#include "spine_core.h"

#include <string.h>

/* now is at or past t (wraps every 71 minutes, as the board's 32-bit microsecond clock). */
static int reached(uint32_t now, uint32_t t) { return (int32_t)(now - t) >= 0; }

/* Ring publication order: the frame first, then the head (one core: a compiler fence). */
#define RELEASE() __atomic_signal_fence(__ATOMIC_RELEASE)
#define ACQUIRE() __atomic_signal_fence(__ATOMIC_ACQUIRE)

void spine_init(spine_core_t* s, uint8_t board, uint32_t now_us) {
  memset(s, 0, sizeof(*s));
  s->board = board;
  s->boot = 1;
  s->wd = SPINE_WD_IDLE;
  s->last_normal_us = now_us;
}

static void tx_push(spine_core_t* s, int bus, const spine_frame_t* f) {
  if (s->tx_count[bus] >= SPINE_TXQ) {
    ++s->tx_drops[bus];
    return;
  }
  s->txq[bus][(s->tx_head[bus] + s->tx_count[bus]) % SPINE_TXQ] = *f;
  ++s->tx_count[bus];
}

static void tx_push_all(spine_core_t* s, spine_frame_t frames[SPINE_BUSES][SPINE_SLOTS],
                        const uint8_t count[SPINE_BUSES]) {
  for (int b = 0; b < SPINE_BUSES; ++b)
    for (int i = 0; i < count[b]; ++i) tx_push(s, b, &frames[b][i]);
}

int spine_tx_next(spine_core_t* s, int bus, spine_frame_t* out) {
  if (s->tx_count[bus] == 0) return 0;
  *out = s->txq[bus][s->tx_head[bus]];
  s->tx_head[bus] = (uint8_t)((s->tx_head[bus] + 1) % SPINE_TXQ);
  --s->tx_count[bus];
  ++s->tx_frames[bus];
  return 1;
}

void spine_tx_failed(spine_core_t* s, int bus) { ++s->tx_drops[bus]; }

void spine_can_received(spine_core_t* s, int bus, const spine_frame_t* f) {
  spine_ring_t* r = &s->rx[bus];
  const uint32_t head = r->head;
  if (head - r->tail >= SPINE_RXQ) {
    ++r->overflows;
    return;
  }
  r->buf[head % SPINE_RXQ] = *f;
  RELEASE();
  r->head = head + 1;
}

/* Keeps only the newest SPINE_SLOTS frames of each ring: a reply carries the motors' latest
 * answers, and a long silence of the master does not fill the ring with old ones. */
static void prune(spine_core_t* s) {
  for (int b = 0; b < SPINE_BUSES; ++b) {
    spine_ring_t* r = &s->rx[b];
    const uint32_t head = r->head;
    uint32_t tail = r->tail;
    while (head - tail > SPINE_SLOTS) {
      ++tail;
      ++s->rx_drops[b];
    }
    r->tail = tail;
  }
}

static void store(spine_frame_t dst[SPINE_BUSES][SPINE_SLOTS], uint8_t n[SPINE_BUSES],
                  const spine_command_t* c) {
  for (int b = 0; b < SPINE_BUSES; ++b) {
    n[b] = c->count[b];
    memcpy(dst[b], c->frames[b], sizeof(spine_frame_t) * c->count[b]);
  }
}

static int any(const uint8_t n[SPINE_BUSES]) {
  for (int b = 0; b < SPINE_BUSES; ++b)
    if (n[b]) return 1;
  return 0;
}

static int answers_in(const spine_core_t* s) {
  for (int b = 0; b < SPINE_BUSES; ++b)
    if (s->rx[b].head - s->rx_mark[b] < s->expect[b]) return 0;
  return 1;
}

int spine_command(spine_core_t* s, const uint8_t* rx, uint32_t now_us) {
  spine_command_t c;
  memcpy(&c, rx, sizeof(c));
  if (!spine_command_valid(&c)) {
    ++s->spi_errors;
    s->echo = 0;
    return 1;  /* a fresh reply right away; its seq shows the command was not taken */
  }
  ++s->commands;
  s->seq = c.seq;
  s->waiting = 0;
  s->echo = 0;
  switch (c.type) {
    case SPINE_CMD_NORMAL:
      for (int b = 0; b < SPINE_BUSES; ++b)
        for (int i = 0; i < c.count[b]; ++i) tx_push(s, b, &c.frames[b][i]);
      s->wd = SPINE_WD_RUN;
      s->last_normal_us = now_us;
      s->cmd_us = now_us;
      s->deadline_us = c.reply_deadline_us;
      for (int b = 0; b < SPINE_BUSES; ++b) {
        s->expect[b] = c.expect[b];
        s->rx_mark[b] = s->rx[b].head;
      }
      s->waiting = 1;
      return c.reply_deadline_us == 0 || answers_in(s);
    case SPINE_CMD_SET_DAMP:
      store(s->damp, s->n_damp, &c);
      s->loaded = (uint8_t)(any(s->n_damp) ? s->loaded | SPINE_STATE_DAMP_LOADED
                                           : s->loaded & ~SPINE_STATE_DAMP_LOADED);
      return 1;
    case SPINE_CMD_SET_OFF:
      store(s->off, s->n_off, &c);
      s->loaded = (uint8_t)(any(s->n_off) ? s->loaded | SPINE_STATE_OFF_LOADED
                                          : s->loaded & ~SPINE_STATE_OFF_LOADED);
      return 1;
    case SPINE_CMD_ECHO:
      store(s->echo_frames, s->echo_count, &c);
      s->echo = 1;
      return 1;
    case SPINE_CMD_DISARM:
      s->wd = SPINE_WD_IDLE;
      return 1;
    default:
      return 1;
  }
}

void spine_bad_transfer(spine_core_t* s) { ++s->spi_errors; }

int spine_poll(spine_core_t* s, uint32_t now_us) {
  const uint32_t since = now_us - s->last_normal_us;
  if (s->wd == SPINE_WD_RUN && since >= SPINE_DAMP_AFTER_MS * 1000u) {
    if (s->loaded & SPINE_STATE_DAMP_LOADED) {
      s->wd = SPINE_WD_DAMP;  /* the first damping frames go out below, now */
      s->next_damp_us = now_us;
    } else {
      tx_push_all(s, s->off, s->n_off);
      s->wd = SPINE_WD_OFF;
    }
  }
  if (s->wd == SPINE_WD_DAMP) {
    if (since >= SPINE_OFF_AFTER_MS * 1000u) {
      tx_push_all(s, s->off, s->n_off);
      s->wd = SPINE_WD_OFF;
    } else if (reached(now_us, s->next_damp_us)) {
      tx_push_all(s, s->damp, s->n_damp);
      s->next_damp_us += SPINE_DAMP_EVERY_MS * 1000u;
      if (reached(now_us, s->next_damp_us)) s->next_damp_us = now_us + SPINE_DAMP_EVERY_MS * 1000u;
    }
  }
  if (!s->waiting) prune(s);
  if (!s->waiting) return 0;
  return answers_in(s) || reached(now_us, s->cmd_us + s->deadline_us);
}

void spine_build_reply(spine_core_t* s, uint32_t now_us,
                       const spine_bus_status_t status[SPINE_BUSES], uint8_t* out) {
  spine_reply_t r;
  memset(&r, 0, sizeof(r));
  r.magic = SPINE_REPLY_MAGIC;
  r.version = SPINE_PROTOCOL_VERSION;
  r.board = s->board;
  r.seq = s->seq;
  r.time_us = now_us;
  r.state = (uint8_t)(s->wd | s->loaded);
  r.flags = s->boot ? SPINE_FLAG_BOOT : 0;
  if (!s->echo) prune(s);
  for (int b = 0; b < SPINE_BUSES; ++b) {
    if (s->echo) {
      r.count[b] = s->echo_count[b];
      memcpy(r.frames[b], s->echo_frames[b], sizeof(spine_frame_t) * s->echo_count[b]);
    } else {
      spine_ring_t* ring = &s->rx[b];
      const uint32_t head = ring->head;
      ACQUIRE();
      uint32_t tail = ring->tail;
      uint8_t n = 0;
      while (tail != head && n < SPINE_SLOTS) r.frames[b][n++] = ring->buf[tail++ % SPINE_RXQ];
      ring->tail = tail;
      r.count[b] = n;
      s->rx_frames[b] += n;
    }
    r.tx_drops[b] = s->tx_drops[b];
    r.rx_drops[b] = (uint16_t)(s->rx_drops[b] + s->rx[b].overflows);
    r.tec[b] = status[b].tec;
    r.rec[b] = status[b].rec;
    r.bus_flags[b] = status[b].flags;
  }
  r.spi_errors = s->spi_errors;
  spine_seal_reply(&r);
  memset(out, 0, SPINE_XFER_BYTES);
  memcpy(out, &r, sizeof(r));
  s->boot = 0;
  s->waiting = 0;
  s->echo = 0;
  ++s->replies;
}
