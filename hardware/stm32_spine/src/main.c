/* robost spine: CAN bridge between the Jetson (SPI master) and the leg motors.
 *
 * The same firmware runs on both Nucleo-F446RE boards; a jumper on PC0 sets the board
 * number the replies carry. The protocol and the watchdog live in spine_core.c (tested on
 * the PC); this loop moves bytes between it and the hardware:
 *
 *   SPI transaction ends   -> spine_command (frames into the CAN queues)
 *   CAN frame received     -> receive ring (interrupt)
 *   reply due              -> spine_build_reply, arm SPI3 for the next transaction
 *   always                 -> CAN mailboxes, watchdog frames, LED, a log line per second
 *
 * LED: short blink each second = waiting for the Jetson; 1 Hz = commands arriving;
 *      10 Hz = the Jetson went silent, motors damped / disabled by the watchdog.
 */
#include <stdio.h>

#include "board.h"
#include "can.h"
#include "spi_link.h"
#include "spine_core.h"

static spine_core_t g_core;

static void led_update(uint32_t now_us) {
  const uint32_t ms = now_us / 1000u;
  int on;
  switch (g_core.wd) {
    case SPINE_WD_IDLE: on = ms % 1000u < 80u; break;
    case SPINE_WD_RUN: on = ms % 1000u < 500u; break;
    default: on = ms % 100u < 50u; break;
  }
  board_led(on);
}

static const char* wd_name(uint8_t wd) {
  switch (wd) {
    case SPINE_WD_IDLE: return "idle";
    case SPINE_WD_RUN: return "run";
    case SPINE_WD_DAMP: return "DAMP";
    default: return "OFF";
  }
}

/* One line per second: what came and went since the last one, and the error counters. */
static void report(uint32_t now_us, uint32_t short_transfers) {
  static uint32_t next_us = 1000000u;
  static uint32_t commands, replies, tx[SPINE_BUSES], rx[SPINE_BUSES];
  if ((int32_t)(now_us - next_us) < 0) return;
  next_us += 1000000u;
  if ((int32_t)(now_us - next_us) >= 0) next_us = now_us + 1000000u;
  spine_bus_status_t st[SPINE_BUSES];
  can_status(st);
  char bus[SPINE_BUSES][96];
  for (int b = 0; b < SPINE_BUSES; ++b) {
    const uint32_t txn = g_core.tx_frames[b] - tx[b], rxn = g_core.rx_frames[b] - rx[b];
    tx[b] = g_core.tx_frames[b];
    rx[b] = g_core.rx_frames[b];
    snprintf(bus[b], sizeof bus[b], "can%d tx %lu rx %lu drop %u/%u abort %lu tec %u rec %u%s%s",
             b + 1, (unsigned long)txn, (unsigned long)rxn, (unsigned)g_core.tx_drops[b],
             (unsigned)(g_core.rx_drops[b] + g_core.rx[b].overflows),
             (unsigned long)can_aborted(b), (unsigned)st[b].tec, (unsigned)st[b].rec,
             (st[b].flags & SPINE_BUS_OFF) ? " BUS-OFF" : "",
             (st[b].flags & SPINE_BUS_PASSIVE) ? " passive" : "");
  }
  board_log("wd %s%s%s | cmd %lu rep %lu | spi err %u (short %lu, unarmed %lu) | %s | %s",
            wd_name(g_core.wd), (g_core.loaded & SPINE_STATE_DAMP_LOADED) ? " +damp" : "",
            (g_core.loaded & SPINE_STATE_OFF_LOADED) ? " +off" : "",
            (unsigned long)(g_core.commands - commands), (unsigned long)(g_core.replies - replies),
            (unsigned)g_core.spi_errors, (unsigned long)short_transfers,
            (unsigned long)spi_link_unarmed(), bus[0], bus[1]);
  commands = g_core.commands;
  replies = g_core.replies;
}

int main(void) {
  const board_clock_t clock = board_clock_init();
  board_init();
  const uint8_t id = board_id();
  spine_init(&g_core, id, board_us());
  const uint32_t joined = can_init(&g_core);
  spi_link_init();

  board_log("----------------------------------------");
  board_log("robost spine bridge: board %u, protocol %d", (unsigned)id, SPINE_PROTOCOL_VERSION);
  board_log("clock: %s", clock == CLOCK_HSE_BYPASS
                             ? "180 MHz from the ST-LINK 8 MHz"
                             : "180 MHz from the internal RC (ST-LINK clock missing: CAN timing "
                               "less tolerant)");
  board_log("reset: %s", board_reset_cause());
  board_log("CAN1 %s, CAN2 %s (1 Mbit/s)", (joined & 1u) ? "on the bus" : "waiting for an idle bus",
            (joined & 2u) ? "on the bus" : "waiting for an idle bus");
  board_watchdog_start();

  int reply_due = 1;  /* the first reply (BOOT flag) */
  uint32_t unarmed_seen = 0, short_transfers = 0;
  for (;;) {
    board_watchdog_kick();
    const uint32_t now = board_us();

    const uint8_t* rx;
    const int got = spi_link_take(&rx);
    if (got == SPINE_XFER_BYTES) {
      if (spine_command(&g_core, rx, now)) reply_due = 1;
    } else if (got >= 0) {
      spine_bad_transfer(&g_core);
      ++short_transfers;
      reply_due = 1;  /* a fresh reply for the master's retry */
    }
    const uint32_t unarmed = spi_link_unarmed();
    for (; unarmed_seen != unarmed; ++unarmed_seen) spine_bad_transfer(&g_core);

    if (spine_poll(&g_core, now)) reply_due = 1;
    if (reply_due && !spi_link_armed() && spi_link_nss_high()) {
      spine_bus_status_t st[SPINE_BUSES];
      can_status(st);
      spine_build_reply(&g_core, board_us(), st, spi_link_tx_buffer());
      spi_link_arm();
      reply_due = 0;
    }

    can_service(now);
    led_update(now);
    report(now, short_transfers);
  }
}
