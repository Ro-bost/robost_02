/* The CAN bridge's logic without any hardware access, so it runs (and is tested) on a PC
 * too: command checks, the CAN transmit queues, the receive rings, building the reply and
 * the watchdog. The board code (bsp.c, main.c) moves bytes and frames in and out.
 *
 * Concurrency on the board: spine_can_received runs in the CAN receive interrupt and only
 * writes a receive ring (single producer, single consumer: the main loop); everything else
 * runs in the main loop.
 */
#ifndef SPINE_CORE_H
#define SPINE_CORE_H

#include <stdint.h>

#include "spine_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPINE_TXQ 8   /* frames waiting for a CAN mailbox, per bus */
#define SPINE_RXQ 32  /* received frames waiting for a reply, per bus (power of two) */

typedef struct {
  spine_frame_t buf[SPINE_RXQ];
  volatile uint32_t head;  /* frames ever written (interrupt) */
  volatile uint32_t tail;  /* frames ever taken (main loop) */
  volatile uint16_t overflows;
} spine_ring_t;

/* What the CAN hardware reports for one bus, for the reply. */
typedef struct {
  uint8_t tec, rec;  /* error counters */
  uint8_t flags;     /* SPINE_BUS_* */
} spine_bus_status_t;

typedef struct {
  uint8_t board;
  /* CAN transmit queues (main loop) */
  spine_frame_t txq[SPINE_BUSES][SPINE_TXQ];
  uint8_t tx_head[SPINE_BUSES], tx_count[SPINE_BUSES];
  /* CAN receive rings (interrupt -> main loop) */
  spine_ring_t rx[SPINE_BUSES];
  /* watchdog frames */
  spine_frame_t damp[SPINE_BUSES][SPINE_SLOTS], off[SPINE_BUSES][SPINE_SLOTS];
  uint8_t n_damp[SPINE_BUSES], n_off[SPINE_BUSES];
  uint8_t loaded;  /* SPINE_STATE_DAMP_LOADED | SPINE_STATE_OFF_LOADED */
  /* the pending reply */
  uint32_t seq;               /* last valid command */
  uint8_t waiting;            /* a reply is due when the answers are in or at the deadline */
  uint32_t cmd_us;            /* when that command came */
  uint32_t deadline_us;       /* after cmd_us */
  uint8_t expect[SPINE_BUSES];
  uint32_t rx_mark[SPINE_BUSES];  /* ring heads at the command: answers come after these */
  uint8_t echo;               /* the reply returns echo_frames */
  uint8_t echo_count[SPINE_BUSES];
  spine_frame_t echo_frames[SPINE_BUSES][SPINE_SLOTS];
  uint8_t boot;               /* the first reply is not out yet */
  /* watchdog */
  uint8_t wd;                 /* enum spine_watchdog */
  uint32_t last_normal_us;    /* last normal command */
  uint32_t next_damp_us;
  /* statistics */
  uint16_t spi_errors;
  uint16_t tx_drops[SPINE_BUSES];
  uint16_t rx_drops[SPINE_BUSES];  /* frames not delivered: replaced by newer ones */
  uint32_t commands, replies, tx_frames[SPINE_BUSES], rx_frames[SPINE_BUSES];
} spine_core_t;

void spine_init(spine_core_t* s, uint8_t board, uint32_t now_us);

/* A complete SPI transaction ended: `rx` holds the master's SPINE_XFER_BYTES. Returns 1 when
 * the next reply is due right away (build it with spine_build_reply and arm the SPI). */
int spine_command(spine_core_t* s, const uint8_t* rx, uint32_t now_us);

/* A transaction ended short or garbled (not SPINE_XFER_BYTES): counted as an SPI error. */
void spine_bad_transfer(spine_core_t* s);

/* Main loop, often: runs the watchdog (queues its frames) and returns 1 when the pending
 * reply is due now (all answers in, or the deadline passed). */
int spine_poll(spine_core_t* s, uint32_t now_us);

/* Writes the reply into `out` (SPINE_XFER_BYTES, zero padded): the newest received frames
 * per bus (older ones beyond SPINE_SLOTS are dropped and counted), state and counters. */
void spine_build_reply(spine_core_t* s, uint32_t now_us,
                       const spine_bus_status_t status[SPINE_BUSES], uint8_t* out);

/* CAN receive interrupt: one frame arrived on `bus`. */
void spine_can_received(spine_core_t* s, int bus, const spine_frame_t* f);

/* Main loop: the next frame to load into a free mailbox of `bus`; 0 when none waits. */
int spine_tx_next(spine_core_t* s, int bus, spine_frame_t* out);

/* A frame that was loaded could not be sent (aborted after a timeout, bus-off). */
void spine_tx_failed(spine_core_t* s, int bus);

#ifdef __cplusplus
}
#endif

#endif /* SPINE_CORE_H */
