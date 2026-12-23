/* SPI link between the Jetson (master) and each Nucleo-F446RE CAN bridge (slave).
 *
 * Every SPI transaction is SPINE_XFER_BYTES long in both directions: the master sends a
 * command (spine_command_t, zero padded), the slave returns the reply it prepared before
 * the transaction (spine_reply_t, zero padded). The bridge relays raw CAN frames: the
 * Jetson builds the RobStride frames itself, the bridge sends them on its two buses and
 * collects what the motors answer.
 *
 *   command N  ->  bridge sends its frames on CAN1 / CAN2, then waits until `expect` frames
 *                  per bus came back (or `reply_deadline_us` passed) and arms the reply
 *   command N+1 <- returns that reply: the motors' answers to the frames of command N
 *
 * A command without frames gets the frames received since the last reply at once, so the
 * master may also exchange twice per control period (read the state, compute, send).
 *
 * Watchdog: once normal commands flow, a bridge that hears none for SPINE_DAMP_AFTER_MS
 * sends the damping frames (SPINE_CMD_SET_DAMP) every SPINE_DAMP_EVERY_MS, and after
 * SPINE_OFF_AFTER_MS the disable frames (SPINE_CMD_SET_OFF). SPINE_CMD_DISARM stops it
 * (a clean shutdown).
 *
 * Both ends are little endian; the structs are laid out with natural alignment (no
 * padding inside, checked below). C99 / C++.
 */
#ifndef SPINE_PROTOCOL_H
#define SPINE_PROTOCOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define SPINE_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define SPINE_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif

#define SPINE_PROTOCOL_VERSION 1
#define SPINE_BUSES 2         /* CAN1, CAN2 */
#define SPINE_SLOTS 4         /* CAN frames per bus in one command / reply */
#define SPINE_XFER_BYTES 168  /* length of every SPI transaction */
#define SPINE_CMD_MAGIC 0xA55Au
#define SPINE_REPLY_MAGIC 0x5AA5u

#define SPINE_DAMP_AFTER_MS 50
#define SPINE_DAMP_EVERY_MS 5
#define SPINE_OFF_AFTER_MS 2000

/* spine_frame_t.id */
#define SPINE_ID_MASK 0x1FFFFFFFu
#define SPINE_ID_EXT 0x80000000u  /* 29-bit extended id (RobStride frames always are) */
#define SPINE_ID_RTR 0x40000000u

typedef struct {
  uint32_t id;      /* id | SPINE_ID_EXT | SPINE_ID_RTR */
  uint8_t dlc;      /* 0..8 */
  uint8_t flags;    /* 0 */
  uint16_t stamp;   /* reply: bridge clock when it arrived [us], low 16 bits; command: 0 */
  uint8_t data[8];
} spine_frame_t;

enum spine_cmd_type {
  SPINE_CMD_NORMAL = 0,    /* send the frames, reply with the answers */
  SPINE_CMD_SET_DAMP = 1,  /* store the frames as the watchdog's damping frames (not sent now) */
  SPINE_CMD_SET_OFF = 2,   /* store the frames as the watchdog's disable frames */
  SPINE_CMD_ECHO = 3,      /* send nothing; the reply carries the command's frames (link test) */
  SPINE_CMD_DISARM = 4,    /* watchdog off until the next normal command (clean shutdown) */
  SPINE_CMD_TYPES
};

typedef struct {
  uint16_t magic;               /* SPINE_CMD_MAGIC */
  uint8_t version;              /* SPINE_PROTOCOL_VERSION */
  uint8_t type;                 /* enum spine_cmd_type */
  uint32_t seq;                 /* the master counts its commands */
  uint8_t count[SPINE_BUSES];   /* frames per bus in `frames` */
  uint8_t expect[SPINE_BUSES];  /* answers per bus to wait for before arming the reply */
  uint16_t reply_deadline_us;   /* arm the reply this long after the command at the latest */
  uint16_t reserved;
  spine_frame_t frames[SPINE_BUSES][SPINE_SLOTS];
  uint32_t crc;                 /* spine_crc32 of everything before it */
} spine_command_t;

/* spine_reply_t.state: watchdog state in the low bits, which safe frames are loaded above. */
enum spine_watchdog {
  SPINE_WD_IDLE = 0,  /* no normal command yet (or disarmed) */
  SPINE_WD_RUN = 1,   /* normal commands arriving */
  SPINE_WD_DAMP = 2,  /* silent master: sending the damping frames */
  SPINE_WD_OFF = 3    /* silent too long: disable frames sent */
};
#define SPINE_STATE_WD_MASK 0x03u
#define SPINE_STATE_DAMP_LOADED 0x10u
#define SPINE_STATE_OFF_LOADED 0x20u

/* spine_reply_t.flags */
#define SPINE_FLAG_MORE 0x01u   /* more received frames wait for the next reply */
#define SPINE_FLAG_BOOT 0x02u   /* first reply since the bridge started (safe frames lost) */

/* spine_reply_t.bus_flags */
#define SPINE_BUS_OFF 0x01u
#define SPINE_BUS_PASSIVE 0x02u
#define SPINE_BUS_WARNING 0x04u

typedef struct {
  uint16_t magic;               /* SPINE_REPLY_MAGIC */
  uint8_t version;              /* SPINE_PROTOCOL_VERSION */
  uint8_t board;                /* board number (jumper on PC0: 0 open, 1 to GND) */
  uint32_t seq;                 /* seq of the last valid command */
  uint32_t time_us;             /* bridge clock when the reply was armed */
  uint8_t count[SPINE_BUSES];   /* frames per bus in `frames` */
  uint8_t state;                /* enum spine_watchdog | SPINE_STATE_*_LOADED */
  uint8_t flags;                /* SPINE_FLAG_* */
  spine_frame_t frames[SPINE_BUSES][SPINE_SLOTS];
  uint16_t spi_errors;          /* commands rejected (magic, version, CRC, counts, type) */
  uint16_t tx_drops[SPINE_BUSES];  /* frames not sent (queue full, bus-off) */
  uint16_t rx_drops[SPINE_BUSES];  /* frames lost (receive queue full) */
  uint8_t tec[SPINE_BUSES];     /* CAN transmit / receive error counters */
  uint8_t rec[SPINE_BUSES];
  uint8_t bus_flags[SPINE_BUSES];  /* SPINE_BUS_* */
  uint32_t crc;                 /* spine_crc32 of everything before it */
} spine_reply_t;

SPINE_STATIC_ASSERT(sizeof(spine_frame_t) == 16, "frame slot layout");
SPINE_STATIC_ASSERT(offsetof(spine_command_t, frames) == 16, "command layout");
SPINE_STATIC_ASSERT(offsetof(spine_command_t, crc) == 144, "command layout");
SPINE_STATIC_ASSERT(sizeof(spine_command_t) == 148, "command layout");
SPINE_STATIC_ASSERT(offsetof(spine_reply_t, frames) == 16, "reply layout");
SPINE_STATIC_ASSERT(offsetof(spine_reply_t, spi_errors) == 144, "reply layout");
SPINE_STATIC_ASSERT(offsetof(spine_reply_t, crc) == 160, "reply layout");
SPINE_STATIC_ASSERT(sizeof(spine_reply_t) == 164, "reply layout");
SPINE_STATIC_ASSERT(sizeof(spine_command_t) <= SPINE_XFER_BYTES, "transfer length");
SPINE_STATIC_ASSERT(sizeof(spine_reply_t) <= SPINE_XFER_BYTES, "transfer length");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "spine_protocol.h assumes a little-endian machine"
#endif

/* CRC-32 as zlib's crc32() (reflected 0xEDB88320, init and final xor 0xFFFFFFFF), four bits
 * at a time from a 16-entry table: small enough for the bridge's flash, ~2 us for a command
 * on the F446. */
static inline uint32_t spine_crc32(const void* data, size_t n) {
  static const uint32_t kTable[16] = {
      0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu, 0x76DC4190u, 0x6B6B51F4u,
      0x4DB26158u, 0x5005713Cu, 0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
      0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu};
  const uint8_t* p = (const uint8_t*)data;
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    c ^= p[i];
    c = (c >> 4) ^ kTable[c & 0x0Fu];
    c = (c >> 4) ^ kTable[c & 0x0Fu];
  }
  return c ^ 0xFFFFFFFFu;
}

static inline void spine_seal_command(spine_command_t* c) {
  c->crc = spine_crc32(c, offsetof(spine_command_t, crc));
}
static inline void spine_seal_reply(spine_reply_t* r) {
  r->crc = spine_crc32(r, offsetof(spine_reply_t, crc));
}

/* 1 when `c` is a command this version understands: magic, version, type, counts, CRC. */
static inline int spine_command_valid(const spine_command_t* c) {
  if (c->magic != SPINE_CMD_MAGIC || c->version != SPINE_PROTOCOL_VERSION) return 0;
  if (c->type >= SPINE_CMD_TYPES) return 0;
  for (int b = 0; b < SPINE_BUSES; ++b) {
    if (c->count[b] > SPINE_SLOTS) return 0;
    for (int i = 0; i < c->count[b]; ++i)
      if (c->frames[b][i].dlc > 8) return 0;
  }
  return c->crc == spine_crc32(c, offsetof(spine_command_t, crc));
}

static inline int spine_reply_valid(const spine_reply_t* r) {
  if (r->magic != SPINE_REPLY_MAGIC || r->version != SPINE_PROTOCOL_VERSION) return 0;
  for (int b = 0; b < SPINE_BUSES; ++b)
    if (r->count[b] > SPINE_SLOTS) return 0;
  return r->crc == spine_crc32(r, offsetof(spine_reply_t, crc));
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* SPINE_PROTOCOL_H */
