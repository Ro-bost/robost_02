/* PC test of the bridge logic (spine_core.c) and the SPI frame format (spine_protocol.h):
 * fake commands, CAN answers and time. Exit code 0 when every check passes. */
#include <stdio.h>
#include <string.h>

#include "spine_core.h"

static int failures = 0;

#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

static const spine_bus_status_t kOk[SPINE_BUSES] = {{0, 0, 0}, {0, 0, 0}};

static spine_frame_t Frame(uint32_t id, uint8_t first) {
  spine_frame_t f;
  memset(&f, 0, sizeof(f));
  f.id = id | SPINE_ID_EXT;
  f.dlc = 8;
  for (int i = 0; i < 8; ++i) f.data[i] = (uint8_t)(first + i);
  return f;
}

static void Command(uint8_t* buf, uint8_t type, uint32_t seq, int n0, int n1, int expect,
                    uint16_t deadline) {
  spine_command_t c;
  memset(&c, 0, sizeof(c));
  c.magic = SPINE_CMD_MAGIC;
  c.version = SPINE_PROTOCOL_VERSION;
  c.type = type;
  c.seq = seq;
  c.count[0] = (uint8_t)n0;
  c.count[1] = (uint8_t)n1;
  c.expect[0] = n0 ? (uint8_t)expect : 0;  /* answers only where frames went out */
  c.expect[1] = n1 ? (uint8_t)expect : 0;
  c.reply_deadline_us = deadline;
  for (int b = 0; b < SPINE_BUSES; ++b)
    for (int i = 0; i < c.count[b]; ++i) c.frames[b][i] = Frame(0x01000000u + (uint32_t)(16 * b + i), (uint8_t)(10 * b + i));
  spine_seal_command(&c);
  memset(buf, 0, SPINE_XFER_BYTES);
  memcpy(buf, &c, sizeof(c));
}

static spine_reply_t Reply(spine_core_t* s, uint32_t now) {
  uint8_t out[SPINE_XFER_BYTES];
  spine_build_reply(s, now, kOk, out);
  spine_reply_t r;
  memcpy(&r, out, sizeof(r));
  return r;
}

static int Drain(spine_core_t* s, int bus) {
  spine_frame_t f;
  int n = 0;
  while (spine_tx_next(s, bus, &f)) ++n;
  return n;
}

static void TestCrc(void) {
  CHECK(spine_crc32("123456789", 9) == 0xCBF43926u);
  CHECK(spine_crc32("", 0) == 0x00000000u);
  CHECK(spine_crc32("a", 1) == 0xE8B7BE43u);
  const char* fox = "The quick brown fox jumps over the lazy dog";
  CHECK(spine_crc32(fox, strlen(fox)) == 0x414FA339u);
}

static void TestNormalCycle(void) {
  spine_core_t s;
  spine_init(&s, 1, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_NORMAL, 7, 3, 3, 3, 1200);
  CHECK(spine_command(&s, buf, 100) == 0);  /* waits for the answers */
  spine_frame_t f;
  CHECK(spine_tx_next(&s, 0, &f) && f.id == (0x01000000u | SPINE_ID_EXT) && f.data[0] == 0);
  CHECK(Drain(&s, 0) == 2 && Drain(&s, 1) == 3);
  CHECK(spine_poll(&s, 300) == 0);
  for (int i = 0; i < 3; ++i) {
    spine_frame_t a = Frame(0x02000000u + (uint32_t)i, (uint8_t)(100 + i));
    spine_can_received(&s, 0, &a);
  }
  for (int i = 0; i < 2; ++i) {
    spine_frame_t a = Frame(0x02000010u + (uint32_t)i, (uint8_t)(200 + i));
    spine_can_received(&s, 1, &a);
  }
  CHECK(spine_poll(&s, 600) == 0);  /* one answer on bus 1 still missing */
  spine_frame_t a = Frame(0x02000012u, 202);
  spine_can_received(&s, 1, &a);
  CHECK(spine_poll(&s, 650) == 1);
  const spine_reply_t r = Reply(&s, 650);
  CHECK(spine_reply_valid(&r));
  CHECK(r.seq == 7 && r.board == 1 && r.time_us == 650);
  CHECK(r.count[0] == 3 && r.count[1] == 3);
  CHECK(r.frames[0][0].data[0] == 100 && r.frames[1][2].data[0] == 202);
  CHECK((r.state & SPINE_STATE_WD_MASK) == SPINE_WD_RUN);
  CHECK(r.flags & SPINE_FLAG_BOOT);
  const spine_reply_t r2 = Reply(&s, 700);
  CHECK(!(r2.flags & SPINE_FLAG_BOOT) && r2.count[0] == 0 && r2.count[1] == 0);
  CHECK(spine_poll(&s, 800) == 0);  /* nothing pending after the reply */
}

static void TestDeadline(void) {
  spine_core_t s;
  spine_init(&s, 0, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_NORMAL, 1, 3, 0, 3, 1200);
  CHECK(spine_command(&s, buf, 1000) == 0);
  spine_frame_t a = Frame(0x02000000u, 1);
  spine_can_received(&s, 0, &a);
  spine_can_received(&s, 0, &a);
  CHECK(spine_poll(&s, 2199) == 0);
  CHECK(spine_poll(&s, 2200) == 1);
  CHECK(Reply(&s, 2200).count[0] == 2);
  /* no frames and no answers expected: at once */
  Command(buf, SPINE_CMD_NORMAL, 2, 0, 0, 0, 1200);
  CHECK(spine_command(&s, buf, 3000) == 1);
  /* answers that came before the command do not count toward `expect`, but are delivered */
  spine_can_received(&s, 0, &a);
  Command(buf, SPINE_CMD_NORMAL, 3, 1, 0, 1, 1200);
  CHECK(spine_command(&s, buf, 4000) == 0);
  CHECK(spine_poll(&s, 4100) == 0);
  spine_can_received(&s, 0, &a);
  CHECK(spine_poll(&s, 4200) == 1);
  CHECK(Reply(&s, 4200).count[0] == 2);
}

static void TestBadCommand(void) {
  spine_core_t s;
  spine_init(&s, 0, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_NORMAL, 5, 1, 0, 1, 1200);
  CHECK(spine_command(&s, buf, 0) == 0);
  CHECK(spine_poll(&s, 1200) == 1);
  Reply(&s, 1200);
  Command(buf, SPINE_CMD_NORMAL, 6, 1, 0, 1, 1200);
  buf[20] ^= 0x40;  /* corrupted in transit */
  CHECK(spine_command(&s, buf, 2000) == 1);
  const spine_reply_t r = Reply(&s, 2000);
  CHECK(r.seq == 5 && r.spi_errors == 1);  /* seq not advanced: the master sees the loss */
  CHECK(Drain(&s, 0) == 1);                /* only the first command's frame */
  Command(buf, SPINE_CMD_NORMAL, 8, 5, 0, 1, 1200);  /* five frames in four slots */
  spine_command_t c;
  memcpy(&c, buf, sizeof(c));
  c.count[0] = 5;
  spine_seal_command(&c);
  memcpy(buf, &c, sizeof(c));
  CHECK(spine_command(&s, buf, 3000) == 1 && s.spi_errors == 2);
  spine_bad_transfer(&s);
  CHECK(s.spi_errors == 3);
}

static void TestEcho(void) {
  spine_core_t s;
  spine_init(&s, 0, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_ECHO, 9, 4, 2, 0, 0);
  CHECK(spine_command(&s, buf, 0) == 1);
  CHECK(Drain(&s, 0) == 0 && Drain(&s, 1) == 0);  /* nothing goes on the buses */
  const spine_reply_t r = Reply(&s, 10);
  spine_command_t c;
  memcpy(&c, buf, sizeof(c));
  CHECK(r.count[0] == 4 && r.count[1] == 2 && r.seq == 9);
  CHECK(memcmp(r.frames, c.frames, sizeof(r.frames)) == 0);
  CHECK((r.state & SPINE_STATE_WD_MASK) == SPINE_WD_IDLE);  /* echo does not arm the watchdog */
}

static void TestWatchdog(void) {
  spine_core_t s;
  spine_init(&s, 0, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_SET_DAMP, 1, 3, 3, 0, 0);
  CHECK(spine_command(&s, buf, 0) == 1);
  Command(buf, SPINE_CMD_SET_OFF, 2, 3, 3, 0, 0);
  CHECK(spine_command(&s, buf, 0) == 1);
  CHECK(Drain(&s, 0) == 0);  /* stored, not sent */
  CHECK(s.loaded == (SPINE_STATE_DAMP_LOADED | SPINE_STATE_OFF_LOADED));
  CHECK(spine_poll(&s, 100000) == 0 && Drain(&s, 0) == 0);  /* idle: no watchdog yet */
  Command(buf, SPINE_CMD_NORMAL, 3, 3, 3, 0, 0);
  spine_command(&s, buf, 200000);
  Reply(&s, 200000);
  Drain(&s, 0);
  Drain(&s, 1);
  spine_poll(&s, 249999);
  CHECK(Drain(&s, 0) == 0 && s.wd == SPINE_WD_RUN);
  spine_poll(&s, 250000);  /* 50 ms silent: damping frames now and every 5 ms */
  CHECK(s.wd == SPINE_WD_DAMP && Drain(&s, 0) == 3 && Drain(&s, 1) == 3);
  spine_poll(&s, 254999);
  CHECK(Drain(&s, 0) == 0);
  spine_poll(&s, 255000);
  CHECK(Drain(&s, 0) == 3);
  int sent = 0;
  for (uint32_t t = 255001; t < 2199999; t += 250) {
    spine_poll(&s, t);
    sent += Drain(&s, 0);
  }
  CHECK(s.wd == SPINE_WD_DAMP && sent == 3 * 388);  /* 255 ms .. 2.2 s: one set per 5 ms */
  spine_poll(&s, 2200000);  /* 2 s silent: disable frames once */
  CHECK(s.wd == SPINE_WD_OFF && Drain(&s, 0) == 3);
  spine_poll(&s, 2300000);
  CHECK(Drain(&s, 0) == 0);
  /* the master comes back: running again; DISARM stops the watchdog */
  Command(buf, SPINE_CMD_NORMAL, 4, 0, 0, 0, 0);
  spine_command(&s, buf, 3000000);
  CHECK(s.wd == SPINE_WD_RUN);
  Command(buf, SPINE_CMD_DISARM, 5, 0, 0, 0, 0);
  spine_command(&s, buf, 3000100);
  spine_poll(&s, 4000000);
  CHECK(s.wd == SPINE_WD_IDLE && Drain(&s, 0) == 0);
  /* without damping frames the silence goes straight to the disable frames */
  Command(buf, SPINE_CMD_SET_DAMP, 6, 0, 0, 0, 0);
  spine_command(&s, buf, 4000000);
  CHECK(s.loaded == SPINE_STATE_OFF_LOADED);
  Command(buf, SPINE_CMD_NORMAL, 7, 0, 0, 0, 0);
  spine_command(&s, buf, 5000000);
  spine_poll(&s, 5050000);
  CHECK(s.wd == SPINE_WD_OFF && Drain(&s, 0) == 3);
}

static void TestQueues(void) {
  spine_core_t s;
  spine_init(&s, 0, 0);
  uint8_t buf[SPINE_XFER_BYTES];
  /* the bus is stuck: three commands of four frames, eight fit */
  for (uint32_t i = 0; i < 3; ++i) {
    Command(buf, SPINE_CMD_NORMAL, i, 4, 0, 0, 0);
    spine_command(&s, buf, 1000 * i);
  }
  CHECK(s.tx_drops[0] == 4 && Drain(&s, 0) == 8);
  spine_tx_failed(&s, 0);
  CHECK(s.tx_drops[0] == 5);
  /* ten answers while the master is away: the newest four are delivered */
  for (int i = 0; i < 10; ++i) {
    spine_frame_t a = Frame(0x02000000u, (uint8_t)i);
    spine_can_received(&s, 1, &a);
  }
  const spine_reply_t r = Reply(&s, 5000);
  CHECK(r.count[1] == 4 && r.frames[1][0].data[0] == 6 && r.frames[1][3].data[0] == 9);
  CHECK(r.rx_drops[1] == 6);
  /* a burst larger than the ring between two polls: the ring keeps what it can hold */
  for (int i = 0; i < SPINE_RXQ + 5; ++i) {
    spine_frame_t a = Frame(0x02000000u, (uint8_t)i);
    spine_can_received(&s, 0, &a);
  }
  CHECK(s.rx[0].overflows == 5);
  CHECK(Reply(&s, 6000).count[0] == 4);
}

static void TestClockWrap(void) {
  spine_core_t s;
  const uint32_t t0 = 0xFFFFFF00u;  /* the microsecond clock wraps during the wait */
  spine_init(&s, 0, t0);
  uint8_t buf[SPINE_XFER_BYTES];
  Command(buf, SPINE_CMD_NORMAL, 1, 1, 0, 1, 1200);
  CHECK(spine_command(&s, buf, t0) == 0);
  CHECK(spine_poll(&s, t0 + 1199) == 0);
  CHECK(spine_poll(&s, t0 + 1200) == 1);
}

int main(void) {
  TestCrc();
  TestNormalCycle();
  TestDeadline();
  TestBadCommand();
  TestEcho();
  TestWatchdog();
  TestQueues();
  TestClockWrap();
  printf(failures ? "%d check(s) failed\n" : "spine_core: all checks passed\n", failures);
  return failures ? 1 : 0;
}
