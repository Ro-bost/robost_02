// The SPI link to the two Nucleo CAN bridges (hardware/common/spine_protocol.h).
//
// Bridge: one board, one fixed-length SPI transaction at a time (spidev on the Jetson, or a
// simulated board in --fake mode). SpineBoard adds the sequence numbers, the checks and the
// statistics on top.
#pragma once

#include <linux/can.h>

#include <cstdint>
#include <memory>
#include <string>

#include "spine_protocol.h"

namespace robot {

class Bridge {
 public:
  virtual ~Bridge() = default;
  // One transaction: SPINE_XFER_BYTES out of `tx`, as many into `rx`. Throws on I/O errors.
  virtual void Transfer(const uint8_t* tx, uint8_t* rx) = 0;
  virtual std::string Name() const = 0;
};

// /dev/spidevB.C, mode 0, 8 bit, `hz`. Throws std::system_error when it cannot be opened.
std::unique_ptr<Bridge> OpenSpidev(const std::string& device, uint32_t hz);

spine_frame_t ToSpine(const can_frame& f);
can_frame FromSpine(const spine_frame_t& f);

// Frames for one command, per bus.
struct FrameSet {
  uint8_t n[SPINE_BUSES] = {0, 0};
  spine_frame_t f[SPINE_BUSES][SPINE_SLOTS];
  // False when the bus already holds SPINE_SLOTS frames.
  bool Add(int bus, const can_frame& frame) {
    if (n[bus] >= SPINE_SLOTS) return false;
    f[bus][n[bus]++] = ToSpine(frame);
    return true;
  }
};

class SpineBoard {
 public:
  // `board`: the number its jumper should give (checked on every reply).
  SpineBoard(std::unique_ptr<Bridge> bridge, int board);

  // One transaction: a command of `type` with `out`, waiting for `expect` answers per bus
  // (or `deadline_us`) before the bridge arms its next reply. Returns true when the reply that
  // came back is valid: magic, version, CRC and board number. That reply was armed after the
  // previous command (its answers).
  bool Exchange(uint8_t type, const FrameSet& out, const uint8_t expect[SPINE_BUSES],
                uint16_t deadline_us);
  // An empty normal command that only collects what the bridge has armed.
  bool Collect() {
    const uint8_t none[SPINE_BUSES] = {0, 0};
    return Exchange(SPINE_CMD_NORMAL, FrameSet{}, none, 0);
  }

  const spine_reply_t& reply() const { return reply_; }  // the last valid reply
  // The last valid reply answered the command before it (no transaction lost in between).
  bool in_order() const { return in_order_; }
  int board() const { return board_; }
  std::string Name() const { return bridge_->Name(); }

  // statistics
  long transfers = 0;
  long bad_replies = 0;     // CRC / magic / board number wrong (the bridge was not armed, noise)
  long out_of_order = 0;    // valid reply, but not to the previous command (one got lost)
  long boots = 0;           // replies flagged BOOT (the bridge restarted)
  int bad_run = 0;          // bad replies in a row now
  int seen_board = -1;      // board number of the last valid reply (even a wrong one)
  std::string Stats() const;

 private:
  std::unique_ptr<Bridge> bridge_;
  int board_;
  uint32_t seq_ = 0;
  spine_reply_t reply_{};
  bool in_order_ = false;
  alignas(8) uint8_t tx_[SPINE_XFER_BYTES];
  alignas(8) uint8_t rx_[SPINE_XFER_BYTES];
};

}  // namespace robot
