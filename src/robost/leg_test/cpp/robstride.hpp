// RobStride motors over Linux SocketCAN: the part of the vendor Python SDK
// (robstride_dynamics) that the leg test uses, with the same frame encoding.
//
// Frame layout (private protocol, 1 Mbit/s, 29-bit extended id):
//   id   = type (bits 28..24) | extra (bits 23..8) | device id (bits 7..0)
//   MIT command (type 1): extra = torque (u16); data = pos, vel, kp, kd (u16, big endian)
//   status reply (type 2): extra = flags (bits 13..8) | device id; data = pos, vel, torque,
//                          temperature x 10 (u16, big endian)
#pragma once

#include <linux/can.h>

#include <cstdint>
#include <string>

namespace robstride {

namespace type {
constexpr uint8_t kOperationControl = 1;
constexpr uint8_t kOperationStatus = 2;
constexpr uint8_t kEnable = 3;
constexpr uint8_t kDisable = 4;
constexpr uint8_t kReadParameter = 17;
constexpr uint8_t kWriteParameter = 18;
constexpr uint8_t kFaultReport = 21;
}  // namespace type

constexpr uint8_t kHostId = 0xFF;  // the SDK's host id

namespace param {
constexpr uint16_t kRunMode = 0x7005;     // int8, 0 = operation control (MIT)
constexpr uint16_t kCanTimeout = 0x7028;  // uint32, 20000 = 1 s, 0 = off
}  // namespace param

// MIT frame scaling. RS06 velocity / torque from the manual (4.1.2): the SDK table has
// 20 rad/s and 60 N m, which is wrong (config/leg_test.json real.mit_range).
struct Range {
  double pos, vel, torque, kp, kd;
};
// "rs-00" ... "rs-06"; throws std::invalid_argument for anything else.
Range ModelRange(const std::string& model);

struct MitCommand {
  double pos = 0.0, vel = 0.0, kp = 0.0, kd = 0.0, torque = 0.0;
};

struct Status {
  double pos = 0.0, vel = 0.0, torque = 0.0, temp = 0.0;
  uint8_t flags = 0;  // bit 5 uncalibrated, 4 stall, 3 encoder, 2 temperature,
                      // 1 overcurrent, 0 undervoltage
};

inline uint32_t MakeId(uint8_t type, uint16_t extra, uint8_t device) {
  return (uint32_t(type & 0x1F) << 24) | (uint32_t(extra) << 8) | device;
}

// Same rounding and clipping as the SDK's write_operation_frame.
can_frame EncodeMit(uint8_t device, const MitCommand& cmd, const Range& range);
can_frame EncodeEnable(uint8_t device);
can_frame EncodeDisable(uint8_t device);
can_frame EncodeRead(uint8_t device, uint16_t index);
can_frame EncodeWriteInt8(uint8_t device, uint16_t index, int8_t value);
can_frame EncodeWriteUint32(uint8_t device, uint16_t index, uint32_t value);

enum class Reply { kOther, kStatus, kFault };
// Classifies a received frame. kStatus / kFault set *device (and *status for kStatus);
// kOther is anything else (standard ids, other types).
Reply Decode(const can_frame& frame, uint8_t* device, Status* status, const Range* range);
inline Reply Peek(const can_frame& frame, uint8_t* device) {
  return Decode(frame, device, nullptr, nullptr);
}

// One raw SocketCAN socket. Throws std::system_error on setup failures.
class Bus {
 public:
  explicit Bus(const std::string& channel);
  ~Bus();
  Bus(const Bus&) = delete;
  Bus& operator=(const Bus&) = delete;

  // false when the kernel queue is full (ENOBUFS) instead of blocking.
  bool Send(const can_frame& frame);
  // Waits up to timeout_us (0 = only what has already arrived). On success fills
  // *frame and, if given, *stamp_ns with the kernel receive time (CLOCK_REALTIME).
  bool Receive(can_frame* frame, long timeout_us, int64_t* stamp_ns = nullptr);
  // Error frames (bus-off, lost arbitration, ...) seen by Receive so far.
  long error_frames() const { return error_frames_; }
  int fd() const { return fd_; }

 private:
  int fd_ = -1;
  long error_frames_ = 0;
};

// Blocking request helpers for setup: send, then wait for that motor's reply.
// Return false on timeout or a fault reply.
bool Request(Bus& bus, const can_frame& frame, uint8_t device, long timeout_us = 100000);

// Parameter read (type 17): the 4 value bytes of the reply (little endian). False on
// timeout. Read-only, works with the motor disabled.
bool ReadParameter(Bus& bus, uint8_t device, uint16_t index, uint8_t value[4],
                   long timeout_us = 100000);

int64_t RealtimeNs();  // CLOCK_REALTIME, same clock as the receive stamps

}  // namespace robstride
