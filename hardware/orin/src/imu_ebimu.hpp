// EBIMU-9DOFV6 (E2BOX) on a serial port, binary ("HEX") output:
//
//   0x55 0x55 | int16 big endian values of the enabled outputs | uint16 checksum
//
// imu.fields lists the outputs in their order in the frame (default quat gyro acc stamp: the
// quaternion as z, y, x, w; gyro x, y, z; acceleration x, y, z; a time stamp), imu.*_scale
// their counts per unit. The checksum (16-bit byte sum, with or without the start bytes, high
// byte first or last) is detected from the first frames.
//
// The sensor's axes and world frame map to the robot's through imu.axes / imu.world /
// imu.quat; imu_test shows the result and the gravity check.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "config.hpp"

namespace robot {

struct ImuSample {
  int64_t t_ns = 0;  // when the frame was complete (CLOCK_MONOTONIC)
  Eigen::Quaterniond quat = Eigen::Quaterniond::Identity();  // as the sensor sent it
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();  // [rad/s], sensor axes
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();   // [m/s^2] specific force, sensor axes
  uint16_t stamp = 0;
  long seq = 0;  // frames so far
};

// The robot's view of a sample: body -> world rotation (z up), body rates and specific force.
struct ImuBody {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d gyro = Eigen::Vector3d::Zero();  // [rad/s] body axes
  Eigen::Vector3d acc = Eigen::Vector3d::Zero();   // [m/s^2] body axes, +g up at rest
};
ImuBody ToBody(const ImuSample& s, const ImuConfig& cfg);

// A serial port in raw mode at `baud` (throws std::system_error).
int OpenSerial(const std::string& dev, int baud);

// Angle [deg] between the accelerometer's up (specific force) and the up the orientation
// predicts: small when the mapping is right and the robot is still.
double GravityMismatchDeg(const ImuBody& b);

class EbimuParser {
 public:
  explicit EbimuParser(const ImuConfig& cfg);
  // One byte in; true when it completed a frame that passed the checksum (into *out).
  bool Push(uint8_t byte, ImuSample* out);
  int frame_bytes() const { return len_; }
  int checksum_variant() const { return variant_; }  // -1 until detected
  long frames = 0, bad_checksum = 0, skipped = 0;

  // Builds a frame (fake IMU, tests) with checksum variant 0 (sum from the start bytes, high
  // byte first).
  std::vector<uint8_t> Encode(const ImuSample& s) const;

 private:
  bool Check() const;
  void Decode(ImuSample* out) const;
  void Drop(int k);

  ImuConfig cfg_;
  std::vector<int> layout_;  // per value: 0 quat z,1 y,2 x,3 w, 4..6 gyro, 7..9 acc, 10 stamp, -1 unused
  int len_ = 0;
  uint8_t buf_[64];
  int n_ = 0;
  int variant_ = -1;
  int votes_[4] = {0, 0, 0, 0};
};

class ImuReader {
 public:
  // fd < 0: opens cfg.device as a serial port at cfg.baud (raw). Otherwise reads `fd` (a pipe
  // from the fake IMU), and owns it.
  explicit ImuReader(const ImuConfig& cfg, int fd = -1);
  ~ImuReader();
  ImuReader(const ImuReader&) = delete;
  ImuReader& operator=(const ImuReader&) = delete;

  void Start(int cpu);
  bool Latest(ImuSample* s) const;  // false until the first frame
  void Send(const std::string& text);  // configuration commands
  long frames() const { return frames_.load(); }
  long bad_checksum() const { return bad_.load(); }
  int checksum_variant() const { return variant_.load(); }
  int frame_bytes() const { return parser_.frame_bytes(); }

 private:
  void Run(int cpu);

  ImuConfig cfg_;
  int fd_ = -1;
  EbimuParser parser_;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::atomic<long> frames_{0}, bad_{0};
  std::atomic<int> variant_{-1};
  mutable std::mutex mu_;
  ImuSample latest_;
  bool have_ = false;
  mutable ImuSample cached_;  // Latest(): what the caller got last (one caller at a time)
  mutable bool cached_have_ = false;
};

}  // namespace robot
