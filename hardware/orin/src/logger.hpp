// Per-period log: the control thread puts a row into a lock-free ring, a writer thread turns
// the rows into CSV (one line per control period).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace robot {

struct LogRow {
  double t = 0.0;                  // [s] since the loop started
  float period_us = 0, compute_us = 0;
  uint8_t phase = 0, mode = 0;     // RobotBrain::Phase, Teleop::Mode
  float cmd[3] = {0, 0, 0};        // vx, vy, yaw rate
  float rpy[3] = {0, 0, 0}, gyro[3] = {0, 0, 0}, acc[3] = {0, 0, 0};  // IMU, body
  float pos[3] = {0, 0, 0}, vel[3] = {0, 0, 0};  // base: estimated (walking) or on the feet
  float q[12] = {}, qd[12] = {}, tau[12] = {};   // joints, measured
  float q_des[12] = {}, tau_ff[12] = {};         // joints, commanded
  float fz[4] = {0, 0, 0, 0};      // estimated foot forces
  uint16_t spi_bad = 0;            // bad replies this period
  uint8_t stale_max = 0;           // oldest motor state [periods]
  float temp_max = 0;              // hottest motor [C]
};

class Logger {
 public:
  // Creates the file (and its folder); throws when it cannot.
  Logger(const std::string& path, int cpu);
  ~Logger();
  Logger(const Logger&) = delete;
  Logger& operator=(const Logger&) = delete;
  void Push(const LogRow& r);  // control thread; drops the row when the ring is full
  long dropped() const { return dropped_.load(); }
  const std::string& path() const { return path_; }

 private:
  void Run(int cpu);
  void Write(const LogRow& r);

  static constexpr size_t kRing = 8192;  // ~16 s at 500 Hz
  std::string path_;
  std::FILE* f_ = nullptr;
  std::vector<LogRow> ring_;
  std::atomic<size_t> head_{0}, tail_{0};
  std::atomic<long> dropped_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace robot
