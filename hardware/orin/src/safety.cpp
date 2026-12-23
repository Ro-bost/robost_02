#include "safety.hpp"

#include <cmath>
#include <cstdio>

#include "robost_mpc/actuator_model.hpp"

namespace robot {
namespace {

std::string Fmt(const char* f, double a, double b = 0.0) {
  char buf[160];
  std::snprintf(buf, sizeof buf, f, a, b);
  return buf;
}

const char* FlagName(int bit) {
  static const char* const kNames[6] = {"undervoltage", "overcurrent", "overtemperature",
                                        "encoder fault", "stall", "uncalibrated"};
  return kNames[bit];
}

}  // namespace

Safety::Safety(const RobotConfig& cfg, double control_hz)
    : cfg_(cfg),
      stale_periods_(std::max(1, int(std::ceil(cfg.stale_ms * 1e-3 * control_hz)))),
      cos_tilt_(std::cos(cfg.tilt_max_deg * M_PI / 180.0)) {}

void Safety::Arm(const std::array<SpineBoard*, 2>& boards) {
  for (int b = 0; b < 2; ++b)
    if (boards[b]) {
      boots_[b] = boards[b]->boots;
      loaded_[b] = boards[b]->reply().state & (SPINE_STATE_DAMP_LOADED | SPINE_STATE_OFF_LOADED);
    }
}

std::string Safety::Check(const Motors& motors, const Vec12& q, const robost_mpc::Mat3& R,
                          double imu_age_s, const std::array<SpineBoard*, 2>& boards,
                          bool controlling) {
  for (int b = 0; b < 2; ++b) {
    if (!boards[b]) continue;
    const SpineBoard& sb = *boards[b];
    if (sb.bad_run > cfg_.spi_bad_max)
      return "board " + std::to_string(b) + ": " + std::to_string(sb.bad_run) +
             " bad SPI replies in a row (cable, power, bridge firmware?)";
    if (sb.boots > boots_[b]) return "board " + std::to_string(b) + " restarted (BOOT flag)";
    const uint8_t state = sb.reply().state;
    if ((state & loaded_[b]) != loaded_[b])
      return "board " + std::to_string(b) + " lost its watchdog frames (restarted?)";
    if ((state & SPINE_STATE_WD_MASK) == SPINE_WD_DAMP || (state & SPINE_STATE_WD_MASK) == SPINE_WD_OFF)
      return "board " + std::to_string(b) +
             ": its watchdog fired (no command for 50 ms: the control loop stalled)";
    for (int bus = 0; bus < 2; ++bus)
      if (sb.reply().bus_flags[bus] & SPINE_BUS_OFF)
        return "board " + std::to_string(b) + " CAN" + std::to_string(bus + 1) + " is bus-off";
  }
  for (int j = 0; j < kMotors; ++j) {
    const MotorState& s = motors.state(j);
    const std::string name = Motors::Name(j);
    if (s.age > stale_periods_)
      return name + Fmt(": no reply for %.0f ms", 1e3 * s.age / cfg_.control_hz);
    if (s.fault_frame) return name + ": fault report";
    for (int bit = 0; bit < 5; ++bit)
      if (s.flags & (1 << bit)) return name + ": " + FlagName(bit);
    if ((s.flags & 0x20) && !(warned_flags_ & (1 << j))) {
      warned_flags_ |= 1 << j;
      warning_ += name + ": flag 'uncalibrated' set. ";
    }
    if (s.mode != 2) return name + ": left run mode (its CAN timeout or a fault reset it)";
    if (s.temp > cfg_.temp_max) return name + Fmt(": %.0f C, hotter than %.0f C", s.temp, cfg_.temp_max);
    const auto r = JointRange(j / 3, j % 3);
    if (q(j) < r.first - cfg_.joint_margin || q(j) > r.second + cfg_.joint_margin)
      return name + Fmt(" at %.2f rad: outside its range (calibration?) by %.2f rad", q(j),
                        q(j) < r.first ? r.first - q(j) : q(j) - r.second);
    if (controlling && j % 3 == 2 && q(j) < robost_mpc::kKneeSoftFoldQ - 0.035)
      return name + Fmt(": knee folded to %.0f deg (limit 142)", -q(j) * 180.0 / M_PI);
  }
  if (R(2, 2) < cos_tilt_)
    return Fmt("body tilted %.0f deg (limit %.0f)", std::acos(std::max(-1.0, std::min(1.0, R(2, 2)))) * 180.0 / M_PI,
               cfg_.tilt_max_deg);
  if (imu_age_s > cfg_.imu_stale_ms * 1e-3) return Fmt("IMU silent for %.0f ms", imu_age_s * 1e3);
  return "";
}

std::string Safety::TakeWarning() {
  std::string w;
  w.swap(warning_);
  return w;
}

}  // namespace robot
