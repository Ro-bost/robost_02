// Checks run every control period; any failure stops the robot (motors damped, then
// disabled) and ends the run with the reason.
//
//   motors   a reply older than safety.stale_ms, a fault report, fault flags, left run mode,
//            hotter than safety.temp_max
//   joints   outside the URDF range by more than safety.joint_margin, knee folded past 142 deg
//            (the four-bar's dead point is at 146.7 deg)
//   body     tilted more than safety.tilt_max_deg
//   IMU      no frame for safety.imu_stale_ms
//   bridges  safety.spi_bad_max bad replies in a row, a restart (BOOT flag, or the watchdog
//            frames gone), bus-off, its watchdog fired (this loop stalled for 50 ms)
#pragma once

#include <array>
#include <string>

#include "config.hpp"
#include "motors.hpp"
#include "robost_mpc/convex_mpc.hpp"
#include "spine_link.hpp"

namespace robot {

class Safety {
 public:
  Safety(const RobotConfig& cfg, double control_hz);

  // Call once the motors run and the boards answer (counts restarts from here).
  void Arm(const std::array<SpineBoard*, 2>& boards);

  // "" when all is well, else why the robot must stop. `controlling`: the controller holds
  // the legs (not the damped mode), when a knee folded past 142 deg is a fault.
  std::string Check(const Motors& motors, const Vec12& q, const robost_mpc::Mat3& R,
                    double imu_age_s, const std::array<SpineBoard*, 2>& boards, bool controlling);
  // Warnings that do not stop the robot (printed once each).
  std::string TakeWarning();

 private:
  RobotConfig cfg_;
  int stale_periods_;
  double cos_tilt_;
  std::array<long, 2> boots_{};
  std::array<uint8_t, 2> loaded_{};  // watchdog frames each board held at Arm()
  int warned_flags_ = 0;
  std::string warning_;
};

}  // namespace robot
