// For the motor tools (motor_check, calibrate): the motors of some legs enabled with zero
// torque, polled for their angles, and switched off again at the end.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "fake_robot.hpp"
#include "hardware.hpp"
#include "motors.hpp"
#include "robost_mpc/transmission.hpp"

namespace robot {

// "FR" -> 0 ... "RL" -> 3, "all" -> all four; throws on anything else.
std::vector<int> ParseLegs(const std::string& s);

class Bench {
 public:
  // Opens the boards of `legs` (fake: the simulated robot, lying, with FakeOffsets in the
  // fake motors; the Motors keep robot.conf's offsets, NaN where not calibrated).
  Bench(const RobotConfig& cfg, bool fake, const std::vector<int>& legs);
  ~Bench();  // motors off, bridges disarmed
  Bench(const Bench&) = delete;
  Bench& operator=(const Bench&) = delete;

  Hardware& hw() { return *hw_; }
  Motors& motors() { return *motors_; }
  const std::vector<int>& joints() const { return joints_; }
  const std::vector<int>& legs() const { return legs_; }

  // Watchdog frames, run mode, CAN timeout, enable (throws naming a silent motor).
  void EnableAll();
  // One exchange of zero-torque frames (call every 2..10 ms once enabled). Returns the bad
  // replies.
  int Poll();
  // "" or why to stop: a motor silent for `stale_ms`, left run mode, fault.
  std::string Check(double stale_ms, double hz) const;

 private:
  RobotConfig cfg_;
  std::vector<int> legs_, joints_;
  std::unique_ptr<robost_mpc::KneeLinkage> knee_;
  std::unique_ptr<FakeRobot> fake_;
  std::unique_ptr<Motors> motors_;
  std::unique_ptr<Hardware> hw_;
  bool enabled_ = false;
};

}  // namespace robot
