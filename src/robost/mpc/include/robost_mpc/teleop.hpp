// Gamepad teleoperation, shared by the simulation viewer and the robot (no MuJoCo / GLFW):
//
//   left stick  up/down vx, left/right vy      right stick left/right  yaw rate
//   A  stand up (from lying / e-stop)          B  lie down (only while standing still)
//   Y  next walking gait (trot <-> walk)       LB + RB  emergency stop (motors damped)
//
// Mode flow: kDamp --A--> kStandUp --posture done--> kWalk --B--> kSitDown --done--> kDamp;
// LB + RB from any mode -> kEStop (damped), A from there stands up again. With no stick
// input the walking controller stands on four feet (LocomotionController auto stand).
#pragma once

#include <string>
#include <vector>

#include "robost_mpc/gamepad.hpp"
#include "robost_mpc/locomotion_controller.hpp"

namespace robost_mpc {

// Command range of one walking gait for one robot build. From the command grid sweeps
// (MPC, 1 kHz control + 2 ms delay, estimators on): sweep_commands.py grid.
struct CommandLimits {
  double vx_fwd = 0.0, vx_back = 0.0;  // [m/s] both positive
  double vy = 0.0;                     // [m/s]
  double wz = 0.0;                     // [rad/s] at standstill
  // The yaw-rate range shrinks with forward speed: wz * (1 - k |vx| / vx_max). Fast walking
  // while turning hard is where the grids failed first.
  double wz_speed_drop = 0.5;
};

// `hip_motor`: "rs02" (the current build) or "rs06" (the what-if build with RS06 hips).
CommandLimits LimitsFor(const std::string& hip_motor, const std::string& gait);

struct ShaperParams {
  double deadzone = 0.10;  // stick radius read as zero (left stick radial, right stick x)
  double expo = 0.30;      // 0 linear .. 1 cubic: finer control near the center
};

// Stick -> twist command: dead zone, expo, scaling to the gait's limits. The acceleration
// limit is the controller's command ramp (ControllerConfig::max_lin_acc / max_yaw_acc).
Command ShapeCommand(const GamepadState& pad, const CommandLimits& lim, const ShaperParams& p);

class Teleop {
 public:
  enum class Mode { kDamp, kStandUp, kWalk, kSitDown, kEStop };
  enum class Event { kNone, kStandUp, kSitDown, kEStop, kGait };

  struct Output {
    Mode mode = Mode::kDamp;
    Event event = Event::kNone;  // what changed this call (one per call)
    Command cmd;                 // shaped twist (zero outside kWalk)
    std::string gait;            // selected walking gait
  };

  // `standing_start`: start in kWalk (robot already standing) instead of kDamp (lying).
  Teleop(std::string hip_motor, std::vector<std::string> gaits, bool standing_start = false,
         ShaperParams shaper = {});

  // Once per control tick. `standing_still`: the walking controller stands on four feet and
  // the commanded twist is zero (lying down is only allowed then).
  Output Update(const GamepadState& pad, bool standing_still);

  // The posture sequence (stand up / lie down) finished: kStandUp -> kWalk, kSitDown -> kDamp.
  void PostureDone();

  Mode mode() const { return mode_; }
  const std::string& gait() const { return gaits_[gait_index_]; }
  CommandLimits limits() const { return LimitsFor(hip_motor_, gait()); }
  const std::string& hip_motor() const { return hip_motor_; }
  static const char* ModeName(Mode m);

 private:
  std::string hip_motor_;
  std::vector<std::string> gaits_;
  ShaperParams shaper_;
  size_t gait_index_ = 0;
  Mode mode_;
  GamepadState prev_;
};

}  // namespace robost_mpc
