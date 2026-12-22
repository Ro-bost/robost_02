// Joint side <-> motor side of the 12 leg motors (RobStride MIT frames).
//
// Hip and thigh drive their joints directly; the knee motor drives the calf through a
// four-bar linkage (assets/robost_hw/knee_linkage.csv): motor angle m(q) and ratio
// r(q) = dm/dq (signed). The controller works in joint units (JointCommand). Each motor runs
//
//   tau_m = tau + kp (pos - m) + kd (vel - m_dot)
//
// on its own encoder angle m, every cycle of its own loop. ToMotor turns a joint-side frame
// into the motor-side frame the robot sends (as leg_test's Transmission::ToMotorFrame, which
// ran on the real leg): r at the joint angles the frame was computed from, pos = m(q_des),
// vel = r qd_des, kp / r^2, kd / r^2, tau / r, each clipped to the motor's MIT range.
// JointTorque is what the motors then do at the current joint state, mapped back to the
// joints (tau_joint = r(q) tau_m). No MuJoCo here: the robot uses the same code.
//
// Motor angles are relative (m(q) from the table, direction +1, zero offset); the robot adds
// each motor's direction and zero offset (hardware calibration) on top, and the position
// range applies to that absolute angle, so pos is not clipped here.
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "robost_mpc/joint_command.hpp"

namespace robost_mpc {

// MIT frame ranges of one motor model (RobStride manuals; leg_test robstride.cpp ModelRange).
struct MitRange {
  double pos, vel, torque, kp, kd;  // [rad], [rad/s], [N m], [N m/rad], [N m s/rad]
  static MitRange RS02() { return {4.0 * M_PI, 44.0, 17.0, 500.0, 5.0}; }
  static MitRange RS06() { return {4.0 * M_PI, 50.0, 36.0, 5000.0, 100.0}; }
};

// The knee four-bar from its table (columns q_calf_rad, motor_rel_rad, ratio), linear
// interpolation, clamped at the table ends.
class KneeLinkage {
 public:
  explicit KneeLinkage(const std::string& csv);

  double MotorRel(double q) const;      // motor angle m(q) [rad], relative
  double Ratio(double q) const;         // r(q) = dm/dq, signed
  double RatioDerivative(double q) const;
  double FromMotorRel(double m) const;  // inverse of MotorRel

 private:
  std::vector<double> q_, motor_, ratio_;           // ascending q
  std::vector<double> motor_sorted_, q_by_motor_;   // for the inverse
};

// One tick's MIT frames for the 12 motors, motor side, controller order.
struct MotorCommand {
  Vec12 pos = Vec12::Zero(), vel = Vec12::Zero(), tau = Vec12::Zero();
  Vec12 kp = Vec12::Zero(), kd = Vec12::Zero();
};

class Transmission {
 public:
  // Motor models per joint type: hip, thigh, calf.
  Transmission(KneeLinkage knee, const MitRange& hip, const MitRange& thigh,
               const MitRange& calf);

  // Joint-side frame -> motor-side frame, with the ratio at the joint angles `q` the frame was
  // computed from (what the robot knows when it sends the frame).
  MotorCommand ToMotor(const JointCommand& c, const Vec12& q) const;
  // The motors' PD at joint state (q, qd), as joint torques.
  Vec12 JointTorque(const MotorCommand& f, const Vec12& q, const Vec12& qd) const;

  const KneeLinkage& knee() const { return knee_; }
  const MitRange& range(int joint) const { return range_[joint % 3]; }

 private:
  KneeLinkage knee_;
  std::array<MitRange, 3> range_;
};

}  // namespace robost_mpc
