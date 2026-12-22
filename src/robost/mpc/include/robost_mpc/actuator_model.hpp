// RobStride actuator model for the RS06 quadruped joints.
//
//   hip (ab/ad)  : RobStride 02, direct drive at the joint
//   thigh        : RobStride 06, direct drive at the joint
//   calf (knee)  : RobStride 06 through a four-bar linkage (knee_linkage.csv)
//
// Motor data are from the RobStride 02 / 06 user manuals (48 V): the T-N
// curve bounds output torque while the motor drives the load (tau * w > 0);
// braking is current limited, so the full peak torque is available there.
// The knee ratio r(q) = d(motor angle)/d(knee angle) maps motor speed
// |r| * |qdot| and joint torque |r| * tau_motor, and gives the reflected rotor
// inertia I_rotor * r(q)^2 that changes with knee angle.
//
// Knee fold limit: the four-bar's fold-side dead point (crank and rod in line)
// is at phi = 146.66 deg (q = -2.5597), only 1.7 deg past the 145 deg hard stop
// (13.6 deg of crank rotation). Near it r grows fast (2.16 at 140 deg, 4.11 at
// 145 deg); past it the motor-knee relation flips sign and position feedback
// runs away. The knee therefore stays inside the 140 deg soft limit (URDF
// safety_controller, crank 27.6 deg from the dead point): Apply turns folding
// torque beyond it into a spring-damper wall, the way the motor driver on the
// robot must, and LegAt plans no foot that needs more fold.
#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

#include <mujoco/mujoco.h>

#include "robost_mpc/convex_mpc.hpp"
#include "robost_mpc/transmission.hpp"

namespace robost_mpc {

constexpr double kKneeSoftFoldQ = -2.44346;  // [rad] phi 140 deg, URDF soft_lower_limit
constexpr double kKneeWallKp = 300.0;        // [N m/rad] wall past the soft limit
constexpr double kKneeWallKd = 6.0;          // [N m s/rad]

struct MotorSpec {
  const char* name;
  double peak_torque;     // [N m] at the motor output shaft
  double rated_torque;    // [N m] continuous
  double rotor_inertia;   // [kg m^2] reflected to the output shaft
  // Output-shaft T-N curve, (speed [rad/s], max torque [N m]), speed ascending.
  std::vector<std::pair<double, double>> tn_curve;

  double MaxTorque(double speed) const;  // motoring envelope at |speed|

  static MotorSpec RS02();
  static MotorSpec RS06();
};

enum class JointCaps {
  kUrdf,   // URDF effort caps (also used by RL): 17 / 23 / 30 N m
  kMotor,  // default: motor peaks only, plus the 30 N m knee structural cap
};

// Per-joint statistics over a run, motor side.
struct ActuatorStats {
  double torque_sq_sum = 0.0;  // for RMS
  double torque_peak = 0.0;
  double speed_peak = 0.0;     // [rad/s] motor output shaft
  long limited_ticks = 0;      // commanded torque was cut by the envelope
  long ticks = 0;
  double q_min = 1e9;          // [rad] joint angle extremes (knee: q_min = most folded)
  double q_max = -1e9;
  long soft_limit_ticks = 0;   // knee past its fold soft limit
};

class ActuatorModel {
 public:
  // `knee_csv`: assets/robost_hw/knee_linkage.csv. `dof`/`act` index the 12 joints
  // in controller order (FR, FL, RR, RL x hip, thigh, calf). Also sets the
  // model's actuator and joint torque ranges to the joint caps.
  // `strength_scale` multiplies the whole envelope (1 = the real motors).
  // `hip_rs06`: what-if, the hip (roll) as an RS06 instead of the RS02 (torque, T-N curve,
  // rotor inertia; the link masses are not changed).
  ActuatorModel(mjModel* m, const std::array<int, 12>& dof, const std::array<int, 12>& act,
                const std::string& knee_csv, JointCaps caps, double strength_scale,
                bool hip_rs06 = false);

  // Before mj_step1: update the knee's reflected inertia for the current angle
  // and apply the matching velocity-dependent term 0.5 I'(q) qdot^2.
  void PreStep(mjData* d);

  // Clip the commanded joint torques to what the motors can deliver at the
  // current joint state and write d->ctrl. Returns the applied torques.
  Vec12 Apply(mjData* d, const Vec12& tau_cmd);

  // Torque each joint of one leg can hold at standstill (no speed derating), for the leg
  // angles `q`. The knee limit depends on the linkage ratio at its angle.
  Vec3 StaticLegLimit(const Vec3& q) const;

  double KneeRatio(double q) const { return knee_.Ratio(q); }  // signed d(motor)/d(knee)
  double KneeRatioDerivative(double q) const { return knee_.RatioDerivative(q); }
  const KneeLinkage& knee() const { return knee_; }
  const Vec12& limit() const { return limit_; }  // joint torque envelope at the last Apply
  const std::array<ActuatorStats, 12>& stats() const { return stats_; }
  const MotorSpec& motor(int joint) const { return joint % 3 == 0 ? hip_ : rs06_; }

 private:
  mjModel* m_;
  std::array<int, 12> dof_, qpos_, act_;
  MotorSpec hip_ = MotorSpec::RS02(), rs06_ = MotorSpec::RS06();
  std::array<double, 3> joint_cap_{};
  double strength_;
  KneeLinkage knee_;
  Vec12 limit_ = Vec12::Zero();
  std::array<ActuatorStats, 12> stats_{};
};

}  // namespace robost_mpc
