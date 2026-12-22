// Whole-body impulse control (WBIC).
//
// Reference: D. Kim, J. Di Carlo, B. Katz, G. Bledt, S. Kim, "Highly Dynamic Quadruped
// Locomotion via Whole-Body Impulse Control and Model Predictive Control", 2019.
//
// 1. Prioritized tasks (contact, then body orientation, body position, swing feet), each
//    projected into the null space of those before it, give joint position and velocity
//    commands (eq. 16, 17, 24) and a configuration acceleration (eq. 18, 21).
// 2. A QP relaxes the floating-base acceleration and the MPC reaction forces just enough
//    for the floating-base dynamics to hold with friction-cone forces (eq. 25).
// 3. Joint torques follow from the full equation of motion (eq. 26). The joint PD on the
//    joint commands (eq. 24) runs in the motors (MIT frames, see joint_command.hpp), as
//    the paper's 40 kHz joint loop: the output carries the commands, not the PD torque.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "robost_mpc/robot_state.hpp"

namespace robost_mpc {

struct WbicParams {
  // Task gains, Table I: [1/s^2] and [1/s].
  double kp_body_ori = 100.0, kd_body_ori = 10.0;
  double kp_body_pos = 100.0, kd_body_pos = 10.0;
  double kp_foot = 100.0, kd_foot = 10.0;
  // The MPC's xy reference is the integrated command and may run well ahead of the body;
  // the body position task only sees the error up to this distance (as MIT's controller).
  double max_body_xy_err = 0.02;  // [m]
  double w_force = 1.0;  // Q1: reaction force relaxation
  double w_base = 0.1;   // Q2: floating-base acceleration relaxation
  double mu = 0.6;  // friction cone, inner pyramid as in the MPC: |fx|, |fy| <= mu / sqrt(2) f_z
  // Joint PD on the joint commands, per joint type (hip, thigh, calf) [N m/rad], [N m s/rad].
  // Mini-Cheetah used 3 / 0.3 (hip kd 1) on a 40 kHz joint loop; here the motors run it.
  Vec3 joint_kp = Vec3(3.0, 3.0, 3.0);
  Vec3 joint_kd = Vec3(1.0, 0.3, 0.3);
};

// A 3-D task x(q): Jacobian over the generalized velocity, and its references.
struct WbicTask {
  Mat3xNv J = Mat3xNv::Zero();
  Vec3 Jdot_qd = Vec3::Zero();     // J_dot qvel
  Vec3 err = Vec3::Zero();         // x_des - x (orientation: rotation vector, world)
  Vec3 vel_des = Vec3::Zero(), vel = Vec3::Zero();
  Vec3 acc_des = Vec3::Zero();
  double kp = 0.0, kd = 0.0;
};

struct WbicOutput {
  Vec12 tau = Vec12::Zero();       // joint torques (eq. 26), controller order, without the PD
  Vec12 dq = Vec12::Zero();        // joint position command minus the measured angle (eq. 24)
  Vec12 qd_cmd = Vec12::Zero();    // joint velocity command (eq. 17)
  Vec12 forces = Vec12::Zero();    // reaction forces after relaxation (world, on the robot)
  bool qp_ok = true;
};

class Wbic {
 public:
  explicit Wbic(const WbicParams& params);
  ~Wbic();
  // A copy starts with its own (empty) solver workspace: two objects never share one.
  Wbic(const Wbic& other);
  Wbic& operator=(const Wbic& other);
  Wbic(Wbic&&) noexcept;
  Wbic& operator=(Wbic&&) noexcept;

  // `contact`: feet held on the ground. `f_mpc`: MPC reaction forces (world, on the robot).
  // `tasks`: in priority order.
  WbicOutput Compute(const RobotState& s, const std::array<bool, kNumLegs>& contact,
                     const Vec12& f_mpc, const std::vector<WbicTask>& tasks) const;

  const WbicParams& params() const { return params_; }

 private:
  WbicParams params_;
  // One OSQP solver per number of feet on the ground (fixed sparsity each), kept between
  // ticks: the data is updated in place and the previous solution warm-starts the next.
  struct Workspace;
  mutable std::unique_ptr<Workspace> ws_;
};

}  // namespace robost_mpc
