// One control tick's MIT-mode frames for the 12 motors (joint units, controller order).
//
// The RobStride driver computes
//
//   tau = tau_ff + kp (q_des - q) + kd (qd_des - qd)
//
// every cycle of its own loop from its own encoder, between CAN frames and without the CAN
// delay. With kp = kd = 0 the host's tau_ff is the whole torque (torque-only control).
// The knee gains are joint-side: its motor sees them divided by r(q)^2 (four-bar ratio).
#pragma once

#include "robost_mpc/convex_mpc.hpp"

namespace robost_mpc {

// MIT frame gain ranges, motor side (RobStride 02 / 06 manuals; leg_test MIT_GAIN_MAX).
// Joint order within a leg: hip (RS02), thigh (RS06), calf (RS06).
inline const Vec3 kMitKpMax(500.0, 5000.0, 5000.0);  // [N m/rad]
inline const Vec3 kMitKdMax(5.0, 100.0, 100.0);      // [N m s/rad]
// MIT frame torque field range, motor side: a frame's tau_ff is cut to it before the motor
// adds its PD.
inline const Vec3 kMitTauMax(17.0, 36.0, 36.0);      // [N m]

struct JointCommand {
  Vec12 q_des = Vec12::Zero();
  Vec12 qd_des = Vec12::Zero();
  Vec12 tau_ff = Vec12::Zero();
  Vec12 kp = Vec12::Zero();
  Vec12 kd = Vec12::Zero();

  static JointCommand TorqueOnly(const Vec12& tau) {
    JointCommand c;
    c.tau_ff = tau;
    return c;
  }

  // The motors' torque at joint state (q, qd).
  Vec12 Torque(const Vec12& q, const Vec12& qd) const {
    return tau_ff + kp.cwiseProduct(q_des - q) + kd.cwiseProduct(qd_des - qd);
  }
};

}  // namespace robost_mpc
