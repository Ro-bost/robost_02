// What the controller knows about the robot at one tick: base state, feet, leg kinematics
// and the dynamics model terms. Filled from MuJoCo in the simulation (MujocoRobot::Read);
// no MuJoCo types here, so the controller builds without it.
//
// Leg order everywhere: FR, FL, RR, RL (same as robost.simulation.hardware).
#pragma once

#include <array>

#include <Eigen/Dense>

#include "robost_mpc/convex_mpc.hpp"

namespace robost_mpc {

// Generalized velocity size: floating base (6) + three joints per leg. Fixed at compile time,
// so every model-sized matrix is a fixed-size Eigen type (no heap allocation per tick).
constexpr int kNv = 6 + 3 * kNumLegs;
using VecNv = Eigen::Matrix<double, kNv, 1>;
using MatNv = Eigen::Matrix<double, kNv, kNv>;
using Mat3xNv = Eigen::Matrix<double, 3, kNv>;

struct RobotState {
  Vec3 rpy;            // roll, pitch, yaw (ZYX)
  Mat3 R;              // body -> world
  Vec3 com;            // whole-robot CoM, world
  Vec3 pos;            // base origin, world
  Vec3 omega_world;    // base angular velocity, world
  Vec3 vel_world;      // base linear velocity, world
  FootArray foot_world;
  FootArray foot_vel_world;
  // Angular velocity of each foot (world; the calf's: gyro + encoders). The foot is a ball:
  // in stance it rolls, and the state estimator takes the contact point below it, not its
  // center, as the point that stands still.
  FootArray foot_omega_world;
  // Normal force on each foot [N]. Read() fills it from the simulator's contact data; with a
  // contact estimator the controller gets the estimated value instead (foot_force_true keeps
  // the simulator value for comparison only).
  std::array<double, kNumLegs> foot_force{};
  std::array<double, kNumLegs> foot_force_true{};
  std::array<Mat3, kNumLegs> J_leg;   // d foot_world / d q_leg  (world frame)
  std::array<Vec3, kNumLegs> leg_bias;  // gravity + Coriolis torques of leg joints
  std::array<Mat3, kNumLegs> M_leg;     // leg-joint block of the mass matrix (incl. rotor armature)
  std::array<Vec3, kNumLegs> qd_leg;    // leg joint velocities (hip, thigh, calf)
  Vec12 q_joint = Vec12::Zero();        // leg joint angles, controller order

  // Full dynamics terms for WBIC: A qdd + b = tau + tau_other + J^T f
  MatNv A = MatNv::Zero();              // mass matrix, incl. rotor armature
  VecNv b = VecNv::Zero();              // Coriolis + gravity
  VecNv tau_other = VecNv::Zero();      // joint damping/friction + the knee's reflected-inertia term
  VecNv qvel = VecNv::Zero();           // generalized velocity (base: world linear, body angular)
  std::array<Mat3xNv, kNumLegs> J_foot;  // full foot Jacobians (world)
  FootArray foot_acc_bias;              // J_foot_dot qvel (world)
  std::array<int, 12> dof{};            // generalized-velocity index of each leg joint, controller order
};

}  // namespace robost_mpc
