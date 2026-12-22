// Thin MuJoCo adapter for the RS06 scene exported by export_scene.py: fills RobotState
// (robot_state.hpp) from the simulator.
#pragma once

#include <array>

#include <mujoco/mujoco.h>

#include "robost_mpc/robot_state.hpp"

namespace robost_mpc {

class MujocoRobot {
 public:
  // Throws unless the model has kNv generalized velocities (floating base + 12 joints).
  MujocoRobot(const mjModel* m, mjData* d);

  // Valid after mj_step1 / mj_forward.
  RobotState Read() const;

  // Leg kinematics at another foot position: inverse kinematics of the three leg joints
  // (base fixed at its current pose) to put the foot at `foot_world`. Gives the 3x3 foot
  // Jacobian and the joint angles there. Returns false if the foot is out of reach.
  bool LegAt(int leg, const Vec3& foot_world, Mat3* J, Vec3* q) const;

  // Whole-robot inertia about its CoM in the base frame, with the legs in the "stand"
  // keyframe pose (the current pose if the model has none): sum over the base subtree of
  // R_b I_b R_b^T + m_b (|r|^2 1 - r r^T). The model (URDF) is all it reads, so the real
  // robot computes the same matrix from the same model.
  Mat3 StandInertia() const;

  // Clips to the actuator ctrlrange and writes d->ctrl. Superseded in the
  // simulation by ActuatorModel::Apply, which adds the motor T-N envelope.
  void ApplyTorques(const Vec12& tau);

  ~MujocoRobot();
  MujocoRobot(const MujocoRobot&) = delete;
  MujocoRobot& operator=(const MujocoRobot&) = delete;

  int base_body() const { return base_body_; }
  // DOF / actuator index of joint `part` (hip, thigh, calf) of `leg`.
  int dof(int leg, int part) const { return dof_[leg][part]; }
  int actuator(int leg, int part) const { return act_[leg][part]; }
  int site(int leg) const { return site_[leg]; }  // foot site

 private:
  const mjModel* m_;
  mjData* d_;
  mjData* scratch_ = nullptr;  // IK workspace
  int base_body_ = -1;
  int root_qpos_ = -1, root_dof_ = -1;
  std::array<int, kNumLegs> site_{};
  std::array<int, kNumLegs> foot_body_{};
  std::array<std::array<int, 3>, kNumLegs> dof_{};
  std::array<std::array<int, 3>, kNumLegs> act_{};
};

}  // namespace robost_mpc
