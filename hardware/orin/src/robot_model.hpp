// The robot's MuJoCo model, filled from its sensors each control period: no physics, only
// kinematics and the dynamics terms the controller needs (RobotState through MujocoRobot).
//
//   joints      encoders (motors)
//   orientation IMU, angular velocity IMU gyro (body axes, as the model's free joint)
//   position    while walking: the state estimator's; otherwise standing on the lowest foot
//   velocity    while walking: the state estimator's; otherwise zero
//
// Contacts are off (the model has a floor; the robot learns about the ground from its
// estimators). Before the forward pass ActuatorModel::PreStep sets the knee's reflected rotor
// inertia for its angle, as in the simulation.
#pragma once

#include <memory>
#include <string>

#include <mujoco/mujoco.h>

#include "robost_mpc/actuator_model.hpp"
#include "robost_mpc/mujoco_robot.hpp"
#include "robost_mpc/robot_state.hpp"

namespace robot {

using robost_mpc::Mat3;
using robost_mpc::RobotState;
using robost_mpc::Vec12;
using robost_mpc::Vec3;

class RobotModel {
 public:
  // Loads the model (.mjb or .xml), clock tick 1 ms (the brain's), contacts off.
  RobotModel(const std::string& model_path, const std::string& knee_csv);
  ~RobotModel();
  RobotModel(const RobotModel&) = delete;
  RobotModel& operator=(const RobotModel&) = delete;

  mjModel* model() { return m_; }
  mjData* data() { return d_; }
  robost_mpc::MujocoRobot& robot() { return *robot_; }
  robost_mpc::ActuatorModel& actuators() { return *actuators_; }
  // RobotState in the model's "stand" keyframe (for RobotBrain).
  RobotState Stand();

  // Fills the model from the measurements; `pos` / `vel` are used when `estimated`, else the
  // base stands on its lowest foot (x, y from pos) at rest.
  RobotState Update(const Vec12& q, const Vec12& qd, const Mat3& R, const Vec3& gyro_body,
                    bool estimated, const Vec3& pos, const Vec3& vel);

  // Joint range [rad] of joint j (controller order) in the model.
  std::pair<double, double> range(int j) const;
  double foot_radius() const { return foot_radius_; }

 private:
  mjModel* m_ = nullptr;
  mjData* d_ = nullptr;
  std::unique_ptr<robost_mpc::MujocoRobot> robot_;
  std::unique_ptr<robost_mpc::ActuatorModel> actuators_;
  int root_qpos_ = 0, root_dof_ = 0;
  std::array<int, 12> qadr_{}, dof_{};
  double foot_radius_ = 0.0;
};

}  // namespace robot
