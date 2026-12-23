#include "robot_model.hpp"

#include <algorithm>
#include <stdexcept>

namespace robot {

RobotModel::RobotModel(const std::string& path, const std::string& knee_csv) {
  char err[1000] = "";
  const bool binary = path.size() > 4 && path.compare(path.size() - 4, 4, ".mjb") == 0;
  m_ = binary ? mj_loadModel(path.c_str(), nullptr)
              : mj_loadXML(path.c_str(), nullptr, err, sizeof err);
  if (!m_)
    throw std::runtime_error("cannot load the model " + path + (binary ? "" : ": ") + err +
                             " (MuJoCo must be the version that wrote it)");
  m_->opt.timestep = 0.001;  // the brain's clock tick
  m_->opt.disableflags |= mjDSBL_CONTACT | mjDSBL_CONSTRAINT;
  d_ = mj_makeData(m_);
  const int key = mj_name2id(m_, mjOBJ_KEY, "stand");
  if (key >= 0) mj_resetDataKeyframe(m_, d_, key);
  mj_forward(m_, d_);
  robot_ = std::make_unique<robost_mpc::MujocoRobot>(m_, d_);
  std::array<int, 12> act{};
  for (int leg = 0; leg < 4; ++leg)
    for (int j = 0; j < 3; ++j) {
      dof_[3 * leg + j] = robot_->dof(leg, j);
      act[3 * leg + j] = robot_->actuator(leg, j);
      qadr_[3 * leg + j] = m_->jnt_qposadr[m_->dof_jntid[dof_[3 * leg + j]]];
    }
  actuators_ = std::make_unique<robost_mpc::ActuatorModel>(
      m_, dof_, act, knee_csv, robost_mpc::JointCaps::kMotor, 1.0, false);
  for (int j = 0; j < m_->njnt; ++j)
    if (m_->jnt_type[j] == mjJNT_FREE) {
      root_qpos_ = m_->jnt_qposadr[j];
      root_dof_ = m_->jnt_dofadr[j];
      break;
    }
  const int foot = mj_name2id(m_, mjOBJ_BODY, "FR_foot");
  for (int g = 0; g < m_->ngeom; ++g)
    if (m_->geom_bodyid[g] == foot && m_->geom_type[g] == mjGEOM_SPHERE)
      foot_radius_ = m_->geom_size[3 * g];
}

RobotModel::~RobotModel() {
  robot_.reset();
  if (d_) mj_deleteData(d_);
  if (m_) mj_deleteModel(m_);
}

RobotState RobotModel::Stand() {
  const int key = mj_name2id(m_, mjOBJ_KEY, "stand");
  if (key >= 0) mj_resetDataKeyframe(m_, d_, key);
  mj_forward(m_, d_);
  return robot_->Read();
}

std::pair<double, double> RobotModel::range(int j) const {
  const int jnt = m_->dof_jntid[dof_[j]];
  return {m_->jnt_range[2 * jnt], m_->jnt_range[2 * jnt + 1]};
}

RobotState RobotModel::Update(const Vec12& q, const Vec12& qd, const Mat3& R,
                              const Vec3& gyro_body, bool estimated, const Vec3& pos,
                              const Vec3& vel) {
  for (int j = 0; j < 12; ++j) {
    d_->qpos[qadr_[j]] = q(j);
    d_->qvel[dof_[j]] = qd(j);
  }
  const Eigen::Quaterniond quat = Eigen::Quaterniond(R).normalized();
  mjtNum* root = d_->qpos + root_qpos_;
  root[3] = quat.w();
  root[4] = quat.x();
  root[5] = quat.y();
  root[6] = quat.z();
  mjtNum* v = d_->qvel + root_dof_;
  for (int i = 0; i < 3; ++i) v[3 + i] = gyro_body(i);  // free joint: body angular velocity
  if (estimated) {
    for (int i = 0; i < 3; ++i) {
      root[i] = pos(i);
      v[i] = vel(i);
    }
  } else {
    root[0] = pos.x();
    root[1] = pos.y();
    for (int i = 0; i < 3; ++i) v[i] = 0.0;
    mj_kinematics(m_, d_);
    double lowest = 1e9;
    for (int leg = 0; leg < 4; ++leg)
      lowest = std::min(lowest, d_->site_xpos[3 * robot_->site(leg) + 2] - foot_radius_);
    root[2] -= lowest;  // the lowest foot on the floor
  }
  actuators_->PreStep(d_);
  mj_fwdPosition(m_, d_);
  mj_fwdVelocity(m_, d_);
  return robot_->Read();
}

}  // namespace robot
