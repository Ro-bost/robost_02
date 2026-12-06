#include "robost_mpc/state_estimator.hpp"

#include <algorithm>

namespace robost_mpc {

StateEstimator::StateEstimator(const StateEstimatorParams& params, double dt)
    : params_(params), dt_(dt) {}

void StateEstimator::Update(const Vec3& acc_world, const FootArray& foot_rel,
                            const FootArray& foot_rel_vel,
                            const std::array<double, kNumLegs>& fz,
                            const std::array<bool, kNumLegs>& stance, const Vec3& p0) {
  if (!started_) {
    x_.setZero();
    x_.head<3>() = p0;
    for (int leg = 0; leg < kNumLegs; ++leg) x_.segment<3>(6 + 3 * leg) = p0 + foot_rel[leg];
    started_ = true;
  }

  // Trust per foot: 0 in the air, ramping to 1 over the first trust_ramp s of contact.
  std::array<double, kNumLegs> trust{};
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const bool down = stance[leg] && fz[leg] >= params_.contact_force;
    contact_time_[leg] = down ? contact_time_[leg] + dt_ : 0.0;
    trust[leg] = std::clamp(contact_time_[leg] / params_.trust_ramp, 0.0, 1.0);
  }

  // Predict.
  MatN A = MatN::Identity();
  A.block<3, 3>(0, 3) = dt_ * Mat3::Identity();
  x_ = A * x_;
  x_.segment<3>(3) += acc_world * dt_;
  MatN Q = MatN::Zero();
  Q.block<3, 3>(0, 0) = Mat3::Identity() * params_.q_pos * dt_ / 20.0;
  Q.block<3, 3>(3, 3) = Mat3::Identity() * params_.q_vel * dt_ * 9.8 / 20.0;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const double k = 1.0 + (1.0 - trust[leg]) * params_.untrusted;
    Q.block<3, 3>(6 + 3 * leg, 6 + 3 * leg) = Mat3::Identity() * params_.q_foot * dt_ * k;
  }
  P_ = A * P_ * A.transpose() + Q;

  // Measurements.
  Eigen::Matrix<double, kM, kN> H = Eigen::Matrix<double, kM, kN>::Zero();
  Eigen::Matrix<double, kM, 1> y, R_diag;
  const Vec3 v_est = x_.segment<3>(3);
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const double t = trust[leg];
    const double k = 1.0 + (1.0 - t) * params_.untrusted;
    const int f = 6 + 3 * leg;
    // Foot position relative to the body: p_foot - p.
    const int rp = 3 * leg;
    H.block<3, 3>(rp, 0) = -Mat3::Identity();
    H.block<3, 3>(rp, f) = Mat3::Identity();
    y.segment<3>(rp) = foot_rel[leg];
    R_diag.segment<3>(rp).setConstant(params_.r_foot_pos * k);
    // Body velocity from a planted foot; an untrusted foot reports the current estimate.
    const int rv = 3 * kNumLegs + 3 * leg;
    H.block<3, 3>(rv, 3) = Mat3::Identity();
    y.segment<3>(rv) = (1.0 - t) * v_est + t * (-foot_rel_vel[leg]);
    R_diag.segment<3>(rv).setConstant(params_.r_vel * k);
    // Foot height on flat ground.
    const int rz = 6 * kNumLegs + leg;
    H(rz, f + 2) = 1.0;
    y(rz) = (1.0 - t) * x_(f + 2) + t * params_.ground_z;
    R_diag(rz) = params_.r_foot_z * k;
  }

  const Eigen::Matrix<double, kM, 1> innov = y - H * x_;
  const Eigen::Matrix<double, kM, kM> S =
      H * P_ * H.transpose() + Eigen::Matrix<double, kM, kM>(R_diag.asDiagonal());
  const Eigen::Matrix<double, kN, kM> K =
      P_ * H.transpose() * S.ldlt().solve(Eigen::Matrix<double, kM, kM>::Identity());
  x_ += K * innov;
  P_ = (MatN::Identity() - K * H) * P_;
  P_ = 0.5 * (P_ + P_.transpose());

  p_ = x_.head<3>();
  v_ = x_.segment<3>(3);
}

}  // namespace robost_mpc
