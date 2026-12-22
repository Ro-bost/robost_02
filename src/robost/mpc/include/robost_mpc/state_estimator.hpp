// Body position and linear velocity from what a real robot has: the IMU (orientation,
// angular velocity, linear acceleration) and the joint encoders. Linear Kalman filter of the
// MIT Cheetah software (PositionVelocityEstimator):
//
//   state     x = [p, v, p_foot x 4]  (world, base origin; 18)
//   predict   p += v dt,  v += a dt  (a: IMU acceleration in the world frame, gravity removed)
//   measure   per foot:  p_foot - p = r          (leg kinematics: R and the encoders)
//                        v = -(w x r + R J qd)   (a planted foot does not move)
//                        p_foot.z = ground height
//
// A foot's measurements count only while it is trusted: it must be in estimated contact and
// in scheduled stance (the gait schedule cuts the contact estimator's lag at liftoff, as
// MIT's phase-based trust does), and trust ramps from 0 to 1 over the first `trust_ramp`
// seconds of that. An untrusted foot gets ~100x the noise and
// its velocity / height measurements blend toward the current estimate, so swing feet and
// touchdown impacts do not pull the body. x / y and yaw are not observable from these
// sensors: the position drifts slowly, which the controller tolerates (it uses velocity,
// height and attitude; the body xy error it sees is clipped).
#pragma once

#include <array>

#include <Eigen/Dense>

#include "robost_mpc/convex_mpc.hpp"

namespace robost_mpc {

struct StateEstimatorParams {
  // Process noise (MIT values): IMU position / velocity, foot position.
  double q_pos = 0.02, q_vel = 0.02, q_foot = 0.002;
  // Measurement noise: foot position relative to the body, body velocity, foot height.
  double r_foot_pos = 0.001, r_vel = 0.1, r_foot_z = 0.001;
  double untrusted = 100.0;     // noise multiplier for a foot with trust 0
  double contact_force = 8.0;   // [N] estimated normal force that counts as contact
  double trust_ramp = 0.02;     // [s] contact time until a foot is fully trusted
  double ground_z = 0.0;        // [m] foot site height when it stands on flat ground
};

class StateEstimator {
 public:
  explicit StateEstimator(const StateEstimatorParams& params);

  // Once per control period, with the sensor sample of that period. `dt`: time since the
  // previous call [s] (the control period: 2 ms at 500 Hz). `acc_world`: IMU linear
  // acceleration in the world frame (rotated by the IMU orientation), gravity removed.
  // `foot_rel`: foot minus base origin (world), from the IMU orientation and the encoders.
  // `foot_rel_vel`: velocity of the foot's contact point relative to the base. `fz`:
  // estimated normal force per foot. `stance`: the controller's scheduled stance. The first
  // call starts the filter at `p0` with zero velocity.
  void Update(double dt, const Vec3& acc_world, const FootArray& foot_rel,
              const FootArray& foot_rel_vel, const std::array<double, kNumLegs>& fz,
              const std::array<bool, kNumLegs>& stance, const Vec3& p0);

  const Vec3& pos() const { return p_; }   // base origin, world
  const Vec3& vel() const { return v_; }   // base linear velocity, world

 private:
  static constexpr int kN = 6 + 3 * kNumLegs;       // state size
  static constexpr int kM = 7 * kNumLegs;           // measurements: 3 pos + 3 vel + 1 z per foot
  using VecN = Eigen::Matrix<double, kN, 1>;
  using MatN = Eigen::Matrix<double, kN, kN>;

  StateEstimatorParams params_;
  bool started_ = false;
  VecN x_ = VecN::Zero();
  MatN P_ = MatN::Identity() * 1e-3;
  std::array<double, kNumLegs> contact_time_{};
  Vec3 p_ = Vec3::Zero(), v_ = Vec3::Zero();
};

}  // namespace robost_mpc
