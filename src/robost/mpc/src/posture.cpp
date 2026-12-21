#include "robost_mpc/posture.hpp"

#include <algorithm>
#include <utility>

namespace robost_mpc {

std::vector<PostureStep> StandUpSteps(const Poses& p) {
  return {
      {p.lie, 1.0, 0.0, 0.0},     // tuck the (possibly splayed) legs, unloaded
      {p.crouch, 1.5, 0.0, 1.0},  // feet under the hips: lifts the belly, takes the weight
      {p.stand, 1.5, 1.0, 1.0},   // rise
      {p.stand, 0.5, 1.0, 1.0},   // settle before the walking controller takes over
  };
}

std::vector<PostureStep> LieDownSteps(const Poses& p) {
  return {
      {p.crouch, 1.5, 1.0, 1.0},  // lower
      {p.lie, 1.5, 1.0, 0.0},     // put the belly down, hand the weight to it
      {p.lie, 0.3, 0.0, 0.0},
  };
}

std::vector<PostureStep> RiseSteps(const Poses& p, double seconds) {
  return {{p.stand, seconds, 1.0, 1.0}, {p.stand, 0.5, 1.0, 1.0}};
}

void PostureController::Start(const Vec12& q_now, std::vector<PostureStep> steps) {
  steps_ = std::move(steps);
  step_ = 0;
  t_ = 0.0;
  from_ = q_now;
}

JointCommand PostureController::Update(double dt, const RobotState& s) {
  JointCommand c;
  if (steps_.empty()) return Damp();
  const PostureStep& st = steps_[std::min(step_, steps_.size() - 1)];
  const double x = done() ? 1.0 : std::min(t_ / st.duration, 1.0);
  const double blend = x * x * (3.0 - 2.0 * x);
  const double rate = done() ? 0.0 : 6.0 * x * (1.0 - x) / st.duration;
  const double ff = st.ff0 + blend * (st.ff1 - st.ff0);
  const Vec3 weight(0.0, 0.0, ff * mass_ * 9.81 / kNumLegs);
  c.kp.setConstant(params_.kp);
  c.kd.setConstant(params_.kd);
  const Vec12 span = st.q - from_;
  c.q_des = from_ + blend * span;
  c.qd_des = rate * span;
  for (int leg = 0; leg < kNumLegs; ++leg)  // stance convention: -J^T f + bias
    c.tau_ff.segment<3>(3 * leg) = -s.J_leg[leg].transpose() * weight + s.leg_bias[leg];
  if (!done()) {
    t_ += dt;
    if (t_ >= st.duration) {
      from_ = st.q;
      t_ = 0.0;
      ++step_;
    }
  }
  return c;
}

JointCommand PostureController::Damp() const {
  JointCommand c;
  for (int leg = 0; leg < kNumLegs; ++leg) c.kd.segment<3>(3 * leg) = params_.damp_kd;
  return c;
}

}  // namespace robost_mpc
