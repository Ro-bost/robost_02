#include "robost_mpc/locomotion_controller.hpp"

#include "robost_mpc/swing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace robost_mpc {
LocomotionController::LocomotionController(const ControllerConfig& cfg, const RobotState& initial,
                                           const Terrain* terrain)
    : cfg_(cfg), mpc_(cfg.mpc), wbic_(cfg.wbic) {
  const Mat3 Rz_T = RotZ(initial.rpy.z()).transpose();
  ground_foot_z_ = 0.0;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    nominal_foot_[leg] = Rz_T * (initial.foot_world[leg] - initial.com);
    nominal_foot_[leg].z() = 0.0;
    ground_foot_z_ += initial.foot_world[leg].z() / kNumLegs;
    liftoff_[leg] = landing_[leg] = initial.foot_world[leg];
    jb_prev_[leg] = initial.R.transpose() * initial.J_leg[leg];
  }
  z_des_ = initial.com.z();
  yaw_des_ = initial.rpy.z();
  xy_des_ = initial.com.head<2>();
  if (StairPlanner::Needed(terrain))
    stairs_ = std::make_unique<StairPlanner>(terrain, cfg.stair, ground_foot_z_, cfg.physics_dt,
                                             cfg.ticks_per_mpc, initial.foot_world);
}

void LocomotionController::SetGait(const Gait& gait, long tick) {
  const long n = cfg_.ticks_per_mpc;
  gait_ = gait;
  // Enter the cycle at the middle of leg 0's stance instead of its start. In
  // a periodic gait the body's pitch/roll rate is zero at mid-stance, which
  // matches the robot starting at rest; entering at touchdown instead throws
  // the first half-cycle to one side (bound/pace/gallop lurch on start).
  const long phase0 = (gait.durations[0] + 1) / 2;
  gait_start_tick_ = ((tick + n - 1) / n) * n - phase0 * n;
}

void LocomotionController::GainCap(const Vec3& q_leg, Vec3* kp_max, Vec3* kd_max) const {
  const double r = cfg_.knee_ratio ? cfg_.knee_ratio(q_leg(2)) : 1.0;
  const Vec3 r2(1.0, 1.0, r * r);
  *kp_max = kMitKpMax.cwiseProduct(r2);
  *kd_max = kMitKdMax.cwiseProduct(r2);
}

JointCommand LocomotionController::Update(long tick, const RobotState& s) {
  auto position = [&]() {
    const long offset = stairs_ ? stairs_->clock_offset() : 0;
    const long rel = std::max(0L, tick - gait_start_tick_ - offset);
    return std::fmod(static_cast<double>(rel) / cfg_.ticks_per_mpc, gait_.segments);
  };
  double segment_pos = position();
  if (stairs_ && std::strcmp(gait_.name, "stand") != 0) {
    stairs_->Gate(gait_, segment_pos, s, liftoff_);  // may shift the gait clock
    segment_pos = position();
  }

  const bool check = ContactCheck();
  std::array<bool, kNumLegs> stance;
  bool landed = false;  // a foot that should push just reached the ground
  for (int leg = 0; leg < kNumLegs; ++leg) {
    stance[leg] = gait_.Stance(leg, segment_pos);
    if (was_stance_[leg] && !stance[leg]) liftoff_[leg] = s.foot_world[leg];
    was_stance_[leg] = stance[leg];
    // Debounce: a touchdown bounce or a single noisy sample does not flip the state.
    const bool raw = s.foot_force[leg] >= cfg_.contact_force;
    touch_change_[leg] = raw == touching_[leg] ? 0 : touch_change_[leg] + 1;
    if (touch_change_[leg] >= cfg_.contact_debounce) {
      touching_[leg] = raw;
      touch_change_[leg] = 0;
      landed |= raw && (stance[leg] || early_[leg]);
    }
    // Paper Sec. II-D: an early contact switches the leg to stance (ground force control)
    // at once; it stays there through its scheduled stance. The first half of a swing is
    // skipped, where the foot is still leaving the ground.
    if (stance[leg] || !check) {
      early_[leg] = false;
    } else if (!early_[leg] && touching_[leg] && gait_.SwingProgress(leg, segment_pos) > 0.5) {
      early_[leg] = landed = true;
    }
  }
  if (stairs_) stairs_->AfterTick(stance);

  // Ramp the command with bounded acceleration: a step from rest to a fast
  // speed otherwise demands one huge push from the first diagonal pair.
  auto ramp = [](double cur, double target, double max_step) {
    return cur + std::clamp(target - cur, -max_step, max_step);
  };
  const double dt = cfg_.physics_dt;
  cmd_.vx = ramp(cmd_.vx, target_cmd_.vx, cfg_.max_lin_acc * dt);
  cmd_.vy = ramp(cmd_.vy, target_cmd_.vy, cfg_.max_lin_acc * dt);
  cmd_.yaw_rate = ramp(cmd_.yaw_rate, target_cmd_.yaw_rate, cfg_.max_yaw_acc * dt);
  // The MPC predicts with dt = ticks_per_mpc but is re-solved every
  // ticks_per_solve; forces are held constant between solves.
  // A foot that lands between solves gets its force right away instead of after
  // up to ticks_per_solve ms of carrying nothing.
  if (tick % cfg_.ticks_per_solve == 0 || (check && landed)) RunMpc(tick, segment_pos, s);

  Vec12 tau;
  JointCommand motor;  // motor-side PD of the swing legs (motor_pd); tau_ff set at the end
  const Mat3 Rt = s.R.transpose();
  // Body acceleration of the MPC's single rigid body under the held forces (base origin
  // taken at the CoM): a = sum f / m + g, I w_dot = sum r x f - w x I w (world frame).
  Vec3 f_sum = Vec3::Zero(), moment = Vec3::Zero();
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const Vec3 f = forces_.segment<3>(3 * leg);
    f_sum += f;
    moment += (s.foot_world[leg] - s.com).cross(f);
  }
  const Mat3 I_world = s.R * cfg_.mpc.inertia_body * Rt;
  const Vec3 body_acc = f_sum / cfg_.mpc.mass - Vec3(0.0, 0.0, cfg_.mpc.gravity);
  const Vec3 body_ang_acc =
      I_world.ldlt().solve(moment - s.omega_world.cross(I_world * s.omega_world));
  // Foot references of the legs not held on the ground, for WBIC.
  std::array<bool, kNumLegs> contact{};
  FootArray ref_pos, ref_vel, ref_acc;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const Mat3& J = s.J_leg[leg];
    const Mat3 Jb = Rt * J;  // d(body-frame foot) / d(q_leg): the fixed-base leg model
    const Mat3 Jb_dot = (Jb - jb_prev_[leg]) / dt;
    jb_prev_[leg] = Jb;
    const bool in_stance = stance[leg] || early_[leg];
    const bool late = in_stance && check && !touching_[leg];
    Vec3 tau_leg;
    if (!late) reaching_[leg] = false;
    if (late) {
      // Stance but the foot is in the air: -J^T f would only swing the light leg, so
      // hold the foot in xy and keep pushing it down. The xy hold is where the foot was
      // when it lost contact (or the swing ended), so a foot that still brushes the
      // ground is not dragged and adds no thrust or braking.
      ++late_ticks_[leg];
      if (!reaching_[leg]) anchor_[leg] = s.foot_world[leg];
      reaching_[leg] = true;
      Vec3 pos = anchor_[leg];
      pos.z() = ground_foot_z_ - cfg_.touchdown_depth;
      const Vec3 vel(0.0, 0.0, -cfg_.reach_speed);
      const Vec3 force = cfg_.swing_kp.cwiseProduct(pos - s.foot_world[leg]) +
                         cfg_.swing_kd.cwiseProduct(vel - s.foot_vel_world[leg]);
      tau_leg = J.transpose() * force + s.leg_bias[leg];
      ref_pos[leg] = pos;
      ref_vel[leg] = vel;
      ref_acc[leg] = Vec3::Zero();
    } else if (in_stance) {
      contact[leg] = true;
      // tau = -J_world^T f: the leg pushes the ground with -f. The leg-link
      // gravity/Coriolis term is added because RS06 legs are ~half the mass.
      tau_leg = -J.transpose() * forces_.segment<3>(3 * leg) + s.leg_bias[leg];
      if (stairs_) tau_leg += J.transpose() * stairs_->ContactSeeking(leg, s);
    } else {
      // Swing: Bezier in xy; z rises to the apex and comes back down, both
      // halves with zero end velocity so the foot lands softly instead of
      // arriving at the sine's peak downward speed.
      const double t_swing = (gait_.segments - gait_.durations[leg]) * cfg_.mpc.dt;
      const double p = std::clamp(gait_.SwingProgress(leg, segment_pos), 0.0, 1.0);
      const Vec3 p0 = liftoff_[leg];
      Vec3 pf = Foothold(leg, s);
      Vec3 pos, vel, acc = Vec3::Zero();  // stair swings give no reference acceleration
      if (stairs_) {
        pf = stairs_->Landing(leg, p, pf);
        stairs_->Swing(leg, p0, pf, cfg_.touchdown_depth, p, t_swing, &pos, &vel);
      } else {
        pf.z() -= cfg_.touchdown_depth;
        LevelSwing(p0, pf, std::max(p0.z(), pf.z()) + cfg_.swing_height, p, t_swing, &pos, &vel,
                   &acc);
      }
      landing_[leg] = pf;

      // Paper eq. (1)-(3): the world-frame trajectory is tracked in the body frame,
      //   tau = Jb^T [Kp (p_ref - p) + Kd (v_ref - v)] + Jb^T Lambda (a_ref - Jb_dot qd) + C qd + G,
      // with Lambda = (Jb M^-1 Jb^T)^-1 the leg's operational-space inertia (M includes the
      // rotor inertia, which dominates for the knee behind its linkage) and Kp = omega^2 Lambda.
      const Vec3 r_ref = pos - s.pos;
      const Vec3 p_ref = Rt * r_ref;
      const Vec3 v_ref = Rt * (vel - s.vel_world - s.omega_world.cross(r_ref));
      const Vec3 p_b = Rt * (s.foot_world[leg] - s.pos);
      const Vec3 v_b = Jb * s.qd_leg[leg];
      const Mat3 lambda = (Jb * s.M_leg[leg].ldlt().solve(Jb.transpose())).inverse();
      const Vec3 kp = cfg_.swing_omega.cwiseAbs2().cwiseProduct(lambda.diagonal());
      Vec3 force = kp.cwiseProduct(p_ref - p_b) + cfg_.swing_kd.cwiseProduct(v_ref - v_b);
      if (cfg_.swing_feedforward) {
        // a_ref is the body-frame reference acceleration, the second derivative of
        // Rt r_ref: Rt (r'' - w_dot x r - 2 w x r' + w x (w x r)), with the body's own
        // acceleration taken from the MPC forces.
        const Vec3& w = s.omega_world;
        const Vec3 r_dot = vel - s.vel_world;
        const Vec3 a_ref = Rt * (acc - body_acc - body_ang_acc.cross(r_ref) -
                                 2.0 * w.cross(r_dot) + w.cross(w.cross(r_ref)));
        force += lambda * (a_ref - Jb_dot * s.qd_leg[leg]);
      }
      tau_leg = Jb.transpose() * force + s.leg_bias[leg];
      if (cfg_.motor_pd) {
        // The motors carry the diagonal of the swing law's joint stiffness and damping
        // around the joint targets (linearized IK of the body-frame reference); the host
        // keeps the rest: tau_ff = tau - (its PD part at the host's state).
        Vec3 kp_j = (Jb.transpose() * kp.asDiagonal() * Jb).diagonal();
        Vec3 kd_j = (Jb.transpose() * cfg_.swing_kd.asDiagonal() * Jb).diagonal();
        Vec3 kp_max, kd_max;
        const Vec3 q_leg = s.q_joint.segment<3>(3 * leg);
        GainCap(q_leg, &kp_max, &kd_max);
        kp_j = kp_j.cwiseMin(kp_max);
        kd_j = kd_j.cwiseMin(kd_max);
        const Mat3 J_inv =
            Jb.transpose() * (Jb * Jb.transpose() + 1e-4 * Mat3::Identity()).inverse();
        const Vec3 dq = J_inv * (p_ref - p_b), qd_des = J_inv * v_ref;
        tau_leg -= kp_j.cwiseProduct(dq) + kd_j.cwiseProduct(qd_des - s.qd_leg[leg]);
        motor.kp.segment<3>(3 * leg) = kp_j;
        motor.kd.segment<3>(3 * leg) = kd_j;
        motor.q_des.segment<3>(3 * leg) = q_leg + dq + cfg_.motor_lead * qd_des;
        motor.qd_des.segment<3>(3 * leg) = qd_des;
      }
      ref_pos[leg] = pos;
      ref_vel[leg] = vel;
      ref_acc[leg] = acc;
    }
    tau.segment<3>(3 * leg) = tau_leg;
  }
  if (cfg_.leg_dynamics) {
    Eigen::Matrix<double, 6, 1> a_base;  // generalized: world linear, body angular
    a_base << body_acc, Rt * body_ang_acc;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      // Stance: J_leg qdd_leg = -(J_base a_base + J_dot qd) keeps the foot still. Damped
      // least squares near the straight-knee singularity.
      Vec3 qdd_leg = Vec3::Zero();
      if (contact[leg]) {
        const Mat3& J = s.J_leg[leg];
        const Vec3 foot_acc = s.J_foot[leg].leftCols<6>() * a_base + s.foot_acc_bias[leg];
        qdd_leg = J.transpose() *
                  (J * J.transpose() + 1e-4 * Mat3::Identity()).ldlt().solve(-foot_acc);
      }
      for (int j = 0; j < 3; ++j) {
        const int v = s.dof[3 * leg + j];
        tau(3 * leg + j) += s.A.row(v).head<6>().dot(a_base) + s.M_leg[leg].row(j).dot(qdd_leg);
      }
    }
  }
  motor.tau_ff = tau;
  if (!cfg_.use_wbic) return motor;

  // WBIC tasks in priority order: body orientation, body position (CoM reference), swing feet.
  const WbicParams& wp = wbic_.params();
  const int nv = static_cast<int>(s.A.rows());
  const double t_ref = (tick - wbc_tick_) * dt;
  std::vector<WbicTask> tasks;
  WbicTask ori;
  ori.J = Eigen::MatrixXd::Zero(3, nv);
  ori.J.block<3, 3>(0, 3) = s.R;  // world angular velocity = R * body angular velocity
  const Mat3 R_des =
      RotZ(yaw_des_ + cmd_.yaw_rate * t_ref) *
      Eigen::AngleAxisd(wbc_pitch_, Vec3::UnitY()).toRotationMatrix();
  const Eigen::AngleAxisd ori_err(R_des * Rt);
  ori.err = ori_err.angle() * ori_err.axis();
  ori.vel_des = Vec3(0.0, 0.0, cmd_.yaw_rate);
  ori.vel = s.omega_world;
  ori.kp = wp.kp_body_ori;
  ori.kd = wp.kd_body_ori;
  tasks.push_back(ori);
  WbicTask pos;
  pos.J = Eigen::MatrixXd::Zero(3, nv);
  pos.J.block<3, 3>(0, 0) = Mat3::Identity();
  pos.err = wbc_pos_ + wbc_vel_ * t_ref - s.com;
  for (int i = 0; i < 2; ++i)
    pos.err(i) = std::clamp(pos.err(i), -wp.max_body_xy_err, wp.max_body_xy_err);
  pos.vel_des = wbc_vel_;
  pos.vel = s.vel_world;
  pos.kp = wp.kp_body_pos;
  pos.kd = wp.kd_body_pos;
  tasks.push_back(pos);
  for (int leg = 0; leg < kNumLegs; ++leg) {
    if (contact[leg]) continue;
    WbicTask foot;
    foot.J = s.J_foot[leg];
    foot.Jdot_qd = s.foot_acc_bias[leg];
    foot.err = ref_pos[leg] - s.foot_world[leg];
    foot.vel_des = ref_vel[leg];
    foot.vel = s.foot_vel_world[leg];
    foot.acc_des = ref_acc[leg];
    foot.kp = wp.kp_foot;
    foot.kd = wp.kd_foot;
    tasks.push_back(foot);
  }
  const WbicOutput w = wbic_.Compute(s, contact, forces_, tasks);
  if (!w.qp_ok) return motor;
  // The joint PD on the WBIC joint commands (eq. 24) runs in the motors.
  JointCommand out;
  out.tau_ff = w.tau;
  out.qd_des = w.qd_cmd;
  out.q_des = s.q_joint + w.dq + cfg_.motor_lead * w.qd_cmd;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    Vec3 kp_max, kd_max;
    GainCap(s.q_joint.segment<3>(3 * leg), &kp_max, &kd_max);
    out.kp.segment<3>(3 * leg) = wp.joint_kp.cwiseMin(kp_max);
    out.kd.segment<3>(3 * leg) = wp.joint_kd.cwiseMin(kd_max);
  }
  return out;
}

void LocomotionController::RunMpc(long tick, double segment_pos, const RobotState& s) {
  const MpcParams& p = cfg_.mpc;
  const int k = p.horizon;
  // References advance by the time since the last solve (extra solves happen on touchdown).
  const long elapsed = last_solve_tick_ < 0 ? cfg_.ticks_per_solve : tick - last_solve_tick_;
  last_solve_tick_ = tick;
  const double solve_dt = elapsed * cfg_.physics_dt;
  const bool is_stand = std::strcmp(gait_.name, "stand") == 0;

  MpcProblem prob;
  prob.x0 << s.rpy, s.com, s.omega_world, s.vel_world;

  // Keep the yaw reference on the same branch as the measured yaw.
  yaw_des_ += cmd_.yaw_rate * solve_dt;
  yaw_des_ = s.rpy.z() + std::remainder(yaw_des_ - s.rpy.z(), 2.0 * M_PI);

  Vec3 v_des = (is_stand || (stairs_ && stairs_->holding())) ? Vec3::Zero() : Vec3(RotZ(s.rpy.z()) * Vec3(cmd_.vx, cmd_.vy, 0.0));
  if (stairs_) {
    std::array<bool, kNumLegs> st;
    for (int leg = 0; leg < kNumLegs; ++leg) st[leg] = gait_.Stance(leg, segment_pos + 1e-6);
    stairs_->LimitVelocity(s, st, &v_des);
  }
  xy_des_ += v_des.head<2>() * solve_dt;

  // Body height and pitch follow the terrain under the predicted footprint.
  // The pitch is the slope of the plane through the front and rear feet, and
  // the height is measured along the body normal, so the legs keep their
  // nominal length on a slope. On flat ground this is (z_des_, 0).
  auto body_ref = [&](double t, double* z, double* pitch) {
    if (!stairs_) {
      *z = z_des_;
      *pitch = 0.0;
      return;
    }
    stairs_->BodyReference(s, v_des, t, z_des_, nominal_foot_, z, pitch);
  };

  prob.x_ref.resize(kStateDim, k);
  prob.contact.resize(kNumLegs, k);
  const double seg0 = segment_pos + 1e-6;
  double z_prev, pitch_now;
  body_ref(0.0, &z_prev, &pitch_now);
  wbc_pos_ = Vec3(xy_des_.x(), xy_des_.y(), z_prev);
  wbc_vel_ = v_des;
  wbc_pitch_ = pitch_now;
  wbc_tick_ = tick;
  for (int n = 0; n < k; ++n) {
    const double t = (n + 1) * p.dt;
    double z_ref, pitch_ref;
    body_ref(t, &z_ref, &pitch_ref);
    prob.x_ref.col(n) << 0.0, pitch_ref, yaw_des_ + cmd_.yaw_rate * t,
        xy_des_.x() + v_des.x() * t, xy_des_.y() + v_des.y() * t, z_ref,
        0.0, 0.0, cmd_.yaw_rate,
        v_des.x(), v_des.y(), (z_ref - z_prev) / p.dt;
    z_prev = z_ref;
    for (int leg = 0; leg < kNumLegs; ++leg)
      prob.contact(leg, n) = gait_.Stance(leg, seg0 + n) ? 1 : 0;
  }
  // An early-touchdown foot is planned on the ground until its scheduled stance. A
  // stance foot that is not on the ground cannot push in the first step; the other
  // legs carry the body until it lands.
  const bool check = ContactCheck();
  std::array<bool, kNumLegs> late{};
  for (int leg = 0; leg < kNumLegs; ++leg) {
    if (check && early_[leg])
      for (int n = 0; n < k && !gait_.Stance(leg, seg0 + n); ++n) prob.contact(leg, n) = 1;
    late[leg] = check && prob.contact(leg, 0) && !touching_[leg];
    if (late[leg]) prob.contact(leg, 0) = 0;
  }

  // Lever arms per horizon step: a foot already on the ground stays where it
  // is; a foot that lands inside the horizon is placed at its planned
  // foothold. Both are taken relative to the predicted CoM at that step.
  for (int leg = 0; leg < kNumLegs; ++leg) prob.r_foot[leg] = s.foot_world[leg] - s.com;
  prob.r_foot_steps.resize(k);
  std::vector<FootArray> foot_plan(k);
  for (int leg = 0; leg < kNumLegs; ++leg) {
    Vec3 foot = late[leg] ? landing_[leg] : s.foot_world[leg];  // a late foot lands there
    bool on_ground = gait_.Stance(leg, seg0) || (check && early_[leg]);
    for (int n = 0; n < k; ++n) {
      const bool st = prob.contact(leg, n);
      if (st && !on_ground) foot = Foothold(leg, s, n * p.dt);
      on_ground = st;
      foot_plan[n][leg] = foot;
      prob.r_foot_steps[n][leg] = foot - (s.com + v_des * (n * p.dt));
    }
  }

  // Stairs: crawl CoM reference and per-leg force bounds.
  if (stairs_) {
    stairs_->CrawlReference(foot_plan, &prob);
    stairs_->ForceLimits(foot_plan, s, nominal_foot_, p.f_max, &prob);
    stairs_->TorqueBounds(foot_plan, s, &prob);
  }

  last_ = mpc_.Solve(prob);
  if (last_.ok) forces_ = last_.forces;
}

bool LocomotionController::ContactCheck() const {
  return cfg_.contact_check && !stairs_ && std::strcmp(gait_.name, "stand") != 0;
}

// Raibert heuristic with capture-point feedback. `t_ahead` shifts the CoM
// prediction for footholds of touchdowns later in the MPC horizon.
Vec3 LocomotionController::Foothold(int leg, const RobotState& s, double t_ahead) const {
  const double t_stance = gait_.durations[leg] * cfg_.mpc.dt;
  const Vec3 v_des = RotZ(s.rpy.z()) * Vec3(cmd_.vx, cmd_.vy, 0.0);
  const Vec3 p_centrifugal =
      0.5 * std::sqrt(s.com.z() / cfg_.mpc.gravity) * s.vel_world.cross(Vec3(0, 0, cmd_.yaw_rate));

  Vec3 shift = v_des * (0.5 * t_stance) + cfg_.foothold_kv * (s.vel_world - v_des) + p_centrifugal;
  shift.z() = 0.0;
  shift.x() = std::clamp(shift.x(), -0.16, 0.16);
  shift.y() = std::clamp(shift.y(), -0.18, 0.18);

  Vec3 com = s.com;
  com.head<2>() += v_des.head<2>() * t_ahead;
  Vec3 target = com + RotZ(s.rpy.z()) * nominal_foot_[leg] + shift;
  if (stairs_) return stairs_->PlaceFoot(target);
  target.z() = ground_foot_z_;
  return target;
}

}  // namespace robost_mpc
