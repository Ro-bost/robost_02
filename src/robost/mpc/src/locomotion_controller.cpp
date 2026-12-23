#include "robost_mpc/locomotion_controller.hpp"

#include "robost_mpc/swing.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace robost_mpc {
LocomotionController::LocomotionController(const ControllerConfig& cfg, const RobotState& initial)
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
  tasks_.reserve(2 + kNumLegs);  // body orientation, body position, swing feet
  // Until the first MPC forces take over (mpc_delay, or the worker's first solve) each leg
  // carries a quarter of the weight, as the posture move that stood the robot up did.
  for (int leg = 0; leg < kNumLegs; ++leg) forces_(3 * leg + 2) = cfg_.mpc.mass * cfg_.mpc.gravity / kNumLegs;
  if (cfg_.mpc_async) {
    if (!cfg_.mpc_worker) cfg_.mpc_worker = std::make_shared<AsyncMpc>(cfg_.mpc, cfg_.mpc_thread_init);
    mpc_client_ = cfg_.mpc_worker->NewClient();
  }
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

void LocomotionController::SetWalkGait(const Gait& gait, long tick) {
  walk_gait_ = gait;
  has_walk_gait_ = std::strcmp(gait.name, "stand") != 0;
  stand_pending_ = false;
  idle_count_ = 0;
  if (!has_walk_gait_) {
    SetGait(Gait::Stand(), tick);
  } else if (!cfg_.auto_stand || !standing()) {
    SetGait(gait, tick);  // switch gaits while walking; the next command starts it otherwise
  }
}

LocomotionController::StanceCheck LocomotionController::CheckStance(const RobotState& s) const {
  StanceCheck c;
  const Mat3 Rz = RotZ(s.rpy.z());
  Vec3 centroid = Vec3::Zero(), nominal_mean = Vec3::Zero();
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const Vec3 off = s.foot_world[leg] - (s.com + Rz * nominal_foot_[leg]);
    c.foot_err = std::max(c.foot_err, off.head<2>().norm());
    centroid += s.foot_world[leg] / kNumLegs;
    nominal_mean += nominal_foot_[leg] / kNumLegs;
  }
  c.body_err = (s.com - (centroid - Rz * nominal_mean)).head<2>().norm();
  c.xy_ref_err = (s.com.head<2>() - xy_des_).norm();
  c.yaw_ref_err = std::remainder(s.rpy.z() - yaw_des_, 2.0 * M_PI);
  return c;
}

bool LocomotionController::standing() const { return std::strcmp(gait_.name, "stand") == 0; }

void LocomotionController::AutoStand(long tick, const RobotState& s) {
  auto zero = [](const Command& c, double v, double w) {
    return std::abs(c.vx) <= v && std::abs(c.vy) <= v && std::abs(c.yaw_rate) <= w;
  };
  const bool target_idle = zero(target_cmd_, 1e-6, 1e-6);
  const double speed = s.vel_world.head<2>().norm();
  if (standing()) {
    if (!target_idle || speed > cfg_.recover_v) {
      SetGait(walk_gait_, tick);
      recovering_ = target_idle && cfg_.follow_on_recover;
    }
    idle_count_ = 0;
    return;
  }
  if (!target_idle) {
    idle_count_ = 0;
    stand_pending_ = false;
    recovering_ = false;
    return;
  }
  idle_count_ = zero(cmd_, cfg_.idle_v, cfg_.idle_w) && speed < cfg_.settle_v
                    ? idle_count_ + static_cast<int>(step_ticks_) : 0;
  if (idle_count_ >= cfg_.idle_ticks && !stand_pending_) {
    stand_pending_ = true;
    pending_ticks_ = 0;
  }
}

void LocomotionController::GainCap(const Vec3& q_leg, Vec3* kp_max, Vec3* kd_max,
                                   Vec3* tau_max) const {
  const double r = cfg_.knee_ratio ? cfg_.knee_ratio(q_leg(2)) : 1.0;
  const Vec3 r2(1.0, 1.0, r * r);
  *kp_max = kMitKpMax.cwiseProduct(r2);
  *kd_max = kMitKdMax.cwiseProduct(r2);
  if (tau_max) *tau_max = kMitTauMax.cwiseProduct(Vec3(1.0, 1.0, std::abs(r)));
}

void LocomotionController::PdToMotors(int leg, const Mat3& J, const Vec3& kp, const Vec3& kd,
                                      const Vec3& pos_err, const Vec3& vel_ref,
                                      const RobotState& s, Vec3* tau_leg,
                                      JointCommand* motor) const {
  Vec3 kp_j = (J.transpose() * kp.asDiagonal() * J).diagonal();
  Vec3 kd_j = (J.transpose() * kd.asDiagonal() * J).diagonal();
  Vec3 kp_max, kd_max, tau_max;
  const Vec3 q_leg = s.q_joint.segment<3>(3 * leg);
  GainCap(q_leg, &kp_max, &kd_max, &tau_max);
  kp_j = kp_j.cwiseMin(kp_max);
  kd_j = kd_j.cwiseMin(kd_max);
  const Mat3 J_inv = J.transpose() * (J * J.transpose() + 1e-4 * Mat3::Identity()).inverse();
  const Vec3 dq = J_inv * pos_err, qd_des = J_inv * vel_ref;
  // The host keeps tau - (the motors' PD at this state) as tau_ff. A large step (push
  // recovery) makes the joints' PD share large and tau_ff large with the opposite sign; the
  // MIT frame cuts tau_ff to its torque range (thigh 36 N m), so the motor's sum came out
  // far from tau (side pushes held 14 of 35 instead of 31). Lower that joint's motor gains
  // just enough that tau_ff fits: the sum at this state stays tau.
  for (int i = 0; i < 3; ++i) {
    const double pd = kp_j(i) * dq(i) + kd_j(i) * (qd_des(i) - s.qd_leg[leg](i));
    const double ff = (*tau_leg)(i) - pd;
    if (std::abs(ff) <= tau_max(i) || std::abs(pd) < 1e-9) continue;
    const double scale =
        std::clamp(((*tau_leg)(i) - std::clamp(ff, -tau_max(i), tau_max(i))) / pd, 0.0, 1.0);
    kp_j(i) *= scale;
    kd_j(i) *= scale;
  }
  *tau_leg -= kp_j.cwiseProduct(dq) + kd_j.cwiseProduct(qd_des - s.qd_leg[leg]);
  motor->kp.segment<3>(3 * leg) = kp_j;
  motor->kd.segment<3>(3 * leg) = kd_j;
  motor->q_des.segment<3>(3 * leg) = q_leg + dq + cfg_.motor_lead * qd_des;
  motor->qd_des.segment<3>(3 * leg) = qd_des;
}

JointCommand LocomotionController::Update(long tick, const RobotState& s) {
  step_ticks_ = last_update_tick_ < 0 ? 1 : std::max(1L, tick - last_update_tick_);
  last_update_tick_ = tick;
  if (cfg_.mpc_async) TakeAsyncMpc();  // a solve the worker finished since the last call
  ApplyDueMpc(tick);  // MPC solutions whose computing time (mpc_delay) has passed
  if (cfg_.auto_stand && has_walk_gait_) AutoStand(tick, s);
  long rel = std::max(0L, tick - gait_start_tick_);
  double segment_pos = std::fmod(static_cast<double>(rel) / cfg_.ticks_per_mpc, gait_.segments);
  if (stand_pending_) {
    // Stand at a liftoff that no swing is still in progress at: all four feet are down.
    bool lift = false, swinging = false;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      if (gait_.Stance(leg, segment_pos) || early_[leg]) continue;
      if (was_stance_[leg]) lift = true;
      else swinging = true;
    }
    // ... and with the feet square under the body (or after waiting too long for that).
    const bool square = CheckStance(s).foot_err <= cfg_.stand_foot_tol ||
                        (pending_ticks_ += step_ticks_) * cfg_.physics_dt >= cfg_.stand_square_timeout;
    if (lift && !swinging && square) {
      SetGait(Gait::Stand(), tick);
      stand_pending_ = false;
      if (cfg_.follow_on_recover) {
        // Stand where the feet are: the body centered over them, heading as it is.
        Vec3 centroid = Vec3::Zero(), nominal_mean = Vec3::Zero();
        for (int leg = 0; leg < kNumLegs; ++leg) {
          centroid += s.foot_world[leg] / kNumLegs;
          nominal_mean += nominal_foot_[leg] / kNumLegs;
        }
        xy_des_ = (centroid - RotZ(s.rpy.z()) * nominal_mean).head<2>();
        yaw_des_ = s.rpy.z();
      }
      recovering_ = false;
      rel = std::max(0L, tick - gait_start_tick_);
      segment_pos = std::fmod(static_cast<double>(rel) / cfg_.ticks_per_mpc, gait_.segments);
    }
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
    touch_change_[leg] = raw == touching_[leg] ? 0 : touch_change_[leg] + static_cast<int>(step_ticks_);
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

  // Ramp the command with bounded acceleration: a step from rest to a fast
  // speed otherwise demands one huge push from the first diagonal pair.
  auto ramp = [](double cur, double target, double max_step) {
    return cur + std::clamp(target - cur, -max_step, max_step);
  };
  const double dt = step_ticks_ * cfg_.physics_dt;  // control period
  cmd_.vx = ramp(cmd_.vx, target_cmd_.vx, cfg_.max_lin_acc * dt);
  cmd_.vy = ramp(cmd_.vy, target_cmd_.vy, cfg_.max_lin_acc * dt);
  cmd_.yaw_rate = ramp(cmd_.yaw_rate, target_cmd_.yaw_rate, cfg_.max_yaw_acc * dt);
  // The MPC predicts with dt = ticks_per_mpc but is re-solved every
  // ticks_per_solve; forces are held constant between solves.
  // A foot that lands between solves gets its force right away instead of after
  // up to ticks_per_solve ms of carrying nothing.
  // A multiple of ticks_per_solve in (previous call, this call]: at 1 kHz tick % n == 0.
  const long n_solve = cfg_.ticks_per_solve;
  const bool due = tick / n_solve != (tick - step_ticks_) / n_solve || last_solve_tick_ < 0;
  if (due || (check && landed)) RunMpc(tick, segment_pos, s);

  Vec12 tau;
  JointCommand motor;  // motor-side PD of the swing legs; tau_ff set at the end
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
      late_ticks_[leg] += step_ticks_;
      if (!reaching_[leg]) anchor_[leg] = s.foot_world[leg];
      reaching_[leg] = true;
      Vec3 pos = anchor_[leg];
      pos.z() = ground_foot_z_ - cfg_.touchdown_depth;
      const Vec3 vel(0.0, 0.0, -cfg_.reach_speed);
      const Vec3 force = cfg_.swing_kp.cwiseProduct(pos - s.foot_world[leg]) +
                         cfg_.swing_kd.cwiseProduct(vel - s.foot_vel_world[leg]);
      tau_leg = J.transpose() * force + s.leg_bias[leg];
      // Its PD runs in the motors too (as the swing's): the joints' share of the reference
      // velocity is what is left after the body's own motion at the foot.
      PdToMotors(leg, J, cfg_.swing_kp, cfg_.swing_kd, pos - s.foot_world[leg],
                 vel - (s.foot_vel_world[leg] - J * s.qd_leg[leg]), s, &tau_leg, &motor);
      ref_pos[leg] = pos;
      ref_vel[leg] = vel;
      ref_acc[leg] = Vec3::Zero();
    } else if (in_stance) {
      contact[leg] = true;
      // tau = -J_world^T f: the leg pushes the ground with -f. The leg-link
      // gravity/Coriolis term is added because RS06 legs are ~half the mass.
      tau_leg = -J.transpose() * forces_.segment<3>(3 * leg) + s.leg_bias[leg];
    } else {
      // Swing: Bezier in xy; z rises to the apex and comes back down, both
      // halves with zero end velocity so the foot lands softly instead of
      // arriving at the sine's peak downward speed.
      const double t_swing = (gait_.segments - gait_.durations[leg]) * cfg_.mpc.dt;
      const double p = std::clamp(gait_.SwingProgress(leg, segment_pos), 0.0, 1.0);
      const Vec3 p0 = liftoff_[leg];
      Vec3 pf = Foothold(leg, s);
      Vec3 pos, vel, acc;
      pf.z() -= cfg_.touchdown_depth;
      LevelSwing(p0, pf, std::max(p0.z(), pf.z()) + cfg_.swing_height, p, t_swing, &pos, &vel,
                 &acc);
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
      PdToMotors(leg, Jb, kp, cfg_.swing_kd, p_ref - p_b, v_ref, s, &tau_leg, &motor);
      ref_pos[leg] = pos;
      ref_vel[leg] = vel;
      ref_acc[leg] = acc;
    }
    tau.segment<3>(3 * leg) = tau_leg;
  }
  motor.tau_ff = tau;
  if (!cfg_.use_wbic) return motor;

  // WBIC tasks in priority order: body orientation, body position (CoM reference), swing feet.
  const WbicParams& wp = wbic_.params();
  const double t_ref = (tick - wbc_tick_) * cfg_.physics_dt;
  std::vector<WbicTask>& tasks = tasks_;  // reused: keeps its capacity, no allocation per tick
  tasks.clear();
  WbicTask ori;
  ori.J.block<3, 3>(0, 3) = s.R;  // world angular velocity = R * body angular velocity
  const Mat3 R_des = RotZ(yaw_des_ + cmd_.yaw_rate * t_ref);
  const Eigen::AngleAxisd ori_err(R_des * Rt);
  ori.err = ori_err.angle() * ori_err.axis();
  ori.vel_des = Vec3(0.0, 0.0, cmd_.yaw_rate);
  ori.vel = s.omega_world;
  ori.kp = wp.kp_body_ori;
  ori.kd = wp.kd_body_ori;
  tasks.push_back(ori);
  WbicTask pos;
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
  BuildMpcProblem(tick, segment_pos, s);
  if (cfg_.mpc_async) {
    cfg_.mpc_worker->Post(mpc_client_, tick, mpc_prob_);
    return;
  }
  last_ = mpc_.Solve(mpc_prob_);
  ++mpc_solves_;
  AcceptMpc(tick, last_);
}

void LocomotionController::TakeAsyncMpc() {
  long solved_from = 0;  // tick of the state the solve started from
  if (!cfg_.mpc_worker->Take(mpc_client_, &last_, &solved_from)) return;
  ++mpc_solves_;
  AcceptMpc(solved_from, last_);
}

void LocomotionController::AcceptMpc(long tick, const MpcSolution& sol) {
  const long delay = std::lround(cfg_.mpc_delay / cfg_.physics_dt);
  if (delay <= 0) {
    if (sol.ok) forces_ = sol.forces;
    return;
  }
  if (pending_n_ == kMaxPending) {  // more solves in flight than slots: the oldest lands now
    if (pending_[pending_head_].ok) forces_ = pending_[pending_head_].forces;
    pending_head_ = (pending_head_ + 1) % kMaxPending;
    --pending_n_;
  }
  PendingMpc& slot = pending_[(pending_head_ + pending_n_) % kMaxPending];
  slot.ready_tick = tick + delay;
  slot.ok = sol.ok;
  slot.forces = sol.forces;
  ++pending_n_;
}

void LocomotionController::ApplyDueMpc(long tick) {
  while (pending_n_ > 0 && pending_[pending_head_].ready_tick <= tick) {
    if (pending_[pending_head_].ok) forces_ = pending_[pending_head_].forces;
    pending_head_ = (pending_head_ + 1) % kMaxPending;
    --pending_n_;
  }
}

void LocomotionController::BuildMpcProblem(long tick, double segment_pos, const RobotState& s) {
  const MpcParams& p = cfg_.mpc;
  const int k = p.horizon;
  // References advance by the time since the last solve (extra solves happen on touchdown).
  const long elapsed = last_solve_tick_ < 0 ? cfg_.ticks_per_solve : tick - last_solve_tick_;
  last_solve_tick_ = tick;
  const double solve_dt = elapsed * cfg_.physics_dt;
  const bool is_stand = std::strcmp(gait_.name, "stand") == 0;

  MpcProblem& prob = mpc_prob_;  // reused: same sizes every solve, no allocation
  prob.x0 << s.rpy, s.com, s.omega_world, s.vel_world;

  // Recovering from a push: the references follow the body, so the MPC only stops it.
  if (recovering_) {
    xy_des_ = s.com.head<2>();
    yaw_des_ = s.rpy.z();
  }
  // Keep the yaw reference on the same branch as the measured yaw.
  yaw_des_ += cmd_.yaw_rate * solve_dt;
  yaw_des_ = s.rpy.z() + std::remainder(yaw_des_ - s.rpy.z(), 2.0 * M_PI);

  const Vec3 v_des = is_stand ? Vec3::Zero() : Vec3(RotZ(s.rpy.z()) * Vec3(cmd_.vx, cmd_.vy, 0.0));
  xy_des_ += v_des.head<2>() * solve_dt;

  // Level body at the standing CoM height.
  prob.x_ref.resize(kStateDim, k);
  prob.contact.resize(kNumLegs, k);
  const double seg0 = segment_pos + 1e-6;
  wbc_pos_ = Vec3(xy_des_.x(), xy_des_.y(), z_des_);
  wbc_vel_ = v_des;
  wbc_tick_ = tick;
  for (int n = 0; n < k; ++n) {
    const double t = (n + 1) * p.dt;
    prob.x_ref.col(n) << 0.0, 0.0, yaw_des_ + cmd_.yaw_rate * t,
        xy_des_.x() + v_des.x() * t, xy_des_.y() + v_des.y() * t, z_des_,
        0.0, 0.0, cmd_.yaw_rate,
        v_des.x(), v_des.y(), 0.0;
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
  for (int leg = 0; leg < kNumLegs; ++leg) {
    Vec3 foot = late[leg] ? landing_[leg] : s.foot_world[leg];  // a late foot lands there
    bool on_ground = gait_.Stance(leg, seg0) || (check && early_[leg]);
    for (int n = 0; n < k; ++n) {
      const bool st = prob.contact(leg, n);
      if (st && !on_ground) foot = Foothold(leg, s, n * p.dt);
      on_ground = st;
      prob.r_foot_steps[n][leg] = foot - (s.com + v_des * (n * p.dt));
    }
  }

}

bool LocomotionController::ContactCheck() const {
  return cfg_.contact_check && std::strcmp(gait_.name, "stand") != 0;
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
  target.z() = ground_foot_z_;
  return target;
}

}  // namespace robost_mpc
