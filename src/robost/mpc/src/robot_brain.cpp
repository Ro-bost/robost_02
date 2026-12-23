#include "robost_mpc/robot_brain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace robost_mpc {

Gait ResolveGait(const std::string& name) {
  if (name == "stand") return Gait::Stand();
  if (name == "trot") return Gait::Trot();
  if (name == "flying_trot") return Gait::FlyingTrot();
  if (name == "bound") return Gait::Bound();
  if (name == "pace") return Gait::Pace();
  if (name == "pronk") return Gait::Pronk();
  if (name == "walk") return Gait::Walk();
  if (name == "gallop") return Gait::Gallop();
  throw std::runtime_error("unknown gait: " + name);
}

RobotBrain::RobotBrain(const mjModel* m, MujocoRobot* robot, const ActuatorModel& actuators,
                       const BrainOptions& opt, const RobotState& stand,
                       std::function<void()> mpc_thread_init)
    : robot_(robot), gait_(opt.gait), use_state_est_(!opt.true_state) {
  const double tick = m->opt.timestep;
  std::array<int, 12> dof;
  for (int leg = 0; leg < kNumLegs; ++leg)
    for (int j = 0; j < 3; ++j) dof[3 * leg + j] = robot_->dof(leg, j);
  {
    SensorNoise noise;
    noise.scale = opt.noise_scale;
    const VecNv damping = Eigen::Map<const VecNv>(m->dof_damping);
    contact_est_ = std::make_unique<ContactEstimator>(dof, damping, noise);
  }

  ControllerConfig cfg;
  cfg.physics_dt = tick;
  cfg.ticks_per_mpc = static_cast<int>(std::lround(cfg.mpc.dt / cfg.physics_dt));
  for (int b = 0; b < m->nbody; ++b) mass_ += m->body_mass[b];
  cfg.mpc.mass = mass_;
  // Body inertia from the model in the standing pose (legs included), about the CoM.
  cfg.mpc.inertia_body = robot_->StandInertia();
  cfg.contact_check = opt.contact_check;
  cfg.auto_stand = opt.auto_stand;
  cfg.swing_feedforward = opt.swing_ff;
  cfg.use_wbic = opt.wbic;
  // A frame computed at tick k acts on ticks k + delay .. k + delay + ctrl_every - 1.
  const int ctrl_every = std::max(1, int(std::lround(1.0 / (opt.control_hz * tick))));
  cfg.motor_lead = opt.delay_ms * 1e-3 + 0.5 * (ctrl_every - 1) * tick;
  cfg.mpc_delay = opt.mpc_delay_ms * 1e-3;
  cfg.mpc_async = opt.mpc_async;
  cfg.mpc_thread_init = std::move(mpc_thread_init);
  const ActuatorModel* act = &actuators;
  cfg.knee_ratio = [act](double q) { return act->KneeRatio(q); };
  cfg.wbic.kp_body_ori = cfg.wbic.kp_body_pos = cfg.wbic.kp_foot = opt.wbic_task_kp;
  cfg.wbic.kd_body_ori = cfg.wbic.kd_body_pos = cfg.wbic.kd_foot = opt.wbic_task_kd;
  cfg.wbic.joint_kp = Vec3::Constant(opt.wbic_joint_kp);
  cfg.wbic.joint_kd = Vec3(opt.wbic_joint_kd * 10.0 / 3.0, opt.wbic_joint_kd, opt.wbic_joint_kd);
  cfg.mpc.mu = opt.mu;
  cfg.wbic.mu = cfg.mpc.mu;
  cfg.wbic.max_body_xy_err = opt.wbic_xy_err;
  // f_max: the largest vertical foot force every leg can hold in the standing pose
  // within its joint torque limits (the hip roll motor binds first on this robot).
  cfg.mpc.f_max = 1e9;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    Mat3 J;
    Vec3 q;
    robot_->LegAt(leg, stand.foot_world[leg], &J, &q);
    const Vec3 limit = actuators.StaticLegLimit(q);
    for (int j = 0; j < 3; ++j)
      if (std::abs(J(2, j)) > 1e-6) cfg.mpc.f_max = std::min(cfg.mpc.f_max, limit(j) / std::abs(J(2, j)));
  }
  if (opt.f_max > 0.0) cfg.mpc.f_max = opt.f_max;
  f_max_ = cfg.mpc.f_max;
  controller_ = std::make_unique<LocomotionController>(cfg, stand);
  {
    const int foot = mj_name2id(m, mjOBJ_BODY, "FR_foot");
    for (int g = 0; g < m->ngeom; ++g)
      if (m->geom_bodyid[g] == foot && m->geom_type[g] == mjGEOM_SPHERE)
        foot_radius_ = m->geom_size[3 * g];
    StateEstimatorParams sp;
    for (int leg = 0; leg < kNumLegs; ++leg) sp.ground_z += stand.foot_world[leg].z() / kNumLegs;
    state_est_ = std::make_unique<StateEstimator>(sp);
    sp_ = sp;
  }
  controller_->SetCommand({0, 0, 0});
  ComputePoses(m, opt.crouch_deg);
  posture_ = std::make_unique<PostureController>(mass_);
  if (opt.teleop) {
    std::vector<std::string> gaits = {"trot", "walk"};
    if (opt.gait == "walk") std::swap(gaits[0], gaits[1]);
    teleop_ = std::make_unique<Teleop>(opt.hip_motor, gaits, !opt.start_lying);
    gait_ = teleop_->gait();
    if (opt.start_lying) phase_ = Phase::kDamp;
    else controller_->SetWalkGait(ResolveGait(gait_), 0);
    cmd_ = Command{};
    controller_->SetCommand(cmd_);
  }
}

void RobotBrain::ComputePoses(const mjModel* m, double crouch_deg) {
  mjData* d = mj_makeData(m);  // the model in its "stand" keyframe
  const int key = mj_name2id(m, mjOBJ_KEY, "stand");
  if (key >= 0) mj_resetDataKeyframe(m, d, key);
  auto adr = [&](int leg, int j) { return m->jnt_qposadr[m->dof_jntid[robot_->dof(leg, j)]]; };
  auto foot = [&](int leg) {
    mj_kinematics(m, d);
    return Vec3(Eigen::Map<const Vec3>(d->site_xpos + 3 * robot_->site(leg)));
  };
  std::array<Vec3, kNumLegs> stand_foot;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    stand_foot[leg] = foot(leg);
    for (int j = 0; j < 3; ++j) poses_.stand(3 * leg + j) = d->qpos[adr(leg, j)];
  }
  // Thigh angle that keeps the foot at its standing x with the knee at `knee_deg`.
  auto over_feet = [&](int leg, double knee_deg) {
    const int th = 3 * leg + 1;
    const double knee = -knee_deg * M_PI / 180.0;
    d->qpos[adr(leg, 2)] = knee;
    double best = 1e9, best_q = poses_.stand(th);
    for (double q = poses_.stand(th); q < poses_.stand(th) + 2.0; q += 0.002) {
      d->qpos[adr(leg, 1)] = q;
      const double err = std::abs(foot(leg).x() - stand_foot[leg].x());
      if (err < best) best = err, best_q = q;
    }
    return Vec3(poses_.stand(3 * leg), best_q, knee);
  };
  for (int leg = 0; leg < kNumLegs; ++leg) {
    poses_.sit.segment<3>(3 * leg) = over_feet(leg, kSitKneeDeg);
    poses_.crouch.segment<3>(3 * leg) = over_feet(leg, crouch_deg);
    poses_.lie.segment<3>(3 * leg) =
        Vec3(poses_.stand(3 * leg), kLieThighDeg * M_PI / 180.0, -kLieKneeDeg * M_PI / 180.0);
  }
  // Foot depth under the base origin, standing and sitting.
  auto depth = [&](const Vec12& q, std::array<double, kNumLegs>* out) {
    for (int leg = 0; leg < kNumLegs; ++leg)
      for (int j = 0; j < 3; ++j) d->qpos[adr(leg, j)] = q(3 * leg + j);
    mj_kinematics(m, d);
    const double base_z = d->xpos[3 * robot_->base_body() + 2];
    for (int leg = 0; leg < kNumLegs; ++leg) (*out)[leg] = base_z - foot(leg).z();
  };
  depth(poses_.stand, &stand_depth_);
  depth(poses_.sit, &sit_depth_);
  mj_deleteData(d);
}

std::vector<PostureStep> RobotBrain::StraightOverFeet(std::vector<PostureStep> steps,
                                                      const std::array<double, kNumLegs>& depth,
                                                      const Vec12& nominal,
                                                      const RobotState& last) const {
  constexpr int kVia = 8;
  std::array<double, kNumLegs> now, at;
  for (int leg = 0; leg < kNumLegs; ++leg) now[leg] = last.pos.z() - last.foot_world[leg].z();
  const Vec12 end = OverFeet(last, depth, nominal);
  for (auto& st : steps) st.q = end;
  for (int i = 1; i < kVia; ++i) {
    for (int leg = 0; leg < kNumLegs; ++leg)
      at[leg] = now[leg] + (depth[leg] - now[leg]) * i / kVia;
    steps[0].via.push_back(OverFeet(last, at, nominal));
  }
  return steps;
}

Vec12 RobotBrain::OverFeet(const RobotState& s, const std::array<double, kNumLegs>& depth,
                           const Vec12& nominal) const {
  Vec12 q = nominal;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    Vec3 target = s.foot_world[leg];
    target.z() = s.pos.z() - depth[leg];
    Mat3 J;
    Vec3 ql;
    if (robot_->LegAt(leg, target, &J, &ql) && -ql(2) * 180.0 / M_PI <= kOverFeetKneeMaxDeg)
      q.segment<3>(3 * leg) = ql;
  }
  return q;
}

RobotBrain::TeleopResult RobotBrain::TeleopStep(double t, long tick, const GamepadState& pad,
                                                const Vec12& q_now, const RobotState& last) {
  TeleopResult r;
  if (!teleop_) return r;
  const bool still = phase_ == Phase::kWalk && controller_->standing() && cmd_.vx == 0.0 &&
                     cmd_.vy == 0.0 && cmd_.yaw_rate == 0.0;
  tel_ = teleop_->Update(pad, still);
  auto start_posture = [&](std::vector<PostureStep> steps) {
    posture_->Start(q_now, std::move(steps));
    phase_ = Phase::kPosture;
    r.posture_started = true;
  };
  switch (tel_.event) {
    case Teleop::Event::kStandUp: start_posture(StandUpSteps(poses_)); break;
    case Teleop::Event::kRise:
      start_posture(StraightOverFeet(RiseSteps(poses_), stand_depth_, poses_.stand, last));
      break;
    case Teleop::Event::kSitDown:
      start_posture(StraightOverFeet(SitDownSteps(poses_), sit_depth_, poses_.sit, last));
      break;
    case Teleop::Event::kLieDown: start_posture(LieDownSteps(poses_)); break;
    case Teleop::Event::kEStop: phase_ = Phase::kDamp; break;
    case Teleop::Event::kGait:
      gait_ = tel_.gait;
      if (phase_ == Phase::kWalk) controller_->SetWalkGait(ResolveGait(gait_), CtrlTick(tick));
      break;
    case Teleop::Event::kNone: break;
  }
  if (tel_.event != Teleop::Event::kNone)
    std::printf("t=%6.2fs teleop: %s, gait %s\n", t, Teleop::ModeName(tel_.mode), tel_.gait.c_str());
  // Sitting holds the last posture step (phase stays kPosture with the move done).
  if (phase_ == Phase::kPosture && posture_->done() && teleop_->moving()) {
    teleop_->PostureDone();
    r.posture_done = true;
    if (teleop_->mode() == Teleop::Mode::kWalk) {
      EnterWalk(tick);
      r.entered_walk = true;
    } else if (teleop_->mode() == Teleop::Mode::kDamp) {
      phase_ = Phase::kDamp;
    }
  }
  if (phase_ == Phase::kWalk) {
    cmd_ = tel_.cmd;
    controller_->SetCommand(cmd_);
  }
  return r;
}

void RobotBrain::EnterWalk(long tick) {
  const RobotState s = robot_->Read();
  const ControllerConfig cfg = controller_->config();
  controller_ = std::make_unique<LocomotionController>(cfg, s);
  StateEstimatorParams sp = sp_;
  sp.ground_z = 0.0;
  for (int leg = 0; leg < kNumLegs; ++leg) sp.ground_z += s.foot_world[leg].z() / kNumLegs;
  state_est_ = std::make_unique<StateEstimator>(sp);
  clock0_ = tick;
  phase_ = Phase::kWalk;
  cmd_ = Command{};
  controller_->SetCommand(cmd_);
  controller_->SetWalkGait(ResolveGait(gait_), 0);
}

const std::array<double, kNumLegs>& RobotBrain::EstimateContact(double dt, const RobotState& s,
                                                                const VecNv& qvel,
                                                                const VecNv& base_qacc,
                                                                const VecNv& known_applied,
                                                                const Vec12& tau_applied) {
  est_fz_ = contact_est_->Update(dt, s, qvel, base_qacc, known_applied, tau_applied);
  return est_fz_;
}

const RobotState& RobotBrain::Sense(double dt, const RobotState& s, const Vec3& acc_world) {
  sensed_ = s;
  if (phase_ != Phase::kWalk) return sensed_;
  // The foot is a ball on the calf: in stance it rolls, so its center (the foot site)
  // moves at w_calf x (0, 0, r). The contact point below it is what stands still.
  FootArray rel, rel_vel;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    const Vec3& w_foot = s.foot_omega_world[leg];  // gyro + encoders
    rel[leg] = s.foot_world[leg] - s.pos;              // R and the encoders
    rel_vel[leg] = s.foot_vel_world[leg] - s.vel_world +  // w x r + R J qd
                   w_foot.cross(Vec3(0.0, 0.0, -foot_radius_));
  }
  state_est_->Update(dt, acc_world, rel, rel_vel, s.foot_force, controller_->stance(), s.pos);
  if (!use_state_est_) return sensed_;
  const Vec3 dp = state_est_->pos() - s.pos, dv = state_est_->vel() - s.vel_world;
  sensed_.pos += dp;
  sensed_.com += dp;
  sensed_.vel_world = state_est_->vel();
  sensed_.qvel.head<3>() += dv;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    sensed_.foot_world[leg] += dp;
    sensed_.foot_vel_world[leg] += dv;
  }
  return sensed_;
}

JointCommand RobotBrain::Control(long tick, double dt, const RobotState& sc) {
  if (phase_ == Phase::kDamp) return posture_->Damp();
  if (phase_ == Phase::kPosture || CtrlTick(tick) < 0) return posture_->Update(dt, sc);
  return controller_->Update(CtrlTick(tick), sc);
}

}  // namespace robost_mpc
