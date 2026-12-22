// The RS06 MuJoCo simulation around the controller: actuator model, timing (control rate,
// delay, motor-side PD), contact / state estimators, stand-up and run summaries. Shared by
// the headless runner (main.cpp) and the interactive viewer (viewer.cpp).
#pragma once

#include <chrono>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <deque>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "robost_mpc/actuator_model.hpp"
#include "robost_mpc/command_script.hpp"
#include "robost_mpc/contact_estimator.hpp"
#include "robost_mpc/locomotion_controller.hpp"
#include "robost_mpc/mujoco_robot.hpp"
#include "robost_mpc/posture.hpp"
#include "robost_mpc/state_estimator.hpp"
#include "robost_mpc/teleop.hpp"
#include "robost_mpc/transmission.hpp"
#include "alloc_counter.hpp"

namespace robost_mpc {

struct Options {
  std::string model = "runs/mpc/scene_flat.mjb";
  std::string gait = "trot";
  Command cmd{0.2, 0.0, 0.0};
  // CSV of piecewise-constant commands (t, vx, vy, yaw_rate; t from the gait start) instead of
  // the fixed `cmd`. Headless runs then print per-segment command tracking.
  std::string cmd_script;
  std::string metrics_csv;           // per-segment tracking table as CSV
  double duration = 0.0;
  bool headless = false;
  double speed = 1.0;
  double torque_scale = 1.0;  // scales the whole motor envelope (1 = the real RS02 / RS06)
  std::string hip_motor = "rs02";  // what-if: "rs06" (torque / T-N / rotor only)
  bool motor_caps = true;     // motor peaks (hip 17, thigh 36) + 30 N m knee structural cap;
                              // false (--urdf-caps): the URDF effort caps 17 / 23 / 30 N m
  std::string knee_csv = "assets/robost_hw/knee_linkage.csv";
  bool contact_check = true;         // flat: stance force only while the foot touches the ground
  bool swing_ff = true;              // swing-leg feedforward (Di Carlo et al. eq. 2)
  double f_max = 0.0;                // [N] MPC normal force cap (0 = what the motors hold)
  double mu = 0.6;                   // friction coefficient the MPC / WBIC forces respect
  bool force_stats = false;          // compare MPC ground forces with the simulator's
  bool wbic = false;                 // whole-body impulse control on the MPC forces
  double wbic_task_kp = 100.0, wbic_task_kd = 10.0;  // all WBIC tasks (paper Table I)
  // Joint PD on the WBIC joint commands (hip kd x 10/3, as the paper: 3 / 0.3, hip kd 1). It
  // runs in the motors (MIT frames) on every physics tick, from the latest joint state, on
  // top of the WBIC torque feedforward. Both must be > 0: frames always carry FF + PD.
  double wbic_joint_kp = 3.0, wbic_joint_kd = 0.3;
  int seed = 0;                      // > 0: random push of the base at gait start
  double wbic_xy_err = 0.02;          // [m] body xy error seen by the WBIC position task
  // What the controller sees. By default only what the robot has: IMU orientation / angular
  // velocity / acceleration and the joint encoders (simulator values), with foot contact
  // from the contact estimator and body position / velocity from the state estimator.
  bool true_contact = false;         // simulator contact forces instead of the contact estimator
  bool true_state = false;           // simulator body position / velocity instead of the estimator
  double noise_scale = 1.0;          // sensor noise multiplier for the estimator
  double standup = 0.0;               // [s] > 0: start crouched and rise by joint PD in this time
  bool auto_stand = true;             // no command: stand on four feet (not step in place)
  // Gamepad teleoperation (viewer; headless with --pad-script): modes, posture moves,
  // walking gait from the pad (teleop.hpp). start_lying: begin lying with the motors damped.
  bool teleop = false;
  bool start_lying = false;
  std::string pad_script;             // headless pad input (t,lx,ly,rx,ry,a,b,y,lb,rb)
  // Scheduled pushes on the base: {t [s], fx, fy [N] (heading frame), duration [s]}.
  std::vector<std::array<double, 4>> pushes;
  double crouch_deg = 135.0;          // knee angle phi of the crouched start (<= 140 soft limit)
  // Real controller timing: run the controller every 1000 / control_hz physics ticks and
  // hold its MIT frames in between (zero-order hold), applied delay_ms after they are
  // computed (CAN state age + command transport). The motors evaluate each frame's PD
  // (tau_ff + kp (q_des - q) + kd (qd_des - qd)) on every physics tick from the latest state.
  double control_hz = 1000.0;
  double delay_ms = 0.0;
  double mpc_delay_ms = 0.0;  // MPC computing time: its forces take over this much later
  // Time every walking-controller call and count its heap allocations (headless summary).
  bool profile = false;
};

inline Gait ResolveGait(const std::string& name) {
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

inline mjModel* LoadModel(const std::string& path) {
  char err[1000] = "";
  mjModel* m = nullptr;
  if (path.size() > 4 && path.substr(path.size() - 4) == ".mjb")
    m = mj_loadModel(path.c_str(), nullptr);
  else
    m = mj_loadXML(path.c_str(), nullptr, err, sizeof(err));
  if (!m) throw std::runtime_error("cannot load " + path + " " + err +
                                   "\n  -> run: python src/robost/mpc/export_scene.py");
  return m;
}

// Per-MPC-tick CSV for analyze_log.py (enabled with MPC_LOG=<path>).
// <leg>_sat is a bitmask of saturated joints: 1 hip, 2 thigh, 4 calf.
class CsvLog {
 public:
  CsvLog(const mjModel* m, const char* path) : m_(m) {
    f_ = std::fopen(path, "w");
    if (!f_) throw std::runtime_error(std::string("cannot open ") + path);
    const char* legs[kNumLegs] = {"FR", "FL", "RR", "RL"};
    std::fprintf(f_, "t,gait,roll,pitch,yaw,cx,cy,cz,vx,vy,vz");
    for (int leg = 0; leg < kNumLegs; ++leg) {
      foot_body_[leg] = mj_name2id(m, mjOBJ_BODY, (std::string(legs[leg]) + "_foot").c_str());
      for (const char* c : {"sched", "cn", "fz_foot", "fx", "fy", "fz", "sat", "px"})
        std::fprintf(f_, ",%s_%s", legs[leg], c);
    }
    std::fprintf(f_, ",other_contacts,qp_ok,qp_iter\n");
    terrain_body_ = mj_name2id(m, mjOBJ_BODY, "terrain");
  }
  ~CsvLog() { std::fclose(f_); }

  // `tau` is the commanded joint torque, `limit` the motor envelope at that tick.
  void Write(const mjData* d, const LocomotionController& c, const RobotState& s,
             const Vec12& tau, const Vec12& limit) {
    std::array<double, kNumLegs> cn{};
    int other = 0;
    for (int i = 0; i < d->ncon; ++i) {
      const mjContact& con = d->contact[i];
      const int b1 = m_->geom_bodyid[con.geom1], b2 = m_->geom_bodyid[con.geom2];
      const int robot = IsGround(b1) ? b2 : IsGround(b2) ? b1 : -1;
      if (robot < 0) continue;
      int leg = -1;
      for (int l = 0; l < kNumLegs; ++l)
        if (robot == foot_body_[l]) leg = l;
      if (leg < 0) { ++other; continue; }
      mjtNum f[6];
      mj_contactForce(m_, d, i, f);
      cn[leg] += f[0];
    }
    const Vec12& f = c.forces();
    std::fprintf(f_, "%.3f,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f", d->time,
                 c.gait().name, s.rpy.x(), s.rpy.y(), s.rpy.z(), s.com.x(), s.com.y(), s.com.z(),
                 s.vel_world.x(), s.vel_world.y(), s.vel_world.z());
    for (int leg = 0; leg < kNumLegs; ++leg) {
      int sat = 0;
      for (int j = 0; j < 3; ++j) {
        const int a = 3 * leg + j;  // actuators are ordered like the controller output
        if (std::abs(tau(a)) >= limit(a) - 1e-9) sat |= 1 << j;
      }
      std::fprintf(f_, ",%d,%.1f,%.4f,%.1f,%.1f,%.1f,%d,%.3f", c.stance()[leg] ? 1 : 0, cn[leg],
                   s.foot_world[leg].z(), f(3 * leg), f(3 * leg + 1), f(3 * leg + 2), sat,
                   s.foot_world[leg].x());
    }
    const MpcSolution& sol = c.last_solution();
    std::fprintf(f_, ",%d,%d,%d\n", other, sol.ok ? 1 : 0, sol.iterations);
  }

 private:
  bool IsGround(int body) const { return body == 0 || body == terrain_body_; }
  const mjModel* m_;
  std::FILE* f_ = nullptr;
  int terrain_body_ = -1;
  std::array<int, kNumLegs> foot_body_{};
};

class Simulation {
 public:
  Simulation(mjModel* m, const Options& opt) : m_(m), opt_(opt) {
    m_->opt.timestep = 0.001;  // 1000 Hz physics
    // Real friction is isotropic: an elliptic cone, |f_t| <= mu f_n in every direction. The
    // scene's default pyramidal cone allows only |fx| + |fy| <= mu f_n (0.57 f_n on a
    // diagonal at mu 0.8), so feet slid under the MPC's planned forces (pace: 0.16 m/s
    // sideways). Set here so the scene shared with RL keeps its own setting.
    m_->opt.cone = mjCONE_ELLIPTIC;
    ctrl_every_ = std::max(1, int(std::lround(1.0 / (opt.control_hz * m_->opt.timestep))));
    pending_.assign(size_t(std::lround(opt.delay_ms * 1e-3 / m_->opt.timestep)), MotorCommand{});
    d_ = mj_makeData(m_);
    const int key = mj_name2id(m_, mjOBJ_KEY, "stand");
    if (key >= 0) mj_resetDataKeyframe(m_, d_, key);
    mj_forward(m_, d_);
    robot_ = std::make_unique<MujocoRobot>(m_, d_);
    std::array<int, 12> dof, act;
    for (int leg = 0; leg < kNumLegs; ++leg)
      for (int j = 0; j < 3; ++j) {
        dof[3 * leg + j] = robot_->dof(leg, j);
        act[3 * leg + j] = robot_->actuator(leg, j);
      }
    actuators_ = std::make_unique<ActuatorModel>(
        m_, dof, act, opt.knee_csv, opt.motor_caps ? JointCaps::kMotor : JointCaps::kUrdf,
        opt.torque_scale, opt.hip_motor == "rs06");
    // Joint-side frames -> the motors' own frames (knee through its linkage), as the robot
    // sends them; the motors run their PD on the motor angle.
    transmission_ = std::make_unique<Transmission>(
        actuators_->knee(), opt.hip_motor == "rs06" ? MitRange::RS06() : MitRange::RS02(),
        MitRange::RS06(), MitRange::RS06());

    // Both estimators always run (so either can be switched on live); the flags choose what
    // the controller gets.
    {
      SensorNoise noise;
      noise.scale = opt.noise_scale;
      const VecNv damping = Eigen::Map<const VecNv>(m_->dof_damping);
      estimator_ = std::make_unique<ContactEstimator>(dof, damping, noise);
    }
    use_contact_est_ = !opt.true_contact;
    use_state_est_ = !opt.true_state;

    ControllerConfig cfg;
    cfg.physics_dt = m_->opt.timestep;
    cfg.ticks_per_mpc = static_cast<int>(std::lround(cfg.mpc.dt / cfg.physics_dt));
    double mass = 0.0;
    for (int b = 0; b < m_->nbody; ++b) mass += m_->body_mass[b];
    cfg.mpc.mass = mass;
    mass_ = mass;
    // Body inertia from the model in the standing pose (legs included), about the CoM.
    cfg.mpc.inertia_body = robot_->StandInertia();
    cfg.contact_check = opt.contact_check;
    cfg.auto_stand = opt.auto_stand;
    cfg.swing_feedforward = opt.swing_ff;
    cfg.use_wbic = opt.wbic;
    // A frame computed at tick k acts on ticks k + delay .. k + delay + ctrl_every_ - 1.
    cfg.motor_lead = opt.delay_ms * 1e-3 + 0.5 * (ctrl_every_ - 1) * m_->opt.timestep;
    cfg.mpc_delay = opt.mpc_delay_ms * 1e-3;
    cfg.knee_ratio = [this](double q) { return actuators_->KneeRatio(q); };
    cfg.wbic.kp_body_ori = cfg.wbic.kp_body_pos = cfg.wbic.kp_foot = opt.wbic_task_kp;
    cfg.wbic.kd_body_ori = cfg.wbic.kd_body_pos = cfg.wbic.kd_foot = opt.wbic_task_kd;
    cfg.wbic.joint_kp = Vec3::Constant(opt.wbic_joint_kp);
    cfg.wbic.joint_kd = Vec3(opt.wbic_joint_kd * 10.0 / 3.0, opt.wbic_joint_kd, opt.wbic_joint_kd);
    cfg.mpc.mu = opt.mu;
    cfg.wbic.mu = cfg.mpc.mu;
    cfg.wbic.max_body_xy_err = opt.wbic_xy_err;
    // f_max: the largest vertical foot force every leg can hold in the standing pose
    // within its joint torque limits (the hip roll motor binds first on this robot).
    const RobotState stand = robot_->Read();
    cfg.mpc.f_max = 1e9;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      Mat3 J;
      Vec3 q;
      robot_->LegAt(leg, stand.foot_world[leg], &J, &q);
      const Vec3 limit = actuators_->StaticLegLimit(q);
      for (int j = 0; j < 3; ++j)
        if (std::abs(J(2, j)) > 1e-6) cfg.mpc.f_max = std::min(cfg.mpc.f_max, limit(j) / std::abs(J(2, j)));
    }
    if (opt.f_max > 0.0) cfg.mpc.f_max = opt.f_max;
    f_max_ = cfg.mpc.f_max;
    controller_ = std::make_unique<LocomotionController>(cfg, stand);
    {
      const int foot = mj_name2id(m_, mjOBJ_BODY, "FR_foot");
      for (int g = 0; g < m_->ngeom; ++g)
        if (m_->geom_bodyid[g] == foot && m_->geom_type[g] == mjGEOM_SPHERE)
          foot_radius_ = m_->geom_size[3 * g];
      StateEstimatorParams sp;
      for (int leg = 0; leg < kNumLegs; ++leg) sp.ground_z += stand.foot_world[leg].z() / kNumLegs;
      state_est_ = std::make_unique<StateEstimator>(sp);
      sp_ = sp;
    }
    controller_->SetCommand({0, 0, 0});
    script_ = opt.cmd_script.empty() ? CommandScript::Constant(opt.cmd)
                                     : CommandScript::Load(opt.cmd_script);
    if (!opt.cmd_script.empty()) opt_.cmd = script_.segments().front().cmd;
    // Settle test averages over one gait cycle.
    tracker_ = CommandTracker(ResolveGait(opt.gait).segments * cfg.ticks_per_mpc * m_->opt.timestep);
    if (const char* path = std::getenv("MPC_LOG")) log_ = std::make_unique<CsvLog>(m_, path);
    const char* legs[kNumLegs] = {"FR", "FL", "RR", "RL"};
    for (int leg = 0; leg < kNumLegs; ++leg)
      foot_body_[leg] = mj_name2id(m_, mjOBJ_BODY, (std::string(legs[leg]) + "_foot").c_str());
    // The controller is set up from the standing pose above; a stand-up run then moves the
    // robot to the crouch (or lying pose) and hands over to the controller once it stands.
    ComputePoses();
    posture_ = std::make_unique<PostureController>(mass_);
    if (opt.teleop || !opt.pad_script.empty()) {
      std::vector<std::string> gaits = {"trot", "walk"};
      if (opt.gait == "walk") std::swap(gaits[0], gaits[1]);
      teleop_ = std::make_unique<Teleop>(opt.hip_motor, gaits, !opt.start_lying);
      opt_.gait = teleop_->gait();
      if (!opt.pad_script.empty()) pad_script_ = PadScript::Load(opt.pad_script);
      if (opt.start_lying) {
        PlaceLying();
        phase_ = Phase::kDamp;
      } else {
        controller_->SetWalkGait(ResolveGait(opt_.gait), 0);
      }
      opt_.cmd = Command{};
      controller_->SetCommand(opt_.cmd);
    } else if (opt.standup > 0.0) {
      Crouch();
      posture_->Start(poses_.crouch, CrouchRiseSteps(poses_, opt.standup));
    }
    last_ = last_sensed_ = robot_->Read();
  }
  ~Simulation() { mj_deleteData(d_); }
  double f_max() const { return f_max_; }

  // Key poses from the "stand" keyframe the model starts in: stand, sit (every knee at
  // kSitKneeDeg) and crouch (knee at crouch_deg), both with each thigh turned so its foot
  // keeps the standing x under the body, and lie (knees near the fold limit, thighs turned
  // back so the feet tuck behind the hips and the belly comes down). The robot is left in the
  // standing pose.
  void ComputePoses() {
    auto adr = [this](int leg, int j) { return m_->jnt_qposadr[m_->dof_jntid[robot_->dof(leg, j)]]; };
    auto foot = [this](int leg) {
      mj_kinematics(m_, d_);
      return Vec3(Eigen::Map<const Vec3>(d_->site_xpos + 3 * robot_->site(leg)));
    };
    std::vector<mjtNum> qpos0(d_->qpos, d_->qpos + m_->nq);
    std::array<Vec3, kNumLegs> stand_foot;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      stand_foot[leg] = foot(leg);
      for (int j = 0; j < 3; ++j) poses_.stand(3 * leg + j) = d_->qpos[adr(leg, j)];
    }
    // Thigh angle that keeps the foot at its standing x with the knee at `knee_deg`.
    auto over_feet = [&](int leg, double knee_deg) {
      const int th = 3 * leg + 1;
      const double knee = -knee_deg * M_PI / 180.0;
      d_->qpos[adr(leg, 2)] = knee;
      double best = 1e9, best_q = poses_.stand(th);
      for (double q = poses_.stand(th); q < poses_.stand(th) + 2.0; q += 0.002) {
        d_->qpos[adr(leg, 1)] = q;
        const double err = std::abs(foot(leg).x() - stand_foot[leg].x());
        if (err < best) best = err, best_q = q;
      }
      return Vec3(poses_.stand(3 * leg), best_q, knee);
    };
    for (int leg = 0; leg < kNumLegs; ++leg) {
      poses_.sit.segment<3>(3 * leg) = over_feet(leg, kSitKneeDeg);
      poses_.crouch.segment<3>(3 * leg) = over_feet(leg, opt_.crouch_deg);
      poses_.lie.segment<3>(3 * leg) =
          Vec3(poses_.stand(3 * leg), kLieThighDeg * M_PI / 180.0, -kLieKneeDeg * M_PI / 180.0);
    }
    // Foot depth under the base origin, standing and sitting.
    auto depth = [&](const Vec12& q, std::array<double, kNumLegs>* out) {
      for (int leg = 0; leg < kNumLegs; ++leg)
        for (int j = 0; j < 3; ++j) d_->qpos[adr(leg, j)] = q(3 * leg + j);
      mj_kinematics(m_, d_);
      const double base_z = d_->xpos[3 * robot_->base_body() + 2];
      for (int leg = 0; leg < kNumLegs; ++leg) (*out)[leg] = base_z - foot(leg).z();
    };
    depth(poses_.stand, &stand_depth_);
    depth(poses_.sit, &sit_depth_);
    std::copy(qpos0.begin(), qpos0.end(), d_->qpos);
    mj_forward(m_, d_);
  }

  // A sit / rise move (`steps`: the move, then holds) on a straight vertical line over the
  // feet where they stand now: the end pose and kVia poses on the way from OverFeet.
  std::vector<PostureStep> StraightOverFeet(std::vector<PostureStep> steps,
                                            const std::array<double, kNumLegs>& depth,
                                            const Vec12& nominal) const {
    constexpr int kVia = 8;
    std::array<double, kNumLegs> now, at;
    for (int leg = 0; leg < kNumLegs; ++leg) now[leg] = last_.pos.z() - last_.foot_world[leg].z();
    const Vec12 end = OverFeet(last_, depth, nominal);
    for (auto& st : steps) st.q = end;
    for (int i = 1; i < kVia; ++i) {
      for (int leg = 0; leg < kNumLegs; ++leg)
        at[leg] = now[leg] + (depth[leg] - now[leg]) * i / kVia;
      steps[0].via.push_back(OverFeet(last_, at, nominal));
    }
    return steps;
  }

  // Joint targets that move the body straight up or down to `depth` (foot depth under the
  // base origin per leg) with every foot kept where it is on the floor: no foot slides, also
  // when walking left the feet off their nominal spots. A leg out of reach or folded past
  // the sitting knee angle takes its nominal pose from `nominal`.
  Vec12 OverFeet(const RobotState& s, const std::array<double, kNumLegs>& depth,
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

  // Put the robot in `q` (controller order) at rest, its lowest point just on the ground.
  void Place(const Vec12& q) {
    int root = -1;
    for (int j = 0; j < m_->njnt && root < 0; ++j)
      if (m_->jnt_type[j] == mjJNT_FREE) root = m_->jnt_qposadr[j];
    for (int leg = 0; leg < kNumLegs; ++leg)
      for (int j = 0; j < 3; ++j)
        d_->qpos[m_->jnt_qposadr[m_->dof_jntid[robot_->dof(leg, j)]]] = q(3 * leg + j);
    mj_kinematics(m_, d_);
    const int terrain = mj_name2id(m_, mjOBJ_BODY, "terrain");
    double lowest = 1e9;
    for (int g = 0; g < m_->ngeom; ++g) {
      const int b = m_->geom_bodyid[g];
      if (b == 0 || b == terrain || !(m_->geom_contype[g] || m_->geom_conaffinity[g])) continue;
      const Eigen::Map<const Eigen::Matrix<mjtNum, 3, 3, Eigen::RowMajor>> R(d_->geom_xmat + 9 * g);
      const Vec3 c = Eigen::Map<const Vec3>(d_->geom_xpos + 3 * g) +
                     R * Eigen::Map<const Vec3>(m_->geom_aabb + 6 * g);
      const Vec3 half = R.cwiseAbs() * Eigen::Map<const Vec3>(m_->geom_aabb + 6 * g + 3);
      lowest = std::min(lowest, c.z() - half.z());
    }
    d_->qpos[root + 2] -= lowest - 0.002;
    mju_zero(d_->qvel, m_->nv);
    mj_forward(m_, d_);
  }

  // --standup start: the crouch pose, rising by joint PD before the controller starts.
  void Crouch() {
    Place(poses_.crouch);
    offset_ = std::lround((opt_.standup + kSettle) / m_->opt.timestep);
    std::printf("stand-up: crouch knee %.0f deg, base z %.3f m -> stand in %.1f s, MPC from %.1f s\n",
                opt_.crouch_deg, robot_->Read().pos.z(), opt_.standup, offset_ * m_->opt.timestep);
  }

  // Teleop start: lying, motors damped (as after power-on).
  void PlaceLying() {
    Place(poses_.lie);
    std::printf("lying: knee %.0f deg, thigh %.0f deg, base z %.3f m (press A to stand up)\n",
                kLieKneeDeg, kLieThighDeg, robot_->Read().pos.z());
  }

  // The state the controller gets: `s` with the body position / velocity replaced by the
  // state estimator's (IMU acceleration + leg kinematics + estimated contact). Orientation,
  // angular velocity and joint state are sensor values; the CoM, foot positions and foot
  // velocities shift with the estimated body (they follow from it and the encoders).
  RobotState Sensed(const RobotState& s, double dt) {
    // The foot is a ball on the calf: in stance it rolls, so its center (the foot site)
    // moves at w_calf x (0, 0, r). The contact point below it is what stands still.
    FootArray rel, rel_vel;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      mjtNum v6[6];
      mj_objectVelocity(m_, d_, mjOBJ_BODY, foot_body_[leg], v6, 0);  // [angular; linear], world
      const Vec3 w_foot(v6[0], v6[1], v6[2]);  // gyro + encoders
      rel[leg] = s.foot_world[leg] - s.pos;              // R and the encoders
      rel_vel[leg] = s.foot_vel_world[leg] - s.vel_world +  // w x r + R J qd
                     w_foot.cross(Vec3(0.0, 0.0, -foot_radius_));
    }
    const Vec3 acc(d_->qacc[0], d_->qacc[1], d_->qacc[2]);  // IMU, world frame, last step
    state_est_->Update(dt, acc, rel, rel_vel, s.foot_force, controller_->stance(), s.pos);
    if (!use_state_est_) return s;
    RobotState e = s;
    const Vec3 dp = state_est_->pos() - s.pos, dv = state_est_->vel() - s.vel_world;
    e.pos += dp;
    e.com += dp;
    e.vel_world = state_est_->vel();
    e.qvel.head<3>() += dv;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      e.foot_world[leg] += dp;
      e.foot_vel_world[leg] += dv;
    }
    if (tick_ > offset_ + kStandTicks) {
      ++est_.n;
      est_.vel_sq += dv.cwiseAbs2();
      est_.z_sq += dp.z() * dp.z();
      est_.xy_drift = dp.head<2>().norm();
    }
    return e;
  }

  void PrintEstimatorSummary() const {
    if (!use_state_est_ || est_.n == 0) return;
    const Vec3 v = (est_.vel_sq / est_.n).cwiseSqrt();
    std::printf("state estimator vs simulator: velocity error rms x %.3f y %.3f z %.3f m/s, "
                "height error rms %.1f mm, xy drift at end %.0f mm\n",
                v.x(), v.y(), v.z(), 1e3 * std::sqrt(est_.z_sq / est_.n), 1e3 * est_.xy_drift);
  }

  // Joint angles and speeds now, controller order: what each motor's own encoder reads.
  void JointState(Vec12* q, Vec12* qd) const {
    for (int leg = 0; leg < kNumLegs; ++leg)
      for (int j = 0; j < 3; ++j) {
        const int dof = robot_->dof(leg, j);
        (*q)(3 * leg + j) = d_->qpos[m_->jnt_qposadr[m_->dof_jntid[dof]]];
        (*qd)(3 * leg + j) = d_->qvel[dof];
      }
  }

  bool Step() {
    if (offset_ > 0 && tick_ == offset_) {
      const auto& st = actuators_->stats();
      double fold = 1e9, thigh = 0.0, calf = 0.0;
      for (int leg = 0; leg < kNumLegs; ++leg) {
        fold = std::min(fold, st[3 * leg + 2].q_min);
        thigh = std::max(thigh, st[3 * leg + 1].torque_peak);
        calf = std::max(calf, st[3 * leg + 2].torque_peak);
      }
      std::printf("stand-up done: base z %.3f m, max knee fold %.1f deg, motor peak thigh %.1f / "
                  "calf %.1f N m -> MPC\n",
                  last_.pos.z(), -fold * 180.0 / M_PI, thigh, calf);
    }
    if (teleop_) TeleopStep();
    // The controller's clock starts after a stand-up (teleop: at each entry into walking).
    const long ctrl_tick = teleop_ ? tick_ - walk_tick0_ : tick_ - offset_;
    const double t_gait = (ctrl_tick - kStandTicks) * m_->opt.timestep;
    if (!teleop_ && !opt_.cmd_script.empty() && ctrl_tick >= kStandTicks) {
      const int seg = script_.SegmentAt(t_gait);
      if (seg != segment_) {
        segment_ = seg;
        opt_.cmd = script_.segments()[seg].cmd;
        if (ctrl_tick > kStandTicks) controller_->SetCommand(opt_.cmd);
      }
    }
    if (!teleop_ && ctrl_tick == kStandTicks) {
      controller_->SetWalkGait(ResolveGait(opt_.gait), ctrl_tick);
      controller_->SetCommand(opt_.cmd);
      if (opt_.seed > 0) {  // a different small push per seed, for repeated trials
        std::mt19937 rng(opt_.seed);
        std::normal_distribution<double> lin(0.0, 0.1), ang(0.0, 0.2);  // [m/s], [rad/s]
        for (int i = 0; i < 3; ++i) d_->qvel[i] += lin(rng);
        for (int i = 3; i < 6; ++i) d_->qvel[i] += ang(rng);
      }
    }
    actuators_->PreStep(d_);  // knee reflected inertia at the current angle
    mj_step1(m_, d_);
    RobotState s = robot_->Read();
    // Sensing and control run once per control period (--control-hz), as on the robot, which
    // gets one sensor frame per period: the estimators see that period's sample and take the
    // period as their time step. Between control ticks the controller's view is the last one.
    const bool control_tick = tick_ % ctrl_every_ == 0;
    const double dt_ctrl = ctrl_every_ * m_->opt.timestep;
    if (control_tick) {
      est_fz_ = estimator_->Update(dt_ctrl, s, Eigen::Map<const VecNv>(d_->qvel),
                                   Eigen::Map<const VecNv>(d_->qacc),
                                   Eigen::Map<const VecNv>(d_->qfrc_applied), tau_applied_);
      if (use_contact_est_)
        for (int leg = 0; leg < kNumLegs; ++leg) {
          const bool truth = s.foot_force_true[leg] >= 8.0, est = est_fz_[leg] >= 8.0;
          ++confusion_[2 * truth + est];
        }
    }
    if (use_contact_est_) s.foot_force = est_fz_;
    // The controller's view; `s` stays the ground truth. Posture moves and the damped mode
    // use only the IMU orientation and the encoders (the body state estimator starts anew
    // when walking begins).
    if (control_tick) last_sensed_ = phase_ == Phase::kWalk ? Sensed(s, dt_ctrl) : s;
    const RobotState& sc = last_sensed_;
    // --control-hz / --delay-ms: the controller runs at its own rate, its frames arrive
    // late; the motors run each frame's PD from the current joint state.
    if (control_tick) {
      if (phase_ == Phase::kDamp) held_ = posture_->Damp();
      else if (phase_ == Phase::kPosture || ctrl_tick < 0) held_ = posture_->Update(dt_ctrl, sc);
      else if (opt_.profile) held_ = ProfiledUpdate(ctrl_tick, sc);
      else held_ = controller_->Update(ctrl_tick, sc);
      held_motor_ = transmission_->ToMotor(held_, sc.q_joint);
    }
    pending_.push_back(held_motor_);
    const MotorCommand frame = pending_.front();
    pending_.pop_front();
    Vec12 q_now, qd_now;
    JointState(&q_now, &qd_now);
    const Vec12 tau_cmd = transmission_->JointTorque(frame, q_now, qd_now);
    if (!teleop_ && ctrl_tick > kStandTicks + 1000) Track(s);
    if (phase_ == Phase::kWalk) {
      TrackKneeFold(s);
      ReportStance(s, sc);
    }
    tau_applied_ = actuators_->Apply(d_, tau_cmd);
    if (phase_ == Phase::kPosture) {
      for (int i = 0; i < 12; ++i) {
        const int part = i % 3;
        const double r = part == 2 ? std::abs(actuators_->KneeRatio(q_now(i))) : 1.0;
        posture_peak_[part] = std::max(posture_peak_[part], std::abs(tau_applied_(i)) / r);
        if (part == 2) posture_fold_ = std::max(posture_fold_, -q_now(i) * 180.0 / M_PI);
      }
      // Foot slip: horizontal travel of the contact point (sphere bottom) against the floor
      // while the foot touches it. Rolling moves the sphere center but does not slip.
      for (int leg = 0; leg < kNumLegs; ++leg) {
        if (s.foot_world[leg].z() > kFootRadius + 0.005) continue;
        mjtNum v[6];  // [angular; linear], world frame, at the foot center
        mj_objectVelocity(m_, d_, mjOBJ_SITE, robot_->site(leg), v, 0);
        const Vec3 w(v[0], v[1], v[2]), vc(v[3], v[4], v[5]);
        const Vec3 v_contact = vc + w.cross(Vec3(0.0, 0.0, -kFootRadius));
        posture_slide_[leg] += v_contact.head<2>().norm() * m_->opt.timestep;
      }
    }
    if (!teleop_ && opt_.headless && ctrl_tick >= kStandTicks)
      SampleCommandTracking(s, t_gait, q_now);
    for (const auto& p : opt_.pushes)
      if (tick_ == std::lround(p[0] / m_->opt.timestep)) {
        Push(RotZ(s.rpy.z()) * Vec3(p[1], p[2], 0.0), p[3]);
        std::printf("t=%6.2fs push %.0f N forward, %.0f N left for %.2f s\n", d_->time, p[1], p[2], p[3]);
      }
    // A push (viewer): an external force on the base for a short time.
    double* xfrc = d_->xfrc_applied + 6 * robot_->base_body();
    for (int i = 0; i < 3; ++i) xfrc[i] = push_ticks_ > 0 ? push_force_(i) : 0.0;
    if (push_ticks_ > 0) --push_ticks_;
    if (log_ && tick_ % kLogEvery == 0)
      log_->Write(d_, *controller_, s, tau_cmd, actuators_->limit());
    mj_step2(m_, d_);
    if (opt_.force_stats) AccumulateForces(s);
    ++tick_;
    last_ = s;
    const bool upright = std::abs(s.rpy.x()) < 0.8 && std::abs(s.rpy.y()) < 0.9;
    if (phase_ != Phase::kWalk) return upright;  // lying or moving between postures
    return s.com.z() > 0.10 && upright;
  }

  // --profile: one controller call, timed, with the heap allocations made inside it. The
  // first second of each walking controller is left out (solver setup, first allocations).
  JointCommand ProfiledUpdate(long ctrl_tick, const RobotState& sc) {
    const long solves = controller_->mpc_solves();
    const unsigned long allocs0 = AllocCount();
    const auto t0 = std::chrono::steady_clock::now();
    JointCommand out = controller_->Update(ctrl_tick, sc);
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const unsigned long allocs = AllocCount() - allocs0;
    if (ctrl_tick < 1000) return out;
    const bool solved = controller_->mpc_solves() != solves;
    Profile::Calls& c = solved ? prof_.solve : prof_.plain;
    c.us.push_back(us);
    c.allocs += allocs;
    c.alloc_max = std::max(c.alloc_max, allocs);
    if (solved) {
      const MpcSolution& sol = controller_->last_solution();
      prof_.build_ms.push_back(sol.build_ms);
      prof_.qp_ms.push_back(sol.solve_ms - sol.build_ms);
      prof_.iters.push_back(sol.iterations);
    }
    return out;
  }

  void PrintProfile() const {
    if (!opt_.profile) return;
    auto stats = [](std::vector<double> v, double* mean, double* p99, double* max) {
      *mean = *p99 = *max = 0.0;
      if (v.empty()) return;
      std::sort(v.begin(), v.end());
      double sum = 0.0;
      for (double x : v) sum += x;
      *mean = sum / v.size();
      *p99 = v[std::min(v.size() - 1, size_t(0.99 * v.size()))];
      *max = v.back();
    };
    std::printf("profile (walking controller, after its first second; control %.0f Hz):\n",
                opt_.control_hz);
    for (int k = 0; k < 2; ++k) {
      const Profile::Calls& c = k == 0 ? prof_.plain : prof_.solve;
      double mean, p99, max;
      stats(c.us, &mean, &p99, &max);
      std::printf("  Update %-18s %6zu calls: mean %7.1f us, p99 %7.1f us, max %7.1f us | heap "
                  "allocations per call: mean %.2f, max %lu\n",
                  k == 0 ? "without MPC solve" : "with MPC solve", c.us.size(), mean, p99, max,
                  c.us.empty() ? 0.0 : double(c.allocs) / c.us.size(), c.alloc_max);
    }
    double b_mean, b_p99, b_max, q_mean, q_p99, q_max;
    stats(prof_.build_ms, &b_mean, &b_p99, &b_max);
    stats(prof_.qp_ms, &q_mean, &q_p99, &q_max);
    double it_sum = 0.0;
    int it_max = 0;
    for (int it : prof_.iters) {
      it_sum += it;
      it_max = std::max(it_max, it);
    }
    std::printf("  MPC solve: build mean %.3f ms (p99 %.3f) + OSQP mean %.3f ms (p99 %.3f, max "
                "%.3f) | iterations mean %.1f, max %d\n",
                b_mean, b_p99, q_mean, q_p99, q_max,
                prof_.iters.empty() ? 0.0 : it_sum / prof_.iters.size(), it_max);
  }

  // Each time the robot comes to stand on four feet: 0.5 s later, how square it stands
  // (feet against their nominal spots, body against the feet: ground truth `s`; body
  // against the MPC references: the controller's view `sc`, whose position drifts).
  void ReportStance(const RobotState& s, const RobotState& sc) {
    const bool standing = controller_->standing();
    if (standing && !was_standing_) stand_tick_ = tick_;
    if (!standing && was_standing_)
      std::printf("t=%6.2fs stepping (%s)\n", d_->time,
                  opt_.cmd.vx == 0.0 && opt_.cmd.vy == 0.0 && opt_.cmd.yaw_rate == 0.0
                      ? "no command: push recovery" : "command");
    was_standing_ = standing;
    if (standing && stand_tick_ >= 0 && tick_ - stand_tick_ == 500) {
      auto c = controller_->CheckStance(s);
      const auto cs = controller_->CheckStance(sc);
      c.xy_ref_err = cs.xy_ref_err;
      c.yaw_ref_err = cs.yaw_ref_err;
      char since[48] = "";
      if (push_tick_ >= 0 && push_tick_ < stand_tick_)
        std::snprintf(since, sizeof since, ", %.2f s after the push", (stand_tick_ - push_tick_) * m_->opt.timestep);
      std::printf("t=%6.2fs standing (from %.2f s%s): foot off nominal max %.1f cm, body off "
                  "feet %.1f cm, off xy ref %.1f cm, yaw off ref %.1f deg\n",
                  d_->time, stand_tick_ * m_->opt.timestep, since, 100 * c.foot_err,
                  100 * c.body_err, 100 * c.xy_ref_err, c.yaw_ref_err * 180.0 / M_PI);
    }
  }

  // Teleop, once per physics tick: pad input -> mode events -> posture moves / walking.
  void TeleopStep() {
    if (!pad_script_.empty()) pad_ = pad_script_.At(d_->time);
    const bool still = phase_ == Phase::kWalk && controller_->standing() &&
                       opt_.cmd.vx == 0.0 && opt_.cmd.vy == 0.0 && opt_.cmd.yaw_rate == 0.0;
    tel_ = teleop_->Update(pad_, still);
    Vec12 q, qd;
    JointState(&q, &qd);
    auto start_posture = [&](std::vector<PostureStep> steps) {
      posture_->Start(q, std::move(steps));
      phase_ = Phase::kPosture;
      posture_peak_ = Vec3::Zero();
      posture_fold_ = 0.0;
      posture_slide_.fill(0.0);
    };
    switch (tel_.event) {
      case Teleop::Event::kStandUp: start_posture(StandUpSteps(poses_)); break;
      case Teleop::Event::kRise:
        start_posture(StraightOverFeet(RiseSteps(poses_), stand_depth_, poses_.stand));
        break;
      case Teleop::Event::kSitDown:
        start_posture(StraightOverFeet(SitDownSteps(poses_), sit_depth_, poses_.sit));
        break;
      case Teleop::Event::kLieDown: start_posture(LieDownSteps(poses_)); break;
      case Teleop::Event::kEStop: phase_ = Phase::kDamp; break;
      case Teleop::Event::kGait:
        opt_.gait = tel_.gait;
        if (phase_ == Phase::kWalk)
          controller_->SetWalkGait(ResolveGait(opt_.gait), tick_ - walk_tick0_);
        break;
      case Teleop::Event::kNone: break;
    }
    if (tel_.event != Teleop::Event::kNone)
      std::printf("t=%6.2fs teleop: %s, gait %s\n", d_->time, Teleop::ModeName(tel_.mode),
                  tel_.gait.c_str());
    // Sitting holds the last posture step (phase stays kPosture with the move done).
    if (phase_ == Phase::kPosture && posture_->done() && teleop_->moving()) {
      teleop_->PostureDone();
      std::printf("t=%6.2fs posture done: base z %.3f m, max knee fold %.1f deg, motor peak "
                  "hip %.1f / thigh %.1f / calf %.1f N m, foot slip max %.1f cm -> %s\n",
                  d_->time, last_.pos.z(), posture_fold_, posture_peak_(0), posture_peak_(1),
                  posture_peak_(2),
                  100.0 * *std::max_element(posture_slide_.begin(), posture_slide_.end()),
                  Teleop::ModeName(teleop_->mode()));
      if (teleop_->mode() == Teleop::Mode::kWalk) EnterWalk();
      else if (teleop_->mode() == Teleop::Mode::kDamp) phase_ = Phase::kDamp;
    }
    if (phase_ == Phase::kWalk) {
      opt_.cmd = tel_.cmd;
      controller_->SetCommand(opt_.cmd);
    }
  }

  // Walking starts from the pose the robot stands in now: a new controller (nominal feet,
  // height, heading, position from here; live settings kept) and a new body estimator.
  void EnterWalk() {
    const RobotState s = robot_->Read();
    const ControllerConfig cfg = controller_->config();
    controller_ = std::make_unique<LocomotionController>(cfg, s);
    StateEstimatorParams sp = sp_;
    sp.ground_z = 0.0;
    for (int leg = 0; leg < kNumLegs; ++leg) sp.ground_z += s.foot_world[leg].z() / kNumLegs;
    state_est_ = std::make_unique<StateEstimator>(sp);
    walk_tick0_ = tick_;
    was_standing_ = false;  // the walking gait runs until auto stand: not a push
    phase_ = Phase::kWalk;
    opt_.cmd = Command{};
    controller_->SetCommand(opt_.cmd);
    controller_->SetWalkGait(ResolveGait(opt_.gait), 0);
  }

  // Knee fold past the soft limit: when, which leg, stance or swing, and how high the foot
  // sits under the body (body frame), for the summary.
  void TrackKneeFold(const RobotState& s) {
    for (int leg = 0; leg < kNumLegs; ++leg) {
      const double q = d_->qpos[m_->jnt_qposadr[m_->dof_jntid[robot_->dof(leg, 2)]]];
      const double phi = -q * 180.0 / M_PI;
      if (q >= kKneeSoftFoldQ) continue;
      const bool stance = controller_->stance()[leg];
      ++knee_past_[stance];
      KneeEvent e{d_->time, leg, stance, phi, (s.R.transpose() * (s.foot_world[leg] - s.pos)).z(),
                  controller_->gait().name};
      if (knee_first_.leg < 0) knee_first_ = e;
      if (phi > knee_worst_.phi) knee_worst_ = e;
    }
  }

  // --force-stats: for each stance foot on the ground, the MPC ground force against
  //   applied: what the applied (motor-limited) torque gives with a massless leg,
  //            f = -J^-T (tau - bias); differs from the plan only where torque was cut,
  //   actual:  the contact force the simulator produced (leg inertia, impacts, slip).
  void AccumulateForces(const RobotState& s) {
    std::array<Vec3, kNumLegs> actual;
    actual.fill(Vec3::Zero());
    for (int i = 0; i < d_->ncon; ++i) {
      const mjContact& c = d_->contact[i];
      for (int leg = 0; leg < kNumLegs; ++leg) {
        const bool first = m_->geom_bodyid[c.geom1] == foot_body_[leg];
        if (!first && m_->geom_bodyid[c.geom2] != foot_body_[leg]) continue;
        mjtNum f6[6];
        mj_contactForce(m_, d_, i, f6);  // contact frame, acting on geom2
        const Vec3 f = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(c.frame)
                           .transpose() * Vec3(f6[0], f6[1], f6[2]);
        actual[leg] += first ? Vec3(-f) : f;
      }
    }
    const Vec12& planned = controller_->forces();
    for (int leg = 0; leg < kNumLegs; ++leg) {
      const Vec3 plan = planned.segment<3>(3 * leg);
      stance_ticks_[leg] = controller_->stance()[leg] ? stance_ticks_[leg] + 1 : 0;
      if (!controller_->stance()[leg] || plan.z() < 1.0 || actual[leg].z() < 1.0) continue;
      const Vec3 applied = -s.J_leg[leg].transpose().inverse() *
                           (tau_applied_.segment<3>(3 * leg) - s.leg_bias[leg]);
      ++fs_.n;
      fs_.plan += plan;
      fs_.actual += actual[leg];
      fs_.plan_sq += plan.cwiseAbs2();
      fs_.cut_sq += (applied - plan).cwiseAbs2();
      fs_.dyn_sq += (actual[leg] - applied).cwiseAbs2();
      fs_.total_sq += (actual[leg] - plan).cwiseAbs2();
      // Where applied -> actual comes from, through the leg's rows of the equation of motion:
      // f_actual - f_applied = J^-T (A_leg,leg qdd_leg + A_leg,base qdd_base - passive).
      const Mat3 JinvT = s.J_leg[leg].transpose().inverse();
      Vec3 own = Vec3::Zero(), base = Vec3::Zero(), passive = Vec3::Zero();
      for (int j = 0; j < 3; ++j) {
        const int r = robot_->dof(leg, j);
        for (int c = 0; c < m_->nv; ++c) (c < 6 ? base : own)(j) += s.A(r, c) * d_->qacc[c];
        passive(j) = d_->qfrc_passive[r] + d_->qfrc_applied[r];
      }
      // Only the leg's own block counts as "own"; the other legs' columns of A are zero.
      fs_.own_sq += (JinvT * own).cwiseAbs2();
      fs_.base_sq += (JinvT * base).cwiseAbs2();
      fs_.passive_sq += (JinvT * passive).cwiseAbs2();
      // The same split after the touchdown impact (first 30 ms of stance) has passed.
      if (stance_ticks_[leg] > 30) {
        ++fs_.n_late;
        fs_.plan_sq_late += plan.cwiseAbs2();
        fs_.dyn_sq_late += (actual[leg] - applied).cwiseAbs2();
      }
    }
  }

  void PrintForceSummary() const {
    if (!opt_.force_stats || fs_.n == 0) return;
    const double n = static_cast<double>(fs_.n);
    auto rms = [n](const Vec3& sq) { return Vec3((sq / n).cwiseSqrt()); };
    auto row = [](const char* name, const Vec3& v) {
      std::printf("  %-34s %7.1f %7.1f %7.1f\n", name, v.x(), v.y(), v.z());
    };
    std::printf("ground force in stance (%ld foot-ticks), N:          fx      fy      fz\n", fs_.n);
    row("planned mean", fs_.plan / n);
    row("actual mean", fs_.actual / n);
    row("planned RMS", rms(fs_.plan_sq));
    row("error plan -> applied (torque cut)", rms(fs_.cut_sq));
    row("error applied -> actual (dynamics)", rms(fs_.dyn_sq));
    row("error plan -> actual (total)", rms(fs_.total_sq));
    row("  from leg's own inertia", rms(fs_.own_sq));
    row("  from body acceleration coupling", rms(fs_.base_sq));
    row("  from damping/friction/knee term", rms(fs_.passive_sq));
    if (fs_.n_late == 0) return;
    const double m = static_cast<double>(fs_.n_late);
    std::printf("  after the first 30 ms of stance (%ld foot-ticks):\n", fs_.n_late);
    row("planned RMS", Vec3((fs_.plan_sq_late / m).cwiseSqrt()));
    row("error applied -> actual (dynamics)", Vec3((fs_.dyn_sq_late / m).cwiseSqrt()));
  }

  // Motor-side load per joint type over the whole run, against the manuals.
  void PrintContactSummary() const {
    if (!use_contact_est_) return;
    const double n = confusion_[0] + confusion_[1] + confusion_[2] + confusion_[3];
    if (n <= 0.0) return;
    std::printf("estimated contact (>= 8 N) vs simulator: agree %.1f %%, false contact %.1f %%, "
                "missed contact %.1f %%\n",
                100.0 * (confusion_[0] + confusion_[3]) / n, 100.0 * confusion_[1] / n,
                100.0 * confusion_[2] / n);
  }

  // Scheduled stance time each foot spent off the ground (flat-ground contact check).
  void PrintLateContactSummary() const {
    if (!opt_.contact_check) return;
    const auto& late = controller_->late_ticks();
    std::printf("contact check: stance without ground contact FR %.2f s, FL %.2f s, RR %.2f s, "
                "RL %.2f s\n", late[0] * 0.001, late[1] * 0.001, late[2] * 0.001, late[3] * 0.001);
  }

  void PrintActuatorSummary() const {
    static const char* kPart[3] = {"hip  ", "thigh", "calf "};
    std::printf("actuators (motor output side; peak / rated torque, peak speed vs T-N end, "
                "share of ticks the envelope cut the command):\n");
    for (int part = 0; part < 3; ++part) {
      double peak = 0, sq = 0, speed = 0;
      long limited = 0, ticks = 0;
      for (int leg = 0; leg < kNumLegs; ++leg) {
        const ActuatorStats& st = actuators_->stats()[3 * leg + part];
        peak = std::max(peak, st.torque_peak);
        speed = std::max(speed, st.speed_peak);
        sq += st.torque_sq_sum;
        limited += st.limited_ticks;
        ticks += st.ticks;
      }
      const MotorSpec& ms = actuators_->motor(part);
      std::printf("  %s (%s) peak %5.1f/%4.1f N m (rms %4.1f)  speed %5.1f rad/s (%3.0f%% of %.1f)  "
                  "cut %4.1f%%\n",
                  kPart[part], ms.name, peak, ms.peak_torque, std::sqrt(sq / std::max(1L, ticks)), speed,
                  100.0 * speed / ms.tn_curve.back().first, ms.tn_curve.back().first,
                  100.0 * limited / std::max(1L, ticks));
    }
    // Knee angle phi = -q: 50 deg stop, 140 deg soft limit, 145 deg stop, dead point 146.66.
    double q_fold = 1e9;
    long past = 0, ticks = 0;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      const ActuatorStats& st = actuators_->stats()[3 * leg + 2];
      q_fold = std::min(q_fold, st.q_min);
      past += st.soft_limit_ticks;
      ticks += st.ticks;
    }
    std::printf("  knee fold: max phi %.1f deg (soft limit %.0f, linkage dead point 146.7), "
                "past soft limit %.2f%% of ticks\n",
                -q_fold * 180.0 / M_PI, -kKneeSoftFoldQ * 180.0 / M_PI,
                100.0 * past / std::max(1L, ticks));
    if (knee_first_.leg < 0) return;
    static const char* kLeg[kNumLegs] = {"FR", "FL", "RR", "RL"};
    std::printf("    past the soft limit: %.2f s in swing, %.2f s in stance (leg-seconds)\n",
                knee_past_[0] * m_->opt.timestep, knee_past_[1] * m_->opt.timestep);
    for (const auto& [name, e] : {std::pair{"first", knee_first_}, std::pair{"worst", knee_worst_}})
      std::printf("    %s: t=%.2f s %s %s phi %.1f deg, foot %.3f m below the base (%s)\n", name,
                  e.t, kLeg[e.leg], e.stance ? "stance" : "swing", e.phi, -e.foot_z, e.gait);
  }

  void Print() const {
    const MpcSolution& sol = controller_->last_solution();
    const Vec12& f = controller_->forces();
    if ((offset_ > 0 && tick_ <= offset_) || phase_ != Phase::kWalk) {  // joint PD / damped
      std::printf("t=%6.2fs %s com=(%6.3f %6.3f %5.3f) rpy=(%6.3f %6.3f %6.3f)\n",
                  d_->time, phase_ == Phase::kDamp ? "damped (joint kd)" : "posture (joint PD)",
                  last_.com.x(), last_.com.y(), last_.com.z(), last_.rpy.x(),
                  last_.rpy.y(), last_.rpy.z());
      return;
    }
    std::printf("t=%6.2fs gait=%-5s com=(%6.3f %6.3f %5.3f) rpy=(%6.3f %6.3f %6.3f) "
                "vx=%6.3f sum_fz=%6.1fN | QP %s it=%4d %5.2fms\n",
                d_->time, controller_->gait().name, last_.com.x(), last_.com.y(),
                last_.com.z(), last_.rpy.x(), last_.rpy.y(), last_.rpy.z(), last_.vel_world.x(),
                f(2) + f(5) + f(8) + f(11), sol.ok ? "ok " : "ERR", sol.iterations, sol.solve_ms);
  }

  // Gait tracking after the first second of the gait: forward speed, base attitude and height.
  void Track(const RobotState& s) {
    ++trk_.n;
    trk_.vx += s.vel_world.x();
    trk_.vx_sq += s.vel_world.x() * s.vel_world.x();
    trk_.roll_sq += s.rpy.x() * s.rpy.x();
    trk_.pitch_sq += s.rpy.y() * s.rpy.y();
    trk_.z += s.com.z();
    trk_.z_sq += s.com.z() * s.com.z();
    trk_.tau_peak = std::max(trk_.tau_peak, tau_applied_.cwiseAbs().maxCoeff());
  }
  // One tick of command tracking (ground truth): yaw-frame velocity, attitude, torque use,
  // contact-point slip of the loaded stance feet, loaded feet outside stance, knee fold.
  void SampleCommandTracking(const RobotState& s, double t_gait, const Vec12& q) {
    TrackSample t;
    t.t = t_gait;
    t.segment = opt_.cmd_script.empty() ? 0 : segment_;
    t.cmd = opt_.cmd;
    const double cy = std::cos(s.rpy.z()), sy = std::sin(s.rpy.z());
    t.vx = cy * s.vel_world.x() + sy * s.vel_world.y();
    t.vy = -sy * s.vel_world.x() + cy * s.vel_world.y();
    t.wz = s.omega_world.z();
    t.roll = s.rpy.x();
    t.pitch = s.rpy.y();
    t.z = s.com.z();
    const Vec12& lim = actuators_->limit();
    for (int i = 0; i < 12; ++i)
      if (lim(i) > 0.0) t.tau_ratio = std::max(t.tau_ratio, std::abs(tau_applied_(i)) / lim(i));
    for (int i = 0; i < 12; ++i) {  // motor side: the knee linkage divides by its ratio
      const double r = i % 3 == 2 ? std::abs(actuators_->KneeRatio(q(i))) : 1.0;
      t.tau_rated[i] = std::abs(tau_applied_(i)) / r / actuators_->motor(i).rated_torque;
    }
    for (int leg = 0; leg < kNumLegs; ++leg) {
      t.knee_phi = std::max(t.knee_phi, -q(3 * leg + 2) * 180.0 / M_PI);
      if (s.foot_force_true[leg] < 8.0) continue;
      mjtNum v6[6];
      mj_objectVelocity(m_, d_, mjOBJ_BODY, foot_body_[leg], v6, 0);  // [angular; linear], world
      const Vec3 v = Vec3(v6[3], v6[4], v6[5]) +
                     Vec3(v6[0], v6[1], v6[2]).cross(Vec3(0.0, 0.0, -foot_radius_));
      if (controller_->stance()[leg]) {
        t.slip_sq += v.head<2>().squaredNorm();
        ++t.loaded_feet;
      } else {
        ++t.dragged_feet;  // loaded but already swinging (lift-off drag) or landing early
      }
    }
    tracker_.Add(t);
  }
  void PrintCommandSummary(bool fell) const {
    const auto rows = tracker_.Report(script_, fell);
    if (rows.empty()) return;
    CommandTracker::Print(rows);
    if (!opt_.metrics_csv.empty()) CommandTracker::WriteCsv(opt_.metrics_csv, rows);
  }
  // [s] simulation time when the gait (and the command script) starts.
  double gait_start_time() const { return (offset_ + kStandTicks) * m_->opt.timestep; }
  const CommandScript& script() const { return script_; }

  void PrintTrackingSummary() const {
    if (trk_.n == 0) return;
    const double n = double(trk_.n), vx = trk_.vx / n, z = trk_.z / n;
    char mpc_delay[32] = "";
    if (opt_.mpc_delay_ms > 0.0)
      std::snprintf(mpc_delay, sizeof mpc_delay, ", MPC delay %.1f ms", opt_.mpc_delay_ms);
    std::printf("timing: control %.0f Hz, delay %.1f ms%s | vx mean %.3f (cmd %.2f) std %.3f m/s | "
                "roll rms %.2f pitch rms %.2f deg | height %.3f std %.4f m | |tau| peak %.1f N m\n",
                opt_.control_hz, opt_.delay_ms, mpc_delay,
                vx, opt_.cmd.vx,
                std::sqrt(std::max(0.0, trk_.vx_sq / n - vx * vx)),
                std::sqrt(trk_.roll_sq / n) * 180 / M_PI, std::sqrt(trk_.pitch_sq / n) * 180 / M_PI,
                z, std::sqrt(std::max(0.0, trk_.z_sq / n - z * z)), trk_.tau_peak);
  }

  // --- Live control (interactive viewer). Each also updates options(), so a reset
  // with options() starts from the current settings.
  // Without teleop: the twist command. With teleop the pad drives (SetPad).
  void SetCommand(const Command& c) {
    if (teleop_) return;
    opt_.cmd = c;
    if (walking()) controller_->SetCommand(c);
  }
  void SetGait(const std::string& name) {
    opt_.gait = name;
    if (walking())
      controller_->SetWalkGait(ResolveGait(name), teleop_ ? tick_ - walk_tick0_ : tick_ - offset_);
  }
  void SetPad(const GamepadState& pad) { pad_ = pad; }
  const Teleop* teleop() const { return teleop_.get(); }
  const Teleop::Output& teleop_output() const { return tel_; }
  double pad_script_end() const { return pad_script_.last_time(); }
  void SetTiming(double control_hz, double delay_ms, double mpc_delay_ms) {
    opt_.control_hz = control_hz;
    opt_.delay_ms = delay_ms;
    opt_.mpc_delay_ms = mpc_delay_ms;
    controller_->SetMpcDelay(mpc_delay_ms * 1e-3);
    ctrl_every_ = std::max(1, int(std::lround(1.0 / (control_hz * m_->opt.timestep))));
    const size_t n = size_t(std::lround(delay_ms * 1e-3 / m_->opt.timestep));
    while (pending_.size() > n) pending_.pop_front();
    while (pending_.size() < n)
      pending_.push_front(pending_.empty() ? held_motor_ : pending_.front());
    controller_->SetMotorLead(delay_ms * 1e-3 + 0.5 * (ctrl_every_ - 1) * m_->opt.timestep);
  }
  void SetUseContactEstimator(bool on) { use_contact_est_ = on; opt_.true_contact = !on; }
  void SetUseStateEstimator(bool on) { use_state_est_ = on; opt_.true_state = !on; }
  void SetWbic(bool on) { opt_.wbic = on; controller_->SetUseWbic(on); }
  // Task gains for all WBIC tasks; joint PD with the hip kd x 10/3 (as the paper).
  void SetWbicGains(double task_kp, double task_kd, double joint_kp, double joint_kd) {
    opt_.wbic_task_kp = task_kp;
    opt_.wbic_task_kd = task_kd;
    opt_.wbic_joint_kp = joint_kp;
    opt_.wbic_joint_kd = joint_kd;
    WbicParams p = controller_->config().wbic;
    p.kp_body_ori = p.kp_body_pos = p.kp_foot = task_kp;
    p.kd_body_ori = p.kd_body_pos = p.kd_foot = task_kd;
    p.joint_kp = Vec3::Constant(joint_kp);
    p.joint_kd = Vec3(joint_kd * 10.0 / 3.0, joint_kd, joint_kd);
    controller_->SetWbicParams(p);
  }
  void SetMu(double mu) { opt_.mu = mu; controller_->SetMu(mu); }
  // External force on the base (world frame) for `seconds`.
  void Push(const Vec3& force, double seconds) {
    push_force_ = force;
    push_ticks_ = std::lround(seconds / m_->opt.timestep);
    push_tick_ = tick_;
  }

  // --- Status (viewer).
  const Options& options() const { return opt_; }
  const LocomotionController& controller() const { return *controller_; }
  bool walking() const {
    return teleop_ ? phase_ == Phase::kWalk : tick_ - offset_ >= kStandTicks;
  }
  const RobotState& truth() const { return last_; }          // simulator state
  const RobotState& sensed() const { return last_sensed_; }  // what the controller got
  const std::array<double, kNumLegs>& estimated_contact_force() const { return est_fz_; }
  const Vec12& tau_applied() const { return tau_applied_; }
  const Vec12& torque_limit() const { return actuators_->limit(); }
  bool pushing() const { return push_ticks_ > 0; }

  mjModel* m() { return m_; }
  mjData* d() { return d_; }
  long tick() const { return tick_; }
  int base_body() const { return robot_->base_body(); }

 private:
  static constexpr long kStandTicks = 500;  // 0.5 s
  static constexpr long kLogEvery = 33;     // one row per MPC solve
  static constexpr double kSettle = 0.5;    // [s] stand-up: hold the standing pose, then MPC
  static constexpr double kStandUpKp = 100.0, kStandUpKd = 3.0;  // [N m/rad], [N m s/rad]
  // Teleop lying pose: knees 4 deg inside the 140 deg soft limit (the hand-over of the weight
  // to the belly sags them about 2 deg), thighs turned back to the
  // 150 deg limit's side so the feet tuck behind the hips (belly about 2 cm up).
  static constexpr double kLieKneeDeg = 136.0, kLieThighDeg = 145.0;
  // Sitting knee angle phi: belly about 13.6 cm up. 5 deg inside the 140 deg soft limit, as
  // lying down from there sags the knees about 2.5 deg under the weight.
  static constexpr double kSitKneeDeg = 135.0;
  static constexpr double kOverFeetKneeMaxDeg = 138.0;  // OverFeet: fold more -> nominal pose
  long offset_ = 0;                         // ticks of stand-up before the controller starts
  double mass_ = 0.0;
  Poses poses_;
  std::unique_ptr<PostureController> posture_;
  // Who commands the motors: the walking controller, a posture move or the damped mode.
  enum class Phase { kWalk, kPosture, kDamp };
  Phase phase_ = Phase::kWalk;
  std::unique_ptr<Teleop> teleop_;
  Teleop::Output tel_;
  GamepadState pad_;
  PadScript pad_script_;
  long walk_tick0_ = 0;                     // teleop: tick the walking controller started
  StateEstimatorParams sp_;
  Vec3 posture_peak_ = Vec3::Zero();        // motor-side peak torque in the last posture move
  double posture_fold_ = 0.0;               // [deg] largest knee fold in it
  std::array<double, kNumLegs> posture_slide_{};  // [m] foot slip on the floor in it
  std::array<double, kNumLegs> stand_depth_{}, sit_depth_{};  // [m] foot under base origin
  static constexpr double kFootRadius = 0.02477;  // [m] foot sphere (URDF)
  mjModel* m_;
  mjData* d_;
  Options opt_;
  double f_max_ = 0.0;
  std::array<int, kNumLegs> foot_body_{};
  struct {
    long n = 0;
    Vec3 plan = Vec3::Zero(), actual = Vec3::Zero(), plan_sq = Vec3::Zero();
    Vec3 cut_sq = Vec3::Zero(), dyn_sq = Vec3::Zero(), total_sq = Vec3::Zero();
    Vec3 own_sq = Vec3::Zero(), base_sq = Vec3::Zero(), passive_sq = Vec3::Zero();
    long n_late = 0;
    Vec3 plan_sq_late = Vec3::Zero(), dyn_sq_late = Vec3::Zero();
  } fs_;
  std::array<long, kNumLegs> stance_ticks_{};
  std::unique_ptr<MujocoRobot> robot_;
  std::unique_ptr<LocomotionController> controller_;
  std::unique_ptr<ActuatorModel> actuators_;
  std::unique_ptr<ContactEstimator> estimator_;
  std::unique_ptr<StateEstimator> state_est_;
  double foot_radius_ = 0.0;  // [m] foot sphere
  struct {
    long n = 0;
    Vec3 vel_sq = Vec3::Zero();
    double z_sq = 0.0, xy_drift = 0.0;
  } est_;
  Vec12 tau_applied_ = Vec12::Zero();
  int ctrl_every_ = 1;           // physics ticks per controller call (--control-hz)
  struct Profile {               // --profile
    struct Calls {
      std::vector<double> us;    // wall time per call
      unsigned long allocs = 0, alloc_max = 0;
    } plain, solve;              // Update without / with an MPC solve
    std::vector<double> build_ms, qp_ms;
    std::vector<int> iters;
  } prof_;
  JointCommand held_;               // last controller frames, joint side (zero-order hold)
  MotorCommand held_motor_;         // the same as the motors get them
  std::deque<MotorCommand> pending_;  // frames on their way to the motors (--delay-ms)
  std::unique_ptr<Transmission> transmission_;
  struct {
    long n = 0;
    double vx = 0, vx_sq = 0, roll_sq = 0, pitch_sq = 0, z = 0, z_sq = 0, tau_peak = 0;
  } trk_;
  CommandScript script_;
  CommandTracker tracker_;
  int segment_ = -1;                // command script segment now applied
  long confusion_[4] = {0, 0, 0, 0};  // [2 * truth + estimate] ticks per foot
  struct KneeEvent {
    double t = 0.0;
    int leg = -1;
    bool stance = false;
    double phi = 0.0, foot_z = 0.0;
    const char* gait = "";
  };
  KneeEvent knee_first_, knee_worst_;
  long knee_past_[2] = {0, 0};  // ticks x legs past the knee soft limit: swing, stance
  std::unique_ptr<CsvLog> log_;
  RobotState last_, last_sensed_;
  long tick_ = 0;
  bool use_contact_est_ = true, use_state_est_ = true;
  std::array<double, kNumLegs> est_fz_{};
  Vec3 push_force_ = Vec3::Zero();
  long push_ticks_ = 0;
  long push_tick_ = -1;      // tick of the last push (ReportStance)
  long stand_tick_ = -1;     // tick the robot last came to stand
  bool was_standing_ = false;
};

}  // namespace robost_mpc
