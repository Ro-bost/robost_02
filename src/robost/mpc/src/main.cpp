// RS06 Convex MPC in MuJoCo: physics at 1000 Hz, MPC at 30 Hz.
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
#include "robost_mpc/contact_estimator.hpp"
#include "robost_mpc/locomotion_controller.hpp"
#include "robost_mpc/mujoco_robot.hpp"
#include "robost_mpc/terrain.hpp"

#ifdef ROBOST_MPC_WITH_VIEWER
#include <GLFW/glfw3.h>
#endif

using namespace robost_mpc;

namespace {

struct Options {
  std::string model = "runs/mpc/scene_flat.mjb";
  std::string gait = "trot";
  Command cmd{0.2, 0.0, 0.0};
  double duration = 0.0;
  bool headless = false;
  double speed = 1.0;
  double torque_scale = 1.0;  // scales the whole motor envelope (1 = the real RS02 / RS06)
  bool motor_caps = false;    // allow the RS06 thigh its 36 N m peak instead of the 23 N m cap
  std::string knee_csv = "assets/robost_hw/knee_linkage.csv";
  double stair_pitch_weight = 40.0;  // MPC pitch weight when the scene has stairs
  double stair_roll_weight = 100.0;  // MPC roll weight when the scene has stairs
  double tread_margin = 0.07;        // [m] footholds stay this far from every riser
  double stair_clearance = 0.06;     // [m] swing apex above the highest terrain on the path
  bool contact_gating = true;        // stairs: gait clock waits for real contact
  bool contact_check = true;         // flat: stance force only while the foot touches the ground
  bool swing_ff = true;              // swing-leg feedforward (Di Carlo et al. eq. 2)
  double f_max = 0.0;                // [N] MPC normal force cap (0 = what the motors hold)
  bool force_stats = false;          // compare MPC ground forces with the simulator's
  bool wbic = false;                 // whole-body impulse control on the MPC forces
  bool leg_dyn = false;              // leg inverse dynamics on the MPC forces
  bool motor_pd = false;             // swing law stiffness / damping in the motors (MIT kp / kd)
  double wbic_task_kp = 100.0, wbic_task_kd = 10.0;  // all WBIC tasks (paper Table I)
  // Joint PD on the WBIC joint commands (hip kd x 10/3, as the paper). It runs in the motors
  // (MIT frames) on every physics tick, from the latest joint state. Off by default.
  double wbic_joint_kp = 0.0, wbic_joint_kd = 0.0;
  int seed = 0;                      // > 0: random push of the base at gait start
  double wbic_xy_err = 0.02;          // [m] body xy error seen by the WBIC position task
  bool sensed_contact = false;       // contact from motor torques + IMU instead of simulator data
  double noise_scale = 1.0;          // sensor noise multiplier for the estimator
  double standoff = 0.16;            // stairs: min front-foot gap ahead of the CoM
  double pitch_gain = 1.0, pitch_limit = 0.45, height_offset = -0.12, height_offset_down = -0.12, seek = 0.0;
  bool torque_aware = false;         // stairs: joint torque limits inside the MPC
  double torque_margin = 0.9;
  bool gate_lift = false;            // also wait for a centered, loaded stance before each lift
  double shift_tol = 0.035;          // [m] CoM-to-support-centroid distance allowed before a lift
  double thigh_budget = 0.0;         // [N m] thigh torque budget for the MPC force bound (0 = off)
  double stair_pos_weight = 300.0;    // MPC x / y position weight on stairs (CoM over the support)
  double standup = 0.0;               // [s] > 0: start crouched and rise by joint PD in this time
  double crouch_deg = 135.0;          // knee angle phi of the crouched start (<= 140 soft limit)
  // Real controller timing: run the controller every 1000 / control_hz physics ticks and
  // hold its MIT frames in between (zero-order hold), applied delay_ms after they are
  // computed (CAN state age + command transport). The motors evaluate each frame's PD
  // (tau_ff + kp (q_des - q) + kd (qd_des - qd)) on every physics tick from the latest state.
  double control_hz = 1000.0;
  double delay_ms = 0.0;
};

Gait ResolveGait(const std::string& name) {
  if (name == "stand") return Gait::Stand();
  if (name == "trot") return Gait::Trot();
  if (name == "flying_trot") return Gait::FlyingTrot();
  if (name == "bound") return Gait::Bound();
  if (name == "pace") return Gait::Pace();
  if (name == "pronk") return Gait::Pronk();
  if (name == "walk") return Gait::Walk();
  if (name == "gallop") return Gait::Gallop();
  if (name == "stair_trot") return Gait::StairTrot();
  if (name == "stair_walk") return Gait::StairWalk();
  if (name == "stair_crawl") return Gait::StairCrawl();
  throw std::runtime_error("unknown gait: " + name);
}

Options ParseArgs(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") o.model = next();
    else if (a == "--gait") o.gait = next();
    else if (a == "--vx") o.cmd.vx = std::atof(next());
    else if (a == "--vy") o.cmd.vy = std::atof(next());
    else if (a == "--yaw-rate") o.cmd.yaw_rate = std::atof(next());
    else if (a == "--duration") o.duration = std::atof(next());
    else if (a == "--headless") o.headless = true;
    else if (a == "--speed") o.speed = std::atof(next());
    else if (a == "--torque-scale") o.torque_scale = std::atof(next());
    else if (a == "--motor-caps") o.motor_caps = true;
    else if (a == "--knee-csv") o.knee_csv = next();
    else if (a == "--stair-pitch-weight") o.stair_pitch_weight = std::atof(next());
    else if (a == "--stair-roll-weight") o.stair_roll_weight = std::atof(next());
    else if (a == "--stair-pos-weight") o.stair_pos_weight = std::atof(next());
    else if (a == "--thigh-budget") o.thigh_budget = std::atof(next());
    else if (a == "--tread-margin") o.tread_margin = std::atof(next());
    else if (a == "--stair-clearance") o.stair_clearance = std::atof(next());
    else if (a == "--no-gating") o.contact_gating = false;
    else if (a == "--no-contact-check") o.contact_check = false;
    else if (a == "--no-swing-ff") o.swing_ff = false;
    else if (a == "--f-max") o.f_max = std::atof(next());
    else if (a == "--force-stats") o.force_stats = true;
    else if (a == "--wbic") o.wbic = true;
    else if (a == "--leg-dyn") o.leg_dyn = true;
    else if (a == "--motor-pd") o.motor_pd = true;
    else if (a == "--wbic-task-kp") o.wbic_task_kp = std::atof(next());
    else if (a == "--wbic-task-kd") o.wbic_task_kd = std::atof(next());
    else if (a == "--wbic-joint-kp") o.wbic_joint_kp = std::atof(next());
    else if (a == "--wbic-joint-kd") o.wbic_joint_kd = std::atof(next());
    else if (a == "--seed") o.seed = std::atoi(next());
    else if (a == "--wbic-xy-err") o.wbic_xy_err = std::atof(next());
    else if (a == "--gate-lift") o.gate_lift = true;
    else if (a == "--torque-aware") o.torque_aware = true;
    else if (a == "--standoff") o.standoff = std::atof(next());
    else if (a == "--sensed-contact") o.sensed_contact = true;
    else if (a == "--noise-scale") o.noise_scale = std::atof(next());
    else if (a == "--seek") o.seek = std::atof(next());
    else if (a == "--pitch-gain") o.pitch_gain = std::atof(next());
    else if (a == "--pitch-limit") o.pitch_limit = std::atof(next());
    else if (a == "--height-offset") o.height_offset = o.height_offset_down = std::atof(next());
    else if (a == "--height-offset-down") o.height_offset_down = std::atof(next());
    else if (a == "--standup") o.standup = std::atof(next());
    else if (a == "--crouch-deg") o.crouch_deg = std::atof(next());
    else if (a == "--torque-margin") o.torque_margin = std::atof(next());
    else if (a == "--shift-tol") o.shift_tol = std::atof(next());
    else if (a == "--control-hz") o.control_hz = std::atof(next());
    else if (a == "--delay-ms") o.delay_ms = std::atof(next());
    else throw std::runtime_error("unknown argument " + a);
  }
  const std::vector<std::string> valid_gaits = {
      "stand", "trot", "flying_trot", "bound", "pace", "pronk", "walk", "gallop",
      "stair_trot", "stair_walk", "stair_crawl"};
  bool valid = false;
  for (const auto& g : valid_gaits) {
    if (o.gait == g) { valid = true; break; }
  }
  if (!valid) throw std::runtime_error("--gait: stand|trot|flying_trot|bound|pace|pronk|walk|gallop|stair_trot|stair_walk|stair_crawl");
  if (o.headless && o.duration <= 0) o.duration = 10.0;
  if (o.crouch_deg > -kKneeSoftFoldQ * 180.0 / M_PI + 0.01 || o.crouch_deg < 70.0)
    throw std::runtime_error("--crouch-deg: 70 .. 140 (knee fold soft limit)");
  return o;
}

mjModel* LoadModel(const std::string& path) {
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
    ctrl_every_ = std::max(1, int(std::lround(1.0 / (opt.control_hz * m_->opt.timestep))));
    pending_.assign(size_t(std::lround(opt.delay_ms * 1e-3 / m_->opt.timestep)), JointCommand());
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
        opt.torque_scale);

    if (opt.sensed_contact) {
      SensorNoise noise;
      noise.scale = opt.noise_scale;
      Eigen::VectorXd damping = Eigen::Map<const Eigen::VectorXd>(m_->dof_damping, m_->nv);
      estimator_ = std::make_unique<ContactEstimator>(dof, damping, 0.001, noise);
    }

    ControllerConfig cfg;
    cfg.physics_dt = m_->opt.timestep;
    cfg.ticks_per_mpc = static_cast<int>(std::lround(cfg.mpc.dt / cfg.physics_dt));
    double mass = 0.0;
    for (int b = 0; b < m_->nbody; ++b) mass += m_->body_mass[b];
    cfg.mpc.mass = mass;
    mass_ = mass;
    cfg.mpc.inertia_body = MpcParams::BoxInertia(mass, 0.70, 0.34, 0.28);
    terrain_ = std::make_unique<Terrain>(m_, d_);
    if (!terrain_->flat()) {  // hold the body level sideways and follow the slope
      cfg.mpc.state_weights[0] = opt.stair_roll_weight;
      cfg.mpc.state_weights[1] = opt.stair_pitch_weight;
      cfg.mpc.state_weights[3] = cfg.mpc.state_weights[4] = opt.stair_pos_weight;
      cfg.mpc.f_min = 0.0;  // crawl gaits unload a leg completely before lifting it
    }
    cfg.stair.tread_margin = opt.tread_margin;
    cfg.stair.clearance = opt.stair_clearance;
    cfg.contact_check = opt.contact_check;
    cfg.swing_feedforward = opt.swing_ff;
    cfg.use_wbic = opt.wbic;
    cfg.leg_dynamics = opt.leg_dyn;
    cfg.motor_pd = opt.motor_pd;
    // A frame computed at tick k acts on ticks k + delay .. k + delay + ctrl_every_ - 1.
    cfg.motor_lead = opt.delay_ms * 1e-3 + 0.5 * (ctrl_every_ - 1) * m_->opt.timestep;
    cfg.knee_ratio = [this](double q) { return actuators_->KneeRatio(q); };
    cfg.wbic.kp_body_ori = cfg.wbic.kp_body_pos = cfg.wbic.kp_foot = opt.wbic_task_kp;
    cfg.wbic.kd_body_ori = cfg.wbic.kd_body_pos = cfg.wbic.kd_foot = opt.wbic_task_kd;
    cfg.wbic.joint_kp = Vec3::Constant(opt.wbic_joint_kp);
    cfg.wbic.joint_kd = Vec3(opt.wbic_joint_kd * 10.0 / 3.0, opt.wbic_joint_kd, opt.wbic_joint_kd);
    cfg.wbic.mu = cfg.mpc.mu;
    cfg.wbic.max_body_xy_err = opt.wbic_xy_err;
    cfg.stair.contact_gating = opt.contact_gating;
    cfg.stair.gate_lift = opt.gate_lift;
    cfg.stair.shift_tolerance = opt.shift_tol;
    cfg.stair.thigh_torque_budget = opt.thigh_budget > 0.0 ? opt.thigh_budget : 1e9;
    cfg.stair.torque_aware = opt.torque_aware;
    cfg.stair.standoff_min = opt.standoff;
    cfg.stair.seek_kp = opt.seek;
    cfg.stair.pitch_gain = opt.pitch_gain;
    cfg.stair.pitch_limit = opt.pitch_limit;
    cfg.stair.height_offset = opt.height_offset;
    cfg.stair.height_offset_down = opt.height_offset_down;
    cfg.stair.torque_margin = opt.torque_margin;
    cfg.stair.leg_model = [this](int leg, const Vec3& foot, Mat3* J, Vec3* limit) {
      Vec3 q;
      if (!robot_->LegAt(leg, foot, J, &q)) return false;
      *limit = actuators_->StaticLegLimit(q);
      return true;
    };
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
    controller_ = std::make_unique<LocomotionController>(cfg, stand, terrain_.get());
    controller_->SetCommand({0, 0, 0});
    if (const char* path = std::getenv("MPC_LOG")) log_ = std::make_unique<CsvLog>(m_, path);
    const char* legs[kNumLegs] = {"FR", "FL", "RR", "RL"};
    for (int leg = 0; leg < kNumLegs; ++leg)
      foot_body_[leg] = mj_name2id(m_, mjOBJ_BODY, (std::string(legs[leg]) + "_foot").c_str());
    // The controller is set up from the standing pose above; a stand-up run then moves the
    // robot to the crouch and hands over to the controller once it stands.
    if (opt.standup > 0.0) Crouch();
  }
  ~Simulation() { mj_deleteData(d_); }
  double f_max() const { return f_max_; }

  // --standup start: every knee at crouch_deg, each thigh turned so its foot keeps the
  // standing x under the body, base lowered until the feet are back on the ground.
  void Crouch() {
    int root = -1;
    for (int j = 0; j < m_->njnt && root < 0; ++j)
      if (m_->jnt_type[j] == mjJNT_FREE) root = m_->jnt_qposadr[j];
    auto adr = [this](int leg, int j) { return m_->jnt_qposadr[m_->dof_jntid[robot_->dof(leg, j)]]; };
    auto foot = [this](int leg) {
      mj_kinematics(m_, d_);
      return Vec3(Eigen::Map<const Vec3>(d_->site_xpos + 3 * robot_->site(leg)));
    };
    std::array<Vec3, kNumLegs> stand_foot;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      stand_foot[leg] = foot(leg);
      for (int j = 0; j < 3; ++j) q_stand_(3 * leg + j) = d_->qpos[adr(leg, j)];
    }
    const double knee = -opt_.crouch_deg * M_PI / 180.0;
    double lowest = 1e9;
    for (int leg = 0; leg < kNumLegs; ++leg) {
      d_->qpos[adr(leg, 2)] = knee;
      double best = 1e9, best_q = q_stand_(3 * leg + 1);
      for (double q = q_stand_(3 * leg + 1); q < q_stand_(3 * leg + 1) + 2.0; q += 0.002) {
        d_->qpos[adr(leg, 1)] = q;
        const double err = std::abs(foot(leg).x() - stand_foot[leg].x());
        if (err < best) best = err, best_q = q;
      }
      d_->qpos[adr(leg, 1)] = best_q;
      for (int j = 0; j < 3; ++j) q_crouch_(3 * leg + j) = d_->qpos[adr(leg, j)];
    }
    for (int leg = 0; leg < kNumLegs; ++leg)
      lowest = std::min(lowest, foot(leg).z() - stand_foot[leg].z());
    d_->qpos[root + 2] -= lowest;
    mju_zero(d_->qvel, m_->nv);
    mj_forward(m_, d_);
    offset_ = std::lround((opt_.standup + kSettle) / m_->opt.timestep);
    std::printf("stand-up: crouch knee %.0f deg, base z %.3f m -> stand in %.1f s, MPC from %.1f s\n",
                opt_.crouch_deg, d_->qpos[root + 2], opt_.standup, offset_ * m_->opt.timestep);
  }

  // Joint PD along a smoothstep from the crouch to the standing pose, with each leg
  // carrying a quarter of the weight as feedforward (stance convention: -J^T f + bias).
  // The PD runs in the motors (MIT frames).
  JointCommand StandUpCommand(const RobotState& s) const {
    const double x = std::min(tick_ * m_->opt.timestep / opt_.standup, 1.0);
    const double blend = x * x * (3.0 - 2.0 * x), rate = 6.0 * x * (1.0 - x) / opt_.standup;
    const Vec3 weight(0.0, 0.0, mass_ * 9.81 / kNumLegs);
    JointCommand c;
    c.kp.setConstant(kStandUpKp);
    c.kd.setConstant(kStandUpKd);
    for (int leg = 0; leg < kNumLegs; ++leg) {
      c.tau_ff.segment<3>(3 * leg) = -s.J_leg[leg].transpose() * weight + s.leg_bias[leg];
      for (int j = 0; j < 3; ++j) {
        const int i = 3 * leg + j;
        const double span = q_stand_(i) - q_crouch_(i);
        c.q_des(i) = q_crouch_(i) + blend * span;
        c.qd_des(i) = rate * span;
      }
    }
    return c;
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
    const long ctrl_tick = tick_ - offset_;  // the controller's clock starts after a stand-up
    if (ctrl_tick == kStandTicks) {
      controller_->SetGait(ResolveGait(opt_.gait), ctrl_tick);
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
    if (estimator_) {
      const int nv = m_->nv;
      const auto fz = estimator_->Update(s, Eigen::Map<const Eigen::VectorXd>(d_->qvel, nv),
                                         Eigen::Map<const Eigen::VectorXd>(d_->qacc, nv),
                                         Eigen::Map<const Eigen::VectorXd>(d_->qfrc_applied, nv),
                                         tau_applied_);
      for (int leg = 0; leg < kNumLegs; ++leg) {
        const bool truth = s.foot_force_true[leg] >= 8.0, est = fz[leg] >= 8.0;
        ++confusion_[2 * truth + est];
        s.foot_force[leg] = fz[leg];
      }
    }
    // --control-hz / --delay-ms: the controller runs at its own rate, its frames arrive
    // late; the motors run each frame's PD from the current joint state.
    if (tick_ % ctrl_every_ == 0)
      held_ = ctrl_tick < 0 ? StandUpCommand(s) : controller_->Update(ctrl_tick, s);
    pending_.push_back(held_);
    const JointCommand frame = pending_.front();
    pending_.pop_front();
    Vec12 q_now, qd_now;
    JointState(&q_now, &qd_now);
    const Vec12 tau_cmd = frame.Torque(q_now, qd_now);
    if (ctrl_tick > kStandTicks + 1000) Track(s);
    TrackKneeFold(s);
    tau_applied_ = actuators_->Apply(d_, tau_cmd);
    if (log_ && tick_ % kLogEvery == 0)
      log_->Write(d_, *controller_, s, tau_cmd, actuators_->limit());
    mj_step2(m_, d_);
    if (opt_.force_stats) AccumulateForces(s);
    ++tick_;
    last_ = s;
    max_x_ = std::max(max_x_, s.com.x());
    max_z_ = std::max(max_z_, s.com.z());
    return s.com.z() > 0.10 && std::abs(s.rpy.x()) < 0.8 && std::abs(s.rpy.y()) < 0.9;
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
  // Stair progress: how far and how high the CoM got, against the terrain.
  void PrintContactSummary() const {
    if (!estimator_) return;
    const double n = confusion_[0] + confusion_[1] + confusion_[2] + confusion_[3];
    if (n <= 0.0) return;
    std::printf("estimated contact (>= 8 N) vs simulator: agree %.1f %%, false contact %.1f %%, "
                "missed contact %.1f %%\n",
                100.0 * (confusion_[0] + confusion_[3]) / n, 100.0 * confusion_[1] / n,
                100.0 * confusion_[2] / n);
  }

  void PrintCourseSummary() const {
    if (terrain_->flat()) {
      if (!opt_.contact_check) return;
      const auto& late = controller_->late_ticks();
      std::printf("contact check: stance without ground contact FR %.2f s, FL %.2f s, RR %.2f s, "
                  "RL %.2f s\n", late[0] * 0.001, late[1] * 0.001, late[2] * 0.001, late[3] * 0.001);
      return;
    }
    const double top = terrain_->TopHeight();
    const double edge_first = terrain_->edges().front(), edge_last = terrain_->edges().back();
    int risers_cleared = 0;
    for (double e : terrain_->edges())
      if (max_x_ > e + 0.15 && terrain_->Height(e + 0.01) > terrain_->Height(e - 0.01)) ++risers_cleared;
    std::printf("course: terrain top %.2f m, stairs span x=%.2f..%.2f m | CoM reached x=%.2f m, "
                "z=%.2f m (top %s), risers climbed: %d\n",
                top, edge_first, edge_last, max_x_, max_z_,
                max_z_ > top + 0.20 ? "REACHED" : "not reached", risers_cleared);
    std::printf("gait clock: waited %.1f s for contact/weight shift, %d early touchdowns\n",
                controller_->hold_ticks() * 0.001, controller_->early_touchdowns());
  }

  void PrintActuatorSummary() const {
    static const char* kPart[3] = {"hip   (RS02)", "thigh (RS06)", "calf  (RS06)"};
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
      std::printf("  %s peak %5.1f/%4.1f N m (rms %4.1f)  speed %5.1f rad/s (%3.0f%% of %.1f)  "
                  "cut %4.1f%%\n",
                  kPart[part], peak, ms.peak_torque, std::sqrt(sq / std::max(1L, ticks)), speed,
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
    if (offset_ > 0 && tick_ <= offset_) {  // stand-up: joint PD, the MPC has not run yet
      std::printf("t=%6.2fs stand-up (joint PD) com=(%6.3f %6.3f %5.3f) rpy=(%6.3f %6.3f %6.3f)\n",
                  d_->time, last_.com.x(), last_.com.y(), last_.com.z(), last_.rpy.x(),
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
  void PrintTrackingSummary() const {
    if (trk_.n == 0) return;
    const double n = double(trk_.n), vx = trk_.vx / n, z = trk_.z / n;
    std::printf("timing: control %.0f Hz, delay %.1f ms, motor PD %s | vx mean %.3f (cmd %.2f) std %.3f m/s | "
                "roll rms %.2f pitch rms %.2f deg | height %.3f std %.4f m | |tau| peak %.1f N m\n",
                opt_.control_hz, opt_.delay_ms,
                opt_.motor_pd || (opt_.wbic && opt_.wbic_joint_kp + opt_.wbic_joint_kd > 0.0)
                    ? "on" : "off",
                vx, opt_.cmd.vx,
                std::sqrt(std::max(0.0, trk_.vx_sq / n - vx * vx)),
                std::sqrt(trk_.roll_sq / n) * 180 / M_PI, std::sqrt(trk_.pitch_sq / n) * 180 / M_PI,
                z, std::sqrt(std::max(0.0, trk_.z_sq / n - z * z)), trk_.tau_peak);
  }

  mjModel* m() { return m_; }
  mjData* d() { return d_; }
  long tick() const { return tick_; }
  int base_body() const { return robot_->base_body(); }

 private:
  static constexpr long kStandTicks = 500;  // 0.5 s
  static constexpr long kLogEvery = 33;     // one row per MPC solve
  static constexpr double kSettle = 0.5;    // [s] stand-up: hold the standing pose, then MPC
  static constexpr double kStandUpKp = 100.0, kStandUpKd = 3.0;  // [N m/rad], [N m s/rad]
  long offset_ = 0;                         // ticks of stand-up before the controller starts
  double mass_ = 0.0;
  Vec12 q_crouch_ = Vec12::Zero(), q_stand_ = Vec12::Zero();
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
  std::unique_ptr<Terrain> terrain_;
  std::unique_ptr<ActuatorModel> actuators_;
  std::unique_ptr<ContactEstimator> estimator_;
  Vec12 tau_applied_ = Vec12::Zero();
  int ctrl_every_ = 1;           // physics ticks per controller call (--control-hz)
  JointCommand held_;               // last controller frames (zero-order hold)
  std::deque<JointCommand> pending_;  // frames on their way to the motors (--delay-ms)
  struct {
    long n = 0;
    double vx = 0, vx_sq = 0, roll_sq = 0, pitch_sq = 0, z = 0, z_sq = 0, tau_peak = 0;
  } trk_;
  long confusion_[4] = {0, 0, 0, 0};  // [2 * truth + estimate] ticks per foot
  double max_x_ = -1e9, max_z_ = -1e9;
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
  RobotState last_;
  long tick_ = 0;
};

int RunHeadless(Simulation& sim, double duration) {
  const auto start = std::chrono::steady_clock::now();
  while (sim.d()->time < duration) {
    if (!sim.Step()) {
      sim.Print();
      std::printf("FALLEN at t=%.3f s\n", sim.d()->time);
      sim.PrintCourseSummary();
      sim.PrintContactSummary();
      sim.PrintForceSummary();
      sim.PrintActuatorSummary();
      sim.PrintTrackingSummary();
      return 1;
    }
    if (sim.tick() % 500 == 0) sim.Print();
  }
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("Finished %.1f s of simulation in %.2f s wall (%.1fx real time)\n", duration, wall,
              duration / wall);
  sim.PrintCourseSummary();
  sim.PrintContactSummary();
  sim.PrintForceSummary();
  sim.PrintActuatorSummary();
  sim.PrintTrackingSummary();
  return 0;
}

#ifdef ROBOST_MPC_WITH_VIEWER
// Mouse / keyboard camera control for the viewer.
struct ViewState {
  const mjModel* m = nullptr;
  mjvCamera* cam = nullptr;
  mjvScene* scn = nullptr;
  const mjData* d = nullptr;
  int base_body = 0;
  bool left = false, middle = false, right = false;
  double last_x = 0.0, last_y = 0.0;
  bool paused = false;
  bool help = true;
};

// Switch to the free camera, starting where the tracking camera is looking.
void FreeCamera(ViewState* v) {
  if (v->cam->type == mjCAMERA_FREE) return;
  for (int i = 0; i < 3; ++i) v->cam->lookat[i] = v->d->xpos[3 * v->base_body + i];
  v->cam->type = mjCAMERA_FREE;
}

void SetView(ViewState* v, double azimuth, double elevation, double distance) {
  v->cam->azimuth = azimuth;
  v->cam->elevation = elevation;
  v->cam->distance = distance;
}

void OnKey(GLFWwindow* w, int key, int, int action, int) {
  if (action != GLFW_PRESS) return;
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  switch (key) {
    case GLFW_KEY_SPACE: v->paused = !v->paused; break;
    case GLFW_KEY_H: v->help = !v->help; break;
    case GLFW_KEY_T:  // follow the robot <-> free camera
      if (v->cam->type == mjCAMERA_FREE) {
        v->cam->type = mjCAMERA_TRACKING;
        v->cam->trackbodyid = v->base_body;
      } else {
        FreeCamera(v);
      }
      break;
    case GLFW_KEY_1: SetView(v, 135, -20, 2.0); break;   // oblique (default)
    case GLFW_KEY_2: SetView(v, 90, -5, 2.5); break;     // side
    case GLFW_KEY_3: SetView(v, 0, -5, 2.5); break;      // seen from behind
    case GLFW_KEY_4: SetView(v, 180, -5, 2.5); break;    // seen from the front
    case GLFW_KEY_5: SetView(v, 90, -89, 3.5); break;    // top
    case GLFW_KEY_EQUAL: v->cam->distance *= 0.85; break;
    case GLFW_KEY_MINUS: v->cam->distance *= 1.15; break;
    default: break;
  }
}

void OnMouseButton(GLFWwindow* w, int button, int action, int) {
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  const bool down = action == GLFW_PRESS;
  if (button == GLFW_MOUSE_BUTTON_LEFT) v->left = down;
  if (button == GLFW_MOUSE_BUTTON_MIDDLE) v->middle = down;
  if (button == GLFW_MOUSE_BUTTON_RIGHT) v->right = down;
  glfwGetCursorPos(w, &v->last_x, &v->last_y);
}

void OnMouseMove(GLFWwindow* w, double x, double y) {
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  if (!v->left && !v->middle && !v->right) return;
  const double dx = x - v->last_x, dy = y - v->last_y;
  v->last_x = x;
  v->last_y = y;
  int width, height;
  glfwGetWindowSize(w, &width, &height);
  const bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                     glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
  mjtMouse action;
  if (v->right) {  // pan
    FreeCamera(v);
    action = shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
  } else if (v->left) {  // orbit
    action = shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
  } else {  // zoom
    action = mjMOUSE_ZOOM;
  }
  mjv_moveCamera(v->m, action, dx / height, dy / height, v->cam);
}

void OnScroll(GLFWwindow* w, double, double yoffset) {
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  mjv_moveCamera(v->m, mjMOUSE_ZOOM, 0.0, -0.05 * yoffset, v->cam);
}

int RunViewer(Simulation& sim, const Options& opt) {
  if (!glfwInit()) throw std::runtime_error("glfwInit failed (no DISPLAY?)");
  GLFWwindow* window = glfwCreateWindow(1280, 900, "RS06 Convex MPC", nullptr, nullptr);
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  mjvCamera cam;
  mjvOption vopt;
  mjvScene scn;
  mjrContext con;
  mjv_defaultCamera(&cam);
  mjv_defaultOption(&vopt);
  mjv_defaultScene(&scn);
  mjr_defaultContext(&con);

  mjv_makeScene(sim.m(), &scn, 10000);
  mjr_makeContext(sim.m(), &con, mjFONTSCALE_150);
  cam.type = mjCAMERA_TRACKING;
  cam.trackbodyid = sim.base_body();
  cam.distance = 2.0;
  cam.azimuth = 135;
  cam.elevation = -20;

  ViewState view;
  view.m = sim.m();
  view.d = sim.d();
  view.cam = &cam;
  view.scn = &scn;
  view.base_body = sim.base_body();
  glfwSetWindowUserPointer(window, &view);
  glfwSetKeyCallback(window, OnKey);
  glfwSetMouseButtonCallback(window, OnMouseButton);
  glfwSetCursorPosCallback(window, OnMouseMove);
  glfwSetScrollCallback(window, OnScroll);

  bool fallen = false;
  auto wall_start = std::chrono::steady_clock::now();
  while (!glfwWindowShouldClose(window) && glfwGetKey(window, GLFW_KEY_ESCAPE) != GLFW_PRESS) {
    const double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count() * opt.speed;
    int steps_this_frame = 0;
    while (!view.paused && !fallen && sim.d()->time < wall && steps_this_frame < 30) {
      if (!sim.Step()) {
        fallen = true;
        sim.Print();
        std::printf("FALLEN at t=%.3f s\n", sim.d()->time);
      }
      if (sim.tick() % 500 == 0) sim.Print();
      ++steps_this_frame;
    }
    if (wall - sim.d()->time > 0.05) {
      wall_start = std::chrono::steady_clock::now() -
                   std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                       std::chrono::duration<double>(sim.d()->time / opt.speed));
    }
    if (opt.duration > 0 && sim.d()->time > opt.duration) break;

    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    mjv_updateScene(sim.m(), sim.d(), &vopt, nullptr, &cam, mjCAT_ALL, &scn);
    mjr_render(viewport, &scn, &con);
    char info[128];
    std::snprintf(info, sizeof(info), "%.2f s%s%s", sim.d()->time, fallen ? "  FALLEN" : "",
                  view.paused ? "  PAUSED" : "");
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, "time", info, &con);
    if (view.help)
      mjr_overlay(mjFONT_NORMAL, mjGRID_BOTTOMLEFT, viewport,
                  "mouse left: orbit (shift: roll)\nmouse right: pan (shift: other plane)\n"
                  "wheel / middle: zoom (also +/-)\nT: follow <-> free camera\n"
                  "1 oblique  2 side  3 rear  4 front  5 top\nSpace: pause   H: hide help   Esc: quit",
                  "", &con);
    glfwSwapBuffers(window);
    glfwPollEvents();
  }
  mjr_freeContext(&con);
  mjv_freeScene(&scn);
  glfwDestroyWindow(window);
  glfwTerminate();
  return fallen ? 1 : 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = ParseArgs(argc, argv);
    mjModel* m = LoadModel(opt.model);
    Simulation sim(m, opt);
    int rc = 0;
    std::printf("RS06 Convex MPC | gait=%s cmd=(%.2f, %.2f, %.2f) | physics 1000 Hz, MPC 30 Hz | "
                "f_max %.0f N\n",
                opt.gait.c_str(), opt.cmd.vx, opt.cmd.vy, opt.cmd.yaw_rate, sim.f_max());
#ifdef ROBOST_MPC_WITH_VIEWER
    rc = opt.headless ? RunHeadless(sim, opt.duration) : RunViewer(sim, opt);
#else
    rc = RunHeadless(sim, opt.duration > 0 ? opt.duration : 10.0);
#endif
    mj_deleteModel(m);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
