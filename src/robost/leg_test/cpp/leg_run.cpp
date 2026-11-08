// Single-leg swing test on the RobStride motors, real-time loop in C++.
//
// The Python side (python -m robost.leg_test.export_cpp) builds the MuJoCo model and the
// swing path and writes PLAN_DIR/{plan.txt, model.mjb}; this program runs the same
// controller as run_real (swing.py SwingController, control.py JointPd, transmission.py)
// at rate_hz without Python in the loop.
//
//   leg_run PLAN_DIR --fake                       # MuJoCo leg (the run_sim plant), no motors
//   leg_run PLAN_DIR --passive 30                 # zero torque, print joint angles
//   leg_run PLAN_DIR --calibrate                  # leg held at calib_q: print offset_rad
//   sudo leg_run PLAN_DIR --fifo 80 --cpu 5       # the test
//
// Each tick (async, as real.async_exchange): wake, take the replies that arrived since
// the last tick (a motor without one keeps its last state), run the controller, send.
// The loop never waits for the bus; the state is ~1-2 periods old (sim.action_delay_s).
// The log has run_real's columns, so compare.py works on it.
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <mujoco/mujoco.h>

#include "robstride.hpp"

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using MatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;  // no heap
using VecX = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1>;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr const char* kParts[3] = {"hip", "thigh", "calf"};

std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop = true; }

[[noreturn]] void Fail(const std::string& what) { throw std::runtime_error(what); }

double PyMod(double x, double y) { return x - y * std::floor(x / y); }  // Python's %

// np.interp: linear, clamped at the ends; xp ascending.
double Interp(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
  if (x <= xp.front()) return fp.front();
  if (x >= xp.back()) return fp.back();
  const size_t i = size_t(std::upper_bound(xp.begin(), xp.end(), x) - xp.begin());
  const double w = (x - xp[i - 1]) / (xp[i] - xp[i - 1]);
  return fp[i - 1] + w * (fp[i] - fp[i - 1]);
}

// ---------------------------------------------------------------------------------- plan

class Plan {
 public:
  explicit Plan(const std::string& path) {
    std::ifstream in(path);
    if (!in) Fail("cannot read " + path + " (run python -m robost.leg_test.export_cpp)");
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream s(line);
      std::string key, v;
      if (!(s >> key)) continue;
      auto& values = entries_[key];
      while (s >> v) values.push_back(v);
    }
  }
  const std::vector<std::string>& Raw(const std::string& key) const {
    const auto it = entries_.find(key);
    if (it == entries_.end()) Fail("plan.txt has no " + key + " (re-export)");
    return it->second;
  }
  std::vector<double> V(const std::string& key, size_t n = 0) const {
    std::vector<double> out;
    for (const auto& s : Raw(key)) out.push_back(std::stod(s));
    if (n && out.size() != n) Fail("plan.txt " + key + ": want " + std::to_string(n) + " values");
    return out;
  }
  double D(const std::string& key) const { return V(key, 1)[0]; }
  Vec3 V3(const std::string& key) const {
    const auto v = V(key, 3);
    return Vec3(v[0], v[1], v[2]);
  }
  std::string S(const std::string& key) const {
    const auto& r = Raw(key);
    if (r.size() != 1) Fail("plan.txt " + key + ": want one value");
    return r[0];
  }

 private:
  std::map<std::string, std::vector<std::string>> entries_;
};

// ------------------------------------------------------------------------ knee, transmission

struct Knee {
  std::vector<double> q, motor, ratio;            // ascending q
  std::vector<double> motor_sorted, q_by_motor;  // for the inverse
  explicit Knee(const Plan& p)
      : q(p.V("knee_q")), motor(p.V("knee_motor_rel")), ratio(p.V("knee_ratio")) {
    std::vector<size_t> order(motor.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return motor[a] < motor[b]; });
    for (size_t i : order) {
      motor_sorted.push_back(motor[i]);
      q_by_motor.push_back(q[i]);
    }
  }
  double MotorRel(double x) const { return Interp(x, q, motor); }
  double Ratio(double x) const { return Interp(x, q, ratio); }
  double FromMotorRel(double m) const { return Interp(m, motor_sorted, q_by_motor); }
};

struct MotorFrame {  // per motor: MIT position, velocity, kp, kd, torque
  Vec3 pos, vel, kp, kd, torque;
};

struct Command {  // joint units; the motor computes tau_ff + kp (q_des - q) + kd (qd_des - qd)
  Vec3 q_des = Vec3::Zero(), qd_des = Vec3::Zero(), tau_ff = Vec3::Zero();
  Vec3 kp = Vec3::Zero(), kd = Vec3::Zero();

  Vec3 Torque(const Vec3& q, const Vec3& qd) const {
    return tau_ff + kp.cwiseProduct(q_des - q) + kd.cwiseProduct(qd_des - qd);
  }
  Command Clipped(const Vec3& q, const Vec3& qd, const Vec3& limit) const {
    const Vec3 total = Torque(q, qd);
    Command c = *this;
    c.tau_ff += total.cwiseMax(-limit).cwiseMin(limit) - total;
    return c;
  }
  static Command TorqueOnly(const Vec3& q_des, const Vec3& qd_des, const Vec3& tau) {
    Command c;
    c.q_des = q_des;
    c.qd_des = qd_des;
    c.tau_ff = tau;
    return c;
  }
  static Command Blend(const Command& a, const Command& b, double w) {
    Command c;
    c.q_des = (1 - w) * a.q_des + w * b.q_des;
    c.qd_des = (1 - w) * a.qd_des + w * b.qd_des;
    c.tau_ff = (1 - w) * a.tau_ff + w * b.tau_ff;
    c.kp = (1 - w) * a.kp + w * b.kp;
    c.kd = (1 - w) * a.kd + w * b.kd;
    return c;
  }
};

class Transmission {  // transmission.py
 public:
  Transmission(const Plan& p, const Knee& knee)
      : knee_(knee), dir_(p.V3("direction")), offset_(p.V3("offset_rad")),
        center_rel_(p.V3("center_rel")) {}

  Vec3 Ratio(const Vec3& q) const { return Vec3(1.0, 1.0, knee_.Ratio(q[2])); }
  Vec3 MotorRel(const Vec3& q) const { return Vec3(q[0], q[1], knee_.MotorRel(q[2])); }
  Vec3 RawToRel(const Vec3& raw) const {
    Vec3 rel = dir_.cwiseProduct(raw - offset_);
    for (int i = 0; i < 3; ++i)
      rel[i] = center_rel_[i] + PyMod(rel[i] - center_rel_[i] + M_PI, 2 * M_PI) - M_PI;
    return rel;
  }
  void ToJoint(const Vec3& raw_pos, const Vec3& raw_vel, const Vec3& raw_tau, Vec3* q, Vec3* qd,
               Vec3* tau) const {
    const Vec3 rel = RawToRel(raw_pos);
    *q = Vec3(rel[0], rel[1], knee_.FromMotorRel(rel[2]));
    const Vec3 r = Ratio(*q);
    *qd = dir_.cwiseProduct(raw_vel).cwiseQuotient(r);
    *tau = dir_.cwiseProduct(raw_tau).cwiseProduct(r);
  }
  Vec3 ToMotorTorque(const Vec3& q, const Vec3& tau) const {
    return dir_.cwiseProduct(tau).cwiseQuotient(Ratio(q));
  }
  Vec3 ToMotorPosition(const Vec3& q) const { return offset_ + dir_.cwiseProduct(MotorRel(q)); }
  MotorFrame ToMotorFrame(const Command& c, const Vec3& q, const Vec3& raw_now) const {
    const Vec3 r = Ratio(q), r2 = r.cwiseProduct(r);
    MotorFrame f;
    f.pos = raw_now + dir_.cwiseProduct(MotorRel(c.q_des) - RawToRel(raw_now));
    f.vel = dir_.cwiseProduct(r).cwiseProduct(c.qd_des);
    f.kp = c.kp.cwiseQuotient(r2);
    f.kd = c.kd.cwiseQuotient(r2);
    f.torque = ToMotorTorque(q, c.tau_ff);
    return f;
  }
  static MotorFrame TorqueFrame(const Vec3& raw_tau, const Vec3& raw_pos) {
    MotorFrame f;
    f.pos = raw_pos;
    f.vel = f.kp = f.kd = Vec3::Zero();
    f.torque = raw_tau;
    return f;
  }
  Vec3 OffsetsFor(const Vec3& raw_pos, const Vec3& q_ref) const {
    return raw_pos - dir_.cwiseProduct(MotorRel(q_ref));
  }

 private:
  const Knee& knee_;
  Vec3 dir_, offset_, center_rel_;
};

// ------------------------------------------------------------------------ MuJoCo calculator

// The leg's foot kinematics and dynamics, body frame (swing.py LegKinematics), and the
// gravity torque (leg_model.py GravityModel). The knee's rotor inertia follows r(q)^2.
class LegCalc {
 public:
  LegCalc(const mjModel* src, const Plan& p, const Knee& knee) : knee_(knee) {
    m_ = mj_copyModel(nullptr, src);
    d_ = mj_makeData(m_);
    for (auto v : p.V("qadr12", 12)) qadr12_.push_back(int(v));
    for (auto v : p.V("vadr12", 12)) vadr12_.push_back(int(v));
    const auto leg = p.V("leg_index", 3);
    for (int i = 0; i < 3; ++i) leg_[i] = int(leg[i]);
    const auto stand = p.V("stand12", 12);
    for (int i = 0; i < 12; ++i) d_->qpos[qadr12_[i]] = stand[i];
    site_ = int(p.D("foot_site"));
    const auto R = p.V("base_R", 9);
    for (int i = 0; i < 9; ++i) R_(i / 3, i % 3) = R[i];
    base_pos_ = p.V3("base_pos");
    arm_ = p.V3("armature");
    knee_rotor_ = p.D("knee_rotor_inertia");
    jacp_.resize(3 * m_->nv);
    jdot_.resize(3 * m_->nv);
    M_.resize(m_->nv * m_->nv);
  }
  ~LegCalc() {
    mj_deleteData(d_);
    mj_deleteModel(m_);
  }
  LegCalc(const LegCalc&) = delete;
  LegCalc& operator=(const LegCalc&) = delete;

  struct Out {
    Vec3 foot, jdot_qd, bias;
    Mat3 J, M;
  };

  Out Update(const Vec3& q, const Vec3& qd) {
    SetState(q, qd);
    for (int i = 0; i < 12; ++i) {  // hardware.update_reflected_inertia
      const int part = i % 3;
      const double qi = d_->qpos[qadr12_[i]];
      const double r = part == 2 ? knee_.Ratio(qi) : 0.0;
      m_->dof_armature[vadr12_[i]] = part == 2 ? knee_rotor_ * r * r : arm_[part];
    }
    // The parts of mj_forward these need (no collision, actuation, constraints).
    mj_kinematics(m_, d_);
    mj_comPos(m_, d_);
    mj_makeM(m_, d_);
    mj_comVel(m_, d_);
    mj_rne(m_, d_, 0, d_->qfrc_bias);
    Out o;
    const Eigen::Map<const Vec3> site(d_->site_xpos + 3 * site_);
    o.foot = R_.transpose() * (site - base_pos_);
    mj_jacSite(m_, d_, jacp_.data(), nullptr, site_);
    mj_jacDot(m_, d_, jdot_.data(), nullptr, d_->site_xpos + 3 * site_, m_->site_bodyid[site_]);
    mj_fullM(m_, d_, M_.data());
    const int nv = m_->nv;
    Mat3 J, Jdot;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        const int dof = vadr12_[leg_[c]];
        J(r, c) = jacp_[r * nv + dof];
        Jdot(r, c) = jdot_[r * nv + dof];
        o.M(r, c) = M_[vadr12_[leg_[r]] * nv + dof];
      }
    o.J = R_.transpose() * J;
    o.jdot_qd = R_.transpose() * (Jdot * qd);
    for (int i = 0; i < 3; ++i) o.bias[i] = d_->qfrc_bias[vadr12_[leg_[i]]];
    return o;
  }

  Vec3 Gravity(const Vec3& q) {  // armature does not enter the gravity torque
    SetState(q, Vec3::Zero());
    mj_kinematics(m_, d_);
    mj_comPos(m_, d_);
    mj_comVel(m_, d_);
    mj_rne(m_, d_, 0, d_->qfrc_bias);
    Vec3 g;
    for (int i = 0; i < 3; ++i) g[i] = d_->qfrc_bias[vadr12_[leg_[i]]];
    return g;
  }

 private:
  void SetState(const Vec3& q, const Vec3& qd) {
    for (int i = 0; i < 3; ++i) d_->qpos[qadr12_[leg_[i]]] = q[i];
    mju_zero(d_->qvel, m_->nv);
    for (int i = 0; i < 3; ++i) d_->qvel[vadr12_[leg_[i]]] = qd[i];
  }

  const Knee& knee_;
  mjModel* m_;
  mjData* d_;
  std::vector<int> qadr12_, vadr12_;
  std::array<int, 3> leg_{};
  int site_ = -1;
  Mat3 R_;
  Vec3 base_pos_, arm_;
  double knee_rotor_ = 0.0;
  std::vector<mjtNum> jacp_, jdot_, M_;
};

// ------------------------------------------------------------------------------ controller

std::array<double, 3> Smooth(double s) {  // swing.py smooth
  const double u = 1.0 - s;
  return {s * s * s * (10 - 15 * s + 6 * s * s), 30 * s * s * u * u, 60 * s * u * (1 - 2 * s)};
}

struct FootRef {
  Vec3 pos, vel, acc;
};

class SwingPath {  // swing.py SwingPath (the joint table comes from the export)
 public:
  explicit SwingPath(const Plan& p)
      : p0_(p.V3("p0")), pf_(p.V3("pf")), z_apex_(p.D("z_apex")), t_swing_(p.D("t_swing")),
        t_return_(p.D("t_return")), times_(p.V("path_times")) {
    period_ = t_swing_ + t_return_;
    const auto q = p.V("path_q", 3 * times_.size()), qd = p.V("path_qd", 3 * times_.size());
    for (int j = 0; j < 3; ++j)
      for (size_t i = 0; i < times_.size(); ++i) {
        q_[j].push_back(q[3 * i + j]);
        qd_[j].push_back(qd[3 * i + j]);
      }
  }
  const Vec3& p0() const { return p0_; }

  FootRef Foot(double t) const {
    t = PyMod(t, period_);
    if (t < t_swing_) return LevelSwing(t / t_swing_);
    const auto b = Smooth((t - t_swing_) / t_return_);  // back along the ground
    const Vec3 d = p0_ - pf_;
    return {pf_ + d * b[0], d * b[1] / t_return_, d * b[2] / (t_return_ * t_return_)};
  }
  void Joints(double t, Vec3* q, Vec3* qd) const {
    t = PyMod(t, period_);
    for (int j = 0; j < 3; ++j) {
      (*q)[j] = Interp(t, times_, q_[j]);
      (*qd)[j] = Interp(t, times_, qd_[j]);
    }
  }

 private:
  FootRef LevelSwing(double p) const {  // swing.py level_swing
    const double T = t_swing_;
    auto b = Smooth(p);
    FootRef r{p0_ + (pf_ - p0_) * b[0], (pf_ - p0_) * b[1] / T, (pf_ - p0_) * b[2] / (T * T)};
    const bool rising = p < 0.5;
    const double z_from = rising ? p0_[2] : z_apex_, z_to = rising ? z_apex_ : pf_[2];
    b = Smooth(rising ? 2 * p : 2 * p - 1);
    r.pos[2] = z_from + (z_to - z_from) * b[0];
    r.vel[2] = (z_to - z_from) * b[1] * 2 / T;
    r.acc[2] = (z_to - z_from) * b[2] * 4 / (T * T);
    return r;
  }

  Vec3 p0_, pf_;
  double z_apex_, t_swing_, t_return_, period_;
  std::vector<double> times_;
  std::array<std::vector<double>, 3> q_, qd_;
};

class SwingController {  // swing.py SwingController + control.py JointPd
 public:
  SwingController(const Plan& p, LegCalc& calc, const Knee& knee)
      : calc_(calc), knee_(knee), path_(p) {
    const auto active = p.V("active", 3);
    for (int i = 0; i < 3; ++i) {
      active_[i] = active[i] != 0.0;
      if (active_[i]) a_.push_back(i);
    }
    for (auto r : p.V("rows")) rows_.push_back(int(r));
    const auto omega2 = p.V("omega2", rows_.size()), kd = p.V("swing_kd", rows_.size());
    omega2_ = Eigen::Map<const VecX>(omega2.data(), Eigen::Index(omega2.size()));
    swing_kd_ = Eigen::Map<const VecX>(kd.data(), Eigen::Index(kd.size()));
    const Vec3 mask(active_[0], active_[1], active_[2]);
    limit_ = p.V3("torque_limit").cwiseProduct(mask);
    kp_ = p.V3("kp").cwiseProduct(mask);
    kd_ = p.V3("kd").cwiseProduct(mask);
    kp_max_ = p.V3("motor_kp_max");
    kd_max_ = p.V3("motor_kd_max");
    fixed_q_ = p.V3("fixed_q");
    ramp_ = p.D("ramp_s");
    blend_ = p.D("blend_s");
    lead_ = p.D("lead_s");
    feedforward_ = p.D("feedforward") != 0.0;
    motor_pd_ = p.D("motor_pd") != 0.0;
    gravity_comp_ = p.D("gravity_comp") != 0.0;
  }

  void Start(const Vec3& q0) {
    q0_ = WithFixed(q0);
    Vec3 qd;
    path_.Joints(0.0, &q_lift_, &qd);
  }

  Command operator()(double t, const Vec3& q, const Vec3& qd) {
    if (t < ramp_) {
      const double x = std::max(t, 0.0) / ramp_;
      const double s = 3 * x * x - 2 * x * x * x, ds = (6 * x - 6 * x * x) / ramp_;
      return JointPd(q, qd, q0_ + s * (q_lift_ - q0_), ds * (q_lift_ - q0_));
    }
    const double tp = t - ramp_ - blend_;
    if (tp < 0.0) {  // hand-over at the liftoff point
      const double w = Smooth((t - ramp_) / blend_)[0];
      const Command joint = JointPd(q, qd, q_lift_, Vec3::Zero());
      const Command swing = Swing(q, qd, {path_.p0(), Vec3::Zero(), Vec3::Zero()}, q_lift_,
                                  Vec3::Zero(), q_lift_, Vec3::Zero());
      return Command::Blend(joint, swing, w).Clipped(q, qd, limit_);
    }
    Vec3 q_des, qd_des, q_tgt, qd_tgt;
    path_.Joints(tp, &q_des, &qd_des);
    path_.Joints(tp + lead_, &q_tgt, &qd_tgt);
    return Swing(q, qd, path_.Foot(tp), q_des, qd_des, q_tgt, qd_tgt);
  }

 private:
  Vec3 WithFixed(Vec3 q) const {
    for (int i = 0; i < 3; ++i)
      if (!active_[i]) q[i] = fixed_q_[i];
    return q;
  }

  Command JointPd(const Vec3& q, const Vec3& qd, const Vec3& q_des, const Vec3& qd_des) {
    Command c;
    c.q_des = q_des;
    c.qd_des = qd_des;
    c.tau_ff = gravity_comp_ ? calc_.Gravity(q) : Vec3::Zero();
    c.kp = kp_;
    c.kd = kd_;
    if (!motor_pd_) c = Command::TorqueOnly(q_des, qd_des, c.Torque(q, qd));
    return c.Clipped(q, qd, limit_);
  }

  // locomotion_controller.cpp swing law in the controlled rows; with motor_pd the motor
  // gets the diagonal of J^T Kp J / J^T Kd J (within its MIT range) aimed at q_tgt.
  Command Swing(const Vec3& q, const Vec3& qd, const FootRef& ref, const Vec3& q_des,
                const Vec3& qd_des, const Vec3& q_tgt, const Vec3& qd_tgt) {
    const LegCalc::Out o = calc_.Update(q, qd);
    const int n = int(a_.size()), m = int(rows_.size());
    MatX Jp(m, n), Ma(n, n);
    VecX qd_a(n), dp(m), dv(m), da(m);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) Jp(r, c) = o.J(rows_[r], a_[c]);
      dp[r] = ref.pos[rows_[r]] - o.foot[rows_[r]];
      dv[r] = ref.vel[rows_[r]];
      da[r] = ref.acc[rows_[r]] - o.jdot_qd[rows_[r]];
    }
    for (int r = 0; r < n; ++r) {
      qd_a[r] = qd[a_[r]];
      for (int c = 0; c < n; ++c) Ma(r, c) = o.M(a_[r], a_[c]);
    }
    const MatX lam = (Jp * Ma.ldlt().solve(Jp.transpose())).inverse();
    const VecX kp = omega2_.cwiseProduct(lam.diagonal());
    VecX force = kp.cwiseProduct(dp) + swing_kd_.cwiseProduct(dv - Jp * qd_a);
    if (feedforward_) force += lam * da;
    const VecX tau_a = Jp.transpose() * force;
    Vec3 tau = Vec3::Zero();
    for (int c = 0; c < n; ++c) tau[a_[c]] = tau_a[c] + o.bias[a_[c]];
    if (!motor_pd_) return Command::TorqueOnly(q_des, qd_des, tau).Clipped(q, qd, limit_);
    const MatX kpj = Jp.transpose() * kp.asDiagonal() * Jp;
    const MatX kdj = Jp.transpose() * swing_kd_.asDiagonal() * Jp;
    Vec3 kp_joint = Vec3::Zero(), kd_joint = Vec3::Zero();
    for (int c = 0; c < n; ++c) {
      kp_joint[a_[c]] = kpj(c, c);
      kd_joint[a_[c]] = kdj(c, c);
    }
    const double r = knee_.Ratio(q[2]);
    const Vec3 r2(1.0, 1.0, r * r);
    kp_joint = kp_joint.cwiseMin(kp_max_.cwiseProduct(r2));
    kd_joint = kd_joint.cwiseMin(kd_max_.cwiseProduct(r2));
    const Vec3 motor_part =
        kp_joint.cwiseProduct(q_des - q) + kd_joint.cwiseProduct(qd_des - qd);
    Command c;
    c.q_des = q_tgt;
    c.qd_des = qd_tgt;
    c.tau_ff = tau - motor_part;
    c.kp = kp_joint;
    c.kd = kd_joint;
    return c.Clipped(q, qd, limit_);
  }

  LegCalc& calc_;
  const Knee& knee_;
  SwingPath path_;
  std::array<bool, 3> active_{};
  std::vector<int> a_, rows_;
  VecX omega2_, swing_kd_;
  Vec3 limit_, kp_, kd_, kp_max_, kd_max_, fixed_q_, q0_, q_lift_;
  double ramp_, blend_, lead_;
  bool feedforward_, motor_pd_, gravity_comp_;
};

class SaturationGuard {  // control.py SaturationGuard
 public:
  SaturationGuard(const Vec3& limit, double rate_hz)
      : limit_(limit), n_(std::max(int(0.1 * rate_hz), 2)), history_(size_t(n_)) {}
  bool operator()(const Vec3& tau) {
    std::array<bool, 3>& h = history_[size_t(i_ % n_)];
    for (int j = 0; j < 3; ++j) h[j] = std::abs(tau[j]) >= limit_[j] - 1e-9 && limit_[j] > 0;
    ++i_;
    if (i_ < n_) return false;
    for (int j = 0; j < 3; ++j) {
      int count = 0;
      for (const auto& x : history_) count += x[j];
      if (count >= n_ / 2) return true;
    }
    return false;
  }

 private:
  Vec3 limit_;
  int n_;
  long i_ = 0;
  std::vector<std::array<bool, 3>> history_;
};

class VelocityFilter {
 public:
  explicit VelocityFilter(double alpha) : alpha_(alpha) {}
  Vec3 operator()(const Vec3& qd) {
    value_ = first_ ? qd : Vec3(value_ + alpha_ * (qd - value_));
    first_ = false;
    return value_;
  }

 private:
  double alpha_;
  bool first_ = true;
  Vec3 value_ = Vec3::Zero();
};

// ----------------------------------------------------------------------------- the plants

struct Reply {  // per motor, raw (motor side): position, velocity, torque, temperature
  Vec3 pos = Vec3::Zero(), vel = Vec3::Zero(), tau = Vec3::Zero();
  Vec3 temp = Vec3::Constant(std::nan(""));
};

// The tested leg in MuJoCo, stepped once per control tick (leg_model.py LegSim).
class FakeLeg {
 public:
  FakeLeg(const mjModel* src, const Plan& p, const Knee& knee, const Vec3& q0) : knee_(knee) {
    m_ = mj_copyModel(nullptr, src);
    d_ = mj_makeData(m_);
    for (auto v : p.V("qadr12", 12)) qadr12_.push_back(int(v));
    for (auto v : p.V("vadr12", 12)) vadr12_.push_back(int(v));
    for (auto v : p.V("act12", 12)) act12_.push_back(int(v));
    const auto leg = p.V("leg_index", 3), active = p.V("active", 3);
    for (int i = 0; i < 3; ++i) {
      leg_[i] = int(leg[i]);
      active_[i] = active[i] != 0.0;
    }
    hold_ = p.V("stand12", 12);
    const Vec3 fixed = p.V3("fixed_q");
    for (int i = 0; i < 3; ++i) hold_[size_t(leg_[i])] = active_[i] ? q0[i] : fixed[i];
    for (int i = 0; i < 12; ++i) d_->qpos[qadr12_[i]] = hold_[size_t(i)];
    mj_forward(m_, d_);
    period_ = 1.0 / p.D("rate_hz");
    const int delay = int(std::lround(p.D("action_delay_s") * p.D("physics_hz")));
    pending_.assign(size_t(delay), Command{});
    hold_kp_ = p.D("hold_kp");
    hold_kd_ = p.D("hold_kd");
    effort_ = p.V3("effort_limit");
    vel_limit_ = p.V3("velocity_limit");
    arm_ = p.V3("armature");
    knee_rotor_ = p.D("knee_rotor_inertia");
  }
  ~FakeLeg() {
    mj_deleteData(d_);
    mj_deleteModel(m_);
  }
  FakeLeg(const FakeLeg&) = delete;
  FakeLeg& operator=(const FakeLeg&) = delete;

  void State(Vec3* q, Vec3* qd) const {
    for (int i = 0; i < 3; ++i) {
      (*q)[i] = d_->qpos[qadr12_[leg_[i]]];
      (*qd)[i] = d_->qvel[vadr12_[leg_[i]]];
    }
  }
  const Vec3& tau_applied() const { return tau_applied_; }

  void Step(const Command& cmd) {
    t_next_ += period_;
    const int steps = std::max(1, int(std::lround((t_next_ - d_->time) / m_->opt.timestep)));
    Vec3 sum = Vec3::Zero();
    for (int s = 0; s < steps; ++s) {
      pending_.push_back(cmd);
      const Command c = pending_.front();
      pending_.pop_front();
      Vec3 q, qd;
      State(&q, &qd);
      const Vec3 tau_leg = c.Torque(q, qd);
      std::array<double, 12> tau{};
      for (int i = 0; i < 12; ++i)
        tau[size_t(i)] = hold_kp_ * (hold_[size_t(i)] - d_->qpos[qadr12_[i]]) -
                         hold_kd_ * d_->qvel[vadr12_[i]];
      Vec3 leg = Vec3::Zero();
      for (int j = 0; j < 3; ++j) {
        if (!active_[j]) continue;
        const double env = Envelope(j, q, qd);
        leg[j] = std::clamp(tau_leg[j], -env, env);
        tau[size_t(leg_[j])] = leg[j];
      }
      for (int i = 0; i < 12; ++i) d_->ctrl[act12_[i]] = tau[size_t(i)];
      ReflectedInertia();
      mj_step(m_, d_);
      sum += leg;
    }
    tau_applied_ = sum / steps;
  }

 private:
  double Envelope(int j, const Vec3& q, const Vec3& qd) const {  // hardware.torque_envelope
    double vlim = vel_limit_[j], peak = effort_[j];
    if (j == 2) {
      const double r = std::abs(knee_.Ratio(q[2]));
      vlim = (480 * 2 * M_PI / 60) / r;
      peak = 36.0 * r;
    }
    const double speed = std::max(0.0, 1.0 - std::abs(qd[j]) / vlim);
    return std::min(effort_[j], peak * speed);
  }
  void ReflectedInertia() {  // hardware.update_reflected_inertia, bias into qfrc_applied
    const double eps = 1e-6;
    for (int i = 0; i < 12; ++i) {
      const int part = i % 3;
      const double q = d_->qpos[qadr12_[i]], v = d_->qvel[vadr12_[i]];
      double arm = arm_[part], deriv = 0.0;
      if (part == 2) {
        const double r = knee_.Ratio(q), rp = knee_.Ratio(q + eps), rm = knee_.Ratio(q - eps);
        arm = knee_rotor_ * r * r;
        deriv = (knee_rotor_ * rp * rp - knee_rotor_ * rm * rm) / (2 * eps);
      }
      m_->dof_armature[vadr12_[i]] = arm;
      d_->qfrc_applied[vadr12_[i]] = -0.5 * deriv * v * v;
    }
  }

  const Knee& knee_;
  mjModel* m_;
  mjData* d_;
  std::vector<int> qadr12_, vadr12_, act12_;
  std::array<int, 3> leg_{};
  std::array<bool, 3> active_{};
  std::vector<double> hold_;
  std::deque<Command> pending_;
  double period_, t_next_ = 0.0, hold_kp_, hold_kd_, knee_rotor_;
  Vec3 effort_, vel_limit_, arm_, tau_applied_ = Vec3::Zero();
};

// The active motors of the leg, each on its CAN bus (one bus for all, or e.g. the hip on
// its own: three RobStride motors fill a 1 Mbit/s bus behind a USB adapter at 1 kHz).
// Inactive joints read as fixed_q.
class Motors {
 public:
  Motors(const Plan& p, const std::array<std::string, 3>& channels, const Transmission& tr,
         double rate_hz) {
    const auto active = p.V("active", 3), id = p.V("motor_id", 3);
    const auto& model = p.Raw("motor_model");
    if (model.size() != 3) Fail("plan.txt motor_model: want 3");
    for (int i = 0; i < 3; ++i) {
      active_[i] = active[i] != 0.0;
      id_[i] = uint8_t(id[i]);
      model_[i] = model[size_t(i)];
      range_[i] = robstride::ModelRange(model_[i]);
      vel_limit_[i] = active_[i] ? range_[i].vel : kInf;
      if (!active_[i]) continue;
      size_t b = 0;
      while (b < channels_.size() && channels_[b] != channels[size_t(i)]) ++b;
      if (b == channels_.size()) {
        channels_.push_back(channels[size_t(i)]);
        buses_.push_back(std::make_unique<robstride::Bus>(channels[size_t(i)]));
        send_drops_.push_back(0);
        other_frames_.push_back(0);
      }
      bus_of_[i] = int(b);
    }
    const Vec3 raw_fixed = tr.ToMotorPosition(p.V3("fixed_q"));
    for (int i = 0; i < 3; ++i)
      if (!active_[i]) last_.pos[i] = raw_fixed[i];
    stale_limit_ = std::max(1, int(std::ceil(0.02 * rate_hz)));  // 20 ms of silence
    can_timeout_ = uint32_t(p.D("can_timeout_raw"));
  }
  ~Motors() { Close(); }

  std::string Describe() const {
    std::string out;
    for (int i = 0; i < 3; ++i)
      if (active_[i])
        out += std::string(out.empty() ? "" : ", ") + kParts[i] + " " + channels_[size_t(bus_of_[i])];
    return out;
  }

  void Enable() {
    Drain();
    for (int i = 0; i < 3; ++i) {
      if (!active_[i]) continue;
      robstride::Bus& bus = *buses_[size_t(bus_of_[i])];
      const uint8_t id = id_[i];
      const bool ok =
          robstride::Request(bus, robstride::EncodeWriteInt8(id, robstride::param::kRunMode, 0),
                             id) &&
          (can_timeout_ == 0 ||
           robstride::Request(
               bus, robstride::EncodeWriteUint32(id, robstride::param::kCanTimeout, can_timeout_),
               id)) &&
          robstride::Request(bus, robstride::EncodeEnable(id), id);
      if (!ok) Fail("no reply from " + std::string(kParts[i]) + " (id " + std::to_string(id) +
                    ") on " + channels_[size_t(bus_of_[i])] + " during setup");
      enabled_.push_back(i);
    }
  }

  // Sends one MIT frame per active motor. False if a kernel queue was full.
  bool Send(const MotorFrame& f) {
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
      if (!active_[i]) continue;
      robstride::MitCommand c{f.pos[i], f.vel[i], f.kp[i], f.kd[i], f.torque[i]};
      const size_t b = size_t(bus_of_[i]);
      if (!buses_[b]->Send(robstride::EncodeMit(id_[i], c, range_[i]))) {
        ++send_drops_[b];
        ok = false;
      }
    }
    return ok;
  }

  // Takes what arrived (timeout_us 0) or waits until every active motor answered.
  // Returns "" or the reason to abort (fault frame, silence).
  std::string Collect(long timeout_us) {
    std::array<bool, 3> fresh{};
    const int64_t deadline = robstride::RealtimeNs() + int64_t(timeout_us) * 1000;
    for (;;) {
      bool all = true;
      for (int i = 0; i < 3; ++i) all &= !active_[i] || fresh[i];
      if (all && timeout_us > 0) break;
      if (timeout_us > 0 && robstride::RealtimeNs() > deadline) break;
      bool got_any = false;
      for (size_t b = 0; b < buses_.size(); ++b) {
        can_frame f;
        // async: empty each queue; waiting: short polls round the buses
        while (buses_[b]->Receive(&f, timeout_us > 0 ? 100 : 0)) {
          got_any = true;
          const std::string why = Handle(b, f, &fresh);
          if (!why.empty()) return why;
          if (timeout_us > 0) break;
        }
      }
      if (timeout_us == 0 && !got_any) break;
    }
    ++polls_;
    std::string why;
    for (int i = 0; i < 3; ++i) {
      if (!active_[i]) continue;
      stale_[i] = fresh[i] ? 0 : stale_[i] + 1;
      if (!fresh[i]) ++stale_total_[i];
      if (stale_[i] > (timeout_us > 0 ? 0 : stale_limit_))
        why += std::string(why.empty() ? "no reply from " : ", ") + kParts[i];
    }
    return why;
  }

  const Reply& last() const { return last_; }
  const Vec3& vel_limit() const { return vel_limit_; }

  void PrintStats() const {
    for (size_t b = 0; b < buses_.size(); ++b)
      std::printf("%s: error frames %ld, send drops %ld, other frames %ld\n", channels_[b].c_str(),
                  buses_[b]->error_frames(), send_drops_[b], other_frames_[b]);
    std::printf("ticks without a new reply (state reused):");
    for (int i = 0; i < 3; ++i)
      if (active_[i])
        std::printf(" %s %.2f %%", kParts[i],
                    polls_ ? 100.0 * double(stale_total_[i]) / double(polls_) : 0.0);
    std::printf("\n");
  }

  void Close() {  // disable whatever was enabled
    for (int i : enabled_) {
      Drain();
      robstride::Bus& bus = *buses_[size_t(bus_of_[i])];
      if (!robstride::Request(bus, robstride::EncodeDisable(id_[i]), id_[i]))
        std::fprintf(stderr, "warning: disable %s not acknowledged\n", kParts[i]);
    }
    enabled_.clear();
  }

 private:
  std::string Handle(size_t b, const can_frame& f, std::array<bool, 3>* fresh) {
    uint8_t device = 0;
    const robstride::Reply kind = robstride::Peek(f, &device);
    int i = -1;
    for (int j = 0; j < 3; ++j)
      if (active_[j] && size_t(bus_of_[j]) == b && id_[j] == device) i = j;
    if (i < 0 || kind == robstride::Reply::kOther) {
      ++other_frames_[b];
      return "";
    }
    if (kind == robstride::Reply::kFault) return "fault frame from " + std::string(kParts[i]);
    robstride::Status s;
    robstride::Decode(f, &device, &s, &range_[i]);
    if (s.flags && !(flag_warned_ & (1 << i))) {
      std::fprintf(stderr, "WARNING: %s status flags 0x%02x\n", kParts[i], s.flags);
      flag_warned_ |= 1 << i;
    }
    last_.pos[i] = s.pos;
    last_.vel[i] = s.vel;
    last_.tau[i] = s.torque;
    last_.temp[i] = s.temp;
    (*fresh)[size_t(i)] = true;
    return "";
  }
  void Drain() {
    can_frame f;
    for (auto& bus : buses_)
      while (bus->Receive(&f, 0)) {
      }
  }

  std::vector<std::string> channels_;
  std::vector<std::unique_ptr<robstride::Bus>> buses_;
  std::array<int, 3> bus_of_{};
  std::array<bool, 3> active_{};
  std::array<uint8_t, 3> id_{};
  std::array<std::string, 3> model_;
  std::array<robstride::Range, 3> range_{};
  Vec3 vel_limit_;
  Reply last_;
  std::array<int, 3> stale_{}, stale_total_{};
  int stale_limit_ = 1, flag_warned_ = 0;
  long polls_ = 0;
  std::vector<long> send_drops_, other_frames_;
  uint32_t can_timeout_ = 0;
  std::vector<int> enabled_;
};

// ------------------------------------------------------------------------------------ log

class Log {  // control.py Log columns
 public:
  explicit Log(size_t reserve) { rows_.reserve(reserve); }
  void Write(double t, double dt, const Vec3& q_des, const Vec3& qd_des, const Vec3& q,
             const Vec3& qd, const Vec3& tau_cmd, const Vec3& tau_meas, const Vec3& temp) {
    Row r;
    r[0] = t;
    r[1] = dt;
    const Vec3* parts[7] = {&q_des, &qd_des, &q, &qd, &tau_cmd, &tau_meas, &temp};
    for (int k = 0; k < 7; ++k)
      for (int j = 0; j < 3; ++j) r[size_t(2 + 3 * k + j)] = (*parts[k])[j];
    rows_.push_back(r);
  }
  void Save(const std::string& path) const {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) Fail("cannot write " + path);
    std::fprintf(f, "t,loop_dt");
    for (const char* name : {"q_des", "qd_des", "q", "qd", "tau_cmd", "tau_meas", "temp"})
      for (const char* part : kParts) std::fprintf(f, ",%s_%s", name, part);
    std::fprintf(f, "\n");
    for (const Row& r : rows_) {
      for (size_t i = 0; i < r.size(); ++i) {
        if (std::isnan(r[i])) std::fprintf(f, "%snan", i ? "," : "");
        else std::fprintf(f, "%s%.6g", i ? "," : "", r[i]);
      }
      std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::printf("Saved %s\n", path.c_str());
  }

 private:
  using Row = std::array<double, 23>;
  std::vector<Row> rows_;
};

// --------------------------------------------------------------------------------- options

struct Options {
  std::string plan_dir, channel, output;
  bool fake = false, calibrate = false;
  double passive = -1.0, duration = -1.0;
  int fifo = 0, cpu = -1;
};

[[noreturn]] void Usage(const char* error) {
  if (error) std::fprintf(stderr, "error: %s\n\n", error);
  std::fprintf(stderr,
               "usage: leg_run PLAN_DIR [--fake | --passive [SECONDS=30] | --calibrate]\n"
               "               [--channel CAN (all joints)] [--duration S] [--output CSV]\n"
               "               [--fifo PRIO] [--cpu N]\n");
  std::exit(error ? 2 : 0);
}

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) Usage(("missing value for " + a).c_str());
      return argv[++i];
    };
    if (a == "--fake") o.fake = true;
    else if (a == "--calibrate") o.calibrate = true;
    else if (a == "--passive") {
      o.passive = 30.0;
      if (i + 1 < argc && argv[i + 1][0] != '-') o.passive = std::atof(argv[++i]);
    } else if (a == "--channel") o.channel = next();
    else if (a == "--duration") o.duration = std::atof(next().c_str());
    else if (a == "--output") o.output = next();
    else if (a == "--fifo") o.fifo = std::atoi(next().c_str());
    else if (a == "--cpu") o.cpu = std::atoi(next().c_str());
    else if (a == "-h" || a == "--help") Usage(nullptr);
    else if (!a.empty() && a[0] != '-' && o.plan_dir.empty()) o.plan_dir = a;
    else Usage(("unknown option " + a).c_str());
  }
  if (o.plan_dir.empty()) Usage("give PLAN_DIR");
  if (int(o.fake) + int(o.calibrate) + int(o.passive >= 0) > 1)
    Usage("--fake, --passive and --calibrate exclude each other");
  return o;
}

int64_t MonoNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

void SleepUntil(int64_t t_ns) {
  timespec ts{time_t(t_ns / 1000000000LL), long(t_ns % 1000000000LL)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR && !g_stop) {
  }
}

void SetupRealtime(const Options& o) {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) std::perror("warning: mlockall");
  if (o.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o.cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) std::perror("warning: sched_setaffinity");
  }
  if (o.fifo > 0) {
    sched_param sp{};
    sp.sched_priority = o.fifo;
    if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0)
      std::perror("warning: SCHED_FIFO (run with sudo or CAP_SYS_NICE)");
  }
}

double Percentile(std::vector<float> v, double p) {
  if (v.empty()) return 0.0;
  const size_t k = std::min(v.size() - 1, size_t(p / 100.0 * double(v.size())));
  std::nth_element(v.begin(), v.begin() + long(k), v.end());
  return v[k];
}

void Summary(const char* name, const std::vector<float>& v) {
  if (v.empty()) return;
  const double mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
  std::printf("  %-16s mean %7.1f  p50 %7.1f  p99 %7.1f  max %7.1f us\n", name, mean,
              Percentile(v, 50), Percentile(v, 99), *std::max_element(v.begin(), v.end()));
}

std::string Stamp() {
  char buf[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", std::localtime(&now));
  return buf;
}

std::string Fmt3(const Vec3& v, int digits = 3) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "[%.*f %.*f %.*f]", digits, v[0], digits, v[1], digits, v[2]);
  return buf;
}

// ---------------------------------------------------------------------------- safe range

struct Limits {
  Eigen::Matrix<double, 3, 2> lo_hi;
  double crank_lo = -kInf, crank_hi = kInf;
};

// control.py safe_range(cfg, q0) and run_real's knee crank window.
Limits SafeRange(const Plan& p, const Knee& knee, const Vec3& q0) {
  const auto soft = p.V("soft_range", 6), hard = p.V("hard_range", 6), active = p.V("active", 3);
  const double margin = p.D("limit_margin_rad"), slack = p.D("start_slack_rad");
  const double tol = p.D("limit_tolerance_rad");
  Limits l;
  for (int j = 0; j < 3; ++j) {
    const bool on = active[size_t(j)] != 0.0;
    if (on && (q0[j] < hard[size_t(2 * j)] - tol || q0[j] > hard[size_t(2 * j + 1)] + tol))
      Fail("start pose " + Fmt3(q0) + " is past the joint limits: recalibrate");
    l.lo_hi(j, 0) = std::min(soft[size_t(2 * j)] + margin, q0[j] - slack);
    l.lo_hi(j, 1) = std::max(soft[size_t(2 * j + 1)] - margin, q0[j] + slack);
    if (!on) l.lo_hi.row(j) << -kInf, kInf;
  }
  if (active[2] != 0.0) {
    const double a = knee.MotorRel(l.lo_hi(2, 0)), b = knee.MotorRel(l.lo_hi(2, 1));
    l.crank_lo = std::min(a, b);
    l.crank_hi = std::max(a, b);
  }
  return l;
}

// With motor_pd the motor pulls towards q_des itself between frames: a target far from the
// leg means a wrong calibration or a runaway command.
std::string TargetCheck(const Command& c, const Vec3& q, const std::vector<double>& active,
                        double limit) {
  Vec3 far = Vec3::Zero();
  bool hit = false;
  for (int j = 0; j < 3; ++j) {
    far[j] = c.kp[j] > 0 ? std::abs(c.q_des[j] - q[j]) : 0.0;
    hit |= active[size_t(j)] != 0.0 && far[j] > limit;
  }
  if (!hit) return "";
  char buf[64];
  std::snprintf(buf, sizeof buf, " rad from the leg > %g", limit);
  return "the motor's target is " + Fmt3(far, 3) + buf;
}

std::string RangeCheck(const Limits& l, const Vec3& q) {
  for (int j = 0; j < 3; ++j)
    if (q[j] < l.lo_hi(j, 0) || q[j] > l.lo_hi(j, 1))
      return "joint left the safe range, q=" + Fmt3(q);
  return "";
}

// ----------------------------------------------------------------------------------- runs

// Per joint: --channel (all) beats plan motor_channel, which defaults to plan channel.
std::array<std::string, 3> Channels(const Options& o, const Plan& p) {
  std::array<std::string, 3> c;
  std::vector<std::string> per;
  try {
    per = p.Raw("motor_channel");
  } catch (const std::exception&) {
  }
  for (size_t i = 0; i < 3; ++i)
    c[i] = !o.channel.empty() ? o.channel : per.size() == 3 ? per[i] : p.S("channel");
  return c;
}

std::string OutputPath(const Options& o, const char* kind) {
  return o.output.empty() ? o.plan_dir + "/" + kind + "_" + Stamp() + ".csv" : o.output;
}

// run_sim.py on the C++ controller: same plant, same order, as fast as it goes.
int RunFake(const Options& o, const Plan& p, const mjModel* model, const Knee& knee) {
  LegCalc calc(model, p, knee);
  SwingController controller(p, calc, knee);
  const Vec3 stand = p.V3("stand_q");
  FakeLeg sim(model, p, knee, stand);
  Vec3 q, qd;
  sim.State(&q, &qd);
  controller.Start(q);
  const Limits lim = SafeRange(p, knee, q);
  const auto active = p.V("active", 3);
  const double rate = p.D("rate_hz"), period = 1.0 / rate;
  const double target_abort = p.D("target_abort_rad");
  const double duration = o.duration > 0 ? o.duration : p.D("duration_s");
  SaturationGuard guard(p.V3("torque_limit").cwiseProduct(Vec3(active[0], active[1], active[2])),
                        rate);
  VelocityFilter filter(p.D("velocity_alpha"));
  const long ticks = std::lround(duration * rate);
  Log record{size_t(ticks)};
  std::vector<float> compute_us;
  compute_us.reserve(size_t(ticks));
  for (long k = 0; k < ticks; ++k) {
    const double t = double(k) * period;
    sim.State(&q, &qd);
    if (const auto why = RangeCheck(lim, q); !why.empty()) {
      std::printf("t=%.3f s: %s (real run would abort)\n", t, why.c_str());
      break;
    }
    const int64_t c0 = MonoNs();
    const Vec3 qd_seen = filter(qd);
    const Command cmd = controller(t, q, qd_seen);
    compute_us.push_back(float((MonoNs() - c0) / 1e3));
    if (const auto why = TargetCheck(cmd, q, active, target_abort); !why.empty()) {
      std::printf("t=%.3f s: %s (real run would abort)\n", t, why.c_str());
      break;
    }
    const Vec3 tau = cmd.Torque(q, qd_seen);
    record.Write(t, period, cmd.q_des, cmd.qd_des, q, qd, tau, sim.tau_applied(),
              Vec3::Constant(std::nan("")));
    if (guard(tau)) {
      std::printf("t=%.3f s: torque at the limit for half of the last 0.1 s (real run would abort)\n",
                  t);
      break;
    }
    sim.Step(cmd);
  }
  std::printf("controller compute per tick:\n");
  Summary("compute", compute_us);
  record.Save(OutputPath(o, "fake"));
  return 0;
}

// run_real.py run_passive: zero torque, print angles; with calibrate, the offsets.
int RunPassive(const Options& o, const Plan& p, const Knee& knee, const Transmission& tr,
               bool calibrate) {
  const double seconds = calibrate ? 2.0 : o.passive, rate = 200.0;
  Motors motors(p, Channels(o, p), tr, rate);
  motors.Enable();
  const Vec3 soft_knee(p.V("soft_range", 6)[4], p.V("soft_range", 6)[5], 0.0);
  const double crank_fold = std::max(knee.MotorRel(soft_knee[0]), knee.MotorRel(soft_knee[1]));
  const Vec3 calib_q = p.V3("calib_q");
  if (calibrate) std::printf("Hold the leg at q = %s rad (hip, thigh, calf)\n", Fmt3(calib_q, 4).c_str());
  std::vector<Vec3> raws;
  motors.Send(Transmission::TorqueFrame(Vec3::Zero(), Vec3::Zero()));
  if (auto why = motors.Collect(20000); !why.empty()) Fail(why);
  const int64_t period = int64_t(1e9 / rate), start = MonoNs();
  int64_t next = start;
  double last_print = -1.0;
  while (!g_stop) {
    next += period;
    SleepUntil(next);
    if (auto why = motors.Collect(0); !why.empty()) Fail(why);
    const Reply& r = motors.last();
    motors.Send(Transmission::TorqueFrame(Vec3::Zero(), r.pos));
    const double t = (MonoNs() - start) / 1e9;
    if (t > seconds) break;
    raws.push_back(r.pos);
    Vec3 q, qd, tau;
    tr.ToJoint(r.pos, r.vel, r.tau, &q, &qd, &tau);
    if (t - last_print >= 0.1) {
      last_print = t;
      const bool folded = tr.RawToRel(r.pos)[2] > crank_fold;
      std::printf("t=%5.1f  q(hip, thigh, calf) = %s rad   raw = %s%s\n", t, Fmt3(q).c_str(),
                  Fmt3(r.pos).c_str(), folded ? "   KNEE PAST FOLD SOFT LIMIT (140 deg)" : "");
    }
  }
  motors.Close();
  if (calibrate && !raws.empty()) {
    Vec3 mean = Vec3::Zero(), lo = raws[0], hi = raws[0];
    for (const auto& r : raws) {
      mean += r;
      lo = lo.cwiseMin(r);
      hi = hi.cwiseMax(r);
    }
    mean /= double(raws.size());
    const Vec3 off = tr.OffsetsFor(mean, calib_q);
    std::printf("raw angle spread (should be ~0, leg held still): %s\n", Fmt3(hi - lo, 4).c_str());
    std::printf("offset_rad for config real.motors (with the current directions):\n");
    std::printf("{\"hip\": %.5f, \"thigh\": %.5f, \"calf\": %.5f}\n", off[0], off[1], off[2]);
  }
  return 0;
}

// run_real.py run_test, async exchange.
int RunReal(const Options& o, const Plan& p, const mjModel* model, const Knee& knee,
            const Transmission& tr) {
  // Everything slow before the motors are enabled (CAN timeout 0.1 s).
  LegCalc calc(model, p, knee);
  SwingController controller(p, calc, knee);
  const auto active = p.V("active", 3);
  const Vec3 mask(active[0], active[1], active[2]);
  const double rate = p.D("rate_hz"), target_abort = p.D("target_abort_rad");
  const double duration = o.duration > 0 ? o.duration : p.D("duration_s");
  const long max_ticks = std::lround(duration * rate) + 10;
  SaturationGuard guard(p.V3("torque_limit").cwiseProduct(mask), rate);
  VelocityFilter filter(p.D("velocity_alpha"));
  Log record{size_t(max_ticks)};
  std::vector<float> period_us, late_us, work_us;
  period_us.reserve(size_t(max_ticks));
  late_us.reserve(size_t(max_ticks));
  work_us.reserve(size_t(max_ticks));

  Motors motors(p, Channels(o, p), tr, rate);
  std::string abort_reason;
  long ticks = 0, overruns = 0;
  int send_failed = 0;  // consecutive ticks with a dropped command frame
  try {
    motors.Enable();
    // First exchange waits for every reply, so the run starts from a measured state.
    motors.Send(Transmission::TorqueFrame(Vec3::Zero(), Vec3::Zero()));
    if (auto why = motors.Collect(20000); !why.empty()) Fail(why);
    Vec3 q, qd, tau_meas;
    tr.ToJoint(motors.last().pos, motors.last().vel, motors.last().tau, &q, &qd, &tau_meas);
    const Limits lim = SafeRange(p, knee, q);
    controller.Start(q);
    Command cmd_prev = Command::TorqueOnly(q, Vec3::Zero(), Vec3::Zero());
    std::array<bool, 3> vel_warned{};
    SetupRealtime(o);
    std::printf("running %.1f s at %.0f Hz (async), %s... Ctrl+C stops\n", duration, rate,
                motors.Describe().c_str());
    const int64_t period = int64_t(std::llround(1e9 / rate)), start = MonoNs();
    int64_t next = start, prev_wake = 0;
    double t_prev = 0.0;
    for (;; ++ticks) {
      if (ticks > 0) {
        next += period;
        SleepUntil(next);
      }
      if (g_stop) {
        abort_reason = "stopped (Ctrl+C)";
        break;
      }
      const int64_t wake = MonoNs();
      const int64_t late = wake - next;
      if (late > period) {  // overran a whole period: restart the schedule from now
        ++overruns;
        next = wake;
      }
      if (prev_wake) period_us.push_back(float((wake - prev_wake) / 1e3));
      prev_wake = wake;
      late_us.push_back(float(late / 1e3));
      if (ticks > 0) {
        abort_reason = motors.Collect(0);
        if (!abort_reason.empty()) break;
      }
      const double t = (wake - start) / 1e9;
      if (t >= duration) break;
      const Reply& raw = motors.last();
      tr.ToJoint(raw.pos, raw.vel, raw.tau, &q, &qd, &tau_meas);

      abort_reason = RangeCheck(lim, q);
      const double crank = tr.RawToRel(raw.pos)[2];
      if (abort_reason.empty() && (crank < lim.crank_lo || crank > lim.crank_hi))
        abort_reason = "knee crank angle " + std::to_string(crank) + " rad outside the window";
      if (abort_reason.empty()) abort_reason = TargetCheck(cmd_prev, q, active, target_abort);
      if (!abort_reason.empty()) {
        abort_reason = "t=" + std::to_string(t) + " s: " + abort_reason;
        break;
      }
      for (int j = 0; j < 3; ++j)
        if (std::abs(raw.vel[j]) > 0.95 * motors.vel_limit()[j] && !vel_warned[size_t(j)]) {
          std::printf("WARNING t=%.3f s: %s speed near the MIT range %s\n", t, kParts[j],
                      Fmt3(raw.vel, 1).c_str());
          vel_warned[size_t(j)] = true;
        }
      const Vec3 qd_seen = filter(qd);
      const Command cmd = controller(t, q, qd_seen);
      const Vec3 tau = cmd.Torque(q, qd_seen);
      record.Write(t, t - t_prev, cmd.q_des, cmd.qd_des, q, qd, tau, tau_meas, raw.temp);
      if (guard(tau)) {  // this torque is not sent
        abort_reason = "t=" + std::to_string(t) +
                       " s: torque at the limit for half of the last 0.1 s (oscillation?), tau=" +
                       Fmt3(tau, 2);
        break;
      }
      // A full kernel queue means the adapter stopped putting frames on the bus: the motors
      // keep the last command. 10 ms of that and the run stops.
      send_failed = motors.Send(tr.ToMotorFrame(cmd, q, raw.pos)) ? 0 : send_failed + 1;
      if (send_failed >= int(0.01 * rate)) {
        abort_reason = "t=" + std::to_string(t) + " s: command frames dropped for " +
                       std::to_string(send_failed) + " ticks (adapter not sending)";
        break;
      }
      cmd_prev = cmd;
      t_prev = t;
      work_us.push_back(float((MonoNs() - wake) / 1e3));
    }
  } catch (...) {
    motors.Close();
    throw;
  }
  motors.Close();
  if (!abort_reason.empty()) std::printf("ABORT %s\n", abort_reason.c_str());
  std::printf("\n%ld ticks at %.0f Hz target (%.3f ms), overran a whole period %ld (%.2f %%)\n",
              ticks, rate, 1e3 / rate, overruns, ticks ? 100.0 * double(overruns) / double(ticks) : 0.0);
  Summary("period", period_us);
  Summary("wake lateness", late_us);
  Summary("work per tick", work_us);
  motors.PrintStats();
  record.Save(OutputPath(o, "real"));
  return abort_reason.empty() || abort_reason.rfind("stopped", 0) == 0 ? 0 : 1;
}

int Run(int argc, char** argv) {
  const Options o = Parse(argc, argv);
  const Plan plan(o.plan_dir + "/plan.txt");
  const Knee knee(plan);
  const Transmission tr(plan, knee);
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  if (o.passive >= 0 || o.calibrate) return RunPassive(o, plan, knee, tr, o.calibrate);
  char error[1000] = "";
  mjModel* model = mj_loadModel((o.plan_dir + "/model.mjb").c_str(), nullptr);
  if (!model) Fail("cannot load " + o.plan_dir + "/model.mjb (MuJoCo " + mj_versionString() +
                   "; export with the same version)" + error);
  int rc = 0;
  try {
    rc = o.fake ? RunFake(o, plan, model, knee) : RunReal(o, plan, model, knee, tr);
  } catch (...) {
    mj_deleteModel(model);
    throw;
  }
  mj_deleteModel(model);
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
