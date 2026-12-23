// rs06_robot: the walking controller on the robot, the same control code as the simulation
// (robost_mpc::RobotBrain), fed by the motors' replies and the IMU.
//
//   rs06_robot [--config FILE] [--set key=value]... [--fake [--pad-script CSV]]
//              [--dry-run] [--hang] [--torque-scale K] [--duration S] [--no-log]
//              [--no-keyboard] [--no-rt]
//
// Start with the robot lying on its belly. The program checks the bridges, the IMU, the
// motors and their calibration, enables the motors damped and waits for the pad:
//   A  stand up        B  sit down / lie down       Y  next gait      LB+RB  emergency stop
//   left stick  walk, right stick  turn                (keyboard over ssh: see gamepad.hpp)
// Ctrl+C or a safety stop: the motors damped for 1.5 s (the robot sinks to its belly), then
// switched off. Lie down with B, B before stopping.
//
// One control period (500 Hz):
//   SPI exchange with both bridges (the frames computed last period out, the motors' replies
//   in) -> joint state, IMU -> safety checks -> MuJoCo model of the robot (kinematics,
//   dynamics terms) -> RobotBrain: teleop, contact estimate, state estimate, controller ->
//   Transmission (knee linkage) -> RobStride MIT frames for the next exchange.
// With spi.exchanges = 2 the replies are collected first and the frames sent right after
// the computation (about 2 ms less delay, tighter timing).

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "app.hpp"
#include "fake_robot.hpp"
#include "gamepad.hpp"
#include "hardware.hpp"
#include "imu_ebimu.hpp"
#include "logger.hpp"
#include "motors.hpp"
#include "robost_mpc/robot_brain.hpp"
#include "robost_mpc/transmission.hpp"
#include "robot_model.hpp"
#include "rt.hpp"
#include "safety.hpp"

namespace robot {
namespace {

using robost_mpc::BrainOptions;
using robost_mpc::JointCommand;
using robost_mpc::RobotBrain;
using robost_mpc::Teleop;
using robost_mpc::Transmission;
using robost_mpc::VecNv;

struct Options {
  CommonOptions common;
  std::string pad_script;
  bool dry_run = false, log = true, keyboard = true, rt = true;
  double torque_scale = 1.0;
  double duration = -1.0;
};

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "rs06_robot: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: rs06_robot [options]\n%s"
               "  --pad-script CSV   (with --fake) pad from a recorded session; stops after it\n"
               "  --dry-run          motors enabled but no torque: sensors, timing, mode flow\n"
               "  --hang             robot hung in the air: gains and torques x 0.3\n"
               "  --torque-scale K   gains and torques x K (0 < K <= 1)\n"
               "  --duration S       stop after S seconds\n"
               "  --no-log           no CSV log (default: files.log_dir)\n"
               "  --no-keyboard      ignore the terminal's keys\n"
               "  --no-rt            no real-time priority / CPU pinning (desktop runs)\n",
               CommonOptions::Help());
  std::exit(error.empty() ? 0 : 2);
}

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Usage(a + " wants a value");
      return argv[++i];
    };
    if (o.common.Take(argc, argv, &i)) continue;
    if (a == "-h" || a == "--help") Usage("");
    else if (a == "--pad-script") o.pad_script = value();
    else if (a == "--dry-run") o.dry_run = true;
    else if (a == "--hang") o.torque_scale = 0.3;
    else if (a == "--torque-scale") o.torque_scale = std::stod(value());
    else if (a == "--duration") o.duration = std::stod(value());
    else if (a == "--no-log") o.log = false;
    else if (a == "--no-keyboard") o.keyboard = false;
    else if (a == "--no-rt") o.rt = false;
    else Usage("unknown option " + a);
  }
  if (!o.pad_script.empty() && !o.common.fake) Usage("--pad-script needs --fake");
  if (!(o.torque_scale > 0.0 && o.torque_scale <= 1.0)) Usage("--torque-scale wants 0 < K <= 1");
  return o;
}

std::string Fmt(const char* f, double a) {
  char b[64];
  std::snprintf(b, sizeof b, f, a);
  return b;
}

// What the status line shows, published by the control thread.
struct Status {
  double t = 0.0;
  char mode[40] = "-";
  double cmd[3] = {0, 0, 0};
  double period_p99 = 0, period_max = 0, compute_p99 = 0;  // [ms], last second
  long spi_bad = 0, late = 0;
  double temp_max = 0;
  long imu_frames = 0;
};

// The control thread and what it works with.
class Robot {
 public:
  Robot(const Options& opt, const RobotConfig& cfg, RobotModel& model, Motors& motors,
        RobotBrain& brain, const Transmission& tr, Hardware& hw, ImuReader& imu, PadSource& pad,
        Safety& safety, Logger* log, ScriptPad* script)
      : opt_(opt), cfg_(cfg), model_(model), m_(motors), brain_(brain), tr_(tr), hw_(hw),
        imu_(imu), pad_(pad), safety_(safety), log_(log), script_(script),
        ticks_(std::max(1, int(std::lround(1000.0 / cfg.control_hz)))) {
    for (int j = 0; j < kMotors; ++j) joints_.push_back(j);
  }

  // Runs until a stop; returns why it stopped. Then Shutdown().
  std::string Loop();
  // Damped for 1.5 s, then the motors off and the bridges disarmed.
  void Shutdown();

  void TakeStatus(Status* s) {
    std::lock_guard<std::mutex> lock(status_mu_);
    *s = status_;
  }
  void Report(const std::string& reason) const;
  int ticks() const { return ticks_; }

 private:
  void Publish(double t, long imu_frames);
  void DampFrames(Outbox* out) const {
    out->Clear();
    for (int j : joints_) out->Add(m_, j, m_.Damp(j, cfg_.damp_kd(j % 3)));
  }

  const Options& opt_;
  const RobotConfig& cfg_;
  RobotModel& model_;
  Motors& m_;
  RobotBrain& brain_;
  const Transmission& tr_;
  Hardware& hw_;
  ImuReader& imu_;
  PadSource& pad_;
  Safety& safety_;
  Logger* log_;
  ScriptPad* script_;
  const int ticks_;  // brain clock ticks (1 ms) per control period
  std::vector<int> joints_;

  // statistics (control thread; read after it ended)
  Histogram period_, compute_, period_window_, compute_window_;
  long cycles_ = 0, late_ = 0, overruns_ = 0, spi_bad_ = 0, spi_bad_window_ = 0;
  int stale_peak_ = 0;
  double temp_peak_ = 0.0;
  std::string shutdown_note_;

  std::mutex status_mu_;
  Status status_;
  double temp_max_now_ = 0.0;
};

std::string Robot::Loop() {
  const double dt = ticks_ * 1e-3;
  const int64_t period = int64_t(ticks_) * 1000000;
  const bool teleop = brain_.teleop() != nullptr;
  Outbox out;
  DampFrames(&out);  // until the first computed frames
  VecNv base_qacc = VecNv::Zero();
  Vec3 last_pos = Vec3::Zero(), last_vel = Vec3::Zero();
  bool last_walk = false;
  const int64_t t0 = NowNs();
  int64_t next = t0, prev_start = t0;
  for (long k = 0;; ++k) {
    SleepUntilNs(next);
    const int64_t start = NowNs();
    const double t = double(start - t0) * 1e-9;
    // 1. Exchange: the frames of the last period out, the motors' replies in.
    m_.Age();
    int bad = cfg_.exchanges == 1 ? hw_.Exchange(m_, out, cfg_.reply_deadline_us) : hw_.Collect(m_);

    // 2. Sensors.
    ImuSample is;
    const bool have_imu = imu_.Latest(&is);
    const ImuBody ib = ToBody(is, cfg_.imu);
    const double imu_age = have_imu ? double(start - is.t_ns) * 1e-9 : 1e9;
    Vec12 q, qd, tau;
    m_.JointState(&q, &qd, &tau);

    // 3. Stops and safety.
    if (StopRequested()) return "stop signal (Ctrl+C)";
    if (opt_.duration > 0.0 && t > opt_.duration) return "--duration reached";
    if (script_ && t > script_->last_time() + 4.0 &&
        (!teleop || brain_.teleop()->mode() == Teleop::Mode::kDamp || t > script_->last_time() + 15.0))
      return "pad script finished";
    const bool controlling = brain_.phase() != RobotBrain::Phase::kDamp;
    const std::string why = safety_.Check(m_, q, ib.R, imu_age, hw_.boards(), controlling);
    if (!why.empty()) return why;
    const std::string warning = safety_.TakeWarning();
    if (!warning.empty()) std::printf("warning: %s\n", warning.c_str());

    // 4. The robot's model from the sensors; position / velocity from the state estimator
    //    while walking (last period's), else standing on the lowest foot at rest.
    const long tick = k * ticks_;
    RobotState s = model_.Update(q, qd, ib.R, ib.gyro, last_walk, last_pos, last_vel);
    const GamepadState pad = pad_.Get();
    const RobotBrain::TeleopResult tr = brain_.TeleopStep(t, tick, pad, q, s);
    if (tr.posture_done)
      std::printf("t=%6.2fs posture done: base z %.3f m -> %s\n", t, s.pos.z(),
                  Teleop::ModeName(brain_.teleop()->mode()));
    // IMU: specific force in body axes -> world acceleration, gravity removed.
    const Vec3 acc_world = ib.R * ib.acc + Vec3(0.0, 0.0, -9.81);
    base_qacc.head<3>() = acc_world;
    mjData* d = model_.data();
    const auto& fz = brain_.EstimateContact(dt, s, Eigen::Map<const VecNv>(d->qvel), base_qacc,
                                            Eigen::Map<const VecNv>(d->qfrc_applied), tau);
    s.foot_force = fz;
    const RobotState& sc = brain_.Sense(dt, s, acc_world);
    last_walk = brain_.phase() == RobotBrain::Phase::kWalk;
    last_pos = sc.pos;
    last_vel = sc.vel_world;
    const JointCommand jc = brain_.Control(tick, dt, sc);
    robost_mpc::MotorCommand mc = tr_.ToMotor(jc, sc.q_joint);
    if (opt_.torque_scale < 1.0) {
      mc.kp *= opt_.torque_scale;
      mc.kd *= opt_.torque_scale;
      mc.tau *= opt_.torque_scale;
    }

    // 5. Frames for the motors.
    out.Clear();
    for (int j : joints_) out.Add(m_, j, opt_.dry_run ? m_.Passive(j) : m_.Mit(j, mc));
    if (cfg_.exchanges == 2) {
      const int64_t left_us = (start + period - NowNs()) / 1000 - 300;
      const uint16_t deadline = uint16_t(std::clamp<int64_t>(left_us, 200, cfg_.reply_deadline_us));
      bad += hw_.Exchange(m_, out, deadline);
    }
    const int64_t end = NowNs();

    // 6. Statistics, log, status.
    const double period_us = double(start - prev_start) * 1e-3, compute_us = double(end - start) * 1e-3;
    prev_start = start;
    if (k > 0) {
      period_.Add(period_us);
      period_window_.Add(period_us);
      if (period_us > 1.5 * double(period) * 1e-3) ++late_;
    }
    compute_.Add(compute_us);
    compute_window_.Add(compute_us);
    ++cycles_;
    spi_bad_ += bad;
    spi_bad_window_ += bad;
    int stale = 0;
    double temp = 0.0;
    for (int j : joints_) {
      stale = std::max(stale, m_.state(j).age);
      temp = std::max(temp, m_.state(j).temp);
    }
    stale_peak_ = std::max(stale_peak_, stale);
    temp_peak_ = std::max(temp_peak_, temp);
    temp_max_now_ = temp;
    if (log_) {
      LogRow r;
      r.t = t;
      r.period_us = float(period_us);
      r.compute_us = float(compute_us);
      r.phase = uint8_t(brain_.phase());
      r.mode = teleop ? uint8_t(brain_.teleop()->mode()) : 0;
      const robost_mpc::Command& c = brain_.command();
      r.cmd[0] = float(c.vx);
      r.cmd[1] = float(c.vy);
      r.cmd[2] = float(c.yaw_rate);
      for (int i = 0; i < 3; ++i) {
        r.rpy[i] = float(s.rpy(i));
        r.gyro[i] = float(ib.gyro(i));
        r.acc[i] = float(ib.acc(i));
        r.pos[i] = float(sc.pos(i));
        r.vel[i] = float(sc.vel_world(i));
      }
      for (int j = 0; j < kMotors; ++j) {
        r.q[j] = float(q(j));
        r.qd[j] = float(qd(j));
        r.tau[j] = float(tau(j));
        r.q_des[j] = float(jc.q_des(j));
        r.tau_ff[j] = float(jc.tau_ff(j));
      }
      for (int leg = 0; leg < 4; ++leg) r.fz[leg] = float(fz[size_t(leg)]);
      r.spi_bad = uint16_t(bad);
      r.stale_max = uint8_t(std::min(stale, 255));
      r.temp_max = float(temp);
      log_->Push(r);
    }
    if (k % int(cfg_.control_hz) == 0) Publish(t, imu_.frames());

    next += period;
    if (NowNs() > next + period) {  // more than a period behind: skip, do not race
      next = NowNs();
      ++overruns_;
    }
  }
}

void Robot::Publish(double t, long imu_frames) {
  std::unique_lock<std::mutex> lock(status_mu_, std::try_to_lock);
  if (!lock.owns_lock()) return;  // the printing thread has it: next second
  Status& s = status_;
  s.t = t;
  const Teleop* tel = brain_.teleop();
  const char* phase = brain_.phase() == RobotBrain::Phase::kWalk      ? "walk"
                      : brain_.phase() == RobotBrain::Phase::kPosture ? "posture"
                                                                      : "damped";
  std::snprintf(s.mode, sizeof s.mode, "%s/%s", tel ? Teleop::ModeName(tel->mode()) : phase,
                brain_.gait().c_str());
  const robost_mpc::Command& c = brain_.command();
  s.cmd[0] = c.vx;
  s.cmd[1] = c.vy;
  s.cmd[2] = c.yaw_rate;
  s.period_p99 = period_window_.Quantile(0.99) * 1e-3;
  s.period_max = period_window_.max() * 1e-3;
  s.compute_p99 = compute_window_.Quantile(0.99) * 1e-3;
  s.spi_bad = spi_bad_window_;
  s.late = late_;
  s.temp_max = temp_max_now_;
  s.imu_frames = imu_frames;
  period_window_.Reset();
  compute_window_.Reset();
  spi_bad_window_ = 0;
}

void Robot::Shutdown() {
  const int64_t period = int64_t(ticks_) * 1000000;
  Outbox out;
  int64_t next = NowNs();
  const long n = std::lround(1.5 * cfg_.control_hz);
  for (long i = 0; i < n; ++i) {
    m_.Age();
    DampFrames(&out);
    hw_.Exchange(m_, out, cfg_.reply_deadline_us);
    next += period;
    SleepUntilNs(next);
  }
  const std::string on = hw_.Disable(m_, joints_);
  if (on.empty()) {
    hw_.Disarm();
    shutdown_note_ = "motors off, bridges disarmed";
  } else {
    // Left armed: the bridges send the disable frames 2 s after the last command.
    shutdown_note_ = "NOT confirmed off: " + on +
                     " (the bridges' watchdog sends the disable frames within 2 s; the motors' "
                     "own CAN timeout stops them too)";
  }
}

void Robot::Report(const std::string& reason) const {
  std::printf("\nstopped: %s\n", reason.c_str());
  std::printf("%s\n", shutdown_note_.c_str());
  const double nominal = ticks_ * 1.0;
  std::printf("loop: %ld periods of %.1f ms | period p50 %.3f p99 %.3f p99.9 %.3f max %.3f ms | "
              "late (>1.5x) %ld, overruns %ld\n",
              cycles_, nominal, period_.Quantile(0.5) * 1e-3, period_.Quantile(0.99) * 1e-3,
              period_.Quantile(0.999) * 1e-3, period_.max() * 1e-3, late_, overruns_);
  std::printf("compute: p50 %.3f p99 %.3f max %.3f ms\n", compute_.Quantile(0.5) * 1e-3,
              compute_.Quantile(0.99) * 1e-3, compute_.max() * 1e-3);
  std::printf("SPI: %ld bad replies; oldest motor state %d periods; hottest motor %.0f C\n",
              spi_bad_, stale_peak_, temp_peak_);
  for (SpineBoard* b : hw_.boards())
    if (b) std::printf("%s\n", b->Stats().c_str());
  std::printf("IMU: %ld frames, %ld bad checksums | motors: %ld unknown frames\n", imu_.frames(),
              imu_.bad_checksum(), m_.other_frames());
  if (log_) std::printf("log: %s (%ld rows dropped)\n", log_->path().c_str(), log_->dropped());
}

// The IMU answers, at a sensible rate, and its orientation agrees with its accelerometer.
void CheckImu(ImuReader& imu, const ImuConfig& cfg) {
  const int64_t t0 = NowNs();
  while (imu.frames() < 20 && NowNs() - t0 < 2000000000LL) SleepNs(10000000);
  if (imu.frames() < 20)
    throw std::runtime_error(
        "no frames from the IMU (" + cfg.device + " at " + std::to_string(cfg.baud) +
        " baud): wiring, imu.baud, binary output (imu_test --raw shows what arrives)");
  const long f0 = imu.frames();
  const int64_t t1 = NowNs();
  double mismatch = 0.0;
  int n = 0;
  while (NowNs() - t1 < 500000000LL) {
    ImuSample s;
    if (imu.Latest(&s)) {
      mismatch += GravityMismatchDeg(ToBody(s, cfg));
      ++n;
    }
    SleepNs(10000000);
  }
  const double hz = double(imu.frames() - f0) / (double(NowNs() - t1) * 1e-9);
  mismatch /= std::max(1, n);
  std::printf("IMU: %.0f frames/s, %d-byte frames, checksum variant %d, gravity check %.1f deg\n",
              hz, imu.frame_bytes(), imu.checksum_variant(), mismatch);
  if (hz < 100.0)
    throw std::runtime_error(Fmt("IMU sends only %.0f frames/s: set its output rate (imu.setup, "
                                 "imu_test --setup)", hz));
  if (mismatch > 3.0)
    throw std::runtime_error(Fmt("IMU orientation and accelerometer disagree by %.1f deg with "
                                 "the robot still: imu.world / imu.quat / imu.acc_sign (imu_test)",
                                 mismatch));
  // The robot starts lying on its belly on flat ground: level. Much tilt means it is not, or
  // the IMU is mounted otherwise than imu.axes says (upside down, on its side).
  ImuSample s;
  imu.Latest(&s);
  const double tilt = std::acos(std::clamp(ToBody(s, cfg).R(2, 2), -1.0, 1.0)) * 180.0 / M_PI;
  if (tilt > 20.0)
    throw std::runtime_error(Fmt("the robot reads %.0f deg tilted: start it lying level, or fix "
                                 "imu.axes (imu_test: nose down must raise pitch)", tilt));
}

int Run(const Options& opt) {
  InstallStopSignals();
  const Config raw = opt.common.Load();
  RobotConfig cfg = RobotConfig::From(raw);
  if (std::abs(cfg.control_hz * std::lround(1000.0 / cfg.control_hz) - 1000.0) > 1e-6)
    throw std::runtime_error("control.hz must divide 1000 (500, 250, 1000)");
  std::printf("rs06_robot: %s%s, config %s\n", opt.common.fake ? "FAKE robot" : "real robot",
              opt.dry_run ? " (dry run: no torque)" : "", raw.path().c_str());
  if (opt.rt) {
    const std::string w = LockMemory();
    if (!w.empty()) std::printf("warning: %s\n", w.c_str());
  }

  RobotModel model(cfg.model_path, cfg.knee_csv);
  if (model.model()->nv != robost_mpc::kNv)
    throw std::runtime_error("model has " + std::to_string(model.model()->nv) + " dofs, want 18");
  for (int j = 0; j < kMotors; ++j) {
    const auto a = JointRange(j / 3, j % 3), b = model.range(j);
    if (std::abs(a.first - b.first) > 1e-3 || std::abs(a.second - b.second) > 1e-3)
      throw std::runtime_error("joint range of " + Motors::Name(j) +
                               " in the model differs from motors.cpp JointRange");
  }
  Motors motors(cfg, model.actuators().knee());
  std::array<double, 12> fake_offsets{};
  if (opt.common.fake) {
    fake_offsets = FakeOffsets(cfg);
    for (int j = 0; j < kMotors; ++j) motors.SetOffset(j, fake_offsets[size_t(j)]);
  }
  for (int j = 0; j < kMotors; ++j)
    if (!motors.calibrated(j))
      throw std::runtime_error(Motors::Name(j) + " has no offset in robot.conf: calibrate --leg " +
                               kLegNames[j / 3] + " first");
  for (int leg = 0; leg < 4; ++leg) {
    const std::string want[3] = {"rs-02", "rs-06", "rs-06"};
    for (int p = 0; p < 3; ++p)
      if (cfg.motor[leg][p].model != want[p])
        std::printf("warning: %s.%s is a %s; the controller's limits assume %s\n", kLegNames[leg],
                    kPartNames[p], cfg.motor[leg][p].model.c_str(), want[p].c_str());
  }

  BrainOptions bo;
  bo.gait = cfg.gait;
  bo.wbic = cfg.wbic;
  bo.mu = cfg.mu;
  bo.teleop = true;
  bo.start_lying = true;
  bo.noise_scale = 0.0;  // real sensors: no simulated noise
  bo.control_hz = cfg.control_hz;
  bo.delay_ms = cfg.delay_ms >= 0.0 ? cfg.delay_ms : (cfg.exchanges == 1 ? 4.0 : 2.0);
  bo.mpc_async = true;
  const int mpc_cpu = opt.rt ? cfg.mpc_cpu : -1;
  const int mpc_prio = opt.rt && cfg.fifo > 10 ? cfg.fifo - 10 : 0;
  RobotBrain brain(model.model(), &model.robot(), model.actuators(), bo, model.Stand(),
                   [mpc_cpu, mpc_prio] {
                     const std::string w = MakeRealtime("mpc", mpc_cpu, mpc_prio);
                     if (!w.empty()) std::printf("warning: %s\n", w.c_str());
                   });
  const Transmission transmission(model.actuators().knee(), robost_mpc::MitRange::RS02(),
                                  robost_mpc::MitRange::RS06(), robost_mpc::MitRange::RS06());
  std::printf("controller: %.0f Hz, gait %s, delay %.1f ms (%d SPI exchange%s per period)%s\n",
              cfg.control_hz, brain.gait().c_str(), bo.delay_ms, cfg.exchanges,
              cfg.exchanges == 1 ? "" : "s", opt.torque_scale < 1.0
                  ? Fmt(", gains and torques x %.2f", opt.torque_scale).c_str() : "");

  std::unique_ptr<FakeRobot> fake;
  if (opt.common.fake) {
    fake = std::make_unique<FakeRobot>(cfg, fake_offsets);
    fake->Place(brain.poses().lie);
    fake->Start(-1);
    SleepNs(1500000000LL);  // settles on the floor (motors off) before the still-robot checks
  }
  const int io_cpu = opt.rt ? cfg.io_cpu : -1;
  Hardware hw(cfg, fake.get());
  hw.CheckBoards();
  ImuReader imu(cfg.imu, fake ? fake->TakeImuFd() : -1);
  imu.Start(io_cpu);
  CheckImu(imu, cfg.imu);

  std::unique_ptr<PadSource> pad;
  ScriptPad* script = nullptr;
  if (!opt.pad_script.empty()) {
    auto s = std::make_unique<ScriptPad>(opt.pad_script);
    script = s.get();
    pad = std::move(s);
  } else {
    pad = std::make_unique<PadInput>(cfg.pad, io_cpu, opt.keyboard && isatty(STDIN_FILENO));
  }
  std::printf("pad: %s\n", pad->Describe().c_str());

  std::unique_ptr<Logger> log;
  if (opt.log) {
    log = std::make_unique<Logger>(cfg.log_dir + "/" + (opt.common.fake ? "fake_" : "robot_") +
                                       Timestamp() + ".csv",
                                   io_cpu);
  }

  // Motors: watchdog frames, run mode and CAN timeout, calibration check, enable. A failure
  // from here on leaves the motors off and the bridges disarmed.
  std::vector<int> all;
  for (int j = 0; j < kMotors; ++j) all.push_back(j);
  struct Disarm {
    Hardware& hw;
    Motors& m;
    const std::vector<int>& joints;
    bool armed = true;
    ~Disarm() {
      if (!armed) return;
      try {
        hw.Disable(m, joints);
        hw.Disarm();
      } catch (...) {
      }
    }
  } disarm{hw, motors, all};
  hw.LoadSafeFrames(motors, all, cfg.damp_kd);
  hw.Configure(motors, all, cfg.can_timeout_raw);
  {
    Vec12 q, qd, tau;
    motors.JointState(&q, &qd, &tau);
    std::string bad;
    for (int j = 0; j < kMotors; ++j) {
      const auto r = JointRange(j / 3, j % 3);
      if (q(j) < r.first - 0.1 || q(j) > r.second + 0.1)
        bad += "\n  " + Motors::Name(j) + Fmt(" reads %.2f rad", q(j)) +
               Fmt(" (range %.2f", r.first) + Fmt(" .. %.2f)", r.second);
    }
    if (!bad.empty())
      throw std::runtime_error("joints outside their range before enabling (calibration, "
                               "direction, or a leg not in place):" + bad);
    std::printf("motors: all 12 answer, joints in range\n");
  }
  Safety safety(cfg, cfg.control_hz);
  Robot robot(opt, cfg, model, motors, brain, transmission, hw, imu, *pad, safety, log.get(), script);
  if (StopRequested()) return 1;
  hw.Enable(motors, all);  // from here: a frame at least every 0.1 s (motors' CAN timeout)
  disarm.armed = false;    // the control thread's Shutdown() does it
  safety.Arm(hw.boards());
  std::printf("motors enabled, damped. %s\n",
              script ? "Playing the pad script." : "A (Enter): stand up | B: sit / lie | "
                                                   "LB+RB (space, x): e-stop | Ctrl+C: stop");

  std::string reason;
  std::mutex done_mu;
  std::condition_variable done_cv;
  bool done = false;
  std::thread control([&] {
    const std::string w = MakeRealtime("control", opt.rt ? cfg.control_cpu : -1, opt.rt ? cfg.fifo : 0);
    if (!w.empty()) std::printf("warning: %s\n", w.c_str());
    try {
      reason = robot.Loop();
    } catch (const std::exception& e) {
      reason = std::string("error: ") + e.what();
    }
    try {
      robot.Shutdown();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "shutdown: %s (the bridges' watchdog takes over)\n", e.what());
    }
    std::lock_guard<std::mutex> lock(done_mu);
    done = true;
    done_cv.notify_all();
  });
  // Status line once a second (this thread is not real time).
  {
    std::unique_lock<std::mutex> lock(done_mu);
    double shown = -1.0;
    while (!done_cv.wait_for(lock, std::chrono::seconds(1), [&] { return done; })) {
      Status s;
      robot.TakeStatus(&s);
      if (s.t == shown) continue;
      shown = s.t;
      std::printf("t=%6.1fs %-14s cmd %+.2f %+.2f %+.2f | period p99 %.2f max %.2f ms, "
                  "compute p99 %.2f ms | spi bad %ld | %.0f C\n",
                  s.t, s.mode, s.cmd[0], s.cmd[1], s.cmd[2], s.period_p99, s.period_max,
                  s.compute_p99, s.spi_bad, s.temp_max);
      std::fflush(stdout);
    }
  }
  control.join();
  robot.Report(reason);
  if (fake) {
    const Vec3 p = fake->base_pos();
    std::printf("fake robot: base at (%.2f, %.2f, %.3f) m\n", p.x(), p.y(), p.z());
  }
  return reason.rfind("error", 0) == 0 ? 1 : 0;
}

}  // namespace
}  // namespace robot

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    return robot::Run(robot::Parse(argc, argv));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rs06_robot: %s\n", e.what());
    return 1;
  }
}
