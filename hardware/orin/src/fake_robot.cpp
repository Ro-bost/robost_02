#include "fake_robot.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "rt.hpp"
#include "spine_core.h"

namespace robot {
namespace {

uint16_t GetU16Be(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
void PutU16Be(uint8_t* p, uint16_t v) {
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
uint16_t ToU16(double x) {
  const double r = std::round(x);
  return uint16_t(std::max(0.0, std::min(65535.0, r)));
}

}  // namespace

std::array<double, 12> FakeOffsets(const RobotConfig& cfg) {
  std::array<double, 12> o{};
  for (int j = 0; j < 12; ++j) {
    const double c = cfg.motor[j / 3][j % 3].offset;
    o[size_t(j)] = std::isfinite(c) ? c : 0.7 + 0.45 * j;  // made up, inside the MIT range
  }
  return o;
}

// One simulated Nucleo: the firmware's bridge logic with the CAN buses wired to the motors.
class FakeBridge : public Bridge {
 public:
  FakeBridge(FakeRobot* robot, int board) : robot_(robot), board_(board) {
    spine_init(&core_, uint8_t(board), Us());
    Arm(Us());  // the boot reply
    robot_->Register(this);
  }
  ~FakeBridge() override { robot_->Unregister(this); }

  void Transfer(const uint8_t* tx, uint8_t* rx) override {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t now = Us();
    if (!armed_ && spine_poll(&core_, now)) Arm(now);
    if (!armed_) {
      // Nothing armed yet (the master came too early): it reads garbage and its command is
      // lost, as on the real bridge with its SPI off.
      std::memset(rx, 0xFF, SPINE_XFER_BYTES);
      spine_bad_transfer(&core_);
      return;
    }
    std::memcpy(rx, reply_, SPINE_XFER_BYTES);
    armed_ = false;
    const bool due = spine_command(&core_, tx, now) != 0;
    Deliver(now);
    if (due || spine_poll(&core_, now)) Arm(now);
  }
  std::string Name() const override { return "fake board " + std::to_string(board_); }

  // Physics thread, every millisecond: the watchdog and the replies that came in.
  void Service() {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t now = Us();
    const bool due = spine_poll(&core_, now) != 0;
    Deliver(now);
    if (due && !armed_) Arm(now);
  }

 private:
  static uint32_t Us() { return uint32_t(NowNs() / 1000); }
  void Arm(uint32_t now) {
    const spine_bus_status_t ok[SPINE_BUSES] = {};
    spine_build_reply(&core_, now, ok, reply_);
    armed_ = true;
  }
  // CAN: queued frames to the motors, their answers into the receive rings.
  void Deliver(uint32_t now) {
    for (int bus = 0; bus < SPINE_BUSES; ++bus) {
      spine_frame_t f, answer;
      while (spine_tx_next(&core_, bus, &f))
        if (robot_->Receive(board_, bus, f, &answer)) {
          answer.stamp = uint16_t(now);
          spine_can_received(&core_, bus, &answer);
        }
    }
  }

  FakeRobot* robot_;
  int board_;
  std::mutex mu_;
  spine_core_t core_;
  uint8_t reply_[SPINE_XFER_BYTES];
  bool armed_ = false;
};

FakeRobot::FakeRobot(const RobotConfig& cfg, const std::array<double, 12>& offsets)
    : cfg_(cfg), imu_codec_(cfg.imu) {
  m_ = mj_loadModel(cfg.model_path.c_str(), nullptr);
  if (!m_) throw std::runtime_error("fake robot: cannot load " + cfg.model_path);
  m_->opt.timestep = 0.001;
  m_->opt.cone = mjCONE_ELLIPTIC;  // as the simulation
  d_ = mj_makeData(m_);
  const int key = mj_name2id(m_, mjOBJ_KEY, "stand");
  if (key >= 0) mj_resetDataKeyframe(m_, d_, key);
  mj_forward(m_, d_);
  robot_ = std::make_unique<robost_mpc::MujocoRobot>(m_, d_);
  std::array<int, 12> act{};
  for (int j = 0; j < 12; ++j) {
    dof_[size_t(j)] = robot_->dof(j / 3, j % 3);
    act[size_t(j)] = robot_->actuator(j / 3, j % 3);
    qadr_[size_t(j)] = m_->jnt_qposadr[m_->dof_jntid[dof_[size_t(j)]]];
  }
  act_ = std::make_unique<robost_mpc::ActuatorModel>(m_, dof_, act, cfg.knee_csv,
                                                     robost_mpc::JointCaps::kMotor, 1.0, false);
  for (int j = 0; j < m_->njnt; ++j)
    if (m_->jnt_type[j] == mjJNT_FREE) {
      root_qpos_ = m_->jnt_qposadr[j];
      root_dof_ = m_->jnt_dofadr[j];
      break;
    }
  for (int j = 0; j < 12; ++j) {
    Motor& mt = motors_[size_t(j)];
    const MotorConfig& mc = cfg.motor[j / 3][j % 3];
    mt.joint = j;
    mt.board = cfg.board[j / 3];
    mt.bus = cfg.bus[j / 3];
    mt.id = mc.id;
    mt.range = robstride::ModelRange(mc.model);
    mt.dir = mc.dir;
    mt.offset = offsets[size_t(j)];
  }
  if (pipe2(imu_pipe_, O_CLOEXEC) != 0) throw std::runtime_error("fake robot: pipe");
  fcntl(imu_pipe_[1], F_SETFL, O_NONBLOCK);
}

FakeRobot::~FakeRobot() {
  Stop();
  if (imu_pipe_[0] >= 0) close(imu_pipe_[0]);
  if (imu_pipe_[1] >= 0) close(imu_pipe_[1]);
  robot_.reset();
  act_.reset();
  if (d_) mj_deleteData(d_);
  if (m_) mj_deleteModel(m_);
}

void FakeRobot::Place(const robost_mpc::Vec12& q) {
  std::lock_guard<std::mutex> lock(mu_);
  int root = -1;
  for (int j = 0; j < m_->njnt && root < 0; ++j)
    if (m_->jnt_type[j] == mjJNT_FREE) root = m_->jnt_qposadr[j];
  for (int j = 0; j < 12; ++j) d_->qpos[qadr_[size_t(j)]] = q(j);
  mj_kinematics(m_, d_);
  const int terrain = mj_name2id(m_, mjOBJ_BODY, "terrain");
  double lowest = 1e9;
  for (int g = 0; g < m_->ngeom; ++g) {
    const int b = m_->geom_bodyid[g];
    if (b == 0 || b == terrain || !(m_->geom_contype[g] || m_->geom_conaffinity[g])) continue;
    const Eigen::Map<const Eigen::Matrix<mjtNum, 3, 3, Eigen::RowMajor>> R(d_->geom_xmat + 9 * g);
    const Eigen::Vector3d c = Eigen::Map<const Eigen::Vector3d>(d_->geom_xpos + 3 * g) +
                              R * Eigen::Map<const Eigen::Vector3d>(m_->geom_aabb + 6 * g);
    const Eigen::Vector3d half = R.cwiseAbs() * Eigen::Map<const Eigen::Vector3d>(m_->geom_aabb + 6 * g + 3);
    lowest = std::min(lowest, c.z() - half.z());
  }
  d_->qpos[root + 2] -= lowest - 0.002;
  mju_zero(d_->qvel, m_->nv);
  mj_forward(m_, d_);
}

void FakeRobot::Start(int cpu) {
  thread_ = std::thread([this, cpu] { Run(cpu); });
}

void FakeRobot::Stop() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
}

std::unique_ptr<Bridge> FakeRobot::MakeBridge(int board) {
  return std::make_unique<FakeBridge>(this, board);
}

int FakeRobot::TakeImuFd() {
  const int fd = imu_pipe_[0];
  imu_pipe_[0] = -1;
  return fd;
}

robost_mpc::Vec3 FakeRobot::base_pos() const {
  std::lock_guard<std::mutex> lock(mu_);
  return robot_->Read().pos;
}

void FakeRobot::Register(FakeBridge* b) {
  std::lock_guard<std::mutex> lock(bridges_mu_);
  bridges_.push_back(b);
}

void FakeRobot::Unregister(FakeBridge* b) {
  std::lock_guard<std::mutex> lock(bridges_mu_);
  bridges_.erase(std::remove(bridges_.begin(), bridges_.end(), b), bridges_.end());
}

spine_frame_t FakeRobot::StatusFrame(const Motor& mt) const {
  can_frame f{};
  const uint16_t extra = uint16_t((mt.mode & 3) << 14 | mt.id);  // no fault bits
  f.can_id = robstride::MakeId(robstride::type::kOperationStatus, extra, robstride::kHostId) |
             CAN_EFF_FLAG;
  f.can_dlc = 8;
  const robstride::Range& r = mt.range;
  PutU16Be(f.data + 0, ToU16((mt.raw / r.pos + 1.0) * 0x7FFF));
  PutU16Be(f.data + 2, ToU16((mt.raw_vel / r.vel + 1.0) * 0x7FFF));
  PutU16Be(f.data + 4, ToU16((mt.raw_tau / r.torque + 1.0) * 0x7FFF));
  PutU16Be(f.data + 6, 300);  // 30.0 C
  return ToSpine(f);
}

bool FakeRobot::Receive(int board, int bus, const spine_frame_t& sf, spine_frame_t* reply) {
  if (!(sf.id & SPINE_ID_EXT) || sf.dlc < 8) return false;
  const uint32_t id = sf.id & SPINE_ID_MASK;
  const int type = int(id >> 24) & 0x1F;
  const uint16_t extra = uint16_t(id >> 8);
  const uint8_t device = uint8_t(id);
  std::lock_guard<std::mutex> lock(mu_);
  Motor* mt = nullptr;
  for (Motor& m : motors_)
    if (m.board == board && m.bus == bus && m.id == device) mt = &m;
  if (!mt) return false;  // nobody with that id on this bus
  const uint8_t* d = sf.data;
  const robstride::Range& r = mt->range;
  const int64_t now = NowNs();
  switch (type) {
    case robstride::type::kOperationControl:
      mt->last_frame_ns = now;
      if (mt->mode == 2) {
        mt->pos = (GetU16Be(d + 0) / double(0x7FFF) - 1.0) * r.pos;
        mt->vel = (GetU16Be(d + 2) / double(0x7FFF) - 1.0) * r.vel;
        mt->kp = GetU16Be(d + 4) / double(0xFFFF) * r.kp;
        mt->kd = GetU16Be(d + 6) / double(0xFFFF) * r.kd;
        mt->tau = (extra / double(0x7FFF) - 1.0) * r.torque;
      }
      break;
    case robstride::type::kEnable:
      mt->mode = 2;
      mt->kp = mt->kd = mt->tau = 0.0;
      mt->last_frame_ns = now;
      break;
    case robstride::type::kDisable:
      mt->mode = 0;
      break;
    case robstride::type::kWriteParameter: {
      const uint16_t index = uint16_t(d[0] | d[1] << 8);
      if (index == robstride::param::kCanTimeout)
        mt->can_timeout = uint32_t(d[4]) | uint32_t(d[5]) << 8 | uint32_t(d[6]) << 16 |
                          uint32_t(d[7]) << 24;
      mt->last_frame_ns = now;
      break;
    }
    case robstride::type::kReadParameter: {
      can_frame f{};
      f.can_id = robstride::MakeId(robstride::type::kReadParameter, mt->id, robstride::kHostId) |
                 CAN_EFF_FLAG;
      f.can_dlc = 8;
      f.data[0] = d[0];
      f.data[1] = d[1];
      *reply = ToSpine(f);
      return true;
    }
    default:
      return false;
  }
  *reply = StatusFrame(*mt);
  return true;
}

void FakeRobot::Run(int cpu) {
  MakeRealtime("fake", cpu, 0);
  int64_t next = NowNs();
  while (!stop_) {
    Step();
    WriteImu();
    {
      std::lock_guard<std::mutex> lock(bridges_mu_);
      for (FakeBridge* b : bridges_) b->Service();
    }
    next += 1000000;
    const int64_t now = NowNs();
    if (next < now - 20000000) next = now;  // fell far behind: do not race to catch up
    SleepUntilNs(next);
  }
}

void FakeRobot::Step() {
  std::lock_guard<std::mutex> lock(mu_);
  const int64_t now = NowNs();
  const robost_mpc::KneeLinkage& knee = act_->knee();
  robost_mpc::Vec12 tau = robost_mpc::Vec12::Zero();
  for (Motor& mt : motors_) {
    const int j = mt.joint;
    if (mt.mode == 2 && mt.can_timeout > 0 &&
        now - mt.last_frame_ns > int64_t(mt.can_timeout) * 50000)  // 20000 = 1 s
      mt.mode = 0;  // the motor's CAN timeout: back to reset, no torque
    const double q = d_->qpos[qadr_[size_t(j)]], qd = d_->qvel[dof_[size_t(j)]];
    const bool calf = j % 3 == 2;
    const double rel = calf ? knee.MotorRel(q) : q;
    const double ratio = calf ? knee.Ratio(q) : 1.0;
    mt.raw = mt.offset + mt.dir * rel;
    mt.raw_vel = mt.dir * ratio * qd;
    double tm = 0.0;
    if (mt.mode == 2)
      tm = std::clamp(mt.tau + mt.kp * (mt.pos - mt.raw) + mt.kd * (mt.vel - mt.raw_vel),
                      -mt.range.torque, mt.range.torque);
    mt.raw_tau = tm;
    tau(j) = mt.dir * ratio * tm;
  }
  act_->PreStep(d_);
  mj_step1(m_, d_);
  act_->Apply(d_, tau);
  mj_step2(m_, d_);
}

void FakeRobot::WriteImu() {
  ImuSample s;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const mjtNum* qp = d_->qpos + root_qpos_;
    const mjtNum* qv = d_->qvel + root_dof_;
    const Eigen::Matrix3d R = Eigen::Quaterniond(qp[3], qp[4], qp[5], qp[6]).toRotationMatrix();
    const Eigen::Matrix3d& B = cfg_.imu.to_body;  // body <- sensor
    Eigen::Matrix3d R_ws = R * B;                 // sensor -> world (z up)
    R_ws = R_ws * cfg_.imu.quat_axes.transpose();  // the quaternion's own body axes
    if (cfg_.imu.world_z_down) R_ws = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal() * R_ws;
    if (cfg_.imu.quat_world_to_sensor) R_ws.transposeInPlace();
    s.quat = Eigen::Quaterniond(R_ws);
    const Eigen::Vector3d w_body(qv[3], qv[4], qv[5]);  // free joint: body axes
    const mjtNum* acc = d_->qacc + root_dof_;
    const Eigen::Vector3d a_world(acc[0], acc[1], acc[2]);
    const Eigen::Vector3d f_body = R.transpose() * (a_world + Eigen::Vector3d(0.0, 0.0, 9.81));
    s.gyro = B.transpose() * w_body;
    s.acc = B.transpose() * f_body;
  }
  for (int i = 0; i < 3; ++i) {
    s.gyro(i) += 0.003 * gauss_(rng_);
    s.acc(i) += 0.05 * gauss_(rng_);
  }
  s.stamp = imu_stamp_++;
  const std::vector<uint8_t> frame = imu_codec_.Encode(s);
  const ssize_t n = write(imu_pipe_[1], frame.data(), frame.size());
  (void)n;  // pipe full: dropped, as a lost serial frame
}

}  // namespace robot
