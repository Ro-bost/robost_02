// --fake: the robot simulated in MuJoCo behind the hardware's own interfaces, so the whole
// program runs without the robot (on the PC or the Jetson):
//
//   bridges  the firmware's spine_core.c behind each Bridge, with simulated CAN buses
//   motors   12 RobStride motors: MIT frames decoded from their u16 fields and run as the
//            motor does (PD on its own encoder at 1 kHz), enable / disable, run mode and CAN
//            timeout parameters, status replies quantized like the real ones; direction and
//            zero offset per motor from robot.conf
//   IMU      EBIMU binary frames at 1 kHz through a pipe, into the real reader
//   physics  1 kHz in real time on its own thread, with the simulation's actuator model
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include <mujoco/mujoco.h>

#include "config.hpp"
#include "imu_ebimu.hpp"
#include "robost_mpc/actuator_model.hpp"
#include "robost_mpc/mujoco_robot.hpp"
#include "robstride.hpp"
#include "spine_link.hpp"

namespace robot {

// Zero offsets the fake motors use: robot.conf's, and made-up ones where it has none yet
// (uncalibrated legs), which the program then also takes in --fake runs.
std::array<double, 12> FakeOffsets(const RobotConfig& cfg);

class FakeBridge;

class FakeRobot {
 public:
  FakeRobot(const RobotConfig& cfg, const std::array<double, 12>& offsets);
  ~FakeRobot();
  FakeRobot(const FakeRobot&) = delete;
  FakeRobot& operator=(const FakeRobot&) = delete;

  // At rest on the floor with the joints at `q` (controller order).
  void Place(const robost_mpc::Vec12& q);
  void Start(int cpu);
  void Stop();
  std::unique_ptr<Bridge> MakeBridge(int board);
  // Read end of the IMU pipe (whoever takes it closes it).
  int TakeImuFd();
  robost_mpc::Vec3 base_pos() const;

 private:
  friend class FakeBridge;
  struct Motor {
    int joint = 0, board = 0, bus = 0;
    uint8_t id = 0;
    robstride::Range range{};
    int dir = 1;
    double offset = 0.0;
    int mode = 0;               // 0 reset, 2 running
    uint32_t can_timeout = 0;   // 0x7028 (20000 = 1 s)
    int64_t last_frame_ns = 0;
    double pos = 0, vel = 0, kp = 0, kd = 0, tau = 0;  // MIT command held
    double raw = 0, raw_vel = 0, raw_tau = 0;          // what it measures
  };
  // One CAN frame to the motors on (board, bus): true with the answering frame in *reply.
  bool Receive(int board, int bus, const spine_frame_t& f, spine_frame_t* reply);
  spine_frame_t StatusFrame(const Motor& mt) const;
  void Run(int cpu);
  void Step();
  void WriteImu();
  void Register(FakeBridge* b);
  void Unregister(FakeBridge* b);

  RobotConfig cfg_;
  mjModel* m_ = nullptr;
  mjData* d_ = nullptr;
  std::unique_ptr<robost_mpc::MujocoRobot> robot_;
  std::unique_ptr<robost_mpc::ActuatorModel> act_;
  std::array<int, 12> qadr_{}, dof_{};
  int root_qpos_ = 0, root_dof_ = 0;
  std::array<Motor, 12> motors_;
  mutable std::mutex mu_;  // motors_, d_
  std::mutex bridges_mu_;
  std::vector<FakeBridge*> bridges_;
  int imu_pipe_[2] = {-1, -1};
  EbimuParser imu_codec_;
  std::mt19937 rng_{7};
  std::normal_distribution<double> gauss_{0.0, 1.0};
  uint16_t imu_stamp_ = 0;
  std::thread thread_;
  std::atomic<bool> stop_{false};
};

}  // namespace robot
