// The 12 leg motors behind the two bridges: where each one is (board, bus, CAN id), its
// calibration (direction, zero offset), joint <-> motor conversion, the frames for it and
// the decoding of its replies. Joint index j = 3 * leg + part (FR, FL, RR, RL x hip, thigh,
// calf), the controller's order.
//
// Calibration, as leg_test (transmission.py) did on the real leg:
//   relative angle  rel = dir * (raw - offset), wrapped into +-pi around the middle of the
//                   joint's range (the raw angle may come a turn off after a power cycle)
//   joint angle     q = rel (hip, thigh), q = knee.FromMotorRel(rel) (calf, four-bar)
//   MIT position    raw_now + dir * (rel_target - rel_now): the target in the turn the motor
//                   is in now
#pragma once

#include <linux/can.h>

#include <array>
#include <vector>

#include "config.hpp"
#include "robost_mpc/transmission.hpp"
#include "robstride.hpp"
#include "spine_link.hpp"
#include "spine_protocol.h"

namespace robot {

using robost_mpc::MotorCommand;
using robost_mpc::Vec12;

constexpr int kMotors = 12;

// URDF joint range [rad] of `part` on `leg` (the model's jnt_range).
std::pair<double, double> JointRange(int leg, int part);

struct MotorState {
  double pos = 0.0, vel = 0.0, torque = 0.0, temp = 0.0;  // raw, motor side
  uint8_t flags = 0;          // fault bits: 5 uncalibrated, 4 stall, 3 encoder, 2 temperature,
                              // 1 overcurrent, 0 undervoltage
  uint8_t mode = 0;           // 0 reset (disabled), 1 calibration, 2 running
  int age = 1 << 20;          // control periods since its last status reply
  bool fault_frame = false;   // it sent a fault report (type 21)
  long replies = 0;
};

class Motors {
 public:
  Motors(const RobotConfig& cfg, const robost_mpc::KneeLinkage& knee);

  int board(int j) const { return board_[j]; }
  int bus(int j) const { return bus_[j]; }
  uint8_t id(int j) const { return cfg_[j].id; }
  int dir(int j) const { return cfg_[j].dir; }
  double offset(int j) const { return cfg_[j].offset; }
  const robstride::Range& range(int j) const { return range_[j]; }
  bool calibrated(int j) const { return std::isfinite(cfg_[j].offset); }
  void SetOffset(int j, double offset) { cfg_[j].offset = offset; }
  static std::string Name(int j);  // "FR.hip"

  double CenterRel(int j) const { return center_rel_[j]; }
  double RawToRel(int j, double raw) const;
  double RelToJoint(int j, double rel) const;
  double JointToRel(int j, double q) const;
  // Offset that makes raw angle `raw` read as joint angle `q` (calibration).
  double OffsetFor(int j, double raw, double q) const;

  // Joint angles, speeds and torques from the latest replies (controller order).
  void JointState(Vec12* q, Vec12* qd, Vec12* tau) const;

  // MIT frame for joint j from the motor-side frame `f` (Transmission::ToMotor: relative
  // angles, direction +1), in the motor's own turn and direction.
  can_frame Mit(int j, const MotorCommand& f) const;
  can_frame Passive(int j) const;            // no torque: kp = kd = torque = 0
  can_frame Damp(int j, double kd) const;    // kp 0, kd [N m s/rad motor side], torque 0

  // Starts a control period: every state one period older.
  void Age();
  // The motors' status frames in a reply of `board`. Returns how many it carried.
  int Decode(int board, const spine_reply_t& r);
  const MotorState& state(int j) const { return state_[j]; }
  MotorState& state(int j) { return state_[j]; }
  long other_frames() const { return other_frames_; }

  // Joints on (board, bus).
  const std::vector<int>& on(int board, int bus) const { return on_[board][bus]; }

 private:
  std::array<MotorConfig, kMotors> cfg_;
  std::array<int, kMotors> board_{}, bus_{};
  std::array<robstride::Range, kMotors> range_{};
  std::array<double, kMotors> center_rel_{};
  std::array<MotorState, kMotors> state_;
  std::array<std::array<std::vector<int>, 2>, 2> on_;
  int16_t lookup_[2][2][256];  // (board, bus, CAN id) -> joint, -1 none
  const robost_mpc::KneeLinkage& knee_;
  long other_frames_ = 0;
};

}  // namespace robot
