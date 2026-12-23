#include "motors.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace robot {
namespace {

double PyMod(double x, double y) { return x - y * std::floor(x / y); }  // Python's %

}  // namespace

std::pair<double, double> JointRange(int leg, int part) {
  const bool right = leg == 0 || leg == 2;  // FR, RR
  switch (part) {
    case 0: return right ? std::make_pair(-2.37365, 0.80285) : std::make_pair(-0.80285, 2.37365);
    case 1: return {-2.61799, 2.61799};
    default: return {-2.53073, -0.87266};
  }
}

std::string Motors::Name(int j) {
  return std::string(kLegNames[j / 3]) + "." + kPartNames[j % 3];
}

Motors::Motors(const RobotConfig& cfg, const robost_mpc::KneeLinkage& knee) : knee_(knee) {
  std::memset(lookup_, -1, sizeof lookup_);
  for (int j = 0; j < kMotors; ++j) {
    const int leg = j / 3, part = j % 3;
    cfg_[j] = cfg.motor[leg][part];
    board_[j] = cfg.board[leg];
    bus_[j] = cfg.bus[leg];
    range_[j] = robstride::ModelRange(cfg_[j].model);
    const auto r = JointRange(leg, part);
    center_rel_[j] = JointToRel(j, 0.5 * (r.first + r.second));
    lookup_[board_[j]][bus_[j]][cfg_[j].id] = int16_t(j);
    on_[board_[j]][bus_[j]].push_back(j);
  }
  for (int b = 0; b < 2; ++b)
    for (int bus = 0; bus < 2; ++bus)
      if (on_[b][bus].size() > SPINE_SLOTS)
        throw std::runtime_error("config: more than 4 motors on board " + std::to_string(b) +
                                 " bus " + std::to_string(bus));
}

double Motors::RawToRel(int j, double raw) const {
  const double rel = cfg_[j].dir * (raw - cfg_[j].offset);
  const double c = center_rel_[j];
  return c + PyMod(rel - c + M_PI, 2.0 * M_PI) - M_PI;
}

double Motors::RelToJoint(int j, double rel) const {
  return j % 3 == 2 ? knee_.FromMotorRel(rel) : rel;
}

double Motors::JointToRel(int j, double q) const {
  return j % 3 == 2 ? knee_.MotorRel(q) : q;
}

double Motors::OffsetFor(int j, double raw, double q) const {
  return raw - cfg_[j].dir * JointToRel(j, q);
}

void Motors::JointState(Vec12* q, Vec12* qd, Vec12* tau) const {
  for (int j = 0; j < kMotors; ++j) {
    const MotorState& s = state_[j];
    const double qj = RelToJoint(j, RawToRel(j, s.pos));
    const double r = j % 3 == 2 ? knee_.Ratio(qj) : 1.0;
    (*q)(j) = qj;
    (*qd)(j) = cfg_[j].dir * s.vel / r;
    (*tau)(j) = cfg_[j].dir * s.torque * r;
  }
}

can_frame Motors::Mit(int j, const MotorCommand& f) const {
  const MotorState& s = state_[j];
  const int d = cfg_[j].dir;
  robstride::MitCommand c;
  c.pos = s.pos + d * (f.pos(j) - RawToRel(j, s.pos));
  c.vel = d * f.vel(j);
  c.kp = f.kp(j);
  c.kd = f.kd(j);
  c.torque = d * f.tau(j);
  return robstride::EncodeMit(cfg_[j].id, c, range_[j]);
}

can_frame Motors::Passive(int j) const {
  robstride::MitCommand c;
  c.pos = state_[j].pos;
  return robstride::EncodeMit(cfg_[j].id, c, range_[j]);
}

can_frame Motors::Damp(int j, double kd) const {
  robstride::MitCommand c;
  c.pos = state_[j].pos;
  c.kd = kd;
  return robstride::EncodeMit(cfg_[j].id, c, range_[j]);
}

void Motors::Age() {
  for (auto& s : state_)
    if (s.age < (1 << 20)) ++s.age;
}

int Motors::Decode(int board, const spine_reply_t& r) {
  int n = 0;
  for (int bus = 0; bus < SPINE_BUSES; ++bus)
    for (int i = 0; i < r.count[bus] && i < SPINE_SLOTS; ++i) {
      const can_frame f = FromSpine(r.frames[bus][i]);
      uint8_t device = 0;
      const robstride::Reply kind = robstride::Peek(f, &device);
      const int j = kind == robstride::Reply::kOther ? -1 : lookup_[board][bus][device];
      if (j < 0) {
        ++other_frames_;
        continue;
      }
      MotorState& s = state_[j];
      if (kind == robstride::Reply::kFault) {
        s.fault_frame = true;
        continue;
      }
      robstride::Status st;
      robstride::Decode(f, &device, &st, &range_[j]);
      s.pos = st.pos;
      s.vel = st.vel;
      s.torque = st.torque;
      s.temp = st.temp;
      s.flags = st.flags;
      s.mode = uint8_t(((f.can_id & CAN_EFF_MASK) >> 22) & 0x3);  // id bits 23..22
      s.age = 0;
      ++s.replies;
      ++n;
    }
  return n;
}

}  // namespace robot
