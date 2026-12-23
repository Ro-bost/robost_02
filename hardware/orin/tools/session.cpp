#include "session.hpp"

#include <cstdio>
#include <stdexcept>

#include "rt.hpp"

namespace robot {

std::vector<int> ParseLegs(const std::string& s) {
  if (s == "all") return {0, 1, 2, 3};
  for (int leg = 0; leg < kLegs; ++leg)
    if (s == kLegNames[leg]) return {leg};
  throw std::runtime_error("--leg wants FR, FL, RR, RL or all, not '" + s + "'");
}

Bench::Bench(const RobotConfig& cfg, bool fake, const std::vector<int>& legs)
    : cfg_(cfg), legs_(legs) {
  knee_ = std::make_unique<robost_mpc::KneeLinkage>(cfg.knee_csv);
  motors_ = std::make_unique<Motors>(cfg, *knee_);
  std::array<bool, 2> use = {false, false};
  for (int leg : legs) {
    use[size_t(cfg.board[leg])] = true;
    for (int p = 0; p < 3; ++p) joints_.push_back(3 * leg + p);
  }
  if (fake) {
    fake_ = std::make_unique<FakeRobot>(cfg, FakeOffsets(cfg));
    robost_mpc::Vec12 q;
    for (int leg = 0; leg < 4; ++leg) q.segment<3>(3 * leg) << 0.0, 0.9, -2.2;
    fake_->Place(q);
    fake_->Start(-1);
  }
  hw_ = std::make_unique<Hardware>(cfg, fake_.get(), use);
  hw_->CheckBoards();
}

Bench::~Bench() {
  try {
    if (enabled_) {
      const std::string on = hw_->Disable(*motors_, joints_);
      if (!on.empty())
        std::fprintf(stderr, "warning: not confirmed off: %s (bridge watchdog: off within 2 s)\n",
                     on.c_str());
      else
        hw_->Disarm();
    } else {
      hw_->Disarm();
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "shutdown: %s\n", e.what());
  }
  hw_.reset();  // the fake bridges before the fake robot
  fake_.reset();
}

void Bench::EnableAll() {
  hw_->LoadSafeFrames(*motors_, joints_, cfg_.damp_kd);
  hw_->Configure(*motors_, joints_, cfg_.can_timeout_raw);
  enabled_ = true;  // Enable() switches off what it enabled when it fails; Disable is harmless
  hw_->Enable(*motors_, joints_);
}

int Bench::Poll() {
  Outbox out;
  for (int j : joints_) out.Add(*motors_, j, motors_->Passive(j));
  motors_->Age();
  return hw_->Exchange(*motors_, out, cfg_.reply_deadline_us);
}

std::string Bench::Check(double stale_ms, double hz) const {
  for (int j : joints_) {
    const MotorState& s = motors_->state(j);
    if (s.age > std::max(1.0, stale_ms * 1e-3 * hz))
      return Hardware::Where(*motors_, j) + ": no reply";
    if (s.fault_frame) return Hardware::Where(*motors_, j) + ": fault report";
    if (s.flags & 0x1F) return Hardware::Where(*motors_, j) + ": fault flags";
    if (enabled_ && s.mode != 2) return Hardware::Where(*motors_, j) + ": left run mode";
  }
  return "";
}

}  // namespace robot
