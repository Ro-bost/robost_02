#include "robost_mpc/teleop.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace robost_mpc {

CommandLimits LimitsFor(const std::string& hip_motor, const std::string& gait) {
  CommandLimits l;
  // Grid results (runs/mpc/sweep_grid_v2, sweep_grid_walk08, sweep_grid_hip06m). RS02 hips
  // bind on lateral and turning commands (17 N m peak, 6 N m rated); RS06 hips (36 / 11 N m,
  // +0.86 kg) roughly double the passing region.
  const bool rs06 = hip_motor == "rs06";
  if (hip_motor != "rs02" && !rs06) throw std::runtime_error("hip motor: rs02 or rs06");
  if (gait == "walk") {
    // RS06 walk: provisional (hip06m grid: vy 0.2 or yaw 0.5 alone pass; both together not).
    if (rs06) l = {0.4, 0.4, 0.2, 0.5};
    // RS02 walk: hip-bound. Grid passes (sweep_walk_rs02lim*): |vx| <= 0.3 with vy 0.05 and
    // yaw 0.15, vy 0.05 with yaw 0.225 at standstill; vy 0.1 with any forward speed, and vy
    // 0.05 with yaw 0.3, hit the hip limits.
    else l = {0.3, 0.3, 0.05, 0.2};
  } else {  // trot (and anything else: the trot range)
    if (rs06) l = {1.0, 0.4, 0.4, 0.8};
    else l = {0.8, 0.4, 0.2, 0.5};
  }
  return l;
}

namespace {

double Expo(double x, double e) { return (1.0 - e) * x + e * x * x * x; }

// 1-D dead zone, rescaled so the output still reaches 1.
double Dead(double x, double dz) {
  const double a = std::abs(x);
  if (a <= dz) return 0.0;
  return std::copysign(std::min(1.0, (a - dz) / (1.0 - dz)), x);
}

}  // namespace

Command ShapeCommand(const GamepadState& pad, const CommandLimits& lim, const ShaperParams& p) {
  Command c;
  if (!pad.connected) return c;
  // Left stick: radial dead zone so a diagonal push does not snap to an axis.
  double sx = pad.ly, sy = -pad.lx;  // forward, left
  const double r = std::hypot(sx, sy);
  if (r <= p.deadzone) {
    sx = sy = 0.0;
  } else {
    const double scale = std::min(1.0, (r - p.deadzone) / (1.0 - p.deadzone)) / r;
    sx *= scale;
    sy *= scale;
  }
  sx = Expo(sx, p.expo);
  sy = Expo(sy, p.expo);
  const double sw = Expo(Dead(-pad.rx, p.deadzone), p.expo);  // left turn positive
  c.vx = sx >= 0.0 ? sx * lim.vx_fwd : sx * lim.vx_back;
  c.vy = sy * lim.vy;
  const double vx_max = c.vx >= 0.0 ? lim.vx_fwd : lim.vx_back;
  const double drop = vx_max > 0.0 ? lim.wz_speed_drop * std::abs(c.vx) / vx_max : 0.0;
  c.yaw_rate = sw * lim.wz * (1.0 - drop);
  return c;
}

Teleop::Teleop(std::string hip_motor, std::vector<std::string> gaits, bool standing_start,
               ShaperParams shaper)
    : hip_motor_(std::move(hip_motor)), gaits_(std::move(gaits)), shaper_(shaper),
      mode_(standing_start ? Mode::kWalk : Mode::kDamp) {
  if (gaits_.empty()) throw std::runtime_error("teleop: no walking gaits");
  LimitsFor(hip_motor_, gaits_[0]);  // validates the hip motor name
}

const char* Teleop::ModeName(Mode m) {
  switch (m) {
    case Mode::kDamp: return "lying (damped)";
    case Mode::kStandUp: return "standing up";
    case Mode::kWalk: return "walking";
    case Mode::kSitDown: return "sitting down";
    case Mode::kSit: return "sitting (held)";
    case Mode::kRise: return "rising";
    case Mode::kLieDown: return "lying down";
    case Mode::kEStop: return "E-STOP (damped)";
  }
  return "?";
}

Teleop::Output Teleop::Update(const GamepadState& pad, bool standing_still) {
  Output out;
  auto pressed = [&](bool now, bool before) { return pad.connected && now && !before; };
  const bool estop = pad.connected && pad.lb && pad.rb && !(prev_.lb && prev_.rb);
  const bool a = pressed(pad.a, prev_.a), b = pressed(pad.b, prev_.b);
  if (estop) {
    mode_ = Mode::kEStop;
    out.event = Event::kEStop;
  } else if (a && (mode_ == Mode::kDamp || mode_ == Mode::kEStop)) {
    mode_ = Mode::kStandUp;
    out.event = Event::kStandUp;
  } else if (a && mode_ == Mode::kSit) {
    mode_ = Mode::kRise;
    out.event = Event::kRise;
  } else if (b && mode_ == Mode::kWalk && standing_still) {
    mode_ = Mode::kSitDown;
    out.event = Event::kSitDown;
  } else if (b && mode_ == Mode::kSit) {
    mode_ = Mode::kLieDown;
    out.event = Event::kLieDown;
  } else if (pressed(pad.y, prev_.y)) {
    gait_index_ = (gait_index_ + 1) % gaits_.size();
    out.event = Event::kGait;
  }
  prev_ = pad;
  out.mode = mode_;
  out.gait = gait();
  if (mode_ == Mode::kWalk) out.cmd = ShapeCommand(pad, limits(), shaper_);
  return out;
}

void Teleop::PostureDone() {
  if (mode_ == Mode::kStandUp || mode_ == Mode::kRise) mode_ = Mode::kWalk;
  else if (mode_ == Mode::kSitDown) mode_ = Mode::kSit;
  else if (mode_ == Mode::kLieDown) mode_ = Mode::kDamp;
}

bool Teleop::moving() const {
  return mode_ == Mode::kStandUp || mode_ == Mode::kRise || mode_ == Mode::kSitDown ||
         mode_ == Mode::kLieDown;
}

}  // namespace robost_mpc
