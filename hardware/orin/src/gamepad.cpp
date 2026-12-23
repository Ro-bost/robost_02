#include "gamepad.hpp"

#include <fcntl.h>
#include <linux/input.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "rt.hpp"

namespace robot {
namespace {

constexpr int kLongBits = 8 * sizeof(unsigned long);
bool TestBit(const unsigned long* bits, int bit) {
  return (bits[bit / kLongBits] >> (bit % kLongBits)) & 1UL;
}

bool LooksLikePad(int fd) {
  unsigned long keys[KEY_MAX / kLongBits + 1] = {0}, abs[ABS_MAX / kLongBits + 1] = {0};
  if (ioctl(fd, EVIOCGBIT(EV_KEY, sizeof keys), keys) < 0) return false;
  if (ioctl(fd, EVIOCGBIT(EV_ABS, sizeof abs), abs) < 0) return false;
  return TestBit(keys, BTN_SOUTH) && TestBit(abs, ABS_X) && TestBit(abs, ABS_Y);
}

}  // namespace

std::string EvdevPad::FindDevice() {
  for (int i = 0; i < 64; ++i) {
    const std::string path = "/dev/input/event" + std::to_string(i);
    const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) continue;
    const bool pad = LooksLikePad(fd);
    close(fd);
    if (pad) return path;
  }
  return "";
}

EvdevPad::EvdevPad(const PadConfig& cfg) : cfg_(cfg) { Open(); }

EvdevPad::~EvdevPad() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  Close();
}

bool EvdevPad::Open() {
  path_ = cfg_.device == "auto" ? FindDevice() : cfg_.device;
  if (path_.empty()) return false;
  fd_ = open(path_.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd_ < 0) return false;
  char name[128] = "?";
  ioctl(fd_, EVIOCGNAME(sizeof name), name);
  name_ = name;
  for (int code : {cfg_.lx, cfg_.ly, cfg_.rx, cfg_.ry, cfg_.lt, cfg_.rt}) {
    if (code < 0 || code >= 64) continue;
    input_absinfo info{};
    if (ioctl(fd_, EVIOCGABS(code), &info) == 0 && info.maximum > info.minimum) {
      axis_[code].min = info.minimum;
      axis_[code].max = info.maximum;
    }
  }
  std::lock_guard<std::mutex> lock(mu_);
  state_ = GamepadState{};
  state_.connected = true;
  return true;
}

void EvdevPad::Close() {
  if (fd_ >= 0) close(fd_);
  fd_ = -1;
  std::lock_guard<std::mutex> lock(mu_);
  state_ = GamepadState{};  // connected = false: zero command
}

void EvdevPad::Start(int cpu) {
  thread_ = std::thread([this, cpu] { Run(cpu); });
}

void EvdevPad::Run(int cpu) {
  MakeRealtime("pad", cpu, 0);
  int64_t next_try = 0;
  input_event ev[64];
  while (!stop_) {
    if (fd_ < 0) {
      if (NowNs() >= next_try) {
        next_try = NowNs() + 1000000000;
        if (Open()) std::printf("pad: %s (%s)\n", name_.c_str(), path_.c_str());
      }
      SleepNs(100000000);
      continue;
    }
    pollfd p{fd_, POLLIN, 0};
    if (poll(&p, 1, 100) <= 0) continue;
    const ssize_t n = read(fd_, ev, sizeof ev);
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) continue;
      std::printf("pad: lost %s\n", path_.c_str());
      Close();
      continue;
    }
    std::lock_guard<std::mutex> lock(mu_);
    GamepadState& s = state_;
    for (size_t i = 0; i < size_t(n) / sizeof(input_event); ++i) {
      const input_event& e = ev[i];
      if (echo_ && (e.type == EV_KEY || e.type == EV_ABS))
        std::printf("  %s code %3d value %6d\n", e.type == EV_KEY ? "key" : "abs", e.code, e.value);
      if (e.type == EV_KEY) {
        const bool on = e.value != 0;
        if (e.code == cfg_.a) s.a = on;
        else if (e.code == cfg_.b) s.b = on;
        else if (e.code == cfg_.x) s.x = on;
        else if (e.code == cfg_.y) s.y = on;
        else if (e.code == cfg_.lb) s.lb = on;
        else if (e.code == cfg_.rb) s.rb = on;
        else if (e.code == cfg_.view) s.view = on;
        else if (e.code == cfg_.menu) s.menu = on;
      } else if (e.type == EV_ABS && e.code < 64) {
        const Axis& a = axis_[e.code];
        const double u = double(e.value - a.min) / double(a.max - a.min);  // 0..1
        const double c = 2.0 * u - 1.0;                                     // -1..1
        if (e.code == cfg_.lx) s.lx = c;
        else if (e.code == cfg_.ly) s.ly = -c;  // evdev: down positive
        else if (e.code == cfg_.rx) s.rx = c;
        else if (e.code == cfg_.ry) s.ry = -c;
        else if (e.code == cfg_.lt) s.lt = u;
        else if (e.code == cfg_.rt) s.rt = u;
        else if (e.code == cfg_.hat_x) s.dpad_left = e.value < 0, s.dpad_right = e.value > 0;
        else if (e.code == cfg_.hat_y) s.dpad_up = e.value < 0, s.dpad_down = e.value > 0;
      }
    }
  }
}

GamepadState EvdevPad::Get() {
  // The control thread never waits for the pad thread: busy -> the state of the last call.
  std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
  if (lock.owns_lock()) cached_ = state_;
  return cached_;
}

std::string EvdevPad::Describe() const {
  if (fd_ < 0) return "no pad yet (" + (cfg_.device == "auto" ? std::string("searching") : cfg_.device) + ")";
  return name_ + " (" + path_ + ")";
}

// ---------------------------------------------------------------------------- keyboard

namespace {
termios g_saved_tty;
bool g_tty_saved = false;
void RestoreTty() {
  if (g_tty_saved) tcsetattr(STDIN_FILENO, TCSANOW, &g_saved_tty);
}
}  // namespace

KeyboardPad::KeyboardPad() {
  if (!isatty(STDIN_FILENO)) return;
  termios t;
  if (tcgetattr(STDIN_FILENO, &t) != 0) return;
  if (!g_tty_saved) {
    g_saved_tty = t;
    g_tty_saved = true;
    std::atexit(RestoreTty);
  }
  t.c_lflag &= tcflag_t(~(ICANON | ECHO));  // keys one by one, Ctrl+C still signals
  t.c_cc[VMIN] = 0;
  t.c_cc[VTIME] = 0;
  ok_ = tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0;
}

KeyboardPad::~KeyboardPad() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  RestoreTty();
}

void KeyboardPad::Start(int cpu) {
  if (ok_) thread_ = std::thread([this, cpu] { Run(cpu); });
}

void KeyboardPad::Run(int cpu) {
  MakeRealtime("keys", cpu, 0);
  while (!stop_) {
    pollfd p{STDIN_FILENO, POLLIN, 0};
    if (poll(&p, 1, 50) <= 0) continue;
    char buf[32];
    const ssize_t n = read(STDIN_FILENO, buf, sizeof buf);
    const int64_t now = NowNs();
    std::lock_guard<std::mutex> lock(mu_);
    for (ssize_t i = 0; i < n; ++i) {
      const char c = buf[i];
      const bool big = c >= 'A' && c <= 'Z';
      switch (big ? char(c - 'A' + 'a') : c) {
        case 'w': t_fwd_ = now; gain_ = big ? 1.0 : 0.6; break;
        case 's': t_back_ = now; gain_ = big ? 1.0 : 0.6; break;
        case 'a': t_left_ = now; gain_ = big ? 1.0 : 0.6; break;
        case 'd': t_right_ = now; gain_ = big ? 1.0 : 0.6; break;
        case 'q': t_tl_ = now; gain_ = big ? 1.0 : 0.6; break;
        case 'e': t_tr_ = now; gain_ = big ? 1.0 : 0.6; break;
        case '\n': case '\r': t_a_ = now; break;
        case 0x7f: case 0x08: t_b_ = now; break;
        case 'g': t_y_ = now; break;
        case ' ': case 'x': t_stop_ = now; break;  // x as in the simulator's viewer
        default: break;
      }
    }
  }
}

GamepadState KeyboardPad::Get() {
  const int64_t now = NowNs();
  std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
  if (!lock.owns_lock()) return cached_;  // never wait for the key thread
  auto held = [&](int64_t t, int64_t ms) { return t > 0 && now - t < ms * 1000000; };
  GamepadState s;
  s.connected = ok_;
  const double g = gain_;
  s.ly = (held(t_fwd_, 250) ? g : 0.0) - (held(t_back_, 250) ? g : 0.0);
  s.lx = (held(t_right_, 250) ? g : 0.0) - (held(t_left_, 250) ? g : 0.0);
  s.rx = (held(t_tr_, 250) ? g : 0.0) - (held(t_tl_, 250) ? g : 0.0);
  s.a = held(t_a_, 150);
  s.b = held(t_b_, 150);
  s.y = held(t_y_, 150);
  s.lb = s.rb = held(t_stop_, 150);
  cached_ = s;
  return s;
}

// ---------------------------------------------------------------------------- combined

PadInput::PadInput(const PadConfig& cfg, int cpu, bool keyboard) {
  pad_ = std::make_unique<EvdevPad>(cfg);
  pad_->Start(cpu);
  if (keyboard) {
    keys_ = std::make_unique<KeyboardPad>();
    if (keys_->ok()) keys_->Start(cpu);
    else keys_.reset();
  }
}

GamepadState PadInput::Get() {
  const GamepadState p = pad_->Get();
  if (keys_) {
    const GamepadState k = keys_->Get();
    const bool active = k.lx != 0.0 || k.ly != 0.0 || k.rx != 0.0 || k.a || k.b || k.y || k.lb;
    if (active || !p.connected) return k;
  }
  return p;
}

std::string PadInput::Describe() const {
  return pad_->Describe() + (keys_ ? " + keyboard" : "");
}

ScriptPad::ScriptPad(const std::string& path)
    : path_(path), script_(robost_mpc::PadScript::Load(path)) {}

GamepadState ScriptPad::Get() {
  const int64_t now = NowNs();
  if (t0_ < 0) t0_ = now;
  return script_.At(double(now - t0_) * 1e-9);
}

}  // namespace robot
