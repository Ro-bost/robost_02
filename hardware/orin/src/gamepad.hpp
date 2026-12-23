// Pad input for the teleop (robost_mpc/teleop.hpp): an Xbox-style pad through Linux evdev,
// the ssh terminal's keyboard as a stand-in, or a recorded pad script (--fake runs).
//
// Keyboard (terminal):  w / s  forward / back     a / d  left / right     q / e  turn
//                       capitals: full stick      Enter  A (stand up)     Backspace  B (sit,
//                       then lie down)            g  Y (next gait)        space or x  LB+RB (e-stop)
#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

#include "config.hpp"
#include "robost_mpc/gamepad.hpp"

namespace robot {

using robost_mpc::GamepadState;

class PadSource {
 public:
  virtual ~PadSource() = default;
  virtual GamepadState Get() = 0;  // the latest state; connected = false while lost
  virtual std::string Describe() const = 0;
};

// One evdev device (/dev/input/eventN; "auto": the first with a south button and a left
// stick). Reconnects by itself after the pad drops out (Bluetooth).
class EvdevPad : public PadSource {
 public:
  explicit EvdevPad(const PadConfig& cfg);
  ~EvdevPad() override;
  void Start(int cpu);
  GamepadState Get() override;
  std::string Describe() const override;
  // Raw events go to stdout too (pad_test).
  void set_echo(bool on) { echo_ = on; }
  static std::string FindDevice();  // "" when none

 private:
  void Run(int cpu);
  bool Open();
  void Close();

  PadConfig cfg_;
  int fd_ = -1;
  std::string path_, name_;
  struct Axis { int min = -32768, max = 32767; };
  Axis axis_[64];
  std::thread thread_;
  std::atomic<bool> stop_{false}, echo_{false};
  mutable std::mutex mu_;
  GamepadState state_;
  GamepadState cached_;  // Get(): the last state it could read
};

// The terminal's keys (stdin must be a terminal). Restores the terminal when destroyed.
class KeyboardPad : public PadSource {
 public:
  KeyboardPad();
  ~KeyboardPad() override;
  void Start(int cpu);
  GamepadState Get() override;
  std::string Describe() const override { return "keyboard (ssh terminal)"; }
  bool ok() const { return ok_; }

 private:
  void Run(int cpu);
  bool ok_ = false;
  std::thread thread_;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  // last key time [ns] per control
  int64_t t_fwd_ = 0, t_back_ = 0, t_left_ = 0, t_right_ = 0, t_tl_ = 0, t_tr_ = 0;
  int64_t t_a_ = 0, t_b_ = 0, t_y_ = 0, t_stop_ = 0;
  double gain_ = 0.6;
  GamepadState cached_;
};

// Pad from an evdev device while it is connected, from the keyboard otherwise.
class PadInput : public PadSource {
 public:
  PadInput(const PadConfig& cfg, int cpu, bool keyboard);
  GamepadState Get() override;
  std::string Describe() const override;

 private:
  std::unique_ptr<EvdevPad> pad_;
  std::unique_ptr<KeyboardPad> keys_;
};

// A pad script (rows "t,lx,ly,rx,ry,a,b,y,lb,rb") played from the first Get().
class ScriptPad : public PadSource {
 public:
  explicit ScriptPad(const std::string& path);
  GamepadState Get() override;
  std::string Describe() const override { return "pad script " + path_; }
  double last_time() const { return script_.last_time(); }

 private:
  std::string path_;
  robost_mpc::PadScript script_;
  int64_t t0_ = -1;
};

}  // namespace robot
