// Gamepad state in the Xbox layout, independent of the input library: the viewer fills it
// from GLFW, the robot from evdev / SDL. Sticks are y-up and x-right (GLFW reports the
// stick y axes down-positive; flip them when filling this).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace robost_mpc {

struct GamepadState {
  bool connected = false;
  double lx = 0.0, ly = 0.0;  // left stick, [-1, 1], right / up positive
  double rx = 0.0, ry = 0.0;  // right stick
  double lt = 0.0, rt = 0.0;  // triggers, [0, 1]
  bool a = false, b = false, x = false, y = false;
  bool lb = false, rb = false;
  bool view = false, menu = false;
  bool dpad_up = false, dpad_down = false, dpad_left = false, dpad_right = false;
};

// Recorded / scripted pad input: rows "t,lx,ly,rx,ry,a,b,y,lb,rb", each held until the next
// row (t in seconds of simulation time). The viewer records this format; --pad-script
// replays it headless through the same teleop code.
class PadScript {
 public:
  static PadScript Load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open pad script " + path);
    PadScript s;
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#' || std::isalpha(static_cast<unsigned char>(line[0])))
        continue;
      std::stringstream ss(line);
      std::string cell;
      std::vector<double> v;
      while (std::getline(ss, cell, ',')) v.push_back(std::stod(cell));
      if (v.size() < 10) throw std::runtime_error(path + ": need t,lx,ly,rx,ry,a,b,y,lb,rb");
      Row r;
      r.t = v[0];
      r.pad.connected = true;
      r.pad.lx = v[1];
      r.pad.ly = v[2];
      r.pad.rx = v[3];
      r.pad.ry = v[4];
      r.pad.a = v[5] != 0;
      r.pad.b = v[6] != 0;
      r.pad.y = v[7] != 0;
      r.pad.lb = v[8] != 0;
      r.pad.rb = v[9] != 0;
      if (!s.rows_.empty() && r.t < s.rows_.back().t)
        throw std::runtime_error(path + ": times must not decrease");
      s.rows_.push_back(r);
    }
    if (s.rows_.empty()) throw std::runtime_error(path + ": no rows");
    return s;
  }

  bool empty() const { return rows_.empty(); }
  double last_time() const { return rows_.empty() ? 0.0 : rows_.back().t; }

  // The pad state at time t (connected, all released before the first row).
  GamepadState At(double t) {
    while (next_ < rows_.size() && rows_[next_].t <= t) ++next_;
    if (next_ == 0) {
      GamepadState idle;
      idle.connected = true;
      return idle;
    }
    return rows_[next_ - 1].pad;
  }

 private:
  struct Row {
    double t = 0.0;
    GamepadState pad;
  };
  std::vector<Row> rows_;
  size_t next_ = 0;
};

// Writes pad input in the PadScript format, one row whenever it changes.
class PadRecorder {
 public:
  explicit PadRecorder(const std::string& path) : f_(std::fopen(path.c_str(), "w")) {
    if (!f_) throw std::runtime_error("cannot write " + path);
    std::fprintf(f_, "t,lx,ly,rx,ry,a,b,y,lb,rb\n");
  }
  ~PadRecorder() { if (f_) std::fclose(f_); }
  PadRecorder(const PadRecorder&) = delete;
  PadRecorder& operator=(const PadRecorder&) = delete;

  void Add(double t, const GamepadState& p) {
    auto q = [](double v) { return std::round(v * 100.0) / 100.0; };  // 0.01 steps
    const double row[9] = {q(p.lx), q(p.ly), q(p.rx), q(p.ry), double(p.a), double(p.b),
                           double(p.y), double(p.lb), double(p.rb)};
    if (rows_ > 0 && std::equal(row, row + 9, last_)) return;
    std::copy(row, row + 9, last_);
    std::fprintf(f_, "%.3f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%d,%d\n", t, row[0], row[1], row[2],
                 row[3], p.a, p.b, p.y, p.lb, p.rb);
    ++rows_;
  }
  long rows() const { return rows_; }

 private:
  std::FILE* f_;
  double last_[9] = {};
  long rows_ = 0;
};

}  // namespace robost_mpc
