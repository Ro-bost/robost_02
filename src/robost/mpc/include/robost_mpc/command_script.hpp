// Command scripts (joystick-like twist sequences) and per-segment command tracking.
//
// A script is a CSV of piecewise-constant commands, times from the gait start:
//
//   # comment
//   t,vx,vy,yaw_rate
//   0.0,0.3,0,0
//   3.0,0.3,0,0.5
//
// Each row holds from its time until the next row. CommandTracker samples the robot every
// tick and reports, per segment, how well the body followed the command: settle time,
// steady-state error, attitude, height, foot slip, torque and knee fold.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "robost_mpc/locomotion_controller.hpp"

namespace robost_mpc {

struct CommandSegment {
  double t = 0.0;  // [s] from the gait start
  Command cmd;
};

class CommandScript {
 public:
  static CommandScript Constant(const Command& c) {
    CommandScript s;
    s.segments_.push_back({0.0, c});
    return s;
  }

  static CommandScript Load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open command script " + path);
    CommandScript s;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
      ++line_no;
      const auto hash = line.find('#');
      if (hash != std::string::npos) line.erase(hash);
      if (line.find_first_not_of(" \t\r,") == std::string::npos) continue;
      if (line.find_first_of("tvy") != std::string::npos &&
          line.find_first_of("0123456789") == std::string::npos)
        continue;  // header row
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      CommandSegment seg;
      if (!(row >> seg.t >> seg.cmd.vx >> seg.cmd.vy >> seg.cmd.yaw_rate))
        throw std::runtime_error(path + ":" + std::to_string(line_no) +
                                 ": expected t, vx, vy, yaw_rate");
      if (!s.segments_.empty() && seg.t <= s.segments_.back().t)
        throw std::runtime_error(path + ":" + std::to_string(line_no) + ": times must increase");
      s.segments_.push_back(seg);
    }
    if (s.segments_.empty()) throw std::runtime_error(path + ": no commands");
    if (s.segments_.front().t > 0.0) s.segments_.insert(s.segments_.begin(), CommandSegment{});
    return s;
  }

  // Segment holding at gait time t (the first before 0).
  int SegmentAt(double t) const {
    int i = 0;
    while (i + 1 < int(segments_.size()) && segments_[i + 1].t <= t) ++i;
    return i;
  }
  const std::vector<CommandSegment>& segments() const { return segments_; }
  double last_start() const { return segments_.back().t; }

 private:
  std::vector<CommandSegment> segments_;
};

// One tick of what the robot did (ground truth), in the yaw frame of the body.
struct TrackSample {
  double t = 0.0;    // [s] from the gait start
  int segment = 0;
  Command cmd;       // target (before the controller's acceleration ramp)
  double vx = 0.0, vy = 0.0, wz = 0.0;  // yaw-frame body velocity, yaw rate
  double roll = 0.0, pitch = 0.0, z = 0.0;
  double tau_ratio = 0.0;   // max over joints of |tau| / limit
  std::array<double, 12> tau_rated{};  // motor-side |tau| / rated (continuous) torque
  double slip_sq = 0.0;     // sum over loaded stance feet of contact-point horizontal speed^2
  int loaded_feet = 0;      // loaded (>= 8 N) feet in scheduled stance
  int dragged_feet = 0;     // loaded feet in scheduled swing (lift-off drag, early touchdown)
  double knee_phi = 0.0;    // [deg] largest knee fold
};

struct SegmentReport {
  int index = 0;
  double t0 = 0.0, t1 = 0.0;
  Command cmd;
  double settle = std::numeric_limits<double>::quiet_NaN();  // [s] after the segment start
  double err_vx = 0.0, err_vy = 0.0, err_wz = 0.0;  // steady mean of (actual - command)
  double roll_rms = 0.0, pitch_rms = 0.0, z_mean = 0.0;  // [deg], [deg], [m]
  double tau_ratio = 0.0, slip_rms = 0.0, knee_phi = 0.0;
  double rms_ratio = 0.0;  // max over joints of the motor-side torque rms / rated torque
  double drag = 0.0;  // share of loaded foot-ticks outside scheduled stance
  bool fell = false;
};

class CommandTracker {
 public:
  // `window`: moving-average length for the settle test (one gait cycle averages out the
  // in-cycle swaying). Settled: the averaged error stays within the tolerance to the end.
  explicit CommandTracker(double window = 0.33) : window_(window) {}

  void Add(const TrackSample& s) { samples_.push_back(s); }
  bool empty() const { return samples_.empty(); }

  std::vector<SegmentReport> Report(const CommandScript& script, bool fell) const {
    std::vector<SegmentReport> out;
    if (samples_.empty()) return out;
    const auto& segs = script.segments();
    const double t_end = samples_.back().t;
    for (int i = 0; i < int(segs.size()) && segs[i].t <= t_end; ++i) {
      SegmentReport r;
      r.index = i;
      r.t0 = segs[i].t;
      r.t1 = i + 1 < int(segs.size()) ? std::min(segs[i + 1].t, t_end) : t_end;
      r.cmd = segs[i].cmd;
      r.fell = fell && (i + 1 >= int(segs.size()) || segs[i + 1].t > t_end);  // fell in here
      std::vector<const TrackSample*> in;
      for (const auto& s : samples_)
        if (s.segment == i) in.push_back(&s);
      if (in.empty()) continue;
      // Moving averages of the velocity error, for the settle time.
      const int n = int(in.size());
      const double dt = n > 1 ? (in.back()->t - in.front()->t) / (n - 1) : 1e-3;
      const int w = std::max(1, int(std::lround(window_ / dt)));
      const double tol_v = std::max(0.05, 0.15 * std::hypot(r.cmd.vx, r.cmd.vy));
      const double tol_w = std::max(0.1, 0.15 * std::abs(r.cmd.yaw_rate));
      double ax = 0, ay = 0, aw = 0;
      int last_bad = -1;
      for (int k = 0; k < n; ++k) {
        ax += in[k]->vx - r.cmd.vx;
        ay += in[k]->vy - r.cmd.vy;
        aw += in[k]->wz - r.cmd.yaw_rate;
        if (k >= w) {
          ax -= in[k - w]->vx - r.cmd.vx;
          ay -= in[k - w]->vy - r.cmd.vy;
          aw -= in[k - w]->wz - r.cmd.yaw_rate;
        }
        const int m = std::min(k + 1, w);
        if (k + 1 < w || std::hypot(ax / m, ay / m) > tol_v || std::abs(aw / m) > tol_w)
          last_bad = k;
      }
      if (last_bad < n - 1 && !r.fell) r.settle = in[last_bad + 1]->t - r.t0;
      // Steady state: the last half of the segment (after settling, if later).
      const double t_ss = std::max(r.t0 + 0.5 * (r.t1 - r.t0),
                                   std::isnan(r.settle) ? r.t0 : r.t0 + r.settle);
      int n_ss = 0, n_slip = 0, n_drag = 0;
      double slip = 0.0;
      std::array<double, 12> rated_sq{};
      for (const auto* s : in) {
        for (int j = 0; j < 12; ++j) rated_sq[j] += s->tau_rated[j] * s->tau_rated[j];
        r.roll_rms += s->roll * s->roll;
        r.pitch_rms += s->pitch * s->pitch;
        r.z_mean += s->z;
        r.tau_ratio = std::max(r.tau_ratio, s->tau_ratio);
        r.knee_phi = std::max(r.knee_phi, s->knee_phi);
        slip += s->slip_sq;
        n_slip += s->loaded_feet;
        n_drag += s->dragged_feet;
        if (s->t >= t_ss) {
          r.err_vx += s->vx - r.cmd.vx;
          r.err_vy += s->vy - r.cmd.vy;
          r.err_wz += s->wz - r.cmd.yaw_rate;
          ++n_ss;
        }
      }
      r.roll_rms = std::sqrt(r.roll_rms / n) * 180.0 / M_PI;
      r.pitch_rms = std::sqrt(r.pitch_rms / n) * 180.0 / M_PI;
      r.z_mean /= n;
      r.slip_rms = n_slip > 0 ? std::sqrt(slip / n_slip) : 0.0;
      r.drag = n_slip + n_drag > 0 ? double(n_drag) / (n_slip + n_drag) : 0.0;
      for (double sq : rated_sq) r.rms_ratio = std::max(r.rms_ratio, std::sqrt(sq / n));
      if (n_ss > 0) {
        r.err_vx /= n_ss;
        r.err_vy /= n_ss;
        r.err_wz /= n_ss;
      }
      out.push_back(r);
    }
    out.push_back(Overall(fell));
    return out;
  }

  // Whole run (segment -1): err_* is the RMS of the one-cycle-averaged velocity error, so a
  // steadily changing command (random gamepad scripts) is judged as a whole.
  SegmentReport Overall(bool fell) const {
    SegmentReport r;
    r.index = -1;
    r.t0 = samples_.front().t;
    r.t1 = samples_.back().t;
    r.fell = fell;
    const int n = int(samples_.size());
    const double dt = n > 1 ? (r.t1 - r.t0) / (n - 1) : 1e-3;
    const int w = std::max(1, int(std::lround(window_ / dt)));
    double ax = 0, ay = 0, aw = 0, slip = 0;
    int n_err = 0, n_slip = 0, n_drag = 0;
    std::array<double, 12> rated_sq{};
    for (int k = 0; k < n; ++k) {
      const TrackSample& s = samples_[k];
      ax += s.vx - s.cmd.vx;
      ay += s.vy - s.cmd.vy;
      aw += s.wz - s.cmd.yaw_rate;
      if (k >= w) {
        const TrackSample& o = samples_[k - w];
        ax -= o.vx - o.cmd.vx;
        ay -= o.vy - o.cmd.vy;
        aw -= o.wz - o.cmd.yaw_rate;
      }
      if (k + 1 >= w) {
        r.err_vx += (ax / w) * (ax / w);
        r.err_vy += (ay / w) * (ay / w);
        r.err_wz += (aw / w) * (aw / w);
        ++n_err;
      }
      r.roll_rms += s.roll * s.roll;
      r.pitch_rms += s.pitch * s.pitch;
      r.z_mean += s.z;
      r.tau_ratio = std::max(r.tau_ratio, s.tau_ratio);
      for (int j = 0; j < 12; ++j) rated_sq[j] += s.tau_rated[j] * s.tau_rated[j];
      r.knee_phi = std::max(r.knee_phi, s.knee_phi);
      slip += s.slip_sq;
      n_slip += s.loaded_feet;
      n_drag += s.dragged_feet;
    }
    if (n_err > 0) {
      r.err_vx = std::sqrt(r.err_vx / n_err);
      r.err_vy = std::sqrt(r.err_vy / n_err);
      r.err_wz = std::sqrt(r.err_wz / n_err);
    }
    r.roll_rms = std::sqrt(r.roll_rms / n) * 180.0 / M_PI;
    r.pitch_rms = std::sqrt(r.pitch_rms / n) * 180.0 / M_PI;
    r.z_mean /= n;
    r.slip_rms = n_slip > 0 ? std::sqrt(slip / n_slip) : 0.0;
    r.drag = n_slip + n_drag > 0 ? double(n_drag) / (n_slip + n_drag) : 0.0;
    for (double sq : rated_sq) r.rms_ratio = std::max(r.rms_ratio, std::sqrt(sq / n));
    return r;
  }

  static void Print(const std::vector<SegmentReport>& rows) {
    std::printf("command tracking (yaw frame; err = steady mean of actual - command; settle = "
                "1-cycle average within max(0.05 m/s, 15%%) / max(0.1 rad/s, 15%%)):\n");
    std::printf("  seg  t0-t1 [s]    cmd vx   vy    wz  | settle  err vx    vy    wz  | "
                "roll pitch [deg]  z [m]  slip [m/s] drag  tau/lim rms/rated  knee [deg]\n");
    // Long scripts (random gamepad) print only the whole-run row.
    const bool brief = rows.size() > 31;
    for (const auto& r : rows) {
      if (brief && r.index >= 0) continue;
      if (r.index < 0)
        std::printf("  whole run (err = rms of the 1-cycle-averaged error):\n");
      char settle[16];
      if (std::isnan(r.settle))
        std::snprintf(settle, sizeof settle, "%6s", r.fell ? "FALL" : "never");
      else
        std::snprintf(settle, sizeof settle, "%5.2fs", r.settle);
      if (r.index < 0)
        std::printf("  all");
      else
        std::printf("  %3d", r.index);
      if (r.index < 0) std::snprintf(settle, sizeof settle, "%6s", r.fell ? "FALL" : "-");
      std::printf(" %5.1f-%5.1f  %6.2f %5.2f %5.2f | %s %6.3f %5.3f %5.2f | %5.2f %5.2f      "
                  "%5.3f  %6.3f    %4.2f     %5.2f     %5.2f    %5.1f\n",
                  r.t0, r.t1, r.cmd.vx, r.cmd.vy, r.cmd.yaw_rate, settle, r.err_vx,
                  r.err_vy, r.err_wz, r.roll_rms, r.pitch_rms, r.z_mean, r.slip_rms, r.drag,
                  r.tau_ratio, r.rms_ratio, r.knee_phi);
    }
  }

  static void WriteCsv(const std::string& path, const std::vector<SegmentReport>& rows) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fprintf(f, "segment,t0,t1,cmd_vx,cmd_vy,cmd_wz,settle,err_vx,err_vy,err_wz,roll_rms_deg,"
                    "pitch_rms_deg,z_mean,slip_rms,drag,tau_ratio,rms_ratio,knee_phi_deg,fell\n");
    for (const auto& r : rows)
      std::fprintf(f, "%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%.3f,"
                      "%.3f,%.3f,%.2f,%d\n",
                   r.index, r.t0, r.t1, r.cmd.vx, r.cmd.vy, r.cmd.yaw_rate, r.settle, r.err_vx,
                   r.err_vy, r.err_wz, r.roll_rms, r.pitch_rms, r.z_mean, r.slip_rms,
                   r.drag, r.tau_ratio, r.rms_ratio, r.knee_phi, r.fell ? 1 : 0);
    std::fclose(f);
  }

 private:
  double window_;
  std::vector<TrackSample> samples_;
};

}  // namespace robost_mpc
