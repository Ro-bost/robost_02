// calibrate: the zero offsets of one leg's motors, as leg_test's --calibrate did.
//
//   calibrate --leg FR|FL|RR|RL [--yes] [--config FILE] [--fake]
//
// The motors run with zero torque. Hold the leg in calib.pose (robot.conf; default hip 0,
// thigh 0, calf -50 deg: leg straight down, knee at its stop) and press Enter: the raw angles
// averaged over 1 s give the offsets, which go into robot.conf (motor.XX.*) after a 'y'
// (--yes: at once). Comments and the other settings in robot.conf stay as they are.

#include <poll.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

#include "app.hpp"
#include "rt.hpp"
#include "session.hpp"

using namespace robot;

namespace {

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "calibrate: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: calibrate --leg FR|FL|RR|RL [--yes] [options]\n%s"
               "  --yes              write the offsets without asking\n",
               CommonOptions::Help());
  std::exit(error.empty() ? 0 : 2);
}

// A line typed on stdin, without blocking: true with the line in *out.
bool LineReady(std::string* out) {
  pollfd p{STDIN_FILENO, POLLIN, 0};
  if (poll(&p, 1, 0) <= 0) return false;
  if (!std::getline(std::cin, *out)) {
    RequestStop();  // stdin closed
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CommonOptions common;
  std::string leg_name;
  bool yes = false;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) Usage(a + " wants a value");
        return argv[++i];
      };
      if (common.Take(argc, argv, &i)) continue;
      if (a == "-h" || a == "--help") Usage("");
      else if (a == "--leg") leg_name = value();
      else if (a == "--yes") yes = true;
      else Usage("unknown option " + a);
    }
    if (leg_name.empty() || leg_name == "all") Usage("--leg wants one leg: FR, FL, RR or RL");
    InstallStopSignals();
    const Config raw = common.Load();
    const RobotConfig cfg = RobotConfig::From(raw);
    const int leg = ParseLegs(leg_name).front();
    Bench bench(cfg, common.fake, {leg});
    bench.EnableAll();
    Motors& m = bench.motors();
    const Eigen::Vector3d pose = cfg.calib_q;
    std::printf("\n%s motors enabled with zero torque.\n"
                "Hold the leg at hip %.1f, thigh %.1f, calf %.1f deg (calib.pose) and press "
                "Enter. Ctrl+C quits.\n\n",
                leg_name.c_str(), pose(0) * 180.0 / M_PI, pose(1) * 180.0 / M_PI,
                pose(2) * 180.0 / M_PI);
    const double hz = 200.0;
    const int64_t period = int64_t(1e9 / hz);
    int64_t next = NowNs();
    enum { kWait, kSample, kAsk } stage = kWait;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero(), lo, hi, offsets = Eigen::Vector3d::Zero();
    int samples = 0;
    long k = 0;
    std::string line;
    while (!StopRequested()) {
      SleepUntilNs(next);
      next += period;
      bench.Poll();
      const std::string why = bench.Check(50.0, hz);
      if (!why.empty()) throw std::runtime_error(why);
      Eigen::Vector3d raw_now;
      for (int p = 0; p < 3; ++p) raw_now(p) = m.state(3 * leg + p).pos;
      if (stage == kWait) {
        if (++k % 40 == 0) {
          Vec12 q, qd, tau;
          m.JointState(&q, &qd, &tau);
          std::printf("raw %+.4f %+.4f %+.4f rad", raw_now(0), raw_now(1), raw_now(2));
          if (std::isfinite(q(3 * leg)) && std::isfinite(q(3 * leg + 1)) && std::isfinite(q(3 * leg + 2)))
            std::printf("   joint (current offsets) %+.1f %+.1f %+.1f deg", q(3 * leg) * 180.0 / M_PI,
                        q(3 * leg + 1) * 180.0 / M_PI, q(3 * leg + 2) * 180.0 / M_PI);
          std::printf("\n");
        }
        if (LineReady(&line)) {
          stage = kSample;
          samples = 0;
          sum.setZero();
          lo = hi = raw_now;
          std::printf("hold still: sampling 1 s ...\n");
        }
      } else if (stage == kSample) {
        sum += raw_now;
        lo = lo.cwiseMin(raw_now);
        hi = hi.cwiseMax(raw_now);
        if (++samples >= int(hz)) {
          const Eigen::Vector3d mean = sum / samples, spread = hi - lo;
          if (spread.maxCoeff() > 0.01) {
            std::printf("the leg moved (spread %.4f %.4f %.4f rad): hold it still, Enter again\n",
                        spread(0), spread(1), spread(2));
            stage = kWait;
            continue;
          }
          for (int p = 0; p < 3; ++p) offsets(p) = m.OffsetFor(3 * leg + p, mean(p), pose(p));
          std::printf("\noffsets (raw at relative 0) for %s, directions as in robot.conf:\n",
                      leg_name.c_str());
          for (int p = 0; p < 3; ++p) {
            const int j = 3 * leg + p;
            std::printf("  motor.%s.%-5s = 0x%02X %s %+d %.5f   (was %.5f)\n", leg_name.c_str(),
                        kPartNames[p], m.id(j), cfg.motor[leg][p].model.c_str(), m.dir(j),
                        offsets(p), m.offset(j));
          }
          if (yes) break;
          std::printf("write them into %s? [y/N] ", raw.path().c_str());
          std::fflush(stdout);
          stage = kAsk;
        }
      } else if (LineReady(&line)) {
        if (line == "y" || line == "Y" || line == "yes") break;
        std::printf("not written. Enter samples again, Ctrl+C quits.\n");
        stage = kWait;
      }
    }
    if (StopRequested()) {
      std::printf("\nstopped, nothing written\n");
      return 0;
    }
    for (int p = 0; p < 3; ++p) {
      const int j = 3 * leg + p;
      char value[96];
      std::snprintf(value, sizeof value, "0x%02X %s %+d %.5f", m.id(j),
                    cfg.motor[leg][p].model.c_str(), m.dir(j), offsets(p));
      Config::Rewrite(raw.path(), "motor." + leg_name + "." + kPartNames[p], value);
    }
    std::printf("written into %s. Check: motor_check --leg %s (calib.pose should read %.0f %.0f "
                "%.0f deg)\n",
                raw.path().c_str(), leg_name.c_str(), pose(0) * 180.0 / M_PI,
                pose(1) * 180.0 / M_PI, pose(2) * 180.0 / M_PI);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "calibrate: %s\n", e.what());
    return 1;
  }
}
