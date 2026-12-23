// Shared by rs06_robot and the tools: the config file and the common command-line options,
// Ctrl+C, timing statistics.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "config.hpp"

namespace robot {

std::string ExeDir();             // folder of the running executable
std::string DefaultConfigPath();  // <exe folder>/../config/robot.conf
std::string Timestamp();          // local time, 20261222_213000

// --config FILE, --set key=value (repeatable), --fake.
struct CommonOptions {
  std::string config;  // empty: DefaultConfigPath()
  std::vector<std::string> sets;
  bool fake = false;
  // Consumes argv[*i] (and its value) when it is one of the common options.
  bool Take(int argc, char** argv, int* i);
  Config Load() const;  // the file with the --set overrides
  static const char* Help();
};

// SIGINT / SIGTERM set the stop flag (a second one exits at once).
void InstallStopSignals();
bool StopRequested();
void RequestStop();

// Durations in 5 us bins up to 20 ms, for quantiles without allocating in the loop.
class Histogram {
 public:
  void Add(double us) {
    const int b = std::clamp(int(us / kBinUs), 0, kBins);
    ++bins_[size_t(b)];
    ++n_;
    max_ = std::max(max_, us);
  }
  long count() const { return n_; }
  double max() const { return max_; }
  double Quantile(double q) const {
    if (n_ == 0) return 0.0;
    const long target = std::max(1L, long(std::ceil(q * double(n_))));
    long acc = 0;
    for (int b = 0; b <= kBins; ++b) {
      acc += bins_[size_t(b)];
      if (acc >= target) return std::min(max_, (b + 1) * kBinUs);
    }
    return max_;
  }
  void Reset() { *this = Histogram{}; }

 private:
  static constexpr int kBins = 4000;
  static constexpr double kBinUs = 5.0;
  std::array<uint32_t, kBins + 1> bins_{};
  long n_ = 0;
  double max_ = 0.0;
};

}  // namespace robot
