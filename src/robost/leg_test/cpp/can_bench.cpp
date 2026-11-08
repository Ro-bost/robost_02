// CAN loop benchmark for RobStride motors: can the bus + adapter + host keep up a
// fixed control rate? No controller: every tick sends each motor a constant MIT frame
// (kp = 0, torque = 0, kd = --kd), so the motors are limp (or lightly damped).
//
//   can_bench --bus can0=17:rs-06,18:rs-06 --rate 1000 --duration 10
//   can_bench --bus can0=16:rs-02,17:rs-06,18:rs-06 --bus can1=... --mode sync
//
// --mode async (default): each tick reads the replies already received, then sends;
//                         the loop never waits for the bus.
// --mode sync:            each tick sends, then waits for every reply (as run_real's
//                         pipelined exchange) - the round trip limits the rate.
//
// Prints the loop period / lateness, the share of ticks each motor answered, the reply
// latency (kernel receive stamp - send time), bus error frames and send drops. --csv
// writes one row per tick. --fifo PRIO / --cpu N: real-time priority and CPU pinning
// (needs root or CAP_SYS_NICE). Before: sudo ip link set can0 up type can bitrate 1000000
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "robstride.hpp"

using namespace robstride;

namespace {

std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop = true; }

struct MotorState {
  uint8_t id;
  std::string model;
  Range range;
  int64_t last_send_rt = 0;  // CLOCK_REALTIME of the last command
  int stale = 0;             // consecutive ticks without a reply
  long replies = 0;
  std::vector<float> latency_us;
  bool fresh = false;
  float tick_latency_us = -1.0f;
  Status status;
};

struct BusState {
  std::string channel;
  std::unique_ptr<Bus> bus;
  std::vector<MotorState> motors;
  long send_drops = 0;
  long other_frames = 0;
};

struct Options {
  std::vector<std::string> bus_specs;
  double rate = 1000.0, duration = 10.0, kd = 0.0;
  bool sync = false;
  int fifo = 0, cpu = -1;
  unsigned can_timeout = 2000;  // 0.1 s: a motor resets if the host stops
  double stale_ms = 20.0;
  std::string csv;
};

[[noreturn]] void Usage(const char* msg) {
  if (msg) std::fprintf(stderr, "error: %s\n\n", msg);
  std::fprintf(stderr,
               "usage: can_bench --bus CHAN=ID:MODEL[,ID:MODEL...] [--bus ...]\n"
               "                 [--rate HZ=1000] [--duration S=10] [--mode async|sync]\n"
               "                 [--kd NMS=0] [--can-timeout RAW=2000] [--stale-ms MS=20]\n"
               "                 [--fifo PRIO] [--cpu N] [--csv PATH]\n");
  std::exit(2);
}

Options Parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) Usage(("missing value for " + a).c_str());
      return argv[++i];
    };
    if (a == "--bus") o.bus_specs.push_back(next());
    else if (a == "--rate") o.rate = std::atof(next().c_str());
    else if (a == "--duration") o.duration = std::atof(next().c_str());
    else if (a == "--kd") o.kd = std::atof(next().c_str());
    else if (a == "--mode") {
      const std::string m = next();
      if (m != "async" && m != "sync") Usage("--mode is async or sync");
      o.sync = m == "sync";
    } else if (a == "--can-timeout") o.can_timeout = unsigned(std::atol(next().c_str()));
    else if (a == "--stale-ms") o.stale_ms = std::atof(next().c_str());
    else if (a == "--fifo") o.fifo = std::atoi(next().c_str());
    else if (a == "--cpu") o.cpu = std::atoi(next().c_str());
    else if (a == "--csv") o.csv = next();
    else if (a == "-h" || a == "--help") Usage(nullptr);
    else Usage(("unknown option " + a).c_str());
  }
  if (o.bus_specs.empty()) Usage("give at least one --bus");
  if (o.rate <= 0 || o.duration <= 0) Usage("--rate and --duration must be > 0");
  return o;
}

// "can0=17:rs-06,18:rs-06"
BusState ParseBus(const std::string& spec) {
  const auto eq = spec.find('=');
  if (eq == std::string::npos || eq == 0) Usage(("bad --bus " + spec).c_str());
  BusState b;
  b.channel = spec.substr(0, eq);
  size_t pos = eq + 1;
  while (pos <= spec.size()) {
    const size_t comma = std::min(spec.find(',', pos), spec.size());
    const std::string item = spec.substr(pos, comma - pos);
    const auto colon = item.find(':');
    if (colon == std::string::npos) Usage(("bad motor " + item + " (want ID:MODEL)").c_str());
    const int id = std::atoi(item.substr(0, colon).c_str());
    if (id <= 0 || id > 0xFE) Usage(("bad motor id in " + item).c_str());
    MotorState m;
    m.id = uint8_t(id);
    m.model = item.substr(colon + 1);
    m.range = ModelRange(m.model);
    b.motors.push_back(m);
    pos = comma + 1;
  }
  return b;
}

int64_t MonoNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

void SleepUntil(int64_t t_ns) {
  timespec ts{time_t(t_ns / 1000000000LL), long(t_ns % 1000000000LL)};
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR && !g_stop) {
  }
}

void SetupRealtime(const Options& o) {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) std::perror("warning: mlockall");
  if (o.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(o.cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) std::perror("warning: sched_setaffinity");
  }
  if (o.fifo > 0) {
    sched_param p{};
    p.sched_priority = o.fifo;
    if (sched_setscheduler(0, SCHED_FIFO, &p) != 0)
      std::perror("warning: SCHED_FIFO (run with sudo or CAP_SYS_NICE)");
  }
}

MotorState* Find(BusState& b, uint8_t id) {
  for (auto& m : b.motors)
    if (m.id == id) return &m;
  return nullptr;
}

// Handles one received frame. Returns false on a fault frame from our motor.
bool Handle(BusState& b, const can_frame& f, int64_t stamp) {
  uint8_t device = 0;
  const Reply kind = Peek(f, &device);
  MotorState* m = kind == Reply::kOther ? nullptr : Find(b, device);
  if (!m) {
    ++b.other_frames;
    return true;
  }
  if (kind == Reply::kFault) {
    std::fprintf(stderr, "FAULT frame from %s id %d\n", b.channel.c_str(), m->id);
    return false;
  }
  Decode(f, &device, &m->status, &m->range);
  if (m->status.flags)
    std::fprintf(stderr, "warning: %s id %d status flags 0x%02x\n", b.channel.c_str(), m->id,
                 m->status.flags);
  m->fresh = true;
  ++m->replies;
  if (stamp > 0 && m->last_send_rt > 0) {
    m->tick_latency_us = float((stamp - m->last_send_rt) / 1e3);
    m->latency_us.push_back(m->tick_latency_us);
  }
  return true;
}

bool SendAll(BusState& b, double kd) {
  for (auto& m : b.motors) {
    MitCommand c;
    c.kd = kd;
    if (!b.bus->Send(EncodeMit(m.id, c, m.range))) {
      ++b.send_drops;
      continue;
    }
    m.last_send_rt = RealtimeNs();
  }
  return true;
}

double Percentile(std::vector<float> v, double p) {
  if (v.empty()) return 0.0;
  const size_t k = std::min(v.size() - 1, size_t(p / 100.0 * double(v.size())));
  std::nth_element(v.begin(), v.begin() + long(k), v.end());
  return v[k];
}

void Summary(const char* name, const std::vector<float>& v, const char* unit) {
  if (v.empty()) return;
  const double mean = std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
  std::printf("  %-22s mean %7.1f  p50 %7.1f  p99 %7.1f  max %7.1f %s\n", name, mean,
              Percentile(v, 50), Percentile(v, 99), *std::max_element(v.begin(), v.end()), unit);
}

}  // namespace

int Run(int argc, char** argv) {
  const Options opt = Parse(argc, argv);
  std::vector<BusState> buses;
  for (const auto& spec : opt.bus_specs) buses.push_back(ParseBus(spec));
  for (auto& b : buses) b.bus = std::make_unique<Bus>(b.channel);

  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);

  // Setup: MIT mode, CAN timeout, enable. Stop at the first motor that does not answer.
  std::vector<std::pair<BusState*, MotorState*>> enabled;
  bool setup_ok = true;
  for (auto& b : buses) {
    can_frame f;
    while (b.bus->Receive(&f, 0)) {
    }
    for (auto& m : b.motors) {
      const bool ok = Request(*b.bus, EncodeWriteInt8(m.id, param::kRunMode, 0), m.id) &&
                      (opt.can_timeout == 0 ||
                       Request(*b.bus, EncodeWriteUint32(m.id, param::kCanTimeout, opt.can_timeout),
                               m.id)) &&
                      Request(*b.bus, EncodeEnable(m.id), m.id);
      if (!ok) {
        std::fprintf(stderr, "no reply from %s id %d during setup\n", b.channel.c_str(), m.id);
        setup_ok = false;
        break;
      }
      enabled.push_back({&b, &m});
    }
    if (!setup_ok) break;
  }

  const int64_t period = int64_t(1e9 / opt.rate);
  const long ticks = long(opt.duration * opt.rate);
  const int stale_limit = std::max(1, int(opt.stale_ms * 1e-3 * opt.rate));
  std::vector<float> period_us, late_us, work_us;
  period_us.reserve(size_t(ticks));
  late_us.reserve(size_t(ticks));
  work_us.reserve(size_t(ticks));
  long overruns = 0, done = 0;
  std::FILE* csv = opt.csv.empty() ? nullptr : std::fopen(opt.csv.c_str(), "w");
  if (csv) {
    std::fprintf(csv, "tick,t_s,late_us,work_us");
    for (auto& b : buses)
      for (auto& m : b.motors)
        std::fprintf(csv, ",%s_%d_fresh,%s_%d_latency_us,%s_%d_pos,%s_%d_vel,%s_%d_torque",
                     b.channel.c_str(), m.id, b.channel.c_str(), m.id, b.channel.c_str(), m.id,
                     b.channel.c_str(), m.id, b.channel.c_str(), m.id);
    std::fprintf(csv, "\n");
  }

  std::string abort_reason;
  if (setup_ok) {
    SetupRealtime(opt);
    std::printf("running %ld ticks at %.0f Hz (%s), %zu bus(es)... Ctrl+C stops\n", ticks,
                opt.rate, opt.sync ? "sync" : "async", buses.size());
    // First exchange always waits, so async starts from a measured state.
    for (auto& b : buses) SendAll(b, opt.kd);
    const int64_t start = MonoNs();
    int64_t next = start, prev_wake = 0;
    for (; done < ticks && !g_stop; ++done) {
      if (done > 0) {
        next += period;
        SleepUntil(next);
      }
      const int64_t wake = MonoNs();
      const int64_t late = wake - next;
      if (late > period) {  // overran a whole period: restart the schedule from now
        ++overruns;
        next = wake;
      }
      if (prev_wake) period_us.push_back(float((wake - prev_wake) / 1e3));
      prev_wake = wake;
      late_us.push_back(float(late / 1e3));
      for (auto& b : buses)
        for (auto& m : b.motors) {
          m.fresh = false;
          m.tick_latency_us = -1.0f;
        }

      bool fault = false;
      if (opt.sync && done > 0) for (auto& b : buses) SendAll(b, opt.kd);
      if (opt.sync || done == 0) {
        // Wait for every motor's reply (or the stale window).
        const int64_t deadline = MonoNs() + int64_t(opt.stale_ms * 1e6);
        for (;;) {
          bool all = true;
          for (auto& b : buses)
            for (auto& m : b.motors) all &= m.fresh;
          if (all || MonoNs() > deadline || fault) break;
          for (auto& b : buses) {
            can_frame f;
            int64_t stamp;
            if (b.bus->Receive(&f, 100, &stamp)) fault |= !Handle(b, f, stamp);
          }
        }
      }
      if (!opt.sync) {
        if (done > 0)
          for (auto& b : buses) {
            can_frame f;
            int64_t stamp;
            while (b.bus->Receive(&f, 0, &stamp)) fault |= !Handle(b, f, stamp);
          }
        for (auto& b : buses) SendAll(b, opt.kd);
      }
      work_us.push_back(float((MonoNs() - wake) / 1e3));

      for (auto& b : buses)
        for (auto& m : b.motors) {
          m.stale = m.fresh ? 0 : m.stale + 1;
          if (m.stale > stale_limit && abort_reason.empty())
            abort_reason = "no reply from " + b.channel + " id " + std::to_string(m.id) +
                           " for " + std::to_string(m.stale) + " ticks";
        }
      if (fault && abort_reason.empty()) abort_reason = "fault frame";
      if (csv) {
        std::fprintf(csv, "%ld,%.6f,%.1f,%.1f", done, (wake - start) / 1e9, late / 1e3,
                     work_us.back());
        for (auto& b : buses)
          for (auto& m : b.motors)
            std::fprintf(csv, ",%d,%.1f,%.5f,%.5f,%.4f", int(m.fresh), m.tick_latency_us,
                         m.status.pos, m.status.vel, m.status.torque);
        std::fprintf(csv, "\n");
      }
      if (!abort_reason.empty()) break;
    }
  }

  // Disable everything that was enabled, whatever happened.
  for (auto& [b, m] : enabled) {
    can_frame f;
    while (b->bus->Receive(&f, 0)) {
    }
    if (!Request(*b->bus, EncodeDisable(m->id), m->id))
      std::fprintf(stderr, "warning: disable %s id %d not acknowledged\n", b->channel.c_str(),
                   m->id);
  }
  if (csv) std::fclose(csv);
  if (!setup_ok) return 1;

  std::printf("\n%s: %ld ticks at %.0f Hz target (%.3f ms)%s\n", opt.sync ? "sync" : "async",
              done, opt.rate, period / 1e6, g_stop ? " (stopped)" : "");
  if (!abort_reason.empty()) std::printf("ABORT: %s\n", abort_reason.c_str());
  std::printf("loop:\n");
  Summary("period", period_us, "us");
  Summary("wake lateness", late_us, "us");
  Summary("work per tick", work_us, "us");
  std::printf("  overran a whole period: %ld (%.2f %%)\n", overruns,
              done ? 100.0 * double(overruns) / double(done) : 0.0);
  for (auto& b : buses) {
    std::printf("%s: error frames %ld, send drops %ld, other frames %ld\n", b.channel.c_str(),
                b.bus->error_frames(), b.send_drops, b.other_frames);
    for (auto& m : b.motors) {
      std::printf("  id %3d %-6s answered %6.2f %% of ticks\n", m.id, m.model.c_str(),
                  done ? 100.0 * double(m.replies) / double(done) : 0.0);
      Summary("  reply latency", m.latency_us, "us");
    }
  }
  if (!opt.csv.empty()) std::printf("saved %s\n", opt.csv.c_str());
  return abort_reason.empty() ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
