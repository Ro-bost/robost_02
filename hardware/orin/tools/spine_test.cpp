// spine_test: the SPI link to the bridges, without motors. Every period an ECHO command with
// a changing pattern; the next reply must carry it back intact. Prints the error counts, the
// transfer time and the bridges' own counters every second.
//
//   spine_test [--config FILE] [--fake] [--seconds 10] [--hz 500] [--board 0|1|both]

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

#include "app.hpp"
#include "fake_robot.hpp"
#include "hardware.hpp"
#include "rt.hpp"

using namespace robot;

namespace {

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "spine_test: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: spine_test [options]\n%s"
               "  --seconds S        test length (default 10)\n"
               "  --hz F             exchanges per second (default 500)\n"
               "  --board 0|1|both   which bridges (default both)\n",
               CommonOptions::Help());
  std::exit(error.empty() ? 0 : 2);
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CommonOptions common;
  double seconds = 10.0, hz = 500.0;
  std::array<bool, 2> use = {true, true};
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) Usage(a + " wants a value");
        return argv[++i];
      };
      if (common.Take(argc, argv, &i)) continue;
      if (a == "-h" || a == "--help") Usage("");
      else if (a == "--seconds") seconds = std::stod(value());
      else if (a == "--hz") hz = std::stod(value());
      else if (a == "--board") {
        const std::string b = value();
        use = {b == "0" || b == "both", b == "1" || b == "both"};
        if (!use[0] && !use[1]) Usage("--board 0, 1 or both");
      } else Usage("unknown option " + a);
    }
    InstallStopSignals();
    const RobotConfig cfg = RobotConfig::From(common.Load());
    std::unique_ptr<FakeRobot> fake;
    if (common.fake) {
      fake = std::make_unique<FakeRobot>(cfg, FakeOffsets(cfg));
      fake->Start(-1);
    }
    Hardware hw(cfg, fake.get(), use);
    for (int b = 0; b < 2; ++b)
      if (use[size_t(b)])
        std::printf("board %d: %s at %.1f MHz\n", b, hw.board(b).Name().c_str(),
                    common.fake ? 0.0 : cfg.spi_hz * 1e-6);
    hw.CheckBoards();

    struct Count {
      long sent = 0, valid = 0, intact = 0, corrupt = 0, lost = 0;
    };
    std::array<Count, 2> total{}, window{};
    std::array<FrameSet, 2> prev{};
    std::array<bool, 2> first = {true, true};  // the first reply carries CheckBoards' pattern
    Histogram xfer, xfer_window;
    std::mt19937 rng(1);
    const uint8_t none[SPINE_BUSES] = {0, 0};
    const int64_t period = int64_t(1e9 / hz), t0 = NowNs();
    int64_t next = t0, last_print = t0;
    while (!StopRequested() && NowNs() - t0 < int64_t(seconds * 1e9)) {
      SleepUntilNs(next);
      next += period;
      for (int b = 0; b < 2; ++b) {
        if (!use[size_t(b)]) continue;
        FrameSet f;
        for (int bus = 0; bus < SPINE_BUSES; ++bus) {
          const int n = int(rng() % (SPINE_SLOTS + 1));
          for (int i = 0; i < n; ++i) {
            can_frame c{};
            c.can_id = (rng() & CAN_EFF_MASK) | CAN_EFF_FLAG;
            c.can_dlc = uint8_t(rng() % 9);
            for (auto& byte : c.data) byte = uint8_t(rng());
            f.Add(bus, c);
          }
        }
        SpineBoard& sb = hw.board(b);
        const int64_t a = NowNs();
        const bool ok = sb.Exchange(SPINE_CMD_ECHO, f, none, 0);
        const double us = double(NowNs() - a) * 1e-3;
        xfer.Add(us);
        xfer_window.Add(us);
        if (first[size_t(b)]) {
          first[size_t(b)] = false;
          prev[size_t(b)] = f;
          continue;
        }
        for (Count* c : {&total[size_t(b)], &window[size_t(b)]}) {
          ++c->sent;
          if (!ok) continue;
          ++c->valid;
          if (!sb.in_order()) {
            ++c->lost;
            continue;
          }
          const spine_reply_t& r = sb.reply();
          bool same = true;
          for (int bus = 0; bus < SPINE_BUSES && same; ++bus) {
            same = r.count[bus] == prev[size_t(b)].n[bus];
            for (int i = 0; same && i < r.count[bus]; ++i) {
              const spine_frame_t &x = r.frames[bus][i], &y = prev[size_t(b)].f[bus][i];
              same = x.id == y.id && x.dlc == y.dlc && std::memcmp(x.data, y.data, 8) == 0;
            }
          }
          ++(same ? c->intact : c->corrupt);
        }
        prev[size_t(b)] = f;
      }
      if (NowNs() - last_print >= 1000000000LL) {
        last_print = NowNs();
        for (int b = 0; b < 2; ++b) {
          if (!use[size_t(b)]) continue;
          const Count& w = window[size_t(b)];
          const spine_reply_t& r = hw.board(b).reply();
          std::printf("board %d: %ld sent, %ld bad, %ld lost, %ld corrupt | bridge: spi errors %u, "
                      "CAN1 tec %u%s, CAN2 tec %u%s\n",
                      b, w.sent, w.sent - w.valid, w.lost, w.corrupt, r.spi_errors, r.tec[0],
                      r.bus_flags[0] & SPINE_BUS_OFF ? " BUS-OFF" : "", r.tec[1],
                      r.bus_flags[1] & SPINE_BUS_OFF ? " BUS-OFF" : "");
          window[size_t(b)] = Count{};
        }
        std::printf("transfer time: p50 %.0f p99 %.0f max %.0f us\n", xfer_window.Quantile(0.5),
                    xfer_window.Quantile(0.99), xfer_window.max());
        xfer_window.Reset();
      }
    }
    hw.Disarm();
    std::printf("\nsummary (%.1f s at %.0f Hz):\n", double(NowNs() - t0) * 1e-9, hz);
    bool good = true;
    for (int b = 0; b < 2; ++b) {
      if (!use[size_t(b)]) continue;
      const Count& c = total[size_t(b)];
      const double err = c.sent ? 100.0 * double(c.sent - c.intact) / double(c.sent) : 100.0;
      std::printf("board %d: %ld exchanges, %ld bad replies, %ld lost, %ld corrupt: %.3f %% errors\n",
                  b, c.sent, c.sent - c.valid, c.lost, c.corrupt, err);
      std::printf("  %s\n", hw.board(b).Stats().c_str());
      good &= err < 0.1;
    }
    std::printf("transfer time: p50 %.0f p99 %.0f max %.0f us\n", xfer.Quantile(0.5),
                xfer.Quantile(0.99), xfer.max());
    std::printf("%s\n", good ? "OK: link good for the robot (< 0.1 % errors)"
                             : "NOT OK: check wiring and ground, try a lower spi.hz");
    return good ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "spine_test: %s\n", e.what());
    return 1;
  }
}
