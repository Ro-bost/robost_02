// pad_test: the pad's raw evdev events and what the teleop gets from them (pad.buttons /
// pad.axes in robot.conf map the codes).
//
//   pad_test [--keyboard] [--seconds 60] [--config FILE]
//
// Press every button and move every stick: the raw line shows the evdev code, the mapped
// line what the robot would see (lx/ly left stick, rx right stick x, A B Y LB RB).

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "app.hpp"
#include "gamepad.hpp"
#include "rt.hpp"

using namespace robot;

namespace {

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "pad_test: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: pad_test [--keyboard] [--seconds S] [--config FILE]\n"
               "  --keyboard         test the terminal keys instead of the pad\n"
               "  --seconds S        how long (default 60, Ctrl+C stops)\n");
  std::exit(error.empty() ? 0 : 2);
}

std::string Line(const GamepadState& p) {
  char b[160];
  std::snprintf(b, sizeof b, "%s lx %+.2f ly %+.2f rx %+.2f ry %+.2f |%s%s%s%s%s",
                p.connected ? "connected" : "LOST     ", p.lx, p.ly, p.rx, p.ry, p.a ? " A" : "",
                p.b ? " B" : "", p.y ? " Y" : "", p.lb ? " LB" : "", p.rb ? " RB" : "");
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CommonOptions common;
  bool keyboard = false;
  double seconds = 60.0;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) Usage(a + " wants a value");
        return argv[++i];
      };
      if (common.Take(argc, argv, &i)) continue;
      if (a == "-h" || a == "--help") Usage("");
      else if (a == "--keyboard") keyboard = true;
      else if (a == "--seconds") seconds = std::stod(value());
      else Usage("unknown option " + a);
    }
    InstallStopSignals();
    const RobotConfig cfg = RobotConfig::From(common.Load());
    std::unique_ptr<PadSource> src;
    if (keyboard) {
      auto k = std::make_unique<KeyboardPad>();
      if (!k->ok()) throw std::runtime_error("stdin is not a terminal");
      k->Start(-1);
      std::printf("keys: w/s a/d q/e (capitals: full), Enter A, Backspace B, g Y, space or x LB+RB\n");
      src = std::move(k);
    } else {
      const std::string found = EvdevPad::FindDevice();
      std::printf("pad device: %s (pad.device = %s)\n",
                  found.empty() ? "none found yet" : found.c_str(), cfg.pad.device.c_str());
      auto p = std::make_unique<EvdevPad>(cfg.pad);
      p->set_echo(true);
      p->Start(-1);
      src = std::move(p);
    }
    std::string last;
    const int64_t t0 = NowNs();
    while (!StopRequested() && NowNs() - t0 < int64_t(seconds * 1e9)) {
      SleepNs(50000000);
      const std::string line = Line(src->Get());
      if (line != last) {
        std::printf("mapped: %s   [%s]\n", line.c_str(), src->Describe().c_str());
        last = line;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pad_test: %s\n", e.what());
    return 1;
  }
}
