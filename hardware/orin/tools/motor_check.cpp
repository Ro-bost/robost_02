// motor_check: find the motors and read their angles.
//
//   motor_check --scan [--board 0|1|both] [--config FILE] [--fake]
//       asks every id 1..127 on every bus for a parameter (the motors stay off) and lists who
//       answers, with the joint robot.conf has for that bus and id
//   motor_check [--leg FR|FL|RR|RL|all] [--seconds 60] [--config FILE] [--fake]
//       the leg's motors enabled with zero torque; prints joint angles [deg] and raw motor
//       angles [rad] 10 times a second. Move each joint by hand: the joint angle must grow in
//       the joint's positive direction (else flip motor.XX.part's dir and calibrate again).

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "app.hpp"
#include "fake_robot.hpp"
#include "hardware.hpp"
#include "rt.hpp"
#include "session.hpp"

using namespace robot;

namespace {

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "motor_check: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: motor_check [--scan | --leg FR|FL|RR|RL|all] [options]\n%s"
               "  --scan             list the motors on every bus (they stay off)\n"
               "  --board 0|1|both   boards to scan (default both)\n"
               "  --leg L            legs to read with zero torque (default all)\n"
               "  --seconds S        how long to read (default 60, Ctrl+C stops)\n",
               CommonOptions::Help());
  std::exit(error.empty() ? 0 : 2);
}

int Scan(const RobotConfig& cfg, bool fake_mode, std::array<bool, 2> use) {
  std::unique_ptr<FakeRobot> fake;
  if (fake_mode) {
    fake = std::make_unique<FakeRobot>(cfg, FakeOffsets(cfg));
    fake->Start(-1);
  }
  std::map<std::tuple<int, int, int>, std::string> configured;  // (board, bus, id) -> joint
  for (int j = 0; j < 12; ++j)
    configured[{cfg.board[j / 3], cfg.bus[j / 3], cfg.motor[j / 3][j % 3].id}] =
        std::string(kLegNames[j / 3]) + "." + kPartNames[j % 3] + " (" +
        cfg.motor[j / 3][j % 3].model + ")";
  {
    Hardware hw(cfg, fake.get(), use);
    hw.CheckBoards();
    std::set<std::tuple<int, int, int>> found;
    auto harvest = [&](int b, const spine_reply_t& r) {
      for (int bus = 0; bus < SPINE_BUSES; ++bus)
        for (int i = 0; i < r.count[bus]; ++i) {
          const spine_frame_t& f = r.frames[bus][i];
          if (!(f.id & SPINE_ID_EXT)) continue;
          const uint32_t id = f.id & SPINE_ID_MASK;
          const int type = int(id >> 24) & 0x1F;
          if (type == robstride::type::kReadParameter || type == robstride::type::kOperationStatus)
            found.insert({b, bus, int((id >> 8) & 0xFF)});
        }
    };
    for (int first = 1; first <= 127 && !StopRequested(); first += SPINE_SLOTS) {
      for (int b = 0; b < 2; ++b) {
        if (!hw.used(b)) continue;
        FrameSet f;
        uint8_t expect[SPINE_BUSES] = {0, 0};
        for (int bus = 0; bus < SPINE_BUSES; ++bus)
          for (int id = first; id < first + SPINE_SLOTS && id <= 127; ++id) {
            f.Add(bus, robstride::EncodeRead(uint8_t(id), robstride::param::kRunMode));
            ++expect[bus];
          }
        if (hw.board(b).Exchange(SPINE_CMD_NORMAL, f, expect, 2500)) harvest(b, hw.board(b).reply());
      }
      SleepNs(3500000);
      for (int b = 0; b < 2; ++b)
        if (hw.used(b) && hw.board(b).Collect()) harvest(b, hw.board(b).reply());
      SleepNs(300000);
    }
    hw.Disarm();
    std::printf("\nmotors that answered:\n");
    for (const auto& [b, bus, id] : found) {
      const auto it = configured.find({b, bus, id});
      std::printf("  board %d CAN%d  id 0x%02X (%3d)  %s\n", b, bus + 1, id, id,
                  it == configured.end() ? "<not in robot.conf>" : it->second.c_str());
    }
    int missing = 0;
    for (const auto& [key, name] : configured) {
      if (!hw.used(std::get<0>(key)) || found.count(key)) continue;
      if (!missing++) std::printf("in robot.conf but silent:\n");
      std::printf("  board %d CAN%d  id 0x%02X  %s\n", std::get<0>(key), std::get<1>(key) + 1,
                  std::get<2>(key), name.c_str());
    }
    if (found.empty())
      std::printf("  none: motor power on? CAN H/L swapped? 120 ohm at both ends of each bus?\n");
  }
  return 0;
}

int Passive(const RobotConfig& cfg, bool fake, const std::vector<int>& legs, double seconds) {
  Bench bench(cfg, fake, legs);
  bench.EnableAll();
  Motors& m = bench.motors();
  std::printf("motors enabled with zero torque. Move the joints by hand; Ctrl+C stops.\n");
  const double hz = 200.0;
  const int64_t period = int64_t(1e9 / hz), t0 = NowNs();
  int64_t next = t0;
  long k = 0;
  while (!StopRequested() && NowNs() - t0 < int64_t(seconds * 1e9)) {
    SleepUntilNs(next);
    next += period;
    bench.Poll();
    const std::string why = bench.Check(50.0, hz);
    if (!why.empty()) throw std::runtime_error(why);
    if (k++ % 20) continue;
    Vec12 q, qd, tau;
    m.JointState(&q, &qd, &tau);
    std::printf("t=%5.1f", double(NowNs() - t0) * 1e-9);
    for (int leg : legs) {
      std::printf(" | %s", kLegNames[leg]);
      for (int p = 0; p < 3; ++p) {
        const int j = 3 * leg + p;
        if (std::isfinite(q(j))) std::printf(" %+7.1f", q(j) * 180.0 / M_PI);
        else std::printf("       ?");
      }
      std::printf(" deg (raw");
      for (int p = 0; p < 3; ++p) std::printf(" %+.3f", m.state(3 * leg + p).pos);
      std::printf(")");
      if (std::isfinite(q(3 * leg + 2)) && q(3 * leg + 2) < robost_mpc::kKneeSoftFoldQ)
        std::printf(" KNEE PAST 140 deg");
    }
    std::printf("\n");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CommonOptions common;
  bool scan = false;
  std::string leg = "all";
  double seconds = 60.0;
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
      else if (a == "--scan") scan = true;
      else if (a == "--leg") leg = value();
      else if (a == "--seconds") seconds = std::stod(value());
      else if (a == "--board") {
        const std::string b = value();
        use = {b == "0" || b == "both", b == "1" || b == "both"};
        if (!use[0] && !use[1]) Usage("--board 0, 1 or both");
      } else Usage("unknown option " + a);
    }
    InstallStopSignals();
    const RobotConfig cfg = RobotConfig::From(common.Load());
    if (scan) return Scan(cfg, common.fake, use);
    return Passive(cfg, common.fake, ParseLegs(leg), seconds);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "motor_check: %s\n", e.what());
    return 1;
  }
}
