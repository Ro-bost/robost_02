#include "hardware.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "fake_robot.hpp"
#include "rt.hpp"

namespace robot {
namespace {

constexpr int64_t kMs = 1000000;
// Pause between setup transactions: the bridge needs a few tens of microseconds to take a
// command and arm its next reply.
constexpr int64_t kGapNs = 300000;

std::string Hex(unsigned v) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%02X", v);
  return b;
}

}  // namespace

Hardware::Hardware(const RobotConfig& cfg, FakeRobot* fake, std::array<bool, 2> use)
    : cfg_(cfg) {
  for (int b = 0; b < 2; ++b) {
    if (!use[size_t(b)]) continue;
    std::unique_ptr<Bridge> bridge =
        fake ? fake->MakeBridge(b) : OpenSpidev(cfg.spi_dev[size_t(b)], cfg.spi_hz);
    boards_[size_t(b)] = std::make_unique<SpineBoard>(std::move(bridge), b);
  }
}

std::vector<int> Hardware::JointsOnUsedBoards(const Motors& m) const {
  std::vector<int> j;
  for (int k = 0; k < kMotors; ++k)
    if (used(m.board(k))) j.push_back(k);
  return j;
}

std::string Hardware::Where(const Motors& m, int j) {
  return Motors::Name(j) + " (id " + Hex(m.id(j)) + ", board " + std::to_string(m.board(j)) +
         " CAN" + std::to_string(m.bus(j) + 1) + ")";
}

void Hardware::CheckBoards(int rounds) {
  for (int b = 0; b < 2; ++b) {
    if (!used(b)) continue;
    SpineBoard& sb = board(b);
    const uint8_t none[SPINE_BUSES] = {0, 0};
    FrameSet prev;
    int valid = 0, echoed = 0;
    for (int k = 0; k < rounds; ++k) {
      // A pattern that changes every round: the reply must carry the previous one.
      FrameSet f;
      for (int bus = 0; bus < SPINE_BUSES; ++bus)
        for (int i = 0; i < 1 + (k + bus) % SPINE_SLOTS; ++i) {
          can_frame c{};
          c.can_id = uint32_t(0x1000000 + (k << 8) + (bus << 4) + i) | CAN_EFF_FLAG;
          c.can_dlc = 8;
          for (int n = 0; n < 8; ++n) c.data[n] = uint8_t(k * 31 + bus * 7 + i * 3 + n);
          f.Add(bus, c);
        }
      const bool ok = sb.Exchange(SPINE_CMD_ECHO, f, none, 0);
      if (ok) ++valid;
      if (ok && k > 0 && sb.in_order()) {
        const spine_reply_t& r = sb.reply();
        bool same = true;
        for (int bus = 0; bus < SPINE_BUSES && same; ++bus) {
          same = r.count[bus] == prev.n[bus];
          for (int i = 0; same && i < prev.n[bus]; ++i)
            same = std::memcmp(&r.frames[bus][i], &prev.f[bus][i], sizeof(spine_frame_t)) == 0;
        }
        if (same) ++echoed;
      }
      prev = f;
      SleepNs(kMs);
    }
    const std::string dev = sb.Name();
    if (valid == 0 && sb.seen_board >= 0 && sb.seen_board != b)
      throw std::runtime_error(
          "board " + std::to_string(b) + " (" + dev + ") answers as board " +
          std::to_string(sb.seen_board) +
          ": the two SPI cables are swapped, or the board-number jumper (PC0 to GND = board 1) "
          "is on the wrong Nucleo");
    if (valid == 0)
      throw std::runtime_error(
          "no valid reply from board " + std::to_string(b) + " (" + dev +
          "): check its power and USB/5 V, the SPI wires (SCK, MISO, MOSI, NSS) and the common "
          "ground, and that the firmware runs (LD2 blinks; serial log at 115200)");
    if (echoed < rounds - 3)
      throw std::runtime_error(
          "board " + std::to_string(b) + " (" + dev + "): only " + std::to_string(echoed) + " of " +
          std::to_string(rounds - 1) + " link tests came back intact (" + std::to_string(valid) +
          " valid replies): noisy or long SPI wires? lower spi.hz, check the ground (spine_test)");
    std::printf("board %d (%s): link ok (%d/%d echoes)%s\n", b, dev.c_str(), echoed, rounds - 1,
                sb.boots ? ", bridge just started" : "");
  }
}

void Hardware::LoadSafeFrames(const Motors& m, const std::vector<int>& joints,
                              const Eigen::Vector3d& damp_kd) {
  const uint8_t none[SPINE_BUSES] = {0, 0};
  for (int b = 0; b < 2; ++b) {
    if (!used(b)) continue;
    FrameSet damp, off;
    for (int j : joints)
      if (m.board(j) == b) {
        damp.Add(m.bus(j), m.Damp(j, damp_kd(j % 3)));
        off.Add(m.bus(j), robstride::EncodeDisable(m.id(j)));
      }
    SpineBoard& sb = board(b);
    const uint8_t want = (damp.n[0] || damp.n[1] ? SPINE_STATE_DAMP_LOADED : 0) |
                         (off.n[0] || off.n[1] ? SPINE_STATE_OFF_LOADED : 0);
    bool loaded = false;
    for (int attempt = 0; attempt < 5 && !loaded; ++attempt) {
      sb.Exchange(SPINE_CMD_SET_DAMP, damp, none, 0);
      SleepNs(kGapNs);
      sb.Exchange(SPINE_CMD_SET_OFF, off, none, 0);
      SleepNs(kGapNs);
      // This reply was armed after SET_OFF: it shows both sets.
      loaded = sb.Exchange(SPINE_CMD_ECHO, FrameSet{}, none, 0) &&
               (sb.reply().state & want) == want;
      SleepNs(kGapNs);
    }
    if (!loaded)
      throw std::runtime_error("board " + std::to_string(b) +
                               ": the watchdog frames did not load (spine_test)");
  }
}

int Hardware::Exchange(Motors& m, const Outbox& out, uint16_t deadline_us) {
  int bad = 0;
  for (int b = 0; b < 2; ++b) {
    if (!used(b)) continue;
    SpineBoard& sb = board(b);
    if (sb.Exchange(SPINE_CMD_NORMAL, out.set[size_t(b)], out.expect[b], deadline_us))
      m.Decode(b, sb.reply());
    else
      ++bad;
  }
  return bad;
}

int Hardware::Collect(Motors& m) {
  int bad = 0;
  for (int b = 0; b < 2; ++b) {
    if (!used(b)) continue;
    SpineBoard& sb = board(b);
    if (sb.Collect())
      m.Decode(b, sb.reply());
    else
      ++bad;
  }
  return bad;
}

std::vector<int> Hardware::Request(Motors& m, const std::vector<int>& joints,
                                   const std::function<can_frame(int)>& make, int tries) {
  std::vector<int> missing = joints;
  for (int attempt = 0; attempt < tries && !missing.empty(); ++attempt) {
    Outbox out;
    for (int j : missing) {
      m.state(j).fault_frame = false;
      out.Add(m, j, make(j));
    }
    Exchange(m, out, 5000);  // its reply holds older frames: decoded, not counted
    std::array<long, kMotors> before{};
    for (int j : missing) before[size_t(j)] = m.state(j).replies;
    SleepNs(7 * kMs);  // the answers (or the 5 ms deadline) arm the bridges' replies
    Collect(m);
    SleepNs(kGapNs);
    std::vector<int> still;
    for (int j : missing)
      if (m.state(j).replies == before[size_t(j)] || m.state(j).fault_frame) still.push_back(j);
    missing = still;
  }
  return missing;
}

void Hardware::Configure(Motors& m, const std::vector<int>& joints, uint32_t can_timeout_raw) {
  auto fail = [&](const char* what, const std::vector<int>& missing) {
    std::string names;
    for (int j : missing)
      names += (names.empty() ? "" : ", ") + Where(m, j) +
               (m.state(j).fault_frame ? " [fault report]" : "");
    throw std::runtime_error(std::string("no answer to ") + what + " from " + names +
                             ": motor power, CAN wiring / termination, the id in robot.conf "
                             "(motor_check --scan)");
  };
  std::vector<int> missing = Request(m, joints, [&](int j) {
    return robstride::EncodeWriteInt8(m.id(j), robstride::param::kRunMode, 0);
  });
  if (!missing.empty()) fail("run mode", missing);
  if (can_timeout_raw > 0) {
    missing = Request(m, joints, [&](int j) {
      return robstride::EncodeWriteUint32(m.id(j), robstride::param::kCanTimeout, can_timeout_raw);
    });
    if (!missing.empty()) fail("CAN timeout", missing);
  }
}

void Hardware::Enable(Motors& m, const std::vector<int>& joints) {
  std::vector<int> missing =
      Request(m, joints, [&](int j) { return robstride::EncodeEnable(m.id(j)); });
  for (int j : joints)
    if (m.state(j).mode != 2 && std::find(missing.begin(), missing.end(), j) == missing.end())
      missing.push_back(j);
  if (!missing.empty()) {
    std::string names;
    for (int j : missing)
      names += (names.empty() ? "" : ", ") + Where(m, j) + " mode " +
               std::to_string(m.state(j).mode) + " flags " + Hex(m.state(j).flags);
    Disable(m, joints);
    throw std::runtime_error("enable failed: " + names);
  }
}

std::string Hardware::Disable(Motors& m, const std::vector<int>& joints) {
  const std::vector<int> missing =
      Request(m, joints, [&](int j) { return robstride::EncodeDisable(m.id(j)); });
  std::string names;
  for (int j : missing) names += (names.empty() ? "" : ", ") + Where(m, j);
  return names;
}

void Hardware::Disarm() {
  const uint8_t none[SPINE_BUSES] = {0, 0};
  for (int b = 0; b < 2; ++b) {
    if (!used(b)) continue;
    for (int k = 0; k < 3; ++k) {
      board(b).Exchange(SPINE_CMD_DISARM, FrameSet{}, none, 0);
      SleepNs(kGapNs);
    }
  }
}

}  // namespace robot
