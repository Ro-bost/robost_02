// Fake RobStride motors on a (virtual) CAN bus, to try can_bench without hardware:
// replies to every MIT / enable / disable / parameter-write frame addressed to one of
// the given ids with a status frame, after --delay-us.
//
//   sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up
//   fake_motors vcan0 17,18 --delay-us 100 &
//   can_bench --bus vcan0=17:rs-06,18:rs-06 --rate 1000 --duration 5
//
// vcan has no bit timing, so this checks the loop logic, not the bus load.
#include <time.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>

#include "robstride.hpp"

using namespace robstride;

namespace {
std::atomic<bool> g_stop{false};
void OnSignal(int) { g_stop = true; }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: fake_motors CHANNEL ID[,ID...] [--delay-us US=100]\n");
    return 2;
  }
  std::set<int> ids;
  for (std::string s = argv[2]; !s.empty();) {
    const size_t c = s.find(',');
    ids.insert(std::atoi(s.substr(0, c).c_str()));
    s = c == std::string::npos ? "" : s.substr(c + 1);
  }
  long delay_us = 100;
  if (argc >= 5 && std::string(argv[3]) == "--delay-us") delay_us = std::atol(argv[4]);
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  try {
    Bus bus(argv[1]);
    std::printf("fake motors %s on %s, reply delay %ld us\n", argv[2], argv[1], delay_us);
    long replies = 0;
    while (!g_stop) {
      can_frame f;
      if (!bus.Receive(&f, 100000)) continue;
      if (!(f.can_id & CAN_EFF_FLAG)) continue;
      const uint32_t id = f.can_id & CAN_EFF_MASK;
      const uint8_t kind = (id >> 24) & 0x1F, device = id & 0xFF;
      if (!ids.count(device)) continue;
      if (kind != type::kOperationControl && kind != type::kEnable && kind != type::kDisable &&
          kind != type::kWriteParameter)
        continue;
      if (delay_us > 0) {
        timespec ts{0, delay_us * 1000};
        nanosleep(&ts, nullptr);
      }
      can_frame r{};
      r.can_id = MakeId(type::kOperationStatus, device, kHostId) | CAN_EFF_FLAG;
      r.can_dlc = 8;
      // position / velocity / torque at mid scale (0), temperature 25.0 C
      const uint8_t data[8] = {0x7F, 0xFF, 0x7F, 0xFF, 0x7F, 0xFF, 0x00, 0xFA};
      for (int i = 0; i < 8; ++i) r.data[i] = data[i];
      if (bus.Send(r)) ++replies;
    }
    std::printf("sent %ld replies\n", replies);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
