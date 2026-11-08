// Read (only) RobStride parameters: limits, zero mode, loop gains, bus voltage.
// Nothing is written and the motors are not enabled.
//
//   motor_params can1 16 17 18
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "robstride.hpp"

namespace {
enum class T { kU8, kI8, kU16, kU32, kF32 };
struct Param {
  uint16_t index;
  T type;
  const char* name;
};
// robstride_dynamics protocol.py ParameterType (RS06 manual 4.1.11).
constexpr Param kParams[] = {
    {0x7005, T::kI8, "run_mode (0 = MIT)"},
    {0x700B, T::kF32, "limit_torque [N m]"},
    {0x7018, T::kF32, "limit_cur [A]"},
    {0x7017, T::kF32, "limit_spd [rad/s]"},
    {0x7029, T::kU8, "zero_sta (0: 0..2pi, 1: -pi..pi)"},
    {0x7028, T::kU32, "canTimeout (20000 = 1 s)"},
    {0x701C, T::kF32, "VBUS [V]"},
    {0x7019, T::kF32, "mechPos [rad]"},
    {0x701E, T::kF32, "loc_kp"},
    {0x701F, T::kF32, "spd_kp"},
    {0x7020, T::kF32, "spd_ki"},
    {0x7010, T::kF32, "cur_kp"},
    {0x7011, T::kF32, "cur_ki"},
    {0x7014, T::kF32, "cur_filter_gain"},
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: motor_params CHANNEL ID [ID...]\n");
    return 2;
  }
  try {
    robstride::Bus bus(argv[1]);
    for (int a = 2; a < argc; ++a) {
      const uint8_t id = uint8_t(std::atoi(argv[a]));
      std::printf("id %d:\n", id);
      for (const Param& p : kParams) {
        uint8_t v[4];
        if (!robstride::ReadParameter(bus, id, p.index, v)) {
          std::printf("  %-36s (no reply)\n", p.name);
          continue;
        }
        std::string text;
        char buf[64];
        switch (p.type) {
          case T::kU8: std::snprintf(buf, sizeof buf, "%u", v[0]); break;
          case T::kI8: std::snprintf(buf, sizeof buf, "%d", int8_t(v[0])); break;
          case T::kU16: std::snprintf(buf, sizeof buf, "%u", unsigned(v[0] | v[1] << 8)); break;
          case T::kU32: {
            uint32_t u;
            std::memcpy(&u, v, 4);
            std::snprintf(buf, sizeof buf, "%u", u);
            break;
          }
          case T::kF32: {
            float f;
            std::memcpy(&f, v, 4);
            std::snprintf(buf, sizeof buf, "%.4g", f);
            break;
          }
        }
        std::printf("  %-36s %s\n", p.name, buf);
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
