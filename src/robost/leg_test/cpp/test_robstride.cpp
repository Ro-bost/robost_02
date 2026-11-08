// Frame encoding against the vendor Python SDK. Expected frames were captured from
// robstride_dynamics (RobstrideBus.write_operation_frame / enable / disable / write)
// with the RS06 table corrected to 50 rad/s, 36 N m, as run_real does.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "robstride.hpp"

using namespace robstride;

namespace {

int failures = 0;

void Expect(const char* name, const can_frame& f, uint32_t id, const char* hex) {
  char got[17];
  for (int i = 0; i < 8; ++i) std::snprintf(got + 2 * i, 3, "%02x", f.data[i]);
  const uint32_t got_id = f.can_id & CAN_EFF_MASK;
  const bool ok = (f.can_id & CAN_EFF_FLAG) && got_id == id && f.can_dlc == 8 &&
                  std::strcmp(got, hex) == 0;
  std::printf("%s %-28s 0x%08X %s\n", ok ? "ok  " : "FAIL", name, got_id, got);
  if (!ok) {
    std::printf("     expected                     0x%08X %s\n", id, hex);
    ++failures;
  }
}

void ExpectNear(const char* name, double got, double want, double tol) {
  const bool ok = std::abs(got - want) <= tol;
  std::printf("%s %-28s %.5f (want %.5f)\n", ok ? "ok  " : "FAIL", name, got, want);
  if (!ok) ++failures;
}

}  // namespace

int main() {
  const Range rs06 = ModelRange("rs-06"), rs02 = ModelRange("rs-02");
  // write_operation_frame(motor, position, kp, kd, velocity, torque)
  Expect("mit thigh", EncodeMit(17, {0.5, -3.0, 30.0, 1.2, 4.5}, rs06), 0x018FFE11,
         "8516785001890312");
  Expect("mit clipped", EncodeMit(17, {-20.0, 80.0, 6000.0, -1.0, -50.0}, rs06), 0x01000011,
         "0000fffeffff0000");
  Expect("mit hip rs-02", EncodeMit(16, {1.0, 2.0, 10.0, 0.5, -1.0}, rs02), 0x01787710,
         "8a2e85d0051e1999");
  Expect("mit zero", EncodeMit(17, {}, rs06), 0x017FFF11, "7fff7fff00000000");
  Expect("enable", EncodeEnable(17), 0x0300FF11, "0000000000000000");
  Expect("disable", EncodeDisable(17), 0x0400FF11, "0000000000000000");
  Expect("write run_mode 0", EncodeWriteInt8(17, param::kRunMode, 0), 0x1200FF11,
         "0570000000000000");
  Expect("write can_timeout 2000", EncodeWriteUint32(17, param::kCanTimeout, 2000), 0x1200FF11,
         "28700000d0070000");

  // Status reply: same scaling as run_real's decoder.
  can_frame r{};
  r.can_id = MakeId(type::kOperationStatus, (0x01 << 8) | 18, kHostId) | CAN_EFF_FLAG;
  r.can_dlc = 8;
  const uint8_t data[8] = {0x80, 0x00, 0x7F, 0xFF, 0x90, 0x00, 0x00, 0xFA};
  std::memcpy(r.data, data, 8);
  uint8_t device = 0;
  Status s;
  if (Decode(r, &device, &s, &rs06) != Reply::kStatus || device != 18) {
    std::printf("FAIL decode kind/device\n");
    ++failures;
  }
  ExpectNear("status pos", s.pos, (0x8000 / double(0x7FFF) - 1.0) * 4 * M_PI, 1e-12);
  ExpectNear("status vel", s.vel, 0.0, 1e-12);
  ExpectNear("status torque", s.torque, (0x9000 / double(0x7FFF) - 1.0) * 36.0, 1e-12);
  ExpectNear("status temp", s.temp, 25.0, 1e-12);
  ExpectNear("status flags", s.flags, 1, 0);

  std::printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
  return failures ? 1 : 0;
}
