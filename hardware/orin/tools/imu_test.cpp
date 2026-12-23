// imu_test: what the EBIMU sends and how robot.conf maps it onto the robot.
//
//   imu_test [--raw] [--setup] [--seconds 60] [--config FILE] [--fake]
//
//   (default)  10 lines a second: frame rate, roll / pitch / yaw, gyro, acceleration in body
//              axes, and the gravity check (accelerometer vs orientation, small when imu.axes
//              / imu.world / imu.quat are right). Tilt the robot nose down: pitch must grow
//              (positive pitch = nose down); roll right side down: roll grows.
//   --raw      the bytes as they arrive, in hex (to find the frame layout: 55 55 ...)
//   --setup    sends imu.setup first, one <command> at a time (the sensor stores it)

#include <poll.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "app.hpp"
#include "fake_robot.hpp"
#include "imu_ebimu.hpp"
#include "rt.hpp"

using namespace robot;

namespace {

[[noreturn]] void Usage(const std::string& error) {
  if (!error.empty()) std::fprintf(stderr, "imu_test: %s\n\n", error.c_str());
  std::fprintf(stderr,
               "usage: imu_test [--raw] [--setup] [--seconds S] [options]\n%s"
               "  --raw              hex dump of the incoming bytes\n"
               "  --setup            send imu.setup (e.g. <sof2><sog1>...) first\n"
               "  --seconds S        how long (default 60, Ctrl+C stops)\n",
               CommonOptions::Help());
  std::exit(error.empty() ? 0 : 2);
}

void Raw(int fd, double seconds) {
  const int64_t t0 = NowNs();
  uint8_t buf[256];
  int col = 0;
  long total = 0;
  while (!StopRequested() && NowNs() - t0 < int64_t(seconds * 1e9)) {
    pollfd p{fd, POLLIN, 0};
    if (poll(&p, 1, 100) <= 0) continue;
    const ssize_t n = read(fd, buf, sizeof buf);
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == 0x55 && i + 1 < n && buf[i + 1] == 0x55 && col) {
        std::printf("\n");
        col = 0;
      }
      std::printf("%02X ", buf[i]);
      if (++col >= 32) {
        std::printf("\n");
        col = 0;
      }
    }
    total += n > 0 ? n : 0;
  }
  std::printf("\n%ld bytes in %.1f s\n", total, double(NowNs() - t0) * 1e-9);
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  CommonOptions common;
  bool raw = false, setup = false;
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
      else if (a == "--raw") raw = true;
      else if (a == "--setup") setup = true;
      else if (a == "--seconds") seconds = std::stod(value());
      else Usage("unknown option " + a);
    }
    InstallStopSignals();
    const RobotConfig cfg = RobotConfig::From(common.Load());
    std::unique_ptr<FakeRobot> fake;
    int fd = -1;
    if (common.fake) {
      fake = std::make_unique<FakeRobot>(cfg, FakeOffsets(cfg));
      fake->Start(-1);
      fd = fake->TakeImuFd();
    }
    std::printf("IMU: %s at %d baud, fields '", common.fake ? "fake" : cfg.imu.device.c_str(),
                cfg.imu.baud);
    for (const auto& f : cfg.imu.fields) std::printf(" %s", f.c_str());
    std::printf(" '\n");
    if (raw) {
      if (fd < 0) fd = OpenSerial(cfg.imu.device, cfg.imu.baud);
      Raw(fd, seconds);
      close(fd);
      return 0;
    }
    ImuReader imu(cfg.imu, fd);
    if (setup) {
      if (cfg.imu.setup.empty()) throw std::runtime_error("imu.setup is empty in robot.conf");
      std::string cmd;
      for (char c : cfg.imu.setup) {
        if (c == ' ') continue;
        cmd += c;
        if (c == '>') {
          std::printf("send %s\n", cmd.c_str());
          imu.Send(cmd);
          SleepNs(200000000);
          cmd.clear();
        }
      }
    }
    imu.Start(-1);
    const int64_t t0 = NowNs();
    int64_t last = t0;
    long last_frames = 0;
    while (!StopRequested() && NowNs() - t0 < int64_t(seconds * 1e9)) {
      SleepNs(100000000);
      const int64_t now = NowNs();
      const long frames = imu.frames();
      const double hz = double(frames - last_frames) / (double(now - last) * 1e-9);
      last = now;
      last_frames = frames;
      ImuSample s;
      if (!imu.Latest(&s)) {
        std::printf("no frames yet (%ld bad checksums) - try --raw\n", imu.bad_checksum());
        continue;
      }
      const ImuBody b = ToBody(s, cfg.imu);
      const double roll = std::atan2(b.R(2, 1), b.R(2, 2)) * 180.0 / M_PI;
      const double pitch = -std::asin(std::clamp(b.R(2, 0), -1.0, 1.0)) * 180.0 / M_PI;
      const double yaw = std::atan2(b.R(1, 0), b.R(0, 0)) * 180.0 / M_PI;
      std::printf("%4.0f Hz | rpy %+6.1f %+6.1f %+7.1f deg | gyro %+6.1f %+6.1f %+6.1f deg/s | "
                  "acc %+6.2f %+6.2f %+6.2f m/s2 | gravity check %4.1f deg | bad %ld, variant %d\n",
                  hz, roll, pitch, yaw, b.gyro(0) * 180.0 / M_PI, b.gyro(1) * 180.0 / M_PI,
                  b.gyro(2) * 180.0 / M_PI, b.acc(0), b.acc(1), b.acc(2), GravityMismatchDeg(b),
                  imu.bad_checksum(), imu.checksum_variant());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "imu_test: %s\n", e.what());
    return 1;
  }
}
