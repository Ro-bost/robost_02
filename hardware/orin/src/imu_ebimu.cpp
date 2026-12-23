#include "imu_ebimu.hpp"

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <system_error>

#include "rt.hpp"

namespace robot {
namespace {

constexpr double kG = 9.80665;
constexpr double kDeg = M_PI / 180.0;

speed_t BaudConst(int baud) {
  switch (baud) {
    case 9600: return B9600;
    case 19200: return B19200;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 921600: return B921600;
    case 1000000: return B1000000;
    default: throw std::runtime_error("imu.baud " + std::to_string(baud) + " not supported");
  }
}

}  // namespace

int OpenSerial(const std::string& dev, int baud) {
  const int fd = open(dev.c_str(), O_RDWR | O_NOCTTY | O_CLOEXEC);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), "open " + dev);
  termios t{};
  if (tcgetattr(fd, &t) != 0) {
    const int e = errno;
    close(fd);
    throw std::system_error(e, std::generic_category(), dev + ": not a serial port");
  }
  cfmakeraw(&t);
  t.c_cflag |= CLOCAL | CREAD;
  t.c_cflag &= ~CRTSCTS;
  t.c_cc[VMIN] = 1;
  t.c_cc[VTIME] = 0;
  const speed_t sp = BaudConst(baud);
  cfsetispeed(&t, sp);
  cfsetospeed(&t, sp);
  if (tcsetattr(fd, TCSANOW, &t) != 0) {
    const int e = errno;
    close(fd);
    throw std::system_error(e, std::generic_category(), dev + ": cannot set " + std::to_string(baud));
  }
  tcflush(fd, TCIFLUSH);
  return fd;
}

namespace {

int16_t Sat16(double x) {
  const double r = std::round(x);
  return int16_t(std::max(-32768.0, std::min(32767.0, r)));
}

}  // namespace

ImuBody ToBody(const ImuSample& s, const ImuConfig& cfg) {
  Eigen::Matrix3d R_ws = s.quat.normalized().toRotationMatrix();  // sensor -> sensor world
  if (cfg.quat_world_to_sensor) R_ws.transposeInPlace();
  if (cfg.world_z_down) R_ws = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal() * R_ws;
  const Eigen::Matrix3d& B = cfg.to_body;  // body <- sensor
  ImuBody b;
  b.R = R_ws * B.transpose();
  b.gyro = B * s.gyro;
  b.acc = B * s.acc;
  return b;
}

double GravityMismatchDeg(const ImuBody& b) {
  const Eigen::Vector3d up_pred = b.R.transpose() * Eigen::Vector3d::UnitZ();
  const double n = b.acc.norm();
  if (n < 1e-6) return 180.0;
  const double c = std::max(-1.0, std::min(1.0, up_pred.dot(b.acc / n)));
  return std::acos(c) / kDeg;
}

EbimuParser::EbimuParser(const ImuConfig& cfg) : cfg_(cfg) {
  for (const std::string& f : cfg.fields) {
    if (f == "quat") {
      for (int r : {0, 1, 2, 3}) layout_.push_back(r);
    } else if (f == "gyro") {
      for (int r : {4, 5, 6}) layout_.push_back(r);
    } else if (f == "acc") {
      for (int r : {7, 8, 9}) layout_.push_back(r);
    } else if (f == "stamp") {
      layout_.push_back(10);
    } else if (f == "euler" || f == "mag") {
      for (int k = 0; k < 3; ++k) layout_.push_back(-1);
    } else {
      throw std::runtime_error("imu.fields: unknown output '" + f +
                               "' (quat, euler, gyro, acc, mag, stamp)");
    }
  }
  len_ = 2 + 2 * int(layout_.size()) + 2;
  if (len_ > int(sizeof buf_)) throw std::runtime_error("imu.fields: frame too long");
}

void EbimuParser::Drop(int k) {
  std::memmove(buf_, buf_ + k, size_t(n_ - k));
  n_ -= k;
  skipped += k;
}

bool EbimuParser::Push(uint8_t byte, ImuSample* out) {
  buf_[n_++] = byte;
  for (;;) {
    if (n_ >= 1 && buf_[0] != 0x55) {
      Drop(1);
      continue;
    }
    if (n_ >= 2 && buf_[1] != 0x55) {
      Drop(1);
      continue;
    }
    if (n_ < len_) return false;
    // checksum: 16-bit sum with / without the start bytes, high byte first / last
    unsigned with = 0, without = 0;
    for (int i = 0; i < len_ - 2; ++i) {
      with += buf_[i];
      if (i >= 2) without += buf_[i];
    }
    with &= 0xFFFFu;
    without &= 0xFFFFu;
    const unsigned be = unsigned(buf_[len_ - 2]) << 8 | buf_[len_ - 1];
    const unsigned le = unsigned(buf_[len_ - 1]) << 8 | buf_[len_ - 2];
    const bool match[4] = {with == be, without == be, with == le, without == le};
    bool ok;
    if (variant_ >= 0) {
      ok = match[variant_];
    } else {
      ok = false;
      for (int v = 0; v < 4; ++v)
        if (match[v]) {
          ok = true;
          if (++votes_[v] >= 10) variant_ = v;
        }
    }
    if (ok) {
      Decode(out);
      n_ = 0;
      ++frames;
      return true;
    }
    ++bad_checksum;
    Drop(1);
  }
}

void EbimuParser::Decode(ImuSample* out) const {
  double q[4] = {0, 0, 0, 1}, g[3] = {0, 0, 0}, a[3] = {0, 0, 0};
  for (size_t i = 0; i < layout_.size(); ++i) {
    const int16_t v = int16_t(uint16_t(buf_[2 + 2 * i]) << 8 | buf_[3 + 2 * i]);
    const int role = layout_[i];
    if (role >= 0 && role <= 3) q[role] = v / cfg_.quat_scale;
    else if (role >= 4 && role <= 6) g[role - 4] = v / cfg_.gyro_scale * kDeg;
    else if (role >= 7 && role <= 9) a[role - 7] = v / cfg_.acc_scale * kG * cfg_.acc_sign;
    else if (role == 10) out->stamp = uint16_t(v);
  }
  out->quat = Eigen::Quaterniond(q[3], q[2], q[1], q[0]);  // sent as z, y, x, w
  out->gyro = Eigen::Vector3d(g[0], g[1], g[2]);
  out->acc = Eigen::Vector3d(a[0], a[1], a[2]);
}

std::vector<uint8_t> EbimuParser::Encode(const ImuSample& s) const {
  std::vector<uint8_t> f(size_t(len_), 0);
  f[0] = f[1] = 0x55;
  const double q[4] = {s.quat.z(), s.quat.y(), s.quat.x(), s.quat.w()};
  for (size_t i = 0; i < layout_.size(); ++i) {
    const int role = layout_[i];
    double x = 0.0;
    if (role >= 0 && role <= 3) x = q[role] * cfg_.quat_scale;
    else if (role >= 4 && role <= 6) x = s.gyro(role - 4) / kDeg * cfg_.gyro_scale;
    else if (role >= 7 && role <= 9) x = s.acc(role - 7) * cfg_.acc_sign / kG * cfg_.acc_scale;
    else if (role == 10) x = double(int16_t(s.stamp));
    const uint16_t v = uint16_t(Sat16(x));
    f[2 + 2 * i] = uint8_t(v >> 8);
    f[3 + 2 * i] = uint8_t(v);
  }
  unsigned sum = 0;
  for (int i = 0; i < len_ - 2; ++i) sum += f[size_t(i)];
  f[size_t(len_ - 2)] = uint8_t(sum >> 8);
  f[size_t(len_ - 1)] = uint8_t(sum);
  return f;
}

ImuReader::ImuReader(const ImuConfig& cfg, int fd) : cfg_(cfg), parser_(cfg) {
  fd_ = fd >= 0 ? fd : OpenSerial(cfg.device, cfg.baud);
}

ImuReader::~ImuReader() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (fd_ >= 0) close(fd_);
}

void ImuReader::Start(int cpu) {
  thread_ = std::thread([this, cpu] { Run(cpu); });
}

void ImuReader::Run(int cpu) {
  const std::string warn = MakeRealtime("imu", cpu, 0);
  (void)warn;
  uint8_t buf[256];
  ImuSample s;
  long seq = 0;
  while (!stop_) {
    pollfd p{fd_, POLLIN, 0};
    const int r = poll(&p, 1, 50);
    if (r <= 0) continue;
    const ssize_t n = read(fd_, buf, sizeof buf);
    if (n <= 0) {
      if (n == 0 || (errno != EINTR && errno != EAGAIN)) SleepNs(10000000);
      continue;
    }
    for (ssize_t i = 0; i < n; ++i)
      if (parser_.Push(buf[i], &s)) {
        s.t_ns = NowNs();
        s.seq = ++seq;
        std::lock_guard<std::mutex> lock(mu_);
        latest_ = s;
        have_ = true;
      }
    frames_ = parser_.frames;
    bad_ = parser_.bad_checksum;
    variant_ = parser_.checksum_variant();
  }
}

bool ImuReader::Latest(ImuSample* s) const {
  // The control thread never waits for the reader thread: busy -> the sample it had.
  std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
  if (lock.owns_lock() && have_) {
    cached_ = latest_;
    cached_have_ = true;
  }
  if (!cached_have_) return false;
  *s = cached_;
  return true;
}

void ImuReader::Send(const std::string& text) {
  const ssize_t n = write(fd_, text.data(), text.size());
  if (n != ssize_t(text.size())) throw std::system_error(errno, std::generic_category(), "imu write");
}

}  // namespace robot
