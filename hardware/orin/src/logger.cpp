#include "logger.hpp"

#include <sys/stat.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include "config.hpp"
#include "rt.hpp"

namespace robot {
namespace {

void MakeDirs(const std::string& path) {
  for (size_t i = 1; i < path.size(); ++i)
    if (path[i] == '/') mkdir(path.substr(0, i).c_str(), 0775);
}

}  // namespace

Logger::Logger(const std::string& path, int cpu) : path_(path), ring_(kRing) {
  MakeDirs(path);
  f_ = std::fopen(path.c_str(), "w");
  if (!f_) throw std::runtime_error("cannot create log " + path + ": " + std::strerror(errno));
  std::fprintf(f_, "t,period_us,compute_us,phase,mode,cmd_vx,cmd_vy,cmd_wz,roll,pitch,yaw,"
                   "gx,gy,gz,ax,ay,az,px,py,pz,vx,vy,vz");
  const char* parts[3] = {"hip", "thigh", "calf"};
  for (const char* col : {"q", "qd", "tau", "qdes", "tauff"})
    for (int j = 0; j < 12; ++j) std::fprintf(f_, ",%s_%s_%s", col, kLegNames[j / 3], parts[j % 3]);
  std::fprintf(f_, ",fz_FR,fz_FL,fz_RR,fz_RL,spi_bad,stale_max,temp_max\n");
  thread_ = std::thread([this, cpu] { Run(cpu); });
}

Logger::~Logger() {
  stop_ = true;
  if (thread_.joinable()) thread_.join();
  if (f_) std::fclose(f_);
}

void Logger::Push(const LogRow& r) {
  const size_t head = head_.load(std::memory_order_relaxed);
  if (head - tail_.load(std::memory_order_acquire) >= kRing) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  ring_[head % kRing] = r;
  head_.store(head + 1, std::memory_order_release);
}

void Logger::Run(int cpu) {
  MakeRealtime("log", cpu, 0);
  for (;;) {
    const bool last = stop_.load();
    const size_t head = head_.load(std::memory_order_acquire);
    size_t tail = tail_.load(std::memory_order_relaxed);
    for (; tail != head; ++tail) Write(ring_[tail % kRing]);
    tail_.store(tail, std::memory_order_release);
    if (last) break;
    std::fflush(f_);
    SleepNs(50000000);
  }
  std::fflush(f_);
}

void Logger::Write(const LogRow& r) {
  std::fprintf(f_, "%.4f,%.0f,%.0f,%u,%u,%.3f,%.3f,%.3f", r.t, r.period_us, r.compute_us, r.phase,
               r.mode, r.cmd[0], r.cmd[1], r.cmd[2]);
  for (float v : r.rpy) std::fprintf(f_, ",%.4f", v);
  for (float v : r.gyro) std::fprintf(f_, ",%.4f", v);
  for (float v : r.acc) std::fprintf(f_, ",%.3f", v);
  for (float v : r.pos) std::fprintf(f_, ",%.4f", v);
  for (float v : r.vel) std::fprintf(f_, ",%.4f", v);
  for (float v : r.q) std::fprintf(f_, ",%.4f", v);
  for (float v : r.qd) std::fprintf(f_, ",%.3f", v);
  for (float v : r.tau) std::fprintf(f_, ",%.3f", v);
  for (float v : r.q_des) std::fprintf(f_, ",%.4f", v);
  for (float v : r.tau_ff) std::fprintf(f_, ",%.3f", v);
  for (float v : r.fz) std::fprintf(f_, ",%.1f", v);
  std::fprintf(f_, ",%u,%u,%.1f\n", r.spi_bad, r.stale_max, r.temp_max);
}

}  // namespace robot
