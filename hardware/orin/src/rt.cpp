#include "rt.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <ctime>

namespace robot {

int64_t NowNs() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

void SleepUntilNs(int64_t t_ns) {
  timespec ts;
  ts.tv_sec = time_t(t_ns / 1000000000);
  ts.tv_nsec = long(t_ns % 1000000000);
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

std::string LockMemory() {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
    return std::string("mlockall: ") + std::strerror(errno) + " (setcap cap_ipc_lock, see README)";
  return "";
}

std::string MakeRealtime(const char* name, int cpu, int priority) {
  std::string warn;
  pthread_setname_np(pthread_self(), name);
  const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
  if (cpu >= 0 && cpu < ncpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
      warn += std::string(name) + ": cannot pin to CPU " + std::to_string(cpu) + ". ";
  }
  if (priority > 0) {
    sched_param sp{};
    sp.sched_priority = priority;
    if (pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp) != 0)
      warn += std::string(name) + ": no SCHED_FIFO (setcap cap_sys_nice, see README). ";
  }
  return warn;
}

}  // namespace robot
