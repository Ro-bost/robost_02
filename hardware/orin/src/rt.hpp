// Real-time helpers: monotonic clock, absolute sleeps, CPU pinning, SCHED_FIFO.
#pragma once

#include <cstdint>
#include <string>

namespace robot {

int64_t NowNs();                 // CLOCK_MONOTONIC
void SleepUntilNs(int64_t t_ns);  // absolute, CLOCK_MONOTONIC
inline void SleepNs(int64_t ns) { SleepUntilNs(NowNs() + ns); }

// Memory locked into RAM (no page faults in the loop). Returns "" or a warning.
std::string LockMemory();
// The calling thread on `cpu` (< 0 or past the last CPU: unchanged) with SCHED_FIFO `priority`
// (<= 0: unchanged). Returns "" or a warning (no CAP_SYS_NICE, ...).
std::string MakeRealtime(const char* name, int cpu, int priority);

}  // namespace robot
