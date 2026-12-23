#include "app.hpp"

#include <limits.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <stdexcept>

namespace robot {
namespace {

std::atomic<int> g_signals{0};

void OnSignal(int) {
  if (++g_signals > 1) {
    // A second Ctrl+C while stopping: leave now. The bridges' watchdog damps the motors
    // 50 ms later and switches them off after 2 s; the motors' own CAN timeout stops them too.
    const char msg[] = "\nsecond stop signal: exiting at once (bridge watchdog takes over)\n";
    ssize_t n = write(STDERR_FILENO, msg, sizeof msg - 1);
    (void)n;
    std::_Exit(2);
  }
}

}  // namespace

std::string ExeDir() {
  char buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return ".";
  std::string p(buf, size_t(n));
  const auto slash = p.rfind('/');
  return slash == std::string::npos ? "." : p.substr(0, slash);
}

std::string DefaultConfigPath() { return ExeDir() + "/../config/robot.conf"; }

std::string Timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y%m%d_%H%M%S", &tm);
  return buf;
}

bool CommonOptions::Take(int argc, char** argv, int* i) {
  const std::string a = argv[*i];
  auto value = [&]() -> std::string {
    if (*i + 1 >= argc) throw std::runtime_error(a + " wants a value");
    return argv[++*i];
  };
  if (a == "--config") {
    config = value();
  } else if (a == "--set") {
    const std::string kv = value();
    if (kv.find('=') == std::string::npos) throw std::runtime_error("--set wants key=value");
    sets.push_back(kv);
  } else if (a == "--fake") {
    fake = true;
  } else {
    return false;
  }
  return true;
}

Config CommonOptions::Load() const {
  Config c = Config::Load(config.empty() ? DefaultConfigPath() : config);
  for (const std::string& kv : sets) {
    const auto eq = kv.find('=');
    c.Set(kv.substr(0, eq), kv.substr(eq + 1));
  }
  return c;
}

const char* CommonOptions::Help() {
  return "  --config FILE      robot.conf (default: <exe>/../config/robot.conf)\n"
         "  --set key=value    override a robot.conf setting (repeatable)\n"
         "  --fake             simulated robot behind the same interfaces (no hardware)\n";
}

void InstallStopSignals() {
  struct sigaction sa {};
  sa.sa_handler = OnSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGHUP, &sa, nullptr);  // the ssh connection dropped
  std::signal(SIGPIPE, SIG_IGN);     // output piped into a program that quit: keep running
}

bool StopRequested() { return g_signals.load() > 0; }
void RequestStop() { g_signals.store(std::max(1, g_signals.load())); }

}  // namespace robot
