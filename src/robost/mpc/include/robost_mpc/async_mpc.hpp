// The MPC solve on its own thread, beside the control loop (on the robot: on its own CPU
// core). The control loop posts each problem and picks up the finished solution at a later
// tick, so a solve that takes milliseconds never holds up a control period.
//
// The mailbox holds one problem: a newer one replaces a problem the worker has not started
// (latest wins). One worker serves every controller made from the same configuration (the
// robot makes a new controller at each entry into walking): each controller posts under
// its own client tag and takes only its own results, so a new controller never gets the
// forces an old one asked for. After the first problem of a size nothing allocates.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

#include "robost_mpc/convex_mpc.hpp"

namespace robost_mpc {

class AsyncMpc {
 public:
  // `thread_init` runs first on the worker thread (the robot pins it to a core and sets its
  // priority there).
  explicit AsyncMpc(const MpcParams& params, std::function<void()> thread_init = {});
  ~AsyncMpc();
  AsyncMpc(const AsyncMpc&) = delete;
  AsyncMpc& operator=(const AsyncMpc&) = delete;

  int NewClient();  // a tag for a new controller
  // Hands over a problem built at `tick` (copied; replaces one not yet started).
  void Post(int client, long tick, const MpcProblem& problem);
  // The newest finished solve of `client` not taken yet, with the tick of its problem.
  bool Take(int client, MpcSolution* solution, long* tick);
  void SetMu(double mu);  // applies from the next solve

 private:
  void Run();

  ConvexMpc mpc_;
  std::function<void()> thread_init_;
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  int clients_ = 0;
  double mu_;
  bool mu_changed_ = false;
  MpcProblem in_, work_;  // mailbox, and the problem being solved (buffers swapped)
  int in_client_ = -1;
  long in_tick_ = 0;
  bool in_full_ = false;
  MpcSolution out_;
  int out_client_ = -1;
  long out_tick_ = 0;
  bool out_full_ = false;
  std::thread thread_;  // last: starts after everything above exists
};

}  // namespace robost_mpc
