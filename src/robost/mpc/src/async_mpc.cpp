#include "robost_mpc/async_mpc.hpp"

#include <utility>

namespace robost_mpc {

AsyncMpc::AsyncMpc(const MpcParams& params, std::function<void()> thread_init)
    : mpc_(params), thread_init_(std::move(thread_init)), mu_(params.mu),
      thread_([this] { Run(); }) {}

AsyncMpc::~AsyncMpc() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_one();
  thread_.join();
}

int AsyncMpc::NewClient() {
  std::lock_guard<std::mutex> lock(mutex_);
  return clients_++;
}

void AsyncMpc::Post(int client, long tick, const MpcProblem& problem) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    in_ = problem;  // same sizes as last time: copies into the existing buffers
    in_client_ = client;
    in_tick_ = tick;
    in_full_ = true;
  }
  wake_.notify_one();
}

bool AsyncMpc::Take(int client, MpcSolution* solution, long* tick) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!out_full_) return false;
  out_full_ = false;
  if (out_client_ != client) return false;  // an earlier controller's: dropped
  *solution = out_;
  *tick = out_tick_;
  return true;
}

void AsyncMpc::SetMu(double mu) {
  std::lock_guard<std::mutex> lock(mutex_);
  mu_ = mu;
  mu_changed_ = true;
}

void AsyncMpc::Run() {
  if (thread_init_) thread_init_();
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock, [this] { return stop_ || in_full_; });
    if (stop_) return;
    std::swap(in_, work_);  // swaps the buffers, no copy
    in_full_ = false;
    const int client = in_client_;
    const long tick = in_tick_;
    if (mu_changed_) {
      mpc_.set_mu(mu_);
      mu_changed_ = false;
    }
    lock.unlock();
    const MpcSolution solution = mpc_.Solve(work_);
    lock.lock();
    out_ = solution;
    out_client_ = client;
    out_tick_ = tick;
    out_full_ = true;
  }
}

}  // namespace robost_mpc
