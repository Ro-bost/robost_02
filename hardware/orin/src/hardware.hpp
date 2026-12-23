// Bring-up and shutdown of the two bridges and the motors behind them, shared by rs06_robot
// and the tools (not the control loop's hot path, apart from Exchange):
//
//   CheckBoards     ECHO round trips: every board answers, with the number its jumper gives
//   LoadSafeFrames  the bridges' watchdog frames: damping (SET_DAMP) and disable (SET_OFF)
//   Request         frames to some motors, then their answers (a few ms; setup only)
//   Configure       run mode 0 (MIT) and the motors' own CAN timeout (0x7028)
//   Enable          type 3 frames: from here the motors want a frame at least every CAN
//                   timeout (0.1 s), so the caller starts its loop right away
//   Disable         type 4 frames, best effort
//   Disarm          the bridges' watchdog off: a clean exit
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "motors.hpp"
#include "spine_link.hpp"

namespace robot {

class FakeRobot;

// The frames of one exchange on both boards, and how many answers each bus should bring.
struct Outbox {
  std::array<FrameSet, 2> set;
  uint8_t expect[2][SPINE_BUSES] = {{0, 0}, {0, 0}};
  void Clear() { *this = Outbox{}; }
  // A frame for joint j's motor; `answered`: the motor replies to it (a status frame).
  bool Add(const Motors& m, int j, const can_frame& f, bool answered = true) {
    if (!set[m.board(j)].Add(m.bus(j), f)) return false;
    if (answered) ++expect[m.board(j)][m.bus(j)];
    return true;
  }
};

class Hardware {
 public:
  // Opens the boards in `use`: spidev (cfg.spi_dev, cfg.spi_hz), or the fake robot's bridges
  // when `fake` is given. Throws when a device cannot be opened.
  Hardware(const RobotConfig& cfg, FakeRobot* fake, std::array<bool, 2> use = {true, true});

  bool used(int b) const { return boards_[size_t(b)] != nullptr; }
  SpineBoard& board(int b) { return *boards_[size_t(b)]; }
  std::array<SpineBoard*, 2> boards() { return {boards_[0].get(), boards_[1].get()}; }
  // The joints whose board is in use.
  std::vector<int> JointsOnUsedBoards(const Motors& m) const;

  // Throws with what to check (power, wiring, swapped cables / jumper) when a board does not
  // answer correctly.
  void CheckBoards(int rounds = 20);
  // Damping (kp 0, kd = damp_kd per part, motor side) and disable frames for `joints`.
  void LoadSafeFrames(const Motors& m, const std::vector<int>& joints,
                      const Eigen::Vector3d& damp_kd);
  // make(j) to each of `joints`, all at once, then their status replies (decoded into `m`).
  // Returns the joints that did not answer after `tries` attempts. A fault report counts as
  // no answer (MotorState::fault_frame tells).
  std::vector<int> Request(Motors& m, const std::vector<int>& joints,
                           const std::function<can_frame(int)>& make, int tries = 3);
  // Run mode 0 and the CAN timeout; throws naming the motors that did not answer.
  void Configure(Motors& m, const std::vector<int>& joints, uint32_t can_timeout_raw);
  void Enable(Motors& m, const std::vector<int>& joints);  // throws like Configure
  // Returns the names of the motors that did not confirm (empty: all off).
  std::string Disable(Motors& m, const std::vector<int>& joints);
  void Disarm();

  // One exchange on every board in use; the replies are decoded into `m`. Returns how many
  // replies were bad.
  int Exchange(Motors& m, const Outbox& out, uint16_t deadline_us);
  // A command without frames on every board in use (collects what the bridges hold).
  int Collect(Motors& m);

  // "FR.hip (id 0x10, board 0 CAN1)"
  static std::string Where(const Motors& m, int j);

 private:
  RobotConfig cfg_;
  std::array<std::unique_ptr<SpineBoard>, 2> boards_;
};

}  // namespace robot
