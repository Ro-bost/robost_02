// Joint-space posture moves (stand up, lie down) and the damped mode, as MIT motor frames.
// Each move starts from the joint angles measured now, so the legs never jump whatever pose
// the robot is in (e.g. limp after power-on). Shared by the simulation and the robot.
#pragma once

#include <vector>

#include "robost_mpc/joint_command.hpp"
#include "robost_mpc/mujoco_robot.hpp"

namespace robost_mpc {

// One leg of a move: blend to `q` in `duration` (smoothstep), with the weight feedforward
// scaled from `ff0` to `ff1` (0: legs unloaded, 1: each leg carries a quarter of the weight).
// `via`: joint poses passed on the way, evenly spread over the move, so a path that is
// straight in another space (e.g. the body moving straight down over the feet) is followed
// closely instead of the straight line in joint space.
struct PostureStep {
  Vec12 q = Vec12::Zero();
  double duration = 1.0;  // [s]
  double ff0 = 0.0, ff1 = 0.0;
  std::vector<Vec12> via = {};
};

struct PostureParams {
  double kp = 100.0;  // [N m/rad] joint-side, all joints (as the old stand-up)
  double kd = 3.0;    // [N m s/rad]
  Vec3 damp_kd = Vec3(0.5, 1.0, 1.0);  // damped mode: hip, thigh, calf (joint side)
};

// The key poses, controller order (FR, FL, RR, RL x hip, thigh, calf).
struct Poses {
  Vec12 lie = Vec12::Zero();     // belly down, knees folded, feet tucked behind the hips
  Vec12 sit = Vec12::Zero();     // knees folded, feet under the hips, belly off the floor
  Vec12 crouch = Vec12::Zero();  // the --standup start (knee at --crouch-deg, feet under the hips)
  Vec12 stand = Vec12::Zero();   // the controller's nominal standing pose
};

// The sequences. Sitting and rising move the body straight up and down over the feet, which
// stay under the hips (as a Go2 lies down and stands up): no foot slides on the floor. Only
// the moves to and from the belly-down pose (after power-on or an e-stop, before power-off)
// slide the feet, since the knees cannot fold far enough to put the belly down over them.
//   StandUpSteps   lying (any pose, damped) -> tuck unloaded -> sit, taking the weight -> stand
//   RiseSteps      sit -> stand
//   SitDownSteps   stand -> sit, holding the weight
//   LieDownSteps   sit -> belly down, handing the weight to the belly
std::vector<PostureStep> StandUpSteps(const Poses& p);
std::vector<PostureStep> RiseSteps(const Poses& p);
std::vector<PostureStep> SitDownSteps(const Poses& p);
std::vector<PostureStep> LieDownSteps(const Poses& p);
// Crouch -> stand only (the old --standup start).
std::vector<PostureStep> CrouchRiseSteps(const Poses& p, double seconds);

class PostureController {
 public:
  PostureController(double mass, PostureParams params = {}) : mass_(mass), params_(params) {}

  void Start(const Vec12& q_now, std::vector<PostureStep> steps);
  // Advance by dt and return the frames for state `s` (joint angles, leg Jacobians, bias).
  JointCommand Update(double dt, const RobotState& s);
  bool done() const { return step_ >= steps_.size(); }
  bool active() const { return !steps_.empty() && !done(); }

  // Motors damped (kp 0, small kd): the passive mode after power-on, lying down and e-stop.
  JointCommand Damp() const;

 private:
  double mass_;
  PostureParams params_;
  std::vector<PostureStep> steps_;
  size_t step_ = 0;
  double t_ = 0.0;        // [s] into the current step
  Vec12 from_ = Vec12::Zero();
};

}  // namespace robost_mpc
