// The robot's control logic, shared by the simulation (simulation.hpp) and the real robot
// (hardware/orin): the walking controller's settings from the model, the key poses, gamepad
// teleop with its posture moves (damped -> stand up -> walk -> sit -> lie), and the
// estimators that turn what a robot measures (IMU, encoders, motor torque) into the
// controller's view. The owner supplies the measured state each control period and sends
// the returned frames to the motors: the simulation from MuJoCo, the robot from its motor
// replies and IMU through a MuJoCo model of itself (no physics, only kinematics and
// dynamics terms).
//
// Clock: ticks of the model's timestep (1 ms; the simulation's physics step). The robot runs
// its control period over several ticks (500 Hz: 2 ticks per call).
//
// Per control period, in this order:
//   TeleopStep        pad -> mode events -> posture moves / walking (the simulation calls it
//                     every physics tick)
//   EstimateContact   foot forces from joint torques and the dynamics model
//   Sense             while walking: body position / velocity from the state estimator
//   Control           the joint-side frames: damped, a posture move, or the walking controller
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "robost_mpc/actuator_model.hpp"
#include "robost_mpc/contact_estimator.hpp"
#include "robost_mpc/gamepad.hpp"
#include "robost_mpc/locomotion_controller.hpp"
#include "robost_mpc/mujoco_robot.hpp"
#include "robost_mpc/posture.hpp"
#include "robost_mpc/state_estimator.hpp"
#include "robost_mpc/teleop.hpp"

namespace robost_mpc {

// "stand", "trot", "flying_trot", "bound", "pace", "pronk", "walk", "gallop".
Gait ResolveGait(const std::string& name);

// Settings of the control logic (the simulation's Options extend them).
struct BrainOptions {
  std::string gait = "trot";
  std::string hip_motor = "rs02";  // what-if: "rs06" (command limits for that build)
  bool contact_check = true;         // flat: stance force only while the foot touches the ground
  bool swing_ff = true;              // swing-leg feedforward (Di Carlo et al. eq. 2)
  double f_max = 0.0;                // [N] MPC normal force cap (0 = what the motors hold)
  double mu = 0.6;                   // friction coefficient the MPC / WBIC forces respect
  bool wbic = false;                 // whole-body impulse control on the MPC forces
  double wbic_task_kp = 100.0, wbic_task_kd = 10.0;  // all WBIC tasks (paper Table I)
  // Joint PD on the WBIC joint commands (hip kd x 10/3, as the paper: 3 / 0.3, hip kd 1). It
  // runs in the motors (MIT frames) on every physics tick, from the latest joint state, on
  // top of the WBIC torque feedforward. Both must be > 0: frames always carry FF + PD.
  double wbic_joint_kp = 3.0, wbic_joint_kd = 0.3;
  double wbic_xy_err = 0.02;          // [m] body xy error seen by the WBIC position task
  // What the controller sees. By default only what the robot has: IMU orientation / angular
  // velocity / acceleration and the joint encoders, with foot contact from the contact
  // estimator and body position / velocity from the state estimator.
  bool true_state = false;           // the given body position / velocity instead of the estimator
  double noise_scale = 1.0;          // sensor noise the contact estimator adds (robot: 0)
  bool auto_stand = true;             // no command: stand on four feet (not step in place)
  // Gamepad teleoperation: modes, posture moves, walking gait from the pad (teleop.hpp).
  // start_lying: begin lying with the motors damped.
  bool teleop = false;
  bool start_lying = false;
  double crouch_deg = 135.0;          // knee angle phi of the crouched start (<= 140 soft limit)
  // Controller timing: called at control_hz, its frames act delay_ms after they are computed
  // (state age + command transport); the motors run each frame's PD between frames.
  double control_hz = 1000.0;
  double delay_ms = 0.0;
  double mpc_delay_ms = 0.0;  // MPC computing time: its forces take over this much later
  bool mpc_async = false;     // solve the MPC on a worker thread (ControllerConfig::mpc_async)
};

class RobotBrain {
 public:
  // Who commands the motors: the walking controller, a posture move or the damped mode.
  enum class Phase { kWalk, kPosture, kDamp };

  // `robot` reads the model state the controller works from (the simulation: the simulated
  // robot; the robot: its model filled from the sensors); `actuators` gives the knee linkage
  // and the motor limits. Both must outlive the brain. `stand`: robot->Read() with the model
  // in its "stand" keyframe. `mpc_thread_init`: runs first on the MPC worker thread
  // (mpc_async). The model's timestep is the clock tick.
  RobotBrain(const mjModel* m, MujocoRobot* robot, const ActuatorModel& actuators,
             const BrainOptions& opt, const RobotState& stand,
             std::function<void()> mpc_thread_init = {});

  struct TeleopResult {
    bool posture_started = false;
    bool posture_done = false;  // the move ended (teleop mode advanced)
    bool entered_walk = false;  // a new walking controller started
  };
  // Teleop (with BrainOptions::teleop): pad -> mode events -> posture moves / walking. `t`:
  // time for the messages [s]; `q_now`: joint angles now; `last`: the latest state (sitting
  // and rising keep the feet where it has them).
  TeleopResult TeleopStep(double t, long tick, const GamepadState& pad, const Vec12& q_now,
                          const RobotState& last);

  // Foot normal forces [N] from the motor torques and the dynamics model, once per control
  // period (ContactEstimator::Update: `dt` the period, `qvel` / `base_qacc` velocity and IMU
  // acceleration, `known_applied` the model's own joint force term, `tau_applied` the torque
  // the motors delivered).
  const std::array<double, kNumLegs>& EstimateContact(double dt, const RobotState& s,
                                                      const VecNv& qvel, const VecNv& base_qacc,
                                                      const VecNv& known_applied,
                                                      const Vec12& tau_applied);

  // The controller's view, once per control period. While walking: `s` with the body
  // position / velocity from the state estimator, which takes the IMU acceleration
  // `acc_world` (world frame, gravity removed), the leg kinematics and the foot forces in
  // `s.foot_force`; the CoM and the feet move with the estimated body. Otherwise `s` itself:
  // posture moves and the damped mode use only the orientation and the encoders.
  const RobotState& Sense(double dt, const RobotState& s, const Vec3& acc_world);

  // The joint-side frames for the controller's view `sc` (from Sense), once per control
  // period at clock `tick`.
  JointCommand Control(long tick, double dt, const RobotState& sc);

  // The walking controller's clock at `tick`: it starts at each entry into walking (without
  // teleop at the clock origin, the end of a stand-up).
  long CtrlTick(long tick) const { return tick - clock0_; }
  void SetClockOrigin(long tick) { clock0_ = tick; }
  // Control() runs the walking controller now (not a posture move or the damped mode).
  bool WalkingControl(long tick) const { return phase_ == Phase::kWalk && CtrlTick(tick) >= 0; }

  // Key poses from the "stand" keyframe: stand, sit (every knee at kSitKneeDeg) and crouch
  // (knee at crouch_deg), both with each thigh turned so its foot keeps the standing x under
  // the body, and lie (knees near the fold limit, thighs turned back so the feet tuck behind
  // the hips and the belly comes down).
  const Poses& poses() const { return poses_; }

  Phase phase() const { return phase_; }
  LocomotionController& controller() { return *controller_; }
  const LocomotionController& controller() const { return *controller_; }
  PostureController& posture() { return *posture_; }
  const Teleop* teleop() const { return teleop_.get(); }
  const Teleop::Output& teleop_output() const { return tel_; }
  const StateEstimator& state_estimator() const { return *state_est_; }
  const std::array<double, kNumLegs>& estimated_contact_force() const { return est_fz_; }
  const std::string& gait() const { return gait_; }
  void set_gait(const std::string& name) { gait_ = name; }
  const Command& command() const { return cmd_; }  // teleop: the shaped stick command
  bool use_state_estimator() const { return use_state_est_; }
  void SetUseStateEstimator(bool on) { use_state_est_ = on; }
  double mass() const { return mass_; }
  double f_max() const { return f_max_; }
  double foot_radius() const { return foot_radius_; }

  // Sitting knee angle phi: belly about 13.6 cm up. 5 deg inside the 140 deg soft limit, as
  // lying down from there sags the knees about 2.5 deg under the weight.
  static constexpr double kSitKneeDeg = 135.0;
  // Lying pose: knees 4 deg inside the 140 deg soft limit (the hand-over of the weight to
  // the belly sags them about 2 deg), thighs turned back to the 150 deg limit's side so the
  // feet tuck behind the hips (belly about 2 cm up).
  static constexpr double kLieKneeDeg = 136.0, kLieThighDeg = 145.0;

 private:
  void ComputePoses(const mjModel* m, double crouch_deg);
  // A sit / rise move (`steps`: the move, then holds) on a straight vertical line over the
  // feet where they stand in `last`: the end pose and kVia poses on the way from OverFeet.
  std::vector<PostureStep> StraightOverFeet(std::vector<PostureStep> steps,
                                            const std::array<double, kNumLegs>& depth,
                                            const Vec12& nominal, const RobotState& last) const;
  // Joint targets that move the body straight up or down to `depth` (foot depth under the
  // base origin per leg) with every foot kept where it is on the floor: no foot slides, also
  // when walking left the feet off their nominal spots. A leg out of reach or folded past
  // the sitting knee angle takes its nominal pose from `nominal`.
  Vec12 OverFeet(const RobotState& s, const std::array<double, kNumLegs>& depth,
                 const Vec12& nominal) const;
  // Walking starts from the pose the robot stands in now: a new controller (nominal feet,
  // height, heading, position from here; live settings kept) and a new body estimator.
  void EnterWalk(long tick);

  static constexpr double kOverFeetKneeMaxDeg = 138.0;  // OverFeet: fold more -> nominal pose

  MujocoRobot* robot_;
  double mass_ = 0.0;
  double f_max_ = 0.0;
  double foot_radius_ = 0.0;  // [m] foot sphere
  Poses poses_;
  std::array<double, kNumLegs> stand_depth_{}, sit_depth_{};  // [m] foot under base origin
  std::unique_ptr<LocomotionController> controller_;
  std::unique_ptr<PostureController> posture_;
  std::unique_ptr<ContactEstimator> contact_est_;
  std::unique_ptr<StateEstimator> state_est_;
  StateEstimatorParams sp_;
  std::unique_ptr<Teleop> teleop_;
  Teleop::Output tel_;
  Phase phase_ = Phase::kWalk;
  long clock0_ = 0;
  std::string gait_;
  Command cmd_;
  bool use_state_est_ = true;
  std::array<double, kNumLegs> est_fz_{};
  RobotState sensed_;
};

}  // namespace robost_mpc
