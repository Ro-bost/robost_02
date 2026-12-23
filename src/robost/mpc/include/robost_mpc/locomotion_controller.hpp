// Gait schedule + stance (MPC) / swing (Cartesian PD) leg control.
#pragma once

#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "robost_mpc/async_mpc.hpp"
#include "robost_mpc/convex_mpc.hpp"
#include "robost_mpc/joint_command.hpp"
#include "robost_mpc/robot_state.hpp"
#include "robost_mpc/wbic.hpp"

namespace robost_mpc {

// Offset/duration gait over `segments` MPC steps (MIT Cheetah gait format).
struct Gait {
  const char* name;
  int segments;
  std::array<int, kNumLegs> offsets;
  std::array<int, kNumLegs> durations;  // stance length in segments

  // Position of `leg` inside its own cycle, in segments [0, segments).
  double LegPhase(int leg, double segment_pos) const {
    double s = std::fmod(segment_pos - offsets[leg], segments);
    return s < 0 ? s + segments : s;
  }
  bool Stance(int leg, double segment_pos) const {
    return LegPhase(leg, segment_pos) < durations[leg];
  }
  // 0..1 progress through the current swing.
  double SwingProgress(int leg, double segment_pos) const {
    return (LegPhase(leg, segment_pos) - durations[leg]) / (segments - durations[leg]);
  }

  static Gait Stand() { return {"stand", 10, {0, 0, 0, 0}, {10, 10, 10, 10}}; }
  // FR+RL and FL+RR move together.
  static Gait Trot() { return {"trot", 10, {0, 5, 5, 0}, {5, 5, 5, 5}}; }
  // Flying trot: diagonal pairs with aerial flight phase (Kim et al. 2019)
  static Gait FlyingTrot() { return {"flying_trot", 10, {0, 5, 5, 0}, {4, 4, 4, 4}}; }
  // Bound: front pair (FR, FL) and rear pair (RR, RL) alternate (Di Carlo 2018, Kim 2019)
  static Gait Bound() { return {"bound", 10, {0, 0, 5, 5}, {5, 5, 5, 5}}; }
  // Pace: right pair (FR, RR) and left pair (FL, RL) alternate (Di Carlo 2018)
  static Gait Pace() { return {"pace", 10, {0, 5, 0, 5}, {5, 5, 5, 5}}; }
  // Pronk: all four legs jump synchronously with flight phase (Di Carlo 2018, Kim 2019)
  static Gait Pronk() { return {"pronk", 10, {0, 0, 0, 0}, {4, 4, 4, 4}}; }
  // Walk: 4-beat crawl with 3 legs in stance (75% duty factor), the slow gait.
  // 24 x 33 ms = 0.8 s cycle, 0.2 s swing (the old 0.4 s / 0.1 s cycle hit the knee cap
  // in swing even in place). The MPC horizon stays 10 steps.
  static Gait Walk() { return {"walk", 24, {0, 12, 18, 6}, {18, 18, 18, 18}}; }
  // Gallop: rotary gallop with staggered sequence (Di Carlo 2018, Kim 2019)
  static Gait Gallop() { return {"gallop", 10, {0, 2, 7, 5}, {4, 4, 4, 4}}; }
};

struct Command {
  double vx = 0.0, vy = 0.0;  // body-frame forward / lateral [m/s]
  double yaw_rate = 0.0;      // [rad/s]
};

struct ControllerConfig {
  MpcParams mpc;
  int ticks_per_mpc = 33;       // MPC prediction step: 33 x 1 ms = 33 ms
  int ticks_per_solve = 10;     // MPC re-solve interval: 10 ms (100 Hz)
  // One tick = physics_dt. Update may be called less often than every tick (control rate
  // below 1 kHz: --control-hz); the counts and rates below are in ticks / seconds and do
  // not depend on how often it is called.
  double physics_dt = 0.001;
  double swing_height = 0.05;   // [m] apex above the higher of liftoff / touchdown
  double touchdown_depth = 0.01;  // [m] swing ends this far below ground for firm contact
  double foothold_kv = 0.15;    // [s] velocity feedback (closer to sqrt(h/g) ~ 0.19)
  double max_lin_acc = 1.5;     // [m/s^2] command ramp
  double max_yaw_acc = 3.0;     // [rad/s^2]
  // Auto stand (SetWalkGait): with no command the robot stands on four feet instead of
  // stepping in place. Once the target and the ramped command have been zero for
  // idle_ticks, the next scheduled liftoff is skipped and the gait becomes Stand (every
  // foot is down at that moment in trot and walk); a new command starts the walking gait.
  bool auto_stand = true;
  double idle_v = 0.02;         // [m/s] ramped command counted as stopped
  double idle_w = 0.05;         // [rad/s]
  int idle_ticks = 200;         // 0.2 s
  // Push recovery: a standing robot pushed past recover_v starts stepping with the walking
  // gait (zero command: it steps back under itself) and stands again once the body is
  // slower than settle_v. Standing alone cannot catch a hard side push; stepping can.
  double recover_v = 0.15;      // [m/s] horizontal body speed
  double settle_v = 0.10;       // [m/s]
  // After a push the robot stops where the push left it (as a Go2 does): while it recovers
  // with no command, the MPC position and yaw references follow the body (only the speed
  // is brought to zero), and standing starts centered over the feet. Off: the references
  // stay where the robot stood before the push and pull the body back there.
  bool follow_on_recover = true;
  // Auto stand waits until every foot is within stand_foot_tol of its nominal spot under
  // the body (zero-command steps put the feet there), so the robot does not stop on
  // slanted legs; after stand_square_timeout it stands anyway.
  double stand_foot_tol = 0.03;     // [m]
  double stand_square_timeout = 2.0;  // [s]
  // Flat ground: a scheduled stance leg gets its MPC force only while its foot really
  // touches the ground. A foot that has not landed (or bounced off) holds its xy and
  // reaches down instead, and the MPC plans that step without it.
  bool contact_check = true;
  double contact_force = 8.0;   // [N] foot normal force that counts as touching
  int contact_debounce = 3;     // [ticks] a contact change must persist this long
  double reach_speed = 1.0;     // [m/s] downward foot speed while reaching for the ground
  // Swing leg (Di Carlo et al. eq. 1-3), body frame. Kp_i = omega_i^2 Lambda_ii keeps each
  // axis at a constant natural frequency; these omegas give Kp = 1500 N/m in the standing
  // pose (URDF v15, Lambda = 0.343 / 0.464 / 2.631 kg).
  Vec3 swing_omega = Vec3(66.1, 56.9, 23.9);  // [rad/s]
  Vec3 swing_kd = Vec3(40, 40, 40);     // [N s/m]
  bool swing_feedforward = true;        // eq. (2): J^T Lambda (a_ref - J_dot qdot)
  Vec3 swing_kp = Vec3(1500, 1500, 1500);  // [N/m] world-frame foot hold while reaching
  // Whole-body impulse control (Kim et al. 2019) turns the MPC forces and the swing
  // references into joint torques with the full multi-body dynamics.
  bool use_wbic = false;
  WbicParams wbic;
  // Every motor frame carries torque feedforward and PD (MIT frames). Swing legs and stance
  // legs reaching for the ground: the foot PD's stiffness and damping mapped to the joints
  // (diagonal of J^T Kp J, J^T Kd J, within the MIT gain range) run in the motors; the host
  // sends the rest as tau_ff. WBIC: its joint PD (WbicParams::joint_kp / joint_kd) runs in
  // the motors. The gains here are joint-side; Transmission (transmission.hpp) turns a
  // frame into the motor's own (knee through its linkage).
  // [s] the motor targets lead the reference by this much: a frame acts from about one
  // delay after it is computed until the next one (delay + half the hold time).
  double motor_lead = 0.0;
  // [s] MPC computing time: a solve's forces replace the held ones this long after the state
  // it started from (0: at once, as if the solve took no time). On the robot the MPC takes
  // milliseconds (1-3 ms on a desktop CPU) and runs beside the control loop; this lets the
  // simulation test that.
  double mpc_delay = 0.0;
  // Solve the MPC on a worker thread (AsyncMpc) instead of inside Update: the forces take over
  // once the solve is done (and no earlier than mpc_delay after the state it started from).
  // The robot runs it this way; the simulation with --mpc-async (its results then depend on
  // the computer's speed).
  bool mpc_async = false;
  std::function<void()> mpc_thread_init;  // runs first on the worker thread
  std::shared_ptr<AsyncMpc> mpc_worker;   // made by the first controller; config copies share it
  // Knee four-bar ratio d(motor)/d(knee) at a knee angle; scales the knee's MIT gain range
  // by r^2. Unset: ratio 1.
  std::function<double(double)> knee_ratio;
};

class LocomotionController {
 public:
  // `initial` defines the nominal stance (foot layout, CoM height, ground).
  LocomotionController(const ControllerConfig& cfg, const RobotState& initial);

  // Takes effect at the next MPC tick so gait segments stay aligned with MPC.
  void SetGait(const Gait& gait, long tick);
  // The gait to walk with. With auto_stand the robot stands while there is no command and
  // walks with this gait when one comes; "stand" means stand only. Without auto_stand it
  // is SetGait.
  void SetWalkGait(const Gait& gait, long tick);
  // Standing on four feet (the Stand gait), e.g. after auto stand.
  bool standing() const;
  void SetCommand(const Command& cmd) { target_cmd_ = cmd; }
  // The command after the acceleration ramp (what the controller tracks now).
  const Command& command() const { return cmd_; }

  // Live settings (interactive viewer). Each applies from the next Update.
  void SetUseWbic(bool on) { cfg_.use_wbic = on; }
  void SetMotorLead(double seconds) { cfg_.motor_lead = seconds; }
  void SetMpcDelay(double seconds) { cfg_.mpc_delay = seconds; }
  void SetWbicParams(const WbicParams& p) {
    cfg_.wbic = p;
    wbic_ = Wbic(p);
  }
  void SetMu(double mu) {
    cfg_.mpc.mu = mu;
    mpc_.set_mu(mu);
    if (cfg_.mpc_worker) cfg_.mpc_worker->SetMu(mu);
    cfg_.wbic.mu = mu;
    wbic_ = Wbic(cfg_.wbic);
  }
  const ControllerConfig& config() const { return cfg_; }

  // Call once per control period with the current tick; runs the MPC whenever a multiple
  // of ticks_per_solve has been reached since the last call.
  // Returns the motors' MIT frames (torque only unless motor-side PD is in use).
  JointCommand Update(long tick, const RobotState& s);

  const MpcSolution& last_solution() const { return last_; }
  long mpc_solves() const { return mpc_solves_; }  // MPC solves so far (profiling)
  const Gait& gait() const { return gait_; }
  const Vec12& forces() const { return forces_; }
  // Scheduled stance per leg from the last Update() (debug/logging).
  const std::array<bool, kNumLegs>& stance() const { return was_stance_; }
  // Flat ground: ticks each leg spent scheduled in stance without ground contact.
  const std::array<long, kNumLegs>& late_ticks() const { return late_ticks_; }

  // How square the robot stands now: feet against their nominal spots and the body against
  // the feet and the references (debug / tests).
  struct StanceCheck {
    double foot_err = 0.0;   // [m] largest horizontal foot offset from its nominal spot
    double body_err = 0.0;   // [m] CoM xy offset from where the feet put it (their centroid)
    double xy_ref_err = 0.0; // [m] CoM xy offset from the MPC position reference
    double yaw_ref_err = 0.0;  // [rad] yaw minus the MPC yaw reference
  };
  StanceCheck CheckStance(const RobotState& s) const;

 private:
  bool ContactCheck() const;
  // Largest joint-side MIT kp / kd of one leg at joint angles q_leg (knee: times r^2).
  // MIT ranges at the joints (knee scaled through its linkage ratio).
  void GainCap(const Vec3& q_leg, Vec3* kp_max, Vec3* kd_max, Vec3* tau_max = nullptr) const;
  // Moves a Cartesian PD (gains kp, kd along the axes of J's frame) into the motors: they
  // carry the diagonal of its joint stiffness and damping (J^T Kp J, J^T Kd J, within the MIT
  // gain range) around joint targets from the linearized IK of the reference (pos_err, and
  // vel_ref: the reference velocity the joints must produce), so it acts between frames and
  // without the transport delay; the host keeps the rest: tau_ff = tau - (the motors' PD
  // part at the host's state). Swing legs and stance legs reaching for the ground.
  void PdToMotors(int leg, const Mat3& J, const Vec3& kp, const Vec3& kd, const Vec3& pos_err,
                  const Vec3& vel_ref, const RobotState& s, Vec3* tau_leg,
                  JointCommand* motor) const;
  // The MPC in three steps, so a robot can run the solve beside the control loop:
  // BuildMpcProblem (references, contact plan, lever arms; control loop), the solve (here, or
  // on the AsyncMpc worker, whose results TakeAsyncMpc picks up at each Update), and
  // AcceptMpc (the forces take over once mpc_delay has passed; ApplyDueMpc at each Update).
  void RunMpc(long tick, double segment_pos, const RobotState& s);
  void BuildMpcProblem(long tick, double segment_pos, const RobotState& s);
  void AcceptMpc(long tick, const MpcSolution& sol);
  void TakeAsyncMpc();
  void ApplyDueMpc(long tick);
  Vec3 Foothold(int leg, const RobotState& s, double t_ahead = 0.0) const;
  void AutoStand(long tick, const RobotState& s);

  ControllerConfig cfg_;
  ConvexMpc mpc_;
  Wbic wbic_;
  // WBIC body references, set at each MPC solve: CoM position (advanced by vel).
  Vec3 wbc_pos_ = Vec3::Zero(), wbc_vel_ = Vec3::Zero();
  long wbc_tick_ = 0;
  Gait gait_ = Gait::Stand();
  long gait_start_tick_ = 0;
  Gait walk_gait_ = Gait::Stand();
  bool has_walk_gait_ = false;  // SetWalkGait was given a walking gait
  long last_update_tick_ = -1;  // tick of the previous Update
  long step_ticks_ = 1;         // ticks since the previous Update (control period)
  int idle_count_ = 0;          // ticks with no command
  bool stand_pending_ = false;  // stand at the next liftoff
  long pending_ticks_ = 0;      // ticks stand_pending_ has waited for square feet
  bool recovering_ = false;     // stepping after a push, with no command
  Command target_cmd_;
  Command cmd_;

  FootArray nominal_foot_;  // foot - CoM in the yaw frame (xy only)
  double z_des_;            // CoM height reference
  Eigen::Vector2d xy_des_;  // CoM xy reference integrated from command
  double ground_foot_z_;    // foot site height when touching the ground
  double yaw_des_;

  Vec12 forces_ = Vec12::Zero();  // held (ZOH) between MPC solves
  long last_solve_tick_ = -1;
  std::array<bool, kNumLegs> was_stance_{true, true, true, true};
  FootArray liftoff_;
  FootArray landing_;  // planned touchdown point of each foot (end of its last swing)
  std::array<bool, kNumLegs> touching_{true, true, true, true};  // debounced foot contact
  std::array<int, kNumLegs> touch_change_{};  // ticks the raw contact has disagreed with it
  std::array<long, kNumLegs> late_ticks_{};
  std::array<bool, kNumLegs> reaching_{};  // stance foot currently reaching for the ground
  FootArray anchor_;                       // its xy hold while reaching
  std::array<bool, kNumLegs> early_{};     // swing foot that touched down early: in stance now
  std::array<Mat3, kNumLegs> jb_prev_;     // body-frame leg Jacobian of the last tick (J_dot)
  std::vector<WbicTask> tasks_;            // WBIC tasks of the current tick (storage reused)
  MpcProblem mpc_prob_;                    // the last MPC problem (storage reused)
  long mpc_solves_ = 0;
  int mpc_client_ = -1;                    // this controller's tag at the AsyncMpc worker
  struct PendingMpc {                      // a solve whose forces are not in use yet
    long ready_tick = 0;
    bool ok = false;
    Vec12 forces = Vec12::Zero();
  };
  static constexpr int kMaxPending = 16;
  std::array<PendingMpc, kMaxPending> pending_;  // ring buffer, oldest at pending_head_
  int pending_head_ = 0, pending_n_ = 0;
  MpcSolution last_;
};

}  // namespace robost_mpc
