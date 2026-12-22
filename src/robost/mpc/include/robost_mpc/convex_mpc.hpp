// Convex MPC for quadruped locomotion.
//
// Reference: J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, S. Kim,
// "Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive
// Control", IROS 2018.
//
// State   x = [Theta(roll, pitch, yaw), p(com), omega(world), p_dot(world), g]  (13, Eq. 17)
// Input   u = [f_1, f_2, f_3, f_4]  ground reaction forces in world frame  (12)
//
// x0, x_ref and the state weights hold the 12 physical states; the solver appends
// the constant gravity state itself.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include <Eigen/Dense>

namespace robost_mpc {

constexpr int kNumLegs = 4;
constexpr int kStateDim = 12;  // physical states in x0 / x_ref / state_weights
constexpr int kModelDim = 13;  // + gravity state of the prediction model
constexpr int kInputDim = 3 * kNumLegs;

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec12 = Eigen::Matrix<double, 12, 1>;
using Mat12 = Eigen::Matrix<double, 12, 12>;
using Mat13 = Eigen::Matrix<double, kModelDim, kModelDim>;
using Mat13x12 = Eigen::Matrix<double, kModelDim, kInputDim>;
using FootArray = std::array<Vec3, kNumLegs>;

struct MpcParams {
  int horizon = 10;          // k
  double dt = 0.033;         // MPC step [s] (30 Hz)
  double mass = 18.08;       // lumped body mass [kg]
  Mat3 inertia_body = Mat3::Identity();  // body-frame inertia about the CoM
  double gravity = 9.81;
  // Friction coefficient the planned forces must respect. The cone |f_t| <= mu f_z is
  // approximated from inside: |fx|, |fy| <= mu / sqrt(2) f_z, so no direction (diagonal
  // included) asks for more than mu f_z. The square |fx|, |fy| <= mu f_z allowed 1.41 mu
  // on a diagonal, and feet slid under it.
  double mu = 0.6;
  double f_min = 10.0;       // stance-leg normal force bounds [N] (paper Table I: 10 / 666)
  double f_max = 300.0;      // main.cpp replaces it with what the leg motors can hold
  // Diagonal of L, ordered like x: [roll, pitch, yaw, x, y, z, wx, wy, wz, vx, vy, vz]
  // Same ratios as the MIT Cheetah MPC: height dominates and roll/pitch are
  // weighted lightly, so the body may oscillate as bound/pace/gallop require
  // (two-leg support away from the CoM cannot hold roll/pitch at zero).
  Vec12 state_weights =
      (Vec12() << 6.0, 6.0, 60.0, 12.0, 12.0, 300.0, 0.0, 0.0, 1.8, 6.0, 6.0, 0.6).finished();
  double input_weight = 1e-4;  // K = alpha * I
};

struct MpcProblem {
  Vec12 x0;                                    // measured state
  Eigen::Matrix<double, 12, Eigen::Dynamic> x_ref;  // column n = desired x[n+1]
  FootArray r_foot;                            // foot position minus CoM (world)
  std::vector<FootArray> r_foot_steps;         // per-horizon-step foot position minus CoM (world)
  Eigen::Matrix<int, kNumLegs, Eigen::Dynamic> contact;  // 1 = stance at step n
};

struct MpcSolution {
  bool ok = false;
  int status = 0;            // OSQP status_val
  int iterations = 0;
  double solve_ms = 0.0;     // matrix build + QP time
  double build_ms = 0.0;     // of which the matrix build (prediction, cost, constraints)
  Vec12 forces = Vec12::Zero();  // first input u[0], applied until next solve
};

class ConvexMpc {
 public:
  explicit ConvexMpc(const MpcParams& params);
  ~ConvexMpc();
  // A copy starts with its own (empty) solver workspace: two objects never share one, so
  // each may be solved from its own thread.
  ConvexMpc(const ConvexMpc& other);
  ConvexMpc& operator=(const ConvexMpc& other);
  ConvexMpc(ConvexMpc&&) noexcept;
  ConvexMpc& operator=(ConvexMpc&&) noexcept;

  // After the first solve (and while the horizon stays the same) it allocates nothing: the
  // matrices live in the workspace.
  MpcSolution Solve(const MpcProblem& problem) const;

  // Continuous dynamics x_dot = A_c x + B_c u (Eq. 17, small roll/pitch).
  static Mat13 ContinuousA(double yaw);
  Mat13x12 ContinuousB(double yaw, const FootArray& r_foot) const;

  // Exact zero-order hold (Eq. 25) in two parts: exp([[Ac I]; [0 0]] dt) = [[Ad G]; [0 I]]
  // does not depend on B, and Bd = G Bc for any Bc. For the Ac of ContinuousA, Ac^3 = 0
  // (Theta <- omega, p <- p_dot <- g), so both series end after three terms:
  //   Ad = I + Ac dt + Ac^2 dt^2 / 2,   G = I dt + Ac dt^2 / 2 + Ac^2 dt^3 / 6.
  void DiscretizeA(const Mat13& Ac, Mat13* Ad, Mat13* G) const;

  const MpcParams& params() const { return params_; }
  void set_mu(double mu) { params_.mu = mu; }  // takes effect at the next solve

 private:
  MpcParams params_;
  // OSQP solver kept between solves (same sparsity every time): the data is updated in
  // place and the previous solution warm-starts the next solve. Also holds the matrices.
  struct Workspace;
  mutable std::unique_ptr<Workspace> ws_;
};

Mat3 RotZ(double yaw);
Mat3 Skew(const Vec3& v);

}  // namespace robost_mpc
