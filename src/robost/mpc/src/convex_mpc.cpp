#include "robost_mpc/convex_mpc.hpp"

#include <chrono>
#include <cmath>
#include <vector>

#include <osqp.h>
#include <Eigen/Sparse>
#include <unsupported/Eigen/MatrixFunctions>

namespace robost_mpc {

Mat3 RotZ(double yaw) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  Mat3 R;
  R << c, -s, 0,
       s,  c, 0,
       0,  0, 1;
  return R;
}

Mat3 Skew(const Vec3& v) {
  Mat3 S;
  S <<     0, -v.z(),  v.y(),
       v.z(),      0, -v.x(),
      -v.y(),  v.x(),      0;
  return S;
}

// ---------------------------------------------------------------------------
// 1. System model (paper Eq. 16):
//
//   d/dt [Theta]   [0 0 Rz^T 0 0] [Theta]   [   0          ...     0        ]
//        [p    ]   [0 0  0   I 0] [p    ]   [   0          ...     0        ]
//        [omega] = [0 0  0   0 0] [omega] + [I^-1[r1]x     ... I^-1[r4]x    ] u
//        [p_dot]   [0 0  0   0 e] [p_dot]   [  I/m         ...    I/m       ]
//        [g    ]   [0 0  0   0 0] [g    ]   [   0          ...     0        ]
//
// with e = (0, 0, 1)^T and the gravity state g = -9.81 (Eq. 17).
// Small roll/pitch: Theta_dot ~= Rz(yaw)^T omega and I_world ~= Rz I_body Rz^T.
// ---------------------------------------------------------------------------
Mat13 ConvexMpc::ContinuousA(double yaw) {
  Mat13 A = Mat13::Zero();
  A.block<3, 3>(0, 6) = RotZ(yaw).transpose();
  A.block<3, 3>(3, 9) = Mat3::Identity();
  A(11, 12) = 1.0;  // p_ddot_z += g
  return A;
}

Mat13x12 ConvexMpc::ContinuousB(double yaw, const FootArray& r_foot) const {
  const Mat3 Rz = RotZ(yaw);
  const Mat3 I_world_inv = (Rz * params_.inertia_body * Rz.transpose()).inverse();
  Mat13x12 B = Mat13x12::Zero();
  for (int leg = 0; leg < kNumLegs; ++leg) {
    B.block<3, 3>(6, 3 * leg) = I_world_inv * Skew(r_foot[leg]);
    B.block<3, 3>(9, 3 * leg) = Mat3::Identity() / params_.mass;
  }
  return B;
}

// ---------------------------------------------------------------------------
// 2a. Zero-order hold (Eq. 25): exp([[Ac Bc]; [0 0]] * dt) = [[Ad Bd]; [0 I]]
// ---------------------------------------------------------------------------
void ConvexMpc::Discretize(const Mat13& Ac, const Mat13x12& Bc, Mat13* Ad, Mat13x12* Bd) const {
  constexpr int n = kModelDim + kInputDim;
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
  M.block(0, 0, kModelDim, kModelDim) = Ac;
  M.block(0, kModelDim, kModelDim, kInputDim) = Bc;
  const Eigen::MatrixXd E = (M * params_.dt).exp();
  *Ad = E.block(0, 0, kModelDim, kModelDim);
  *Bd = E.block(0, kModelDim, kModelDim, kInputDim);
}

void ConvexMpc::DiscretizeA(const Mat13& Ac, Mat13* Ad, Mat13* G) const {
  constexpr int n = 2 * kModelDim;
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n, n);
  M.block(0, 0, kModelDim, kModelDim) = Ac;
  M.block(0, kModelDim, kModelDim, kModelDim) = Mat13::Identity();
  const Eigen::MatrixXd E = (M * params_.dt).exp();
  *Ad = E.block(0, 0, kModelDim, kModelDim);
  *G = E.block(0, kModelDim, kModelDim, kModelDim);
}

namespace {

using SpMat = Eigen::SparseMatrix<OSQPFloat, Eigen::ColMajor, OSQPInt>;

// OSQP keeps raw pointers into the Eigen storage; `m` must outlive the solver.
OSQPCscMatrix ToOsqp(SpMat& m) {
  m.makeCompressed();
  OSQPCscMatrix out;
  OSQPCscMatrix_set_data(&out, m.rows(), m.cols(), m.nonZeros(), m.valuePtr(),
                         m.innerIndexPtr(), m.outerIndexPtr());
  return out;
}

}  // namespace

struct ConvexMpc::Workspace {
  OSQPSolver* solver = nullptr;
  SpMat P, A;  // the matrices the solver was set up with
  OSQPInt P_nnz = -1, A_nnz = -1;
  void Reset() {
    if (solver) osqp_cleanup(solver);
    solver = nullptr;
    P_nnz = A_nnz = -1;
  }
  ~Workspace() { Reset(); }
};

// ---------------------------------------------------------------------------
// 2b. Condensed QP over U = [u0; ...; u_{k-1}]:
//
//   X = A_qp x0 + B_qp U                            (Eq. 27, x0 includes g)
//   J = ||X - X_ref||_L^2 + ||U||_K^2
//     = 1/2 U^T H U + U^T q + const,
//   H = 2 (B_qp^T L B_qp + K),  q = 2 B_qp^T L (A_qp x0 - X_ref)   (Eq. 31, 32)
//
// 2c. Per leg and step (c = 1 stance / 0 swing):
//   -inf <= fx - mu fz <= 0,   0 <= fx + mu fz <= inf
//   -inf <= fy - mu fz <= 0,   0 <= fy + mu fz <= inf
//   c f_min <= fz <= c f_max   (swing => f = 0 through the cone)
// ---------------------------------------------------------------------------
MpcSolution ConvexMpc::Solve(const MpcProblem& problem) const {
  const auto t_start = std::chrono::steady_clock::now();
  const int k = params_.horizon;
  const int nx = kModelDim, nu = kInputDim;
  const int n_var = nu * k;
  MpcSolution sol;

  // Linearize about the current yaw. A does not depend on the feet; B is
  // rebuilt per step when per-step lever arms are given (feet that land
  // inside the horizon), otherwise the current ones are used throughout.
  const double yaw = problem.x0(2);
  const Mat13 Ac = ContinuousA(yaw);
  Mat13 Ad;
  Mat13 G;
  DiscretizeA(Ac, &Ad, &G);
  std::vector<Mat13x12> Bd_steps(k);
  for (int j = 0; j < k; ++j) {
    const bool per_step = j < static_cast<int>(problem.r_foot_steps.size());
    if (j > 0 && !per_step) {
      Bd_steps[j] = Bd_steps[0];
      continue;
    }
    const FootArray& r_f = per_step ? problem.r_foot_steps[j] : problem.r_foot;
    Bd_steps[j] = G * ContinuousB(yaw, r_f);
  }

  // Prediction matrices.
  std::vector<Mat13> A_pow(k + 1);
  A_pow[0] = Mat13::Identity();
  for (int i = 1; i <= k; ++i) A_pow[i] = Ad * A_pow[i - 1];

  Eigen::MatrixXd A_qp(nx * k, nx);
  Eigen::MatrixXd B_qp = Eigen::MatrixXd::Zero(nx * k, n_var);
  for (int i = 0; i < k; ++i) {
    A_qp.block(i * nx, 0, nx, nx) = A_pow[i + 1];
    for (int j = 0; j <= i; ++j) {
      B_qp.block(i * nx, j * nu, nx, nu) = A_pow[i - j] * Bd_steps[j];
    }
  }

  // Cost. The gravity state is constant and carries no weight.
  Eigen::Matrix<double, kModelDim, 1> x0;
  x0 << problem.x0, -params_.gravity;
  Eigen::VectorXd L_diag = Eigen::VectorXd::Zero(nx * k);
  Eigen::VectorXd X_ref(nx * k);
  for (int i = 0; i < k; ++i) {
    L_diag.segment(i * nx, kStateDim) = params_.state_weights;
    X_ref.segment(i * nx, nx) << problem.x_ref.col(i), -params_.gravity;
  }
  // H = 2 (B^T L B + K): only its upper triangle is used, so build it as a symmetric rank
  // update of W = sqrt(L) B (half the work of the full product).
  const Eigen::MatrixXd W = L_diag.cwiseSqrt().asDiagonal() * B_qp;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n_var, n_var);
  H.selfadjointView<Eigen::Upper>().rankUpdate(W.transpose(), 2.0);
  H.diagonal().array() += 2.0 * params_.input_weight;
  Eigen::VectorXd q = 2.0 * B_qp.transpose() * (L_diag.asDiagonal() * (A_qp * x0 - X_ref));

  // OSQP takes the upper triangle of H, every entry (zeros too): a fixed sparsity pattern,
  // whose CSC values are simply the upper triangle column by column.
  std::vector<OSQPFloat> P_values;
  P_values.reserve(n_var * (n_var + 1) / 2);
  for (int col = 0; col < n_var; ++col)
    for (int row = 0; row <= col; ++row) P_values.push_back(H(row, col));
  std::vector<Eigen::Triplet<OSQPFloat, OSQPInt>> trip;

  // Friction cone + normal force bounds.
  const int n_con = 5 * kNumLegs * k;
  const double mu = params_.mu / std::sqrt(2.0);  // inner pyramid of the cone (see MpcParams)
  Eigen::VectorXd lo(n_con), hi(n_con);
  trip.clear();
  for (int i = 0; i < k; ++i) {
    for (int leg = 0; leg < kNumLegs; ++leg) {
      const int col = i * nu + 3 * leg;   // fx, fy, fz at col, col+1, col+2
      const int row = (i * kNumLegs + leg) * 5;
      const double stance = problem.contact(leg, i) ? 1.0 : 0.0;
      trip.emplace_back(row + 0, col + 0, 1.0); trip.emplace_back(row + 0, col + 2, -mu);
      trip.emplace_back(row + 1, col + 0, 1.0); trip.emplace_back(row + 1, col + 2, mu);
      trip.emplace_back(row + 2, col + 1, 1.0); trip.emplace_back(row + 2, col + 2, -mu);
      trip.emplace_back(row + 3, col + 1, 1.0); trip.emplace_back(row + 3, col + 2, mu);
      trip.emplace_back(row + 4, col + 2, 1.0);
      const double f_max = params_.f_max;
      lo.segment<5>(row) << -OSQP_INFTY, 0.0, -OSQP_INFTY, 0.0, stance * std::min(params_.f_min, f_max);
      hi.segment<5>(row) << 0.0, OSQP_INFTY, 0.0, OSQP_INFTY, stance * f_max;
    }
  }
  SpMat A_con(n_con, n_var);
  A_con.setFromTriplets(trip.begin(), trip.end());

  // Solve. The first call sets OSQP up; later calls update P, q, A, bounds in place (same
  // pattern) and OSQP warm-starts from the previous solution.
  A_con.makeCompressed();
  if (!ws_) ws_ = std::make_shared<Workspace>();
  Workspace& w = *ws_;
  const OSQPInt P_nnz = static_cast<OSQPInt>(P_values.size());
  bool ready = w.solver != nullptr && w.P_nnz == P_nnz && w.A_nnz == A_con.nonZeros();
  if (ready) {
    ready = osqp_update_data_mat(w.solver, P_values.data(), OSQP_NULL, P_nnz,
                                 A_con.valuePtr(), OSQP_NULL, A_con.nonZeros()) == 0 &&
            osqp_update_data_vec(w.solver, q.data(), lo.data(), hi.data()) == 0;
  }
  if (!ready) {
    w.Reset();
    std::vector<Eigen::Triplet<OSQPFloat, OSQPInt>> p_trip;
    p_trip.reserve(P_values.size());
    for (int col = 0, i = 0; col < n_var; ++col)
      for (int row = 0; row <= col; ++row) p_trip.emplace_back(row, col, P_values[i++]);
    w.P.resize(n_var, n_var);
    w.P.setFromTriplets(p_trip.begin(), p_trip.end());  // keeps explicit zeros
    w.P.makeCompressed();
    w.A = A_con;
    OSQPCscMatrix P_csc = ToOsqp(w.P);
    OSQPCscMatrix A_csc = ToOsqp(w.A);
    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    settings.verbose = 0;
    settings.eps_abs = 1e-5;
    settings.eps_rel = 1e-5;
    settings.max_iter = 4000;
    settings.polishing = 0;
    settings.warm_starting = 1;
    if (osqp_setup(&w.solver, &P_csc, q.data(), &A_csc, lo.data(), hi.data(), n_con, n_var,
                   &settings) != 0) {
      w.Reset();
    } else {
      // The in-place updates write P_values in this exact order: only when every entry of
      // the upper triangle is stored; otherwise set up again next time.
      w.P_nnz = w.P.nonZeros() == P_nnz ? P_nnz : -1;
      w.A_nnz = A_con.nonZeros();
    }
  }
  if (w.solver) {
    osqp_solve(w.solver);
    sol.status = static_cast<int>(w.solver->info->status_val);
    sol.iterations = static_cast<int>(w.solver->info->iter);
    sol.ok = sol.status == OSQP_SOLVED || sol.status == OSQP_SOLVED_INACCURATE;
    if (sol.ok) {
      sol.forces = Eigen::Map<const Vec12>(w.solver->solution->x);
    } else {
      w.Reset();  // start the next solve cold
    }
  }

  sol.solve_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
          .count();
  return sol;
}

}  // namespace robost_mpc
