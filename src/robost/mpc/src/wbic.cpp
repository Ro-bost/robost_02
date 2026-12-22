#include "robost_mpc/wbic.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <osqp.h>
#include <Eigen/Sparse>

namespace robost_mpc {
namespace {

using SpMat = Eigen::SparseMatrix<OSQPFloat, Eigen::ColMajor, OSQPInt>;

constexpr int kMaxC = 3 * kNumLegs;        // contact rows: 3 per foot on the ground
constexpr int kMaxVar = 6 + kMaxC;         // QP variables: base relaxation + force relaxation
constexpr int kMaxCon = 6 + 5 * kNumLegs;  // floating-base rows + 5 friction rows per foot

// Every matrix here has a size known at compile time or a compile-time maximum (contact rows
// up to kMaxC): Eigen keeps them on the stack, so a tick allocates nothing on the heap.
// JMat: R rows (at most MR) over the generalized velocity; JtMat its transpose; SMat R x R.
template <int R, int MR>
using JMat = Eigen::Matrix<double, R, kNv, 0, MR, kNv>;
template <int R, int MR>
using JtMat = Eigen::Matrix<double, kNv, R, 0, kNv, MR>;
template <int R, int MR>
using SMat = Eigen::Matrix<double, R, R, 0, MR, MR>;
using JcMat = JMat<Eigen::Dynamic, kMaxC>;
using VecC = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxC, 1>;
using VecVar = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxVar, 1>;
using VecCon = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxCon, 1>;
using Vec6 = Eigen::Matrix<double, 6, 1>;

// Pseudo-inverse of a symmetric positive semi-definite matrix; eigenvalues below `tol`
// times the largest are dropped.
template <typename Mat>
Mat PinvSym(const Mat& S, double tol) {
  Eigen::SelfAdjointEigenSolver<Mat> es(S);
  const auto& ev = es.eigenvalues();  // ascending
  const double cut = ev.size() > 0 ? tol * std::max(ev(ev.size() - 1), 0.0) : 0.0;
  typename Eigen::SelfAdjointEigenSolver<Mat>::RealVectorType inv = ev;
  for (int i = 0; i < ev.size(); ++i) inv(i) = ev(i) > cut ? 1.0 / ev(i) : 0.0;
  return es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
}

// Pseudo-inverse with singular values below `tol` times the largest dropped, through the
// smaller Gram matrix (its eigenvalues are the squared singular values): M^+ = M^T (M M^T)^+.
// A 3 x 3 eigenproblem for a 3 x 18 task Jacobian instead of an SVD over 18 columns.
template <int R, int MR>
JtMat<R, MR> Pinv(const JMat<R, MR>& M, double tol = 1e-6) {
  const SMat<R, MR> S = M * M.transpose();
  return M.transpose() * PinvSym(S, tol * tol);
}

// Dynamically consistent pseudo-inverse, eq. (23): A^-1 J^T (J A^-1 J^T)^+.
template <int R, int MR>
JtMat<R, MR> DynPinv(const JMat<R, MR>& J, const MatNv& A_inv) {
  const JtMat<R, MR> AJt = A_inv * J.transpose();
  const SMat<R, MR> S = J * AJt;
  return AJt * PinvSym(S, 1e-6);
}

OSQPCscMatrix ToOsqp(SpMat& m) {
  m.makeCompressed();
  OSQPCscMatrix out;
  OSQPCscMatrix_set_data(&out, m.rows(), m.cols(), m.nonZeros(), m.valuePtr(),
                         m.innerIndexPtr(), m.outerIndexPtr());
  return out;
}

}  // namespace

struct Wbic::Workspace {
  struct Qp {
    OSQPSolver* solver = nullptr;
    SpMat P, A;  // the matrices the solver was set up with (fixed pattern for this foot count)
    // Position in A's CSC values of each floating-base-row entry, index 6 * column + row:
    // those rows hold the mass matrix and the contact Jacobian, the only values that change
    // between ticks (P and the friction rows are constant).
    std::vector<int> base_idx;
    void Reset() {
      if (solver) osqp_cleanup(solver);
      solver = nullptr;
    }
    ~Qp() { Reset(); }
  };
  std::array<Qp, kNumLegs + 1> qp;  // by number of feet on the ground
};

Wbic::Wbic(const WbicParams& params) : params_(params) {}
Wbic::~Wbic() = default;
Wbic::Wbic(const Wbic& other) : params_(other.params_) {}
Wbic& Wbic::operator=(const Wbic& other) {
  if (this != &other) {
    params_ = other.params_;
    ws_.reset();
  }
  return *this;
}
Wbic::Wbic(Wbic&&) noexcept = default;
Wbic& Wbic::operator=(Wbic&&) noexcept = default;

WbicOutput Wbic::Compute(const RobotState& s, const std::array<bool, kNumLegs>& contact,
                         const Vec12& f_mpc, const std::vector<WbicTask>& tasks) const {
  const MatNv I = MatNv::Identity();
  const MatNv A_inv = s.A.ldlt().solve(I);

  std::array<int, kNumLegs> legs{};
  int n_legs = 0;
  for (int leg = 0; leg < kNumLegs; ++leg)
    if (contact[leg]) legs[n_legs++] = leg;
  const int nc = 3 * n_legs;
  JcMat Jc(nc, kNv);
  VecC Jc_dot_qd(nc), fc_mpc(nc);
  for (int i = 0; i < n_legs; ++i) {
    Jc.middleRows<3>(3 * i) = s.J_foot[legs[i]];
    Jc_dot_qd.segment<3>(3 * i) = s.foot_acc_bias[legs[i]];
    fc_mpc.segment<3>(3 * i) = f_mpc.segment<3>(3 * legs[i]);
  }

  // Prioritized tasks. Kinematics (eq. 16, 17) use the SVD pseudo-inverse, accelerations
  // (eq. 18, 21) the dynamically consistent one; the contact constraint comes first.
  VecNv dq = VecNv::Zero(), qd_cmd = VecNv::Zero(), qdd = VecNv::Zero();
  MatNv N_kin = I, N_dyn = I;
  if (nc > 0) {
    N_kin = I - Pinv(Jc) * Jc;
    const JtMat<Eigen::Dynamic, kMaxC> Jc_bar = DynPinv(Jc, A_inv);
    qdd = Jc_bar * (-Jc_dot_qd);
    N_dyn = I - Jc_bar * Jc;
  }
  for (const WbicTask& t : tasks) {
    const Mat3xNv J_kin = t.J * N_kin;
    const JtMat<3, 3> J_kin_pinv = Pinv(J_kin);
    dq += J_kin_pinv * (t.err - t.J * dq);
    qd_cmd += J_kin_pinv * (t.vel_des - t.J * qd_cmd);
    N_kin = N_kin * (I - J_kin_pinv * J_kin);

    const Mat3xNv J_dyn = t.J * N_dyn;
    const JtMat<3, 3> J_dyn_bar = DynPinv(J_dyn, A_inv);
    const Vec3 acc_cmd = t.acc_des + t.kp * t.err + t.kd * (t.vel_des - t.vel);  // eq. (22)
    qdd += J_dyn_bar * (acc_cmd - t.Jdot_qd - t.J * qdd);
    N_dyn = N_dyn * (I - J_dyn_bar * J_dyn);
  }

  // QP, eq. (25): min dfr^T Q1 dfr + df^T Q2 df subject to the floating-base rows of
  //   A (qdd + [df; 0]) + b - tau_other = Jc^T (f_mpc + dfr)
  // and the friction cone on f_mpc + dfr.
  const VecNv b = s.b - s.tau_other;
  const Eigen::Matrix<double, 6, kNv> A_f = s.A.topRows<6>();
  const Vec6 base_rhs = -(A_f * qdd + b.head<6>());  // A_ff df - Jc_f^T dfr = this + Jc_f^T f
  WbicOutput out;
  Vec6 df = Vec6::Zero();
  VecC dfr = VecC::Zero(nc);
  if (nc == 0) {
    df = s.A.topLeftCorner<6, 6>().ldlt().solve(base_rhs);  // flight: the base just falls
  } else {
    const int n_var = 6 + nc, n_con = 6 + 5 * n_legs;
    const Eigen::Matrix<double, 6, Eigen::Dynamic, 0, 6, kMaxC> Jc_f_T =
        Jc.leftCols<6>().transpose();  // 6 x nc
    // Floating-base rows of the constraint matrix: [A_ff  -Jc_f^T].
    auto base_value = [&](int r, int c) { return c < 6 ? s.A(r, c) : -Jc_f_T(r, c - 6); };
    VecCon lo(n_con), hi(n_con);
    lo.head<6>() = hi.head<6>() = base_rhs + Jc_f_T * fc_mpc;
    const double mu = params_.mu / std::sqrt(2.0);  // inner pyramid of the cone
    for (int i = 0; i < n_legs; ++i) {
      const int row = 6 + 5 * i;
      const Vec3 f = fc_mpc.segment<3>(3 * i);
      // fz >= 0, mu fz -+ fx >= 0, mu fz -+ fy >= 0, as bounds on dfr.
      lo(row) = -f.z();
      lo(row + 1) = f.x() - mu * f.z();
      lo(row + 2) = -f.x() - mu * f.z();
      lo(row + 3) = f.y() - mu * f.z();
      lo(row + 4) = -f.y() - mu * f.z();
      hi.segment<5>(row).setConstant(OSQP_INFTY);
    }

    out.qp_ok = false;
    if (!ws_) ws_ = std::make_unique<Workspace>();
    Workspace::Qp& w = ws_->qp[n_legs];
    bool ready = w.solver != nullptr;
    if (ready) {
      OSQPFloat* values = w.A.valuePtr();
      for (int c = 0; c < n_var; ++c)
        for (int r = 0; r < 6; ++r) values[w.base_idx[6 * c + r]] = base_value(r, c);
      ready = osqp_update_data_mat(w.solver, OSQP_NULL, OSQP_NULL, 0, values, OSQP_NULL,
                                   w.A.nonZeros()) == 0 &&
              osqp_update_data_vec(w.solver, OSQP_NULL, lo.data(), hi.data()) == 0;
    }
    if (!ready) {
      // Set up (first time with this many feet down, or after a failed solve).
      w.Reset();
      std::vector<Eigen::Triplet<OSQPFloat, OSQPInt>> trip;
      for (int i = 0; i < 6; ++i) trip.emplace_back(i, i, 2.0 * params_.w_base);
      for (int i = 0; i < nc; ++i) trip.emplace_back(6 + i, 6 + i, 2.0 * params_.w_force);
      w.P.resize(n_var, n_var);
      w.P.setFromTriplets(trip.begin(), trip.end());
      trip.clear();
      for (int r = 0; r < 6; ++r)  // every entry, zeros too: a fixed sparsity pattern
        for (int c = 0; c < n_var; ++c) trip.emplace_back(r, c, base_value(r, c));
      for (int i = 0; i < n_legs; ++i) {
        const int row = 6 + 5 * i, col = 6 + 3 * i;
        trip.emplace_back(row, col + 2, 1.0);
        trip.emplace_back(row + 1, col, -1.0); trip.emplace_back(row + 1, col + 2, mu);
        trip.emplace_back(row + 2, col, 1.0); trip.emplace_back(row + 2, col + 2, mu);
        trip.emplace_back(row + 3, col + 1, -1.0); trip.emplace_back(row + 3, col + 2, mu);
        trip.emplace_back(row + 4, col + 1, 1.0); trip.emplace_back(row + 4, col + 2, mu);
      }
      w.A.resize(n_con, n_var);
      w.A.setFromTriplets(trip.begin(), trip.end());
      w.A.makeCompressed();
      w.base_idx.assign(6 * n_var, -1);
      for (int c = 0; c < n_var; ++c)
        for (OSQPInt k = w.A.outerIndexPtr()[c]; k < w.A.outerIndexPtr()[c + 1]; ++k)
          if (w.A.innerIndexPtr()[k] < 6) w.base_idx[6 * c + w.A.innerIndexPtr()[k]] = k;
      const VecVar q = VecVar::Zero(n_var);
      OSQPCscMatrix P_csc = ToOsqp(w.P), A_csc = ToOsqp(w.A);
      OSQPSettings settings;
      osqp_set_default_settings(&settings);
      settings.verbose = 0;
      settings.eps_abs = 1e-6;
      settings.eps_rel = 1e-6;
      settings.max_iter = 4000;
      // No polishing: it allocated memory on every solve (60 mallocs per tick) and changed
      // no result in the scenario, pad, push and rate runs (2026-12-22).
      settings.polishing = 0;
      settings.warm_starting = 1;
      if (osqp_setup(&w.solver, &P_csc, q.data(), &A_csc, lo.data(), hi.data(), n_con, n_var,
                     &settings) != 0)
        w.Reset();
    }
    if (w.solver) {
      osqp_solve(w.solver);
      const auto st = w.solver->info->status_val;
      out.qp_ok = st == OSQP_SOLVED || st == OSQP_SOLVED_INACCURATE;
      if (out.qp_ok) {
        const Eigen::Map<const Eigen::VectorXd> z(w.solver->solution->x, n_var);
        df = z.head<6>();
        dfr = z.tail(nc);
      } else {
        w.Reset();
      }
    }
  }

  // Eq. (26): tau = A qdd + b - Jc^T f, with the relaxed base acceleration and forces.
  qdd.head<6>() += df;
  const VecC fc = fc_mpc + dfr;
  VecNv tau_full = s.A * qdd + b;
  if (nc > 0) tau_full -= Jc.transpose() * fc;
  for (int i = 0; i < n_legs; ++i) out.forces.segment<3>(3 * legs[i]) = fc.segment<3>(3 * i);

  // Joint commands q_cmd = q + dq (eq. 24) and qd_cmd for the motors' PD.
  for (int j = 0; j < 12; ++j) {
    const int v = s.dof[j];
    out.tau(j) = tau_full(v);
    out.dq(j) = dq(v);
    out.qd_cmd(j) = qd_cmd(v);
  }
  return out;
}

}  // namespace robost_mpc
