#include "robost_mpc/wbic.hpp"

#include <cmath>
#include <vector>

#include <osqp.h>
#include <Eigen/Sparse>

namespace robost_mpc {
namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;
using SpMat = Eigen::SparseMatrix<OSQPFloat, Eigen::ColMajor, OSQPInt>;

// SVD pseudo-inverse; singular values below `tol` times the largest are dropped.
MatrixXd Pinv(const MatrixXd& M, double tol = 1e-6) {
  Eigen::JacobiSVD<MatrixXd> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const VectorXd& sv = svd.singularValues();
  const double cut = sv.size() > 0 ? tol * sv(0) : 0.0;
  VectorXd inv = VectorXd::Zero(sv.size());
  for (int i = 0; i < sv.size(); ++i)
    if (sv(i) > cut) inv(i) = 1.0 / sv(i);
  return svd.matrixV() * inv.asDiagonal() * svd.matrixU().transpose();
}

// Dynamically consistent pseudo-inverse, eq. (23): A^-1 J^T (J A^-1 J^T)^+.
MatrixXd DynPinv(const MatrixXd& J, const MatrixXd& A_inv) {
  return A_inv * J.transpose() * Pinv(J * A_inv * J.transpose());
}

OSQPCscMatrix ToOsqp(SpMat& m) {
  m.makeCompressed();
  OSQPCscMatrix out;
  OSQPCscMatrix_set_data(&out, m.rows(), m.cols(), m.nonZeros(), m.valuePtr(),
                         m.innerIndexPtr(), m.outerIndexPtr());
  return out;
}

}  // namespace

WbicOutput Wbic::Compute(const RobotState& s, const std::array<bool, kNumLegs>& contact,
                         const Vec12& f_mpc, const std::vector<WbicTask>& tasks) const {
  const int nv = static_cast<int>(s.A.rows());
  const MatrixXd I = MatrixXd::Identity(nv, nv);
  const MatrixXd A_inv = s.A.ldlt().solve(I);

  std::vector<int> legs;
  for (int leg = 0; leg < kNumLegs; ++leg)
    if (contact[leg]) legs.push_back(leg);
  const int nc = 3 * static_cast<int>(legs.size());
  MatrixXd Jc(nc, nv);
  VectorXd Jc_dot_qd(nc), fc_mpc(nc);
  for (size_t i = 0; i < legs.size(); ++i) {
    Jc.middleRows(3 * i, 3) = s.J_foot[legs[i]];
    Jc_dot_qd.segment<3>(3 * i) = s.foot_acc_bias[legs[i]];
    fc_mpc.segment<3>(3 * i) = f_mpc.segment<3>(3 * legs[i]);
  }

  // Prioritized tasks. Kinematics (eq. 16, 17) use the SVD pseudo-inverse, accelerations
  // (eq. 18, 21) the dynamically consistent one; the contact constraint comes first.
  VectorXd dq = VectorXd::Zero(nv), qd_cmd = VectorXd::Zero(nv), qdd = VectorXd::Zero(nv);
  MatrixXd N_kin = I, N_dyn = I;
  if (nc > 0) {
    N_kin = I - Pinv(Jc) * Jc;
    const MatrixXd Jc_bar = DynPinv(Jc, A_inv);
    qdd = Jc_bar * (-Jc_dot_qd);
    N_dyn = I - Jc_bar * Jc;
  }
  for (const WbicTask& t : tasks) {
    const MatrixXd J_kin = t.J * N_kin;
    const MatrixXd J_kin_pinv = Pinv(J_kin);
    dq += J_kin_pinv * (t.err - t.J * dq);
    qd_cmd += J_kin_pinv * (t.vel_des - t.J * qd_cmd);
    N_kin = N_kin * (I - J_kin_pinv * J_kin);

    const MatrixXd J_dyn = t.J * N_dyn;
    const MatrixXd J_dyn_bar = DynPinv(J_dyn, A_inv);
    const Vec3 acc_cmd = t.acc_des + t.kp * t.err + t.kd * (t.vel_des - t.vel);  // eq. (22)
    qdd += J_dyn_bar * (acc_cmd - t.Jdot_qd - t.J * qdd);
    N_dyn = N_dyn * (I - J_dyn_bar * J_dyn);
  }

  // QP, eq. (25): min dfr^T Q1 dfr + df^T Q2 df subject to the floating-base rows of
  //   A (qdd + [df; 0]) + b - tau_other = Jc^T (f_mpc + dfr)
  // and the friction cone on f_mpc + dfr.
  const VectorXd b = s.b - s.tau_other;
  const MatrixXd A_f = s.A.topRows(6);
  const VectorXd base_rhs = -(A_f * qdd + b.head(6));  // A_ff df - Jc_f^T dfr = this + Jc_f^T f
  WbicOutput out;
  VectorXd df = VectorXd::Zero(6), dfr = VectorXd::Zero(nc);
  if (nc == 0) {
    df = s.A.topLeftCorner(6, 6).ldlt().solve(base_rhs);  // flight: the base just falls
  } else {
    const int n_var = 6 + nc, n_con = 6 + 5 * nc / 3;
    std::vector<Eigen::Triplet<OSQPFloat, OSQPInt>> trip;
    for (int i = 0; i < 6; ++i) trip.emplace_back(i, i, 2.0 * params_.w_base);
    for (int i = 0; i < nc; ++i) trip.emplace_back(6 + i, 6 + i, 2.0 * params_.w_force);
    SpMat P(n_var, n_var);
    P.setFromTriplets(trip.begin(), trip.end());
    VectorXd q = VectorXd::Zero(n_var);

    trip.clear();
    VectorXd lo(n_con), hi(n_con);
    const MatrixXd Jc_f_T = Jc.leftCols(6).transpose();  // 6 x nc
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) trip.emplace_back(r, c, s.A(r, c));
      for (int c = 0; c < nc; ++c) trip.emplace_back(r, 6 + c, -Jc_f_T(r, c));
    }
    lo.head(6) = hi.head(6) = base_rhs + Jc_f_T * fc_mpc;
    const double mu = params_.mu / std::sqrt(2.0);  // inner pyramid of the cone
    for (int i = 0; i < nc / 3; ++i) {
      const int row = 6 + 5 * i, col = 6 + 3 * i;
      const Vec3 f = fc_mpc.segment<3>(3 * i);
      // fz >= 0, mu fz -+ fx >= 0, mu fz -+ fy >= 0, as bounds on dfr.
      trip.emplace_back(row, col + 2, 1.0);
      lo(row) = -f.z();
      trip.emplace_back(row + 1, col, -1.0); trip.emplace_back(row + 1, col + 2, mu);
      lo(row + 1) = f.x() - mu * f.z();
      trip.emplace_back(row + 2, col, 1.0); trip.emplace_back(row + 2, col + 2, mu);
      lo(row + 2) = -f.x() - mu * f.z();
      trip.emplace_back(row + 3, col + 1, -1.0); trip.emplace_back(row + 3, col + 2, mu);
      lo(row + 3) = f.y() - mu * f.z();
      trip.emplace_back(row + 4, col + 1, 1.0); trip.emplace_back(row + 4, col + 2, mu);
      lo(row + 4) = -f.y() - mu * f.z();
      hi.segment<5>(row).setConstant(OSQP_INFTY);
    }
    SpMat Acon(n_con, n_var);
    Acon.setFromTriplets(trip.begin(), trip.end());

    OSQPCscMatrix P_csc = ToOsqp(P), A_csc = ToOsqp(Acon);
    OSQPSettings settings;
    osqp_set_default_settings(&settings);
    settings.verbose = 0;
    settings.eps_abs = 1e-6;
    settings.eps_rel = 1e-6;
    settings.max_iter = 4000;
    settings.polishing = 1;
    OSQPSolver* solver = nullptr;
    out.qp_ok = false;
    if (osqp_setup(&solver, &P_csc, q.data(), &A_csc, lo.data(), hi.data(), n_con, n_var,
                   &settings) == 0) {
      osqp_solve(solver);
      const auto st = solver->info->status_val;
      out.qp_ok = st == OSQP_SOLVED || st == OSQP_SOLVED_INACCURATE;
      if (out.qp_ok) {
        const Eigen::Map<const VectorXd> z(solver->solution->x, n_var);
        df = z.head(6);
        dfr = z.tail(nc);
      }
    }
    osqp_cleanup(solver);
  }

  // Eq. (26): tau = A qdd + b - Jc^T f, with the relaxed base acceleration and forces.
  qdd.head(6) += df;
  const VectorXd fc = fc_mpc + dfr;
  VectorXd tau_full = s.A * qdd + b;
  if (nc > 0) tau_full -= Jc.transpose() * fc;
  for (size_t i = 0; i < legs.size(); ++i) out.forces.segment<3>(3 * legs[i]) = fc.segment<3>(3 * i);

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
