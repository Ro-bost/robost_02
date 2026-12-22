// Numerical checks of controller pieces against a reference:
//   1. MPC zero-order hold in closed form (Ac^3 = 0) against the matrix exponential.
//   2. The estimators at 1 kHz and 500 Hz give the same result (time step per call).
//   3. Motor-side frames (knee linkage): the motors' PD equals the joint-side PD for hip and
//      thigh, and for the knee near the frame's angle; motor angle <-> knee angle round trip.
// Exit code 0 when every check passes.
#include <cmath>
#include <cstdio>

#include <unsupported/Eigen/MatrixFunctions>

#include "robost_mpc/contact_estimator.hpp"
#include "robost_mpc/convex_mpc.hpp"
#include "robost_mpc/state_estimator.hpp"
#include "robost_mpc/transmission.hpp"

using namespace robost_mpc;

namespace {

int failures = 0;

void Check(bool ok, const char* what, double value) {
  std::printf("%s %-58s %.3g\n", ok ? "ok  " : "FAIL", what, value);
  if (!ok) ++failures;
}

void CheckZeroOrderHold() {
  MpcParams p;
  const ConvexMpc mpc(p);
  double worst = 0.0;
  for (double yaw : {0.0, 0.3, -1.2, 2.9, 3.14159}) {
    const Mat13 Ac = ConvexMpc::ContinuousA(yaw);
    Mat13 Ad, G;
    mpc.DiscretizeA(Ac, &Ad, &G);
    Eigen::Matrix<double, 26, 26> M = Eigen::Matrix<double, 26, 26>::Zero();
    M.topLeftCorner<13, 13>() = Ac;
    M.topRightCorner<13, 13>() = Mat13::Identity();
    const Eigen::Matrix<double, 26, 26> E = (M * p.dt).exp();
    worst = std::max(worst, (Ad - E.topLeftCorner<13, 13>()).cwiseAbs().maxCoeff());
    worst = std::max(worst, (G - E.topRightCorner<13, 13>()).cwiseAbs().maxCoeff());
    worst = std::max(worst, (Ac * Ac * Ac).cwiseAbs().maxCoeff());  // nilpotent
  }
  Check(worst < 1e-12, "MPC zero-order hold: closed form vs matrix exponential", worst);
}

// IMU dead reckoning with every foot untrusted (no contact): 0.2 s at 1 m/s^2 is 0.2 m/s at
// any call rate. (A filter that assumed 1 ms per call reached 0.1 m/s at 500 Hz.)
double DeadReckoning(int rate_hz) {
  StateEstimator est{StateEstimatorParams{}};
  const double dt = 1.0 / rate_hz;
  FootArray rel, rel_vel;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    rel[leg] = Vec3(leg < 2 ? 0.25 : -0.25, leg % 2 ? 0.15 : -0.15, -0.37);
    rel_vel[leg] = Vec3::Zero();
  }
  const std::array<double, kNumLegs> fz{};  // all feet in the air
  const std::array<bool, kNumLegs> stance{};
  for (int i = 0; i < rate_hz / 5; ++i)
    est.Update(dt, Vec3(1.0, 0.0, 0.0), rel, rel_vel, fz, stance, Vec3(0.0, 0.0, 0.4));
  return est.vel().x();
}

// Contact force residual low-pass: 10 ms after a 1 N m step, both rates near the continuous
// first-order response 1 - exp(-t / rc) (40 Hz cutoff: 0.919).
double LowPassAfter10ms(int rate_hz) {
  std::array<int, 12> dof;
  for (int j = 0; j < 12; ++j) dof[j] = 6 + j;
  SensorNoise noise;
  noise.scale = 0.0;
  ContactEstimator est(dof, VecNv::Zero(), noise);
  RobotState s;  // A = 0, b = 0: the residual is minus the measured torque
  for (int leg = 0; leg < kNumLegs; ++leg) s.J_leg[leg] = Mat3::Identity();
  const VecNv zero = VecNv::Zero();
  const double dt = 1.0 / rate_hz;
  est.Update(dt, s, zero, zero, zero, Vec12::Zero());  // starts at 0
  std::array<double, kNumLegs> fz{};
  for (int i = 0; i < rate_hz / 100; ++i)
    fz = est.Update(dt, s, zero, zero, zero, Vec12::Constant(-1.0));
  return fz[0];
}

void CheckEstimatorRates() {
  const double v1k = DeadReckoning(1000), v500 = DeadReckoning(500);
  Check(std::abs(v1k - 0.2) < 2e-3 && std::abs(v500 - 0.2) < 2e-3,
        "state estimator: IMU velocity after 0.2 s, 1 kHz / 500 Hz [m/s]", v500);
  const double f1k = LowPassAfter10ms(1000), f500 = LowPassAfter10ms(500);
  const double exact = 1.0 - std::exp(-0.01 * 2.0 * M_PI * 40.0);
  Check(std::abs(f1k - exact) < 0.06 && std::abs(f500 - exact) < 0.06,
        "contact estimator: low-pass 10 ms after a step, 500 Hz", f500);
}

void CheckTransmission() {
  const Transmission t(KneeLinkage(ROBOST_KNEE_CSV), MitRange::RS02(), MitRange::RS06(),
                       MitRange::RS06());
  double round_trip = 0.0;
  for (double q = -2.40; q <= -0.80; q += 0.01)
    round_trip = std::max(round_trip, std::abs(t.knee().FromMotorRel(t.knee().MotorRel(q)) - q));
  Check(round_trip < 1e-9, "knee linkage: motor angle -> knee angle round trip [rad]", round_trip);

  JointCommand c;
  Vec12 q, qd;
  for (int leg = 0; leg < kNumLegs; ++leg) {
    q.segment<3>(3 * leg) << 0.05 * leg, 0.632, -1.147 - 0.2 * leg;
    qd.segment<3>(3 * leg) << 0.3, -0.5, 0.8;
    c.q_des.segment<3>(3 * leg) = q.segment<3>(3 * leg) + Vec3(0.002, -0.003, 0.002);
    c.qd_des.segment<3>(3 * leg) << 0.2, -0.4, 1.0;
    c.kp.segment<3>(3 * leg) << 20.0, 60.0, 40.0;
    c.kd.segment<3>(3 * leg) << 1.0, 2.0, 1.5;
    c.tau_ff.segment<3>(3 * leg) << 1.0, -2.0, 3.0;
  }
  const Vec12 motor = t.JointTorque(t.ToMotor(c, q), q, qd), joint = c.Torque(q, qd);
  double direct = 0.0, knee = 0.0;
  for (int j = 0; j < 12; ++j)
    (j % 3 == 2 ? knee : direct) = std::max(j % 3 == 2 ? knee : direct, std::abs(motor(j) - joint(j)));
  Check(direct < 1e-12, "motor frames: hip / thigh PD equals joint-side PD [N m]", direct);
  Check(knee < 2e-3, "motor frames: knee PD near the frame's angle [N m]", knee);
}

}  // namespace

int main() {
  CheckZeroOrderHold();
  CheckEstimatorRates();
  CheckTransmission();
  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
