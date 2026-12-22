#include "robost_mpc/transmission.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace robost_mpc {
namespace {

// Piecewise-linear interpolation, clamped at both ends. xs ascending.
double Interp(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  if (x <= xs.front()) return ys.front();
  if (x >= xs.back()) return ys.back();
  const size_t i = std::upper_bound(xs.begin(), xs.end(), x) - xs.begin();
  const double t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
  return ys[i - 1] + t * (ys[i] - ys[i - 1]);
}

}  // namespace

KneeLinkage::KneeLinkage(const std::string& csv) {
  std::ifstream in(csv);
  if (!in) throw std::runtime_error("cannot open knee linkage table " + csv);
  std::string line;
  std::getline(in, line);  // header: phi_deg,q_calf_rad,motor_rel_rad,ratio,...
  while (std::getline(in, line)) {
    std::stringstream ss(line);
    std::string cell;
    std::vector<double> v;
    while (std::getline(ss, cell, ',')) v.push_back(std::stod(cell));
    if (v.size() < 4) continue;
    q_.push_back(v[1]);
    motor_.push_back(v[2]);
    ratio_.push_back(v[3]);
  }
  if (q_.size() < 2) throw std::runtime_error("empty knee linkage table " + csv);
  if (q_.front() > q_.back()) {
    std::reverse(q_.begin(), q_.end());
    std::reverse(motor_.begin(), motor_.end());
    std::reverse(ratio_.begin(), ratio_.end());
  }
  std::vector<size_t> order(motor_.size());
  std::iota(order.begin(), order.end(), 0);  // motor_rel is monotonic in q
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return motor_[a] < motor_[b]; });
  for (size_t i : order) {
    motor_sorted_.push_back(motor_[i]);
    q_by_motor_.push_back(q_[i]);
  }
}

double KneeLinkage::MotorRel(double q) const { return Interp(q_, motor_, q); }
double KneeLinkage::Ratio(double q) const { return Interp(q_, ratio_, q); }
double KneeLinkage::FromMotorRel(double m) const { return Interp(motor_sorted_, q_by_motor_, m); }

double KneeLinkage::RatioDerivative(double q) const {
  constexpr double h = 1e-3;
  return (Ratio(q + h) - Ratio(q - h)) / (2.0 * h);
}

Transmission::Transmission(KneeLinkage knee, const MitRange& hip, const MitRange& thigh,
                           const MitRange& calf)
    : knee_(std::move(knee)), range_{hip, thigh, calf} {}

MotorCommand Transmission::ToMotor(const JointCommand& c, const Vec12& q) const {
  MotorCommand f;
  for (int j = 0; j < 12; ++j) {
    const bool calf = j % 3 == 2;
    const double r = calf ? knee_.Ratio(q(j)) : 1.0;
    const MitRange& lim = range(j);
    f.pos(j) = calf ? knee_.MotorRel(c.q_des(j)) : c.q_des(j);
    f.vel(j) = std::clamp(r * c.qd_des(j), -lim.vel, lim.vel);
    f.kp(j) = std::clamp(c.kp(j) / (r * r), 0.0, lim.kp);
    f.kd(j) = std::clamp(c.kd(j) / (r * r), 0.0, lim.kd);
    f.tau(j) = std::clamp(c.tau_ff(j) / r, -lim.torque, lim.torque);
  }
  return f;
}

Vec12 Transmission::JointTorque(const MotorCommand& f, const Vec12& q, const Vec12& qd) const {
  Vec12 tau;
  for (int j = 0; j < 12; ++j) {
    if (j % 3 != 2) {
      tau(j) = f.tau(j) + f.kp(j) * (f.pos(j) - q(j)) + f.kd(j) * (f.vel(j) - qd(j));
      continue;
    }
    const double r = knee_.Ratio(q(j));  // motor angle and speed from the joint state now
    const double tau_m = f.tau(j) + f.kp(j) * (f.pos(j) - knee_.MotorRel(q(j))) +
                         f.kd(j) * (f.vel(j) - r * qd(j));
    tau(j) = r * tau_m;
  }
  return tau;
}

}  // namespace robost_mpc
