#include "config.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace robot {
namespace {

std::string Trim(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  const auto b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

double ParseNum(const std::string& key, const std::string& v) {
  try {
    size_t used = 0;
    const double x = std::stod(v, &used);  // also hex (0x10) and nan
    if (Trim(v.substr(used)).empty()) return x;
  } catch (const std::exception&) {
  }
  throw std::runtime_error("config: " + key + " = '" + v + "' is not a number");
}

}  // namespace

Config Config::Load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open config " + path);
  Config c;
  c.path_ = path;
  std::string line;
  int n = 0;
  while (std::getline(in, line)) {
    ++n;
    const auto hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    line = Trim(line);
    if (line.empty()) continue;
    const auto eq = line.find('=');
    if (eq == std::string::npos)
      throw std::runtime_error(path + ":" + std::to_string(n) + ": want 'key = value'");
    c.kv_[Trim(line.substr(0, eq))] = Trim(line.substr(eq + 1));
  }
  return c;
}

std::string Config::Str(const std::string& key) const {
  const auto it = kv_.find(key);
  if (it == kv_.end()) throw std::runtime_error("config " + path_ + ": missing " + key);
  return it->second;
}

std::string Config::Str(const std::string& key, const std::string& def) const {
  const auto it = kv_.find(key);
  return it == kv_.end() ? def : it->second;
}

double Config::Num(const std::string& key) const { return ParseNum(key, Str(key)); }

double Config::Num(const std::string& key, double def) const {
  return Has(key) ? Num(key) : def;
}

std::vector<std::string> Config::Words(const std::string& key) const {
  std::istringstream ss(Str(key, ""));
  std::vector<std::string> w;
  for (std::string s; ss >> s;) w.push_back(s);
  return w;
}

std::string Config::Resolve(const std::string& rel) const {
  if (rel.empty() || rel[0] == '/') return rel;
  const auto slash = path_.find_last_of('/');
  return slash == std::string::npos ? rel : path_.substr(0, slash + 1) + rel;
}

void Config::Rewrite(const std::string& path, const std::string& key, const std::string& value) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open config " + path);
  std::vector<std::string> lines;
  bool found = false;
  for (std::string line; std::getline(in, line);) {
    const auto hash = line.find('#');
    const std::string body = hash == std::string::npos ? line : line.substr(0, hash);
    const auto eq = body.find('=');
    if (!found && eq != std::string::npos && Trim(body.substr(0, eq)) == key) {
      std::string out = body.substr(0, eq + 1) + " " + value;
      if (hash != std::string::npos) {
        // keep the comment where it was when it still fits
        const size_t col = std::max(out.size() + 2, hash);
        out.resize(col, ' ');
        out += line.substr(hash);
      }
      line = out;
      found = true;
    }
    lines.push_back(line);
  }
  if (!found) throw std::runtime_error(path + ": no line for " + key);
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp);
    for (const auto& l : lines) out << l << "\n";
    if (!out) throw std::runtime_error("cannot write " + tmp);
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("cannot replace " + path);
}

namespace {

Eigen::Vector3d Vec3Of(const Config& c, const std::string& key, const Eigen::Vector3d& def) {
  const auto w = c.Words(key);
  if (w.empty()) return def;
  if (w.size() != 3) throw std::runtime_error("config: " + key + " wants 3 numbers");
  return Eigen::Vector3d(ParseNum(key, w[0]), ParseNum(key, w[1]), ParseNum(key, w[2]));
}

// "x y z", "-y x z", ...: which IMU axis lies along body x, y, z.
Eigen::Matrix3d AxesOf(const std::string& key, const std::vector<std::string>& w) {
  if (w.size() != 3) throw std::runtime_error("config: " + key + " wants 3 axes, e.g. 'x y z'");
  Eigen::Matrix3d R = Eigen::Matrix3d::Zero();
  for (int row = 0; row < 3; ++row) {
    std::string a = w[size_t(row)];
    double sign = 1.0;
    if (!a.empty() && (a[0] == '-' || a[0] == '+')) {
      sign = a[0] == '-' ? -1.0 : 1.0;
      a = a.substr(1);
    }
    if (a != "x" && a != "y" && a != "z")
      throw std::runtime_error("config: " + key + ": axis '" + w[size_t(row)] + "'");
    R(row, a[0] - 'x') = sign;
  }
  if (std::abs(std::abs(R.determinant()) - 1.0) > 1e-9)
    throw std::runtime_error("config: " + key + " uses an axis twice");
  return R;
}

}  // namespace

RobotConfig RobotConfig::From(const Config& c) {
  RobotConfig r;
  r.spi_dev[0] = c.Str("spi.board0", r.spi_dev[0]);
  r.spi_dev[1] = c.Str("spi.board1", r.spi_dev[1]);
  r.spi_hz = uint32_t(c.Num("spi.hz", r.spi_hz));
  r.exchanges = int(c.Num("spi.exchanges", r.exchanges));
  if (r.exchanges != 1 && r.exchanges != 2) throw std::runtime_error("config: spi.exchanges 1 or 2");
  r.reply_deadline_us = uint16_t(c.Num("spi.reply_deadline_us", r.reply_deadline_us));

  for (int leg = 0; leg < kLegs; ++leg) {
    const std::string name = kLegNames[leg];
    const auto w = c.Words("leg." + name);
    if (w.size() != 2) throw std::runtime_error("config: leg." + name + " = <board> <bus>");
    r.board[leg] = int(ParseNum("leg." + name, w[0]));
    r.bus[leg] = int(ParseNum("leg." + name, w[1]));
    if (r.board[leg] < 0 || r.board[leg] > 1 || r.bus[leg] < 0 || r.bus[leg] > 1)
      throw std::runtime_error("config: leg." + name + ": board and bus are 0 or 1");
    for (int j = 0; j < 3; ++j) {
      const std::string key = "motor." + name + "." + kPartNames[j];
      const auto m = c.Words(key);
      if (m.size() != 4) throw std::runtime_error("config: " + key + " = <id> <model> <dir> <offset>");
      MotorConfig& mc = r.motor[leg][j];
      mc.id = uint8_t(ParseNum(key, m[0]));
      mc.model = m[1];
      mc.dir = ParseNum(key, m[2]) < 0 ? -1 : 1;
      mc.offset = ParseNum(key, m[3]);
    }
  }
  for (int a = 0; a < kLegs * 3; ++a)
    for (int b = a + 1; b < kLegs * 3; ++b) {
      const int la = a / 3, lb = b / 3;
      if (r.board[la] == r.board[lb] && r.bus[la] == r.bus[lb] &&
          r.motor[la][a % 3].id == r.motor[lb][b % 3].id)
        throw std::runtime_error(std::string("config: motors ") + kLegNames[la] + "." +
                                 kPartNames[a % 3] + " and " + kLegNames[lb] + "." +
                                 kPartNames[b % 3] + " share a bus and an id");
    }
  r.can_timeout_raw = uint32_t(c.Num("motor.can_timeout", r.can_timeout_raw));
  r.damp_kd = Vec3Of(c, "motor.damp_kd", r.damp_kd);
  r.calib_q = Vec3Of(c, "calib.pose", r.calib_q);

  ImuConfig& i = r.imu;
  i.device = c.Str("imu.device", i.device);
  i.baud = int(c.Num("imu.baud", i.baud));
  const std::string format = c.Str("imu.format", "ascii");
  if (format != "ascii" && format != "binary") throw std::runtime_error("config: imu.format ascii|binary");
  i.ascii = format == "ascii";
  if (c.Has("imu.fields")) i.fields = c.Words("imu.fields");
  i.quat_scale = c.Num("imu.quat_scale", i.quat_scale);
  i.gyro_scale = c.Num("imu.gyro_scale", i.gyro_scale);
  i.acc_scale = c.Num("imu.acc_scale", i.acc_scale);
  if (c.Has("imu.axes")) i.to_body = AxesOf("imu.axes", c.Words("imu.axes"));
  const std::string world = c.Str("imu.world", "z_up");
  if (world != "z_up" && world != "z_down") throw std::runtime_error("config: imu.world z_up|z_down");
  i.world_z_down = world == "z_down";
  if (c.Has("imu.quat_axes")) i.quat_axes = AxesOf("imu.quat_axes", c.Words("imu.quat_axes"));
  const std::string quat = c.Str("imu.quat", "sensor_to_world");
  if (quat != "sensor_to_world" && quat != "world_to_sensor")
    throw std::runtime_error("config: imu.quat sensor_to_world|world_to_sensor");
  i.quat_world_to_sensor = quat == "world_to_sensor";
  i.acc_sign = c.Num("imu.acc_sign", i.acc_sign) < 0 ? -1.0 : 1.0;
  i.setup = c.Str("imu.setup", "");

  PadConfig& p = r.pad;
  p.device = c.Str("pad.device", p.device);
  if (c.Has("pad.buttons")) {
    const auto w = c.Words("pad.buttons");
    if (w.size() != 8) throw std::runtime_error("config: pad.buttons = a b x y lb rb view menu");
    int* dst[8] = {&p.a, &p.b, &p.x, &p.y, &p.lb, &p.rb, &p.view, &p.menu};
    for (int k = 0; k < 8; ++k) *dst[k] = int(ParseNum("pad.buttons", w[size_t(k)]));
  }
  if (c.Has("pad.axes")) {
    const auto w = c.Words("pad.axes");
    if (w.size() != 8) throw std::runtime_error("config: pad.axes = lx ly rx ry lt rt hat_x hat_y");
    int* dst[8] = {&p.lx, &p.ly, &p.rx, &p.ry, &p.lt, &p.rt, &p.hat_x, &p.hat_y};
    for (int k = 0; k < 8; ++k) *dst[k] = int(ParseNum("pad.axes", w[size_t(k)]));
  }

  r.control_hz = c.Num("control.hz", r.control_hz);
  const std::string delay = c.Str("control.delay_ms", "auto");
  r.delay_ms = delay == "auto" ? -1.0 : ParseNum("control.delay_ms", delay);
  r.gait = c.Str("control.gait", r.gait);
  r.wbic = c.Num("control.wbic", 0.0) != 0.0;
  r.mu = c.Num("control.mu", r.mu);

  r.control_cpu = int(c.Num("rt.control_cpu", r.control_cpu));
  r.mpc_cpu = int(c.Num("rt.mpc_cpu", r.mpc_cpu));
  r.io_cpu = int(c.Num("rt.io_cpu", r.io_cpu));
  r.fifo = int(c.Num("rt.fifo", r.fifo));

  r.tilt_max_deg = c.Num("safety.tilt_max_deg", r.tilt_max_deg);
  r.stale_ms = c.Num("safety.stale_ms", r.stale_ms);
  r.imu_stale_ms = c.Num("safety.imu_stale_ms", r.imu_stale_ms);
  r.temp_max = c.Num("safety.temp_max", r.temp_max);
  r.joint_margin = c.Num("safety.joint_margin", r.joint_margin);
  r.spi_bad_max = int(c.Num("safety.spi_bad_max", r.spi_bad_max));

  r.model_path = c.Resolve(c.Str("files.model"));
  r.knee_csv = c.Resolve(c.Str("files.knee_csv"));
  r.log_dir = c.Resolve(c.Str("files.log_dir", "../logs"));
  return r;
}

}  // namespace robot
