// robot.conf: "key = value  # comment" lines, and the robot's typed settings read from it.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace robot {

class Config {
 public:
  // Throws std::runtime_error on a missing file or a line without '='.
  static Config Load(const std::string& path);
  // Overrides (command line --set key=value).
  void Set(const std::string& key, const std::string& value) { kv_[key] = value; }
  bool Has(const std::string& key) const { return kv_.count(key) > 0; }
  std::string Str(const std::string& key) const;  // throws when missing
  std::string Str(const std::string& key, const std::string& def) const;
  double Num(const std::string& key) const;       // "nan" reads as NaN
  double Num(const std::string& key, double def) const;
  std::vector<std::string> Words(const std::string& key) const;  // whitespace split
  const std::string& path() const { return path_; }
  // `rel` relative to the config file's folder (absolute paths unchanged).
  std::string Resolve(const std::string& rel) const;
  // Replaces the value of `key` in the file, keeping comments and everything else
  // (calibrate writes the offsets this way). Throws when the key is not in the file.
  static void Rewrite(const std::string& path, const std::string& key, const std::string& value);

 private:
  std::string path_;
  std::map<std::string, std::string> kv_;
};

constexpr int kLegs = 4;
inline const char* const kLegNames[kLegs] = {"FR", "FL", "RR", "RL"};
inline const char* const kPartNames[3] = {"hip", "thigh", "calf"};

struct MotorConfig {
  uint8_t id = 0;
  std::string model;     // "rs-02", "rs-06"
  int dir = 1;           // +1 / -1: motor angle grows with the joint angle or against it
  double offset = NAN;   // [rad] raw motor angle at relative angle 0; NaN = not calibrated
};

struct ImuConfig {
  std::string device = "/dev/ttyUSB0";
  int baud = 921600;
  bool ascii = true;  // ASCII lines (<soc1>); false: binary frames (<soc2>)
  std::vector<std::string> fields = {"quat", "gyro", "acc", "stamp"};  // frame layout
  double quat_scale = 10000.0;  // binary only: counts per unit
  double gyro_scale = 10.0;     // binary only: counts per deg/s
  double acc_scale = 1000.0;    // binary only: counts per g
  Eigen::Matrix3d to_body = Eigen::Matrix3d::Identity();  // body vector = to_body * imu vector
  bool world_z_down = false;    // the sensor's world frame has z down (NED-like)
  // The quaternion's own body axes, in sensor axes: quaternion-body vector = quat_axes * sensor
  // vector. Identity when the quaternion turns the frame of the gyro and accelerometer; the
  // EBIMU-9DOFV6 sends a z-down one ("x -y -z", with imu.world = z_down).
  Eigen::Matrix3d quat_axes = Eigen::Matrix3d::Identity();
  bool quat_world_to_sensor = false;  // the quaternion rotates world -> sensor (not the usual)
  double acc_sign = 1.0;        // +1: reads +1 g upward at rest (specific force)
  std::string setup;            // imu_test --setup sends this
};

struct PadConfig {
  std::string device = "auto";  // /dev/input/eventN, or the first device that looks like a pad
  int a = 304, b = 305, x = 307, y = 308, lb = 310, rb = 311, view = 314, menu = 315;
  int lx = 0, ly = 1, rx = 3, ry = 4, lt = 2, rt = 5, hat_x = 16, hat_y = 17;
};

struct RobotConfig {
  // SPI bridges: spi_dev[board]
  std::array<std::string, 2> spi_dev = {"/dev/spidev0.0", "/dev/spidev1.0"};
  uint32_t spi_hz = 8000000;
  int exchanges = 1;              // SPI transactions per control period (1 or 2)
  uint16_t reply_deadline_us = 1200;
  // Which board / bus (0: CAN1, 1: CAN2) each leg is on, and its motors (hip, thigh, calf).
  std::array<int, kLegs> board{}, bus{};
  std::array<std::array<MotorConfig, 3>, kLegs> motor;
  uint32_t can_timeout_raw = 2000;  // motor parameter 0x7028 (20000 = 1 s)
  Eigen::Vector3d calib_q = Eigen::Vector3d(0.0, 0.0, -0.87266);  // leg pose for calibrate
  Eigen::Vector3d damp_kd = Eigen::Vector3d(0.5, 1.0, 0.4);  // watchdog damping, motor side
  ImuConfig imu;
  PadConfig pad;
  // control
  double control_hz = 500.0;
  double delay_ms = -1.0;  // state age + transport the controller plans for; < 0: from exchanges
  std::string gait = "trot";
  bool wbic = false;
  double mu = 0.6;
  // real time (CPU numbers; -1 = any)
  int control_cpu = 5, mpc_cpu = 4, io_cpu = 3, fifo = 80;
  // safety
  double tilt_max_deg = 50.0;
  double stale_ms = 20.0;
  double imu_stale_ms = 20.0;
  double temp_max = 80.0;
  double joint_margin = 0.05;  // [rad] past the URDF range
  int spi_bad_max = 5;         // bad replies in a row
  // files (resolved against the config's folder)
  std::string model_path, knee_csv, log_dir;

  static RobotConfig From(const Config& c);
  int MotorCount() const { return 3 * kLegs; }
};

}  // namespace robot
