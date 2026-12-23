// PC checks of the robot program's pieces that need no hardware: the EBIMU frame format,
// the IMU axis mapping, motor angle wrapping and calibration, MIT frames, robot.conf, the
// SPI frame conversion. Exit code 0 when every check passes.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

#include "config.hpp"
#include "imu_ebimu.hpp"
#include "motors.hpp"
#include "spine_link.hpp"

using namespace robot;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                   \
  do {                                                                                          \
    const double a_ = (a), b_ = (b);                                                            \
    if (!(std::abs(a_ - b_) <= (tol))) {                                                        \
      std::printf("FAIL %s:%d: %s = %.6f, %s = %.6f (tol %g)\n", __FILE__, __LINE__, #a, a_, #b, \
                  b_, double(tol));                                                             \
      ++g_failures;                                                                             \
    }                                                                                           \
  } while (0)

const char* const kKneeCsv = ROBOT_KNEE_CSV;

void TestEbimu() {
  ImuConfig cfg;
  cfg.ascii = false;
  EbimuParser enc(cfg), dec(cfg);
  ImuSample s;
  s.quat = Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d(0.2, -0.5, 1.0).normalized()));
  s.gyro = Eigen::Vector3d(0.5, -1.2, 2.0);  // rad/s
  s.acc = Eigen::Vector3d(0.3, -0.4, 9.7);   // m/s^2
  s.stamp = 1234;
  const std::vector<uint8_t> frame = enc.Encode(s);
  CHECK(int(frame.size()) == enc.frame_bytes());
  CHECK(frame.size() == 26);  // 2 start + 11 values x 2 + 2 checksum
  // Garbage first (and a false start byte pair): the parser must find the frames.
  std::vector<uint8_t> stream = {0x13, 0x55, 0x55, 0x02, 0xAA, 0x55};
  for (int k = 0; k < 15; ++k) stream.insert(stream.end(), frame.begin(), frame.end());
  ImuSample out;
  int got = 0;
  for (uint8_t b : stream)
    if (dec.Push(b, &out)) ++got;
  CHECK(got >= 12);
  CHECK(dec.checksum_variant() == 0);
  CHECK(out.quat.angularDistance(s.quat) < 2e-3);
  CHECK((out.gyro - s.gyro).norm() < 0.01);  // 0.1 deg/s steps
  CHECK((out.acc - s.acc).norm() < 0.02);    // 1 mg steps
  CHECK(out.stamp == 1234);
  // A corrupted byte: that frame is dropped, the next one parses.
  std::vector<uint8_t> bad = frame;
  bad[7] ^= 0x40;
  int before = got;
  for (uint8_t b : bad)
    if (dec.Push(b, &out)) ++got;
  for (uint8_t b : frame)
    if (dec.Push(b, &out)) ++got;
  CHECK(got == before + 1);
  CHECK(dec.bad >= 1);
}

void TestEbimuAscii() {
  ImuConfig cfg;  // ascii, quat gyro acc stamp
  EbimuParser enc(cfg), dec(cfg);
  ImuSample s;
  s.quat = Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d(0.2, -0.5, 1.0).normalized()));
  s.gyro = Eigen::Vector3d(0.5, -1.2, 2.0);
  s.acc = Eigen::Vector3d(0.3, -0.4, 9.7);
  s.stamp = 59999;
  const std::vector<uint8_t> line = enc.Encode(s);
  CHECK(line.front() == '*' && line.back() == '\n');
  ImuSample out;
  int got = 0;
  // A partial line first (the reader starts mid-stream), a command answer, then the frames.
  const std::string head = "0.1234,-0.5\r\n<ok>\r\n";
  for (char c : head)
    if (dec.Push(uint8_t(c), &out)) ++got;
  CHECK(got == 0);
  CHECK(dec.bad == 0);  // neither is a data line
  for (uint8_t b : line)
    if (dec.Push(b, &out)) ++got;
  CHECK(got == 1);
  CHECK(out.quat.angularDistance(s.quat) < 2e-4);
  CHECK((out.gyro - s.gyro).norm() < 1e-3);
  CHECK((out.acc - s.acc).norm() < 2e-3);
  CHECK(out.stamp == 59999);
  CHECK(dec.frame_bytes() == int(line.size()));
  // A line as the sensor prints it: qz,qy,qx,qw, gyro [deg/s], acc [g], stamp [ms].
  const std::string real = "*0.0012,-0.0025,0.0040,0.9999,0.1,-0.2,0.0,0.002,-0.001,1.001,41234\r\n";
  for (char c : real)
    if (dec.Push(uint8_t(c), &out)) ++got;
  CHECK(got == 2);
  CHECK(std::abs(out.quat.w() - 0.9999) < 1e-9 && std::abs(out.quat.z() - 0.0012) < 1e-9);
  CHECK(std::abs(out.quat.x() - 0.0040) < 1e-9);
  CHECK(std::abs(out.acc.z() - 1.001 * 9.80665) < 1e-9);
  CHECK(std::abs(out.gyro.y() + 0.2 * M_PI / 180.0) < 1e-12);
  CHECK(out.stamp == 41234);
  // Malformed lines are dropped and counted: a value missing, a stray character, a cut line.
  const std::string bad = "*0.1,0.2,0.3,0.9,0,0,0,0,0,1\r\n*0.1,0.2,0.3,0.9,0,0,0,0,0,1,x\r\n"
                          "*0.1,0.2,0.3,0.9,0,0,0,0,0,1,5,7\r\n";
  for (char c : bad)
    if (dec.Push(uint8_t(c), &out)) ++got;
  CHECK(got == 2);
  CHECK(dec.bad == 3);
}

void TestImuMapping() {
  // A sensor mounted rotated 90 deg about z (its x along body y) on a robot pitched 10 deg.
  ImuConfig cfg;
  cfg.to_body << 0, -1, 0,  //
      1, 0, 0,              //
      0, 0, 1;              // body x = -sensor y, body y = sensor x
  const Eigen::Matrix3d R_body = Eigen::AngleAxisd(0.1745, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Matrix3d B = cfg.to_body;  // body <- sensor
  ImuSample s;
  s.quat = Eigen::Quaterniond(R_body * B);  // sensor -> world
  const Eigen::Vector3d f_body = R_body.transpose() * Eigen::Vector3d(0, 0, 9.81);
  s.acc = B.transpose() * f_body;
  s.gyro = B.transpose() * Eigen::Vector3d(0.1, 0.2, 0.3);
  const ImuBody b = ToBody(s, cfg);
  CHECK((b.R - R_body).norm() < 1e-9);
  CHECK((b.gyro - Eigen::Vector3d(0.1, 0.2, 0.3)).norm() < 1e-9);
  CHECK(GravityMismatchDeg(b) < 1e-6);
  // A wrong mounting (imu.axes) does not show in the gravity check: the quaternion and the
  // accelerometer turn together. The robot's tilt shows it (imu_test, rs06_robot's start).
  ImuConfig mount_wrong;
  CHECK(GravityMismatchDeg(ToBody(s, mount_wrong)) < 1e-6);
  // A wrong world frame / quaternion convention does.
  ImuConfig world_wrong = cfg;
  world_wrong.world_z_down = true;
  CHECK(GravityMismatchDeg(ToBody(s, world_wrong)) > 90.0);
  ImuConfig sign_wrong = cfg;
  sign_wrong.quat_world_to_sensor = true;
  CHECK(GravityMismatchDeg(ToBody(s, sign_wrong)) > 5.0);
  // z-down world and a world -> sensor quaternion.
  ImuConfig ned = cfg;
  ned.world_z_down = true;
  ned.quat_world_to_sensor = true;
  ImuSample n = s;
  const Eigen::Matrix3d D = Eigen::Vector3d(1, -1, -1).asDiagonal();
  n.quat = Eigen::Quaterniond((D * R_body * B).transpose());
  CHECK((ToBody(n, ned).R - R_body).norm() < 1e-9);
  // The EBIMU-9DOFV6: a z-down world and z-down quaternion body axes (x -y -z), while the
  // gyro and accelerometer use the sensor's z-up axes. Read as z-up, roll agrees and pitch
  // and yaw flip sign: the gravity check shows it.
  ImuConfig ebimu = cfg;
  ebimu.world_z_down = true;
  ebimu.quat_axes = D;
  ImuSample e = s;
  e.quat = Eigen::Quaterniond(D * R_body * B * D);
  CHECK((ToBody(e, ebimu).R - R_body).norm() < 1e-9);
  CHECK(GravityMismatchDeg(ToBody(e, ebimu)) < 1e-6);
  // Sensor mounted straight, robot pitched 10 deg: read as z-up the pitch comes out -10.
  ImuConfig straight;
  ImuSample p;
  p.quat = Eigen::Quaterniond(D * R_body * D);
  p.acc = R_body.transpose() * Eigen::Vector3d(0, 0, 9.81);
  CHECK(GravityMismatchDeg(ToBody(p, straight)) > 15.0);
  straight.world_z_down = true;
  straight.quat_axes = D;
  CHECK(GravityMismatchDeg(ToBody(p, straight)) < 1e-6);
}

// The robot.conf in the source tree parses (its values change with calibration: not checked).
// The parsing and Rewrite run on a test file with known values.
RobotConfig TestConfig() {
  RobotConfig live = RobotConfig::From(Config::Load(ROBOT_CONF));
  CHECK(live.control_hz > 0.0);
  const std::string path = "test_robot_hw.conf";
  {
    std::ifstream in(ROBOT_CONF);
    std::stringstream text;
    text << in.rdbuf();
    // known motor lines, whatever the calibration says now
    std::stringstream out;
    std::istringstream lines(text.str());
    for (std::string line; std::getline(lines, line);) {
      if (line.rfind("motor.FR.hip", 0) == 0) line = "motor.FR.hip   = 0x10 rs-02 +1 5.81091   # kept comment";
      else if (line.rfind("motor.FR.calf", 0) == 0) line = "motor.FR.calf  = 0x12 rs-06 +1 4.61830";
      else if (line.rfind("motor.FL.hip", 0) == 0) line = "motor.FL.hip   = 0x20 rs-02 -1 nan";
      out << line << "\n";
    }
    std::ofstream f(path);
    f << out.str();
  }
  RobotConfig cfg = RobotConfig::From(Config::Load(path));
  CHECK(cfg.motor[0][0].id == 0x10);
  CHECK(cfg.motor[0][1].model == "rs-06");
  CHECK_NEAR(cfg.motor[0][2].offset, 4.61830, 1e-9);
  CHECK(std::isnan(cfg.motor[1][0].offset));
  CHECK(cfg.motor[1][0].dir == -1);
  CHECK(cfg.board[2] == 1 && cfg.bus[1] == 1);
  // Rewrite keeps the comments and changes one value.
  Config::Rewrite(path, "motor.FR.hip", "0x10 rs-02 +1 1.23450");
  Config c2 = Config::Load(path);
  CHECK(c2.Str("motor.FR.hip") == "0x10 rs-02 +1 1.23450");
  CHECK(c2.Str("motor.FR.calf") == "0x12 rs-06 +1 4.61830");
  std::ifstream back(path);
  std::stringstream text;
  text << back.rdbuf();
  CHECK(text.str().find("# kept comment") != std::string::npos);
  std::remove(path.c_str());
  return cfg;
}

void TestMotors(RobotConfig cfg) {
  robost_mpc::KneeLinkage knee(kKneeCsv);
  // Every joint calibrated, some directions flipped.
  for (int j = 0; j < kMotors; ++j) {
    cfg.motor[j / 3][j % 3].offset = 0.5 + 0.7 * j;
    cfg.motor[j / 3][j % 3].dir = j % 2 ? -1 : 1;
  }
  Motors m(cfg, knee);
  std::mt19937 rng(3);
  for (int j = 0; j < kMotors; ++j) {
    const auto r = JointRange(j / 3, j % 3);
    for (int k = 0; k < 20; ++k) {
      const double q = r.first + (r.second - r.first) * (k + 0.5) / 20.0;
      const double rel = m.JointToRel(j, q);
      const double raw = m.offset(j) + m.dir(j) * rel;
      // The raw angle a turn off reads the same.
      CHECK_NEAR(m.RawToRel(j, raw), rel, 1e-9);
      CHECK_NEAR(m.RawToRel(j, raw + 2 * M_PI), rel, 1e-9);
      CHECK_NEAR(m.RawToRel(j, raw - 2 * M_PI), rel, 1e-9);
      CHECK_NEAR(m.RelToJoint(j, rel), q, 1e-6);
      // Calibration: the offset that makes `raw` read q is the one in use.
      CHECK_NEAR(m.OffsetFor(j, raw, q), m.offset(j), 1e-9);
    }
  }
  // JointState from status values, MIT frames back in the motor's own turn.
  Vec12 q_set;
  for (int j = 0; j < kMotors; ++j) {
    const auto r = JointRange(j / 3, j % 3);
    q_set(j) = 0.3 * r.first + 0.7 * r.second;
    m.state(j).pos = m.offset(j) + m.dir(j) * m.JointToRel(j, q_set(j)) + (j == 4 ? 2 * M_PI : 0.0);
    m.state(j).vel = m.dir(j) * 2.0;
    m.state(j).torque = m.dir(j) * 3.0;
  }
  Vec12 q, qd, tau;
  m.JointState(&q, &qd, &tau);
  for (int j = 0; j < kMotors; ++j) {
    CHECK_NEAR(q(j), q_set(j), 1e-6);
    const double ratio = j % 3 == 2 ? knee.Ratio(q(j)) : 1.0;
    CHECK_NEAR(qd(j), 2.0 / ratio, 1e-9);
    CHECK_NEAR(tau(j), 3.0 * ratio, 1e-9);
  }
  MotorCommand f;
  for (int j = 0; j < kMotors; ++j) {
    f.pos(j) = m.JointToRel(j, q_set(j)) + 0.1;  // 0.1 rad further, motor side
    f.vel(j) = 1.5;
    f.kp(j) = 20.0;
    f.kd(j) = 0.8;
    f.tau(j) = -2.0;
  }
  for (int j = 0; j < kMotors; ++j) {
    const can_frame c = m.Mit(j, f);
    const robstride::Range& r = m.range(j);
    auto u16 = [&](int k) { return double(c.data[k] << 8 | c.data[k + 1]); };
    const uint16_t extra = uint16_t((c.can_id & CAN_EFF_MASK) >> 8);
    CHECK(((c.can_id & CAN_EFF_MASK) >> 24) == robstride::type::kOperationControl);
    CHECK((c.can_id & 0xFF) == m.id(j));
    const double pos = (u16(0) / 0x7FFF - 1.0) * r.pos, vel = (u16(2) / 0x7FFF - 1.0) * r.vel;
    const double kp = u16(4) / 0xFFFF * r.kp, kd = u16(6) / 0xFFFF * r.kd;
    const double torque = (extra / double(0x7FFF) - 1.0) * r.torque;
    // Target: 0.1 rad on from where the motor is, in its direction and turn.
    CHECK_NEAR(pos, m.state(j).pos + m.dir(j) * 0.1, 2.0 * r.pos / 0x7FFF);
    CHECK_NEAR(vel, m.dir(j) * 1.5, 2.0 * r.vel / 0x7FFF);
    CHECK_NEAR(kp, 20.0, r.kp / 0xFFFF);
    CHECK_NEAR(kd, 0.8, r.kd / 0xFFFF);
    CHECK_NEAR(torque, m.dir(j) * -2.0, 2.0 * r.torque / 0x7FFF);
  }
  // Status replies decode into the right joint (board, bus, id), with the mode bits.
  spine_reply_t rep{};
  const int j = 4;  // FL.thigh: board 0, CAN2
  can_frame st{};
  st.can_id = robstride::MakeId(robstride::type::kOperationStatus,
                                uint16_t(2 << 14 | m.id(j)), robstride::kHostId) |
              CAN_EFF_FLAG;
  st.can_dlc = 8;
  st.data[0] = 0x80;  // pos u16 0x8000 -> just above 0
  st.data[1] = 0x00;
  st.data[6] = 0x01;
  st.data[7] = 0x2C;  // 30.0 C
  rep.count[m.bus(j)] = 1;
  rep.frames[m.bus(j)][0] = ToSpine(st);
  m.Age();
  CHECK(m.Decode(m.board(j), rep) == 1);
  CHECK(m.state(j).age == 0 && m.state(j).mode == 2);
  CHECK_NEAR(m.state(j).temp, 30.0, 1e-9);
  CHECK(m.Decode(1 - m.board(j), rep) == 0);  // same id on the other board: nobody
}

void TestSpineFrames() {
  can_frame c{};
  c.can_id = 0x1ABCDEF | CAN_EFF_FLAG;
  c.can_dlc = 5;
  for (int i = 0; i < 8; ++i) c.data[i] = uint8_t(i * 17);
  const can_frame back = FromSpine(ToSpine(c));
  CHECK(back.can_id == c.can_id && back.can_dlc == 5);
  for (int i = 0; i < 8; ++i) CHECK(back.data[i] == c.data[i]);
  can_frame s{};
  s.can_id = 0x123;
  CHECK(FromSpine(ToSpine(s)).can_id == 0x123);
  FrameSet set;
  for (int i = 0; i < SPINE_SLOTS; ++i) CHECK(set.Add(1, c));
  CHECK(!set.Add(1, c));
  CHECK(set.n[0] == 0 && set.n[1] == SPINE_SLOTS);
}

}  // namespace

int main() {
  TestEbimu();
  TestEbimuAscii();
  TestImuMapping();
  const RobotConfig cfg = TestConfig();
  TestMotors(cfg);
  TestSpineFrames();
  if (g_failures) {
    std::printf("test_robot_hw: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_robot_hw: all checks passed\n");
  return 0;
}
