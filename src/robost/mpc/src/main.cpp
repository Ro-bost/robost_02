// RS06 Convex MPC / WBIC in MuJoCo: headless runs, or the interactive viewer (viewer.cpp).
#include <array>
#include <cstdio>
#include <sstream>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

#include "simulation.hpp"
#ifdef ROBOST_MPC_WITH_VIEWER
#include "viewer.hpp"
#endif

using namespace robost_mpc;

namespace {

Options ParseArgs(int argc, char** argv) {
  Options o;
  bool teleop_set = false, lying_set = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") o.model = next();
    else if (a == "--gait") o.gait = next();
    else if (a == "--vx") o.cmd.vx = std::atof(next());
    else if (a == "--vy") o.cmd.vy = std::atof(next());
    else if (a == "--yaw-rate") o.cmd.yaw_rate = std::atof(next());
    else if (a == "--cmd-script") o.cmd_script = next();
    else if (a == "--metrics-csv") o.metrics_csv = next();
    else if (a == "--duration") o.duration = std::atof(next());
    else if (a == "--headless") o.headless = true;
    else if (a == "--speed") o.speed = std::atof(next());
    else if (a == "--torque-scale") o.torque_scale = std::atof(next());
    else if (a == "--motor-caps") o.motor_caps = true;
    else if (a == "--urdf-caps") o.motor_caps = false;
    else if (a == "--hip-motor") {
      o.hip_motor = next();
      if (o.hip_motor != "rs02" && o.hip_motor != "rs06")
        throw std::runtime_error("--hip-motor: rs02 or rs06");
    }
    else if (a == "--knee-csv") o.knee_csv = next();
    else if (a == "--no-contact-check") o.contact_check = false;
    else if (a == "--no-swing-ff") o.swing_ff = false;
    else if (a == "--f-max") o.f_max = std::atof(next());
    else if (a == "--mu") o.mu = std::atof(next());
    else if (a == "--force-stats") o.force_stats = true;
    else if (a == "--wbic") o.wbic = true;
    else if (a == "--wbic-task-kp") o.wbic_task_kp = std::atof(next());
    else if (a == "--wbic-task-kd") o.wbic_task_kd = std::atof(next());
    else if (a == "--wbic-joint-kp") o.wbic_joint_kp = std::atof(next());
    else if (a == "--wbic-joint-kd") o.wbic_joint_kd = std::atof(next());
    else if (a == "--seed") o.seed = std::atoi(next());
    else if (a == "--wbic-xy-err") o.wbic_xy_err = std::atof(next());
    else if (a == "--true-contact") o.true_contact = true;
    else if (a == "--true-state") o.true_state = true;
    else if (a == "--noise-scale") o.noise_scale = std::atof(next());
    else if (a == "--standup") o.standup = std::atof(next());
    else if (a == "--no-auto-stand") o.auto_stand = false;
    else if (a == "--teleop") o.teleop = true, teleop_set = true;
    else if (a == "--no-teleop") o.teleop = false, teleop_set = true;
    else if (a == "--start-lying") o.start_lying = true, lying_set = true;
    else if (a == "--start-standing") o.start_lying = false, lying_set = true;
    else if (a == "--pad-script") o.pad_script = next();
    else if (a == "--push") {  // t,fx,fy,duration (heading frame), repeatable
      std::array<double, 4> p{0, 0, 0, 0.1};
      std::stringstream ss(next());
      std::string cell;
      for (int k = 0; k < 4 && std::getline(ss, cell, ','); ++k) p[k] = std::stod(cell);
      o.pushes.push_back(p);
    }
    else if (a == "--crouch-deg") o.crouch_deg = std::atof(next());
    else if (a == "--control-hz") o.control_hz = std::atof(next());
    else if (a == "--delay-ms") o.delay_ms = std::atof(next());
    else if (a == "--mpc-delay-ms") o.mpc_delay_ms = std::atof(next());
    else if (a == "--mpc-async") o.mpc_async = true;
    else if (a == "--profile") o.profile = true;
    else throw std::runtime_error("unknown argument " + a);
  }
  const std::vector<std::string> valid_gaits = {
      "stand", "trot", "flying_trot", "bound", "pace", "pronk", "walk", "gallop"};
  bool valid = false;
  for (const auto& g : valid_gaits) {
    if (o.gait == g) { valid = true; break; }
  }
  if (!valid) throw std::runtime_error("--gait: stand|trot|flying_trot|bound|pace|pronk|walk|gallop");
  if (!(o.wbic_joint_kp > 0.0 && o.wbic_joint_kd > 0.0))
    throw std::runtime_error("--wbic-joint-kp / --wbic-joint-kd must be > 0 (frames carry FF + PD)");
  // The viewer drives by gamepad from a lying start unless told otherwise; headless runs
  // use teleop only with a pad script.
  if (!o.headless && !teleop_set) o.teleop = true;
  if (!o.headless && o.teleop && !lying_set) o.start_lying = true;
  if (!o.pad_script.empty()) {
    o.teleop = true;
    if (!lying_set) o.start_lying = true;
  }
  if (o.headless && o.duration <= 0 && o.cmd_script.empty() && o.pad_script.empty())
    o.duration = 10.0;
  if (o.crouch_deg > -kKneeSoftFoldQ * 180.0 / M_PI + 0.01 || o.crouch_deg < 70.0)
    throw std::runtime_error("--crouch-deg: 70 .. 140 (knee fold soft limit)");
  return o;
}

int RunHeadless(Simulation& sim, double duration) {
  const auto start = std::chrono::steady_clock::now();
  // --mpc-async: the MPC worker takes its real computing time, so the simulation keeps to real
  // time (as on the robot); run unpaced it would get the forces many simulated ms late.
  const bool paced = sim.options().mpc_async;
  if (paced) std::printf("--mpc-async: simulating at real time\n");
  while (sim.d()->time < duration) {
    if (paced) std::this_thread::sleep_until(start + std::chrono::duration<double>(sim.d()->time));
    if (!sim.Step()) {
      sim.Print();
      std::printf("FALLEN at t=%.3f s\n", sim.d()->time);
      sim.PrintLateContactSummary();
      sim.PrintContactSummary();
      sim.PrintEstimatorSummary();
      sim.PrintForceSummary();
      sim.PrintActuatorSummary();
      sim.PrintTrackingSummary();
      sim.PrintCommandSummary(true);
      sim.PrintProfile();
      return 1;
    }
    if (sim.tick() % 500 == 0) sim.Print();
  }
  const double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("Finished %.1f s of simulation in %.2f s wall (%.1fx real time)\n", duration, wall,
              duration / wall);
  sim.PrintLateContactSummary();
  sim.PrintContactSummary();
  sim.PrintEstimatorSummary();
  sim.PrintForceSummary();
  sim.PrintActuatorSummary();
  sim.PrintTrackingSummary();
  sim.PrintCommandSummary(false);
  sim.PrintProfile();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = ParseArgs(argc, argv);
    mjModel* m = LoadModel(opt.model);
    int rc = 0;
#ifdef ROBOST_MPC_WITH_VIEWER
    if (!opt.headless) {
      rc = RunViewer(m, opt);
      mj_deleteModel(m);
      return rc;
    }
#endif
    {
      Simulation sim(m, opt);
      std::printf("RS06 Convex MPC | gait=%s cmd=(%.2f, %.2f, %.2f) | physics 1000 Hz, MPC 30 Hz | "
                  "f_max %.0f N\n",
                  opt.gait.c_str(), opt.cmd.vx, opt.cmd.vy, opt.cmd.yaw_rate, sim.f_max());
      // A script runs to 4 s past its last command unless --duration says otherwise.
      const double duration =
          opt.duration > 0          ? opt.duration
          : !opt.pad_script.empty() ? sim.pad_script_end() + 4.0
                                    : sim.gait_start_time() + sim.script().last_start() + 4.0;
      rc = RunHeadless(sim, duration);
    }
    mj_deleteModel(m);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
