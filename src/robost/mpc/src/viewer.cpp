// Interactive viewer: MuJoCo scene with a Dear ImGui control panel.
//
//   Gamepad  Xbox layout (teleop.hpp): left stick vx / vy, right stick yaw rate, A stand up,
//            B sit down (again: lie down), Y trot <-> walk, LB + RB e-stop. Without a pad: the panel pads,
//            keyboard W/S A/D Q/E, Enter (A), Backspace (B), G (Y), X (e-stop).
//   Drive    virtual joystick (mouse drag) or keyboard W/S A/D Q/E -> twist (vx, vy, yaw rate)
//   Settings gait, WBIC and its gains, motor PD, estimators, control rate / delay, mu, live
//   Test     pushes on the base, pause, speed, reset
//   Status   command / actual / estimated velocity, attitude, feet, torque saturation, knee
#include "viewer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#define GL_GLEXT_PROTOTYPES
#include <GLFW/glfw3.h>
#include <GL/glext.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl2.h"

namespace robost_mpc {
namespace {

// --- Camera (mouse / keys), as before, but only when the panel does not want the input. ---
struct ViewState {
  const mjModel* m = nullptr;
  mjvCamera* cam = nullptr;
  const mjData* d = nullptr;
  int base_body = 0;
  bool left = false, middle = false, right = false;
  double last_x = 0.0, last_y = 0.0;
  bool paused = false;
  bool help = true;
  bool reset = false;
};

void FreeCamera(ViewState* v) {
  if (v->cam->type == mjCAMERA_FREE) return;
  for (int i = 0; i < 3; ++i) v->cam->lookat[i] = v->d->xpos[3 * v->base_body + i];
  v->cam->type = mjCAMERA_FREE;
}

void SetView(ViewState* v, double azimuth, double elevation, double distance) {
  v->cam->azimuth = azimuth;
  v->cam->elevation = elevation;
  v->cam->distance = distance;
}

void OnKey(GLFWwindow* w, int key, int, int action, int) {
  if (action != GLFW_PRESS || ImGui::GetIO().WantCaptureKeyboard) return;
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  switch (key) {
    case GLFW_KEY_SPACE: v->paused = !v->paused; break;
    case GLFW_KEY_H: v->help = !v->help; break;
    case GLFW_KEY_R: v->reset = true; break;
    case GLFW_KEY_T:  // follow the robot <-> free camera
      if (v->cam->type == mjCAMERA_FREE) {
        v->cam->type = mjCAMERA_TRACKING;
        v->cam->trackbodyid = v->base_body;
      } else {
        FreeCamera(v);
      }
      break;
    case GLFW_KEY_1: SetView(v, 135, -20, 2.0); break;   // oblique (default)
    case GLFW_KEY_2: SetView(v, 90, -5, 2.5); break;     // side
    case GLFW_KEY_3: SetView(v, 0, -5, 2.5); break;      // seen from behind
    case GLFW_KEY_4: SetView(v, 180, -5, 2.5); break;    // seen from the front
    case GLFW_KEY_5: SetView(v, 90, -89, 3.5); break;    // top
    case GLFW_KEY_EQUAL: v->cam->distance *= 0.85; break;
    case GLFW_KEY_MINUS: v->cam->distance *= 1.15; break;
    default: break;
  }
}

void OnMouseButton(GLFWwindow* w, int button, int action, int) {
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  const bool down = action == GLFW_PRESS && !ImGui::GetIO().WantCaptureMouse;
  if (button == GLFW_MOUSE_BUTTON_LEFT) v->left = down;
  if (button == GLFW_MOUSE_BUTTON_MIDDLE) v->middle = down;
  if (button == GLFW_MOUSE_BUTTON_RIGHT) v->right = down;
  glfwGetCursorPos(w, &v->last_x, &v->last_y);
}

void OnMouseMove(GLFWwindow* w, double x, double y) {
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  if (!v->left && !v->middle && !v->right) return;
  const double dx = x - v->last_x, dy = y - v->last_y;
  v->last_x = x;
  v->last_y = y;
  int width, height;
  glfwGetWindowSize(w, &width, &height);
  const bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                     glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
  mjtMouse action;
  if (v->right) {  // pan
    FreeCamera(v);
    action = shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V;
  } else if (v->left) {  // orbit
    action = shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V;
  } else {  // zoom
    action = mjMOUSE_ZOOM;
  }
  mjv_moveCamera(v->m, action, dx / height, dy / height, v->cam);
}

void OnScroll(GLFWwindow* w, double, double yoffset) {
  if (ImGui::GetIO().WantCaptureMouse) return;
  auto* v = static_cast<ViewState*>(glfwGetWindowUserPointer(w));
  mjv_moveCamera(v->m, mjMOUSE_ZOOM, 0.0, -0.05 * yoffset, v->cam);
}

// MuJoCo's renderer leaves buffers / a program bound; ImGui's OpenGL2 backend draws from
// client-side arrays and would read them as offsets into the bound buffer.
void ResetGlState() {
  glUseProgram(0);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
  glActiveTexture(GL_TEXTURE0);
  glClientActiveTexture(GL_TEXTURE0);
}

// --- Widgets ---

// Round joystick pad dragged with the mouse. `value` in [-1, 1]^2 (x right, y up); it springs
// back to 0 on release. Returns true while held.
bool Joystick(const char* id, float radius, ImVec2* value, bool x_only = false) {
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton(id, ImVec2(2 * radius, 2 * radius));
  const bool active = ImGui::IsItemActive();
  const ImVec2 c(p.x + radius, p.y + radius);
  ImVec2 v(0, 0);
  if (active) {
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    float dx = (mouse.x - c.x) / radius, dy = (c.y - mouse.y) / radius;
    if (x_only) dy = 0.0f;
    const float n = std::sqrt(dx * dx + dy * dy);
    if (n > 1.0f) { dx /= n; dy /= n; }
    v = ImVec2(dx, dy);
  }
  *value = v;
  ImDrawList* dl = ImGui::GetWindowDrawList();
  dl->AddCircleFilled(c, radius, IM_COL32(45, 50, 60, 255), 48);
  dl->AddCircle(c, radius, IM_COL32(120, 130, 150, 255), 48, 2.0f);
  dl->AddLine(ImVec2(c.x - radius, c.y), ImVec2(c.x + radius, c.y), IM_COL32(90, 95, 110, 255));
  if (!x_only)
    dl->AddLine(ImVec2(c.x, c.y - radius), ImVec2(c.x, c.y + radius), IM_COL32(90, 95, 110, 255));
  const ImVec2 knob(c.x + v.x * radius, c.y - v.y * radius);
  dl->AddCircleFilled(knob, radius * 0.28f,
                      active ? IM_COL32(90, 170, 255, 255) : IM_COL32(150, 160, 180, 255), 32);
  return active;
}

// Several series in one box, each with its own color; `lo` / `hi` fix the range.
void PlotSeries(const char* label, const std::vector<const std::vector<float>*>& series,
                const std::vector<ImU32>& colors, float lo, float hi, float height) {
  ImGui::TextUnformatted(label);
  const ImVec2 p = ImGui::GetCursorScreenPos();
  const float width = ImGui::GetContentRegionAvail().x;
  ImGui::Dummy(ImVec2(width, height));
  ImDrawList* dl = ImGui::GetWindowDrawList();
  dl->AddRectFilled(p, ImVec2(p.x + width, p.y + height), IM_COL32(25, 28, 34, 255));
  if (lo < 0.0f && hi > 0.0f) {  // zero line
    const float y0 = p.y + height * (hi / (hi - lo));
    dl->AddLine(ImVec2(p.x, y0), ImVec2(p.x + width, y0), IM_COL32(70, 75, 85, 255));
  }
  for (size_t s = 0; s < series.size(); ++s) {
    const std::vector<float>& v = *series[s];
    if (v.size() < 2) continue;
    std::vector<ImVec2> pts(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
      const float t = std::clamp((v[i] - lo) / (hi - lo), 0.0f, 1.0f);
      pts[i] = ImVec2(p.x + width * i / (v.size() - 1), p.y + height * (1.0f - t));
    }
    dl->AddPolyline(pts.data(), int(pts.size()), colors[s], 0, 1.5f);
  }
}

void Push(std::vector<float>* v, float x, size_t n) {
  v->push_back(x);
  if (v->size() > n) v->erase(v->begin());
}

constexpr const char* kGaits[] = {"stand", "trot", "walk", "flying_trot", "bound",
                                  "pace", "pronk", "gallop"};
constexpr int kNumGaits = sizeof(kGaits) / sizeof(kGaits[0]);
constexpr const char* kRates[] = {"1000 Hz", "500 Hz", "250 Hz"};
constexpr double kRateHz[] = {1000.0, 500.0, 250.0};

const ImU32 kWhite = IM_COL32(230, 230, 230, 255), kBlue = IM_COL32(90, 170, 255, 255),
            kOrange = IM_COL32(255, 170, 60, 255), kGreen = IM_COL32(90, 220, 120, 255),
            kRed = IM_COL32(255, 80, 80, 255), kGrey = IM_COL32(80, 85, 95, 255);

// Xbox Series controllers with firmware 5.09 (GUID version field 0905), missing from GLFW
// 3.3's built-in database. Same layouts as the 5.05 entries: USB (xpad) and Bluetooth.
constexpr const char* kExtraMappings =
    "030000005e040000120b000009050000,Xbox Series Controller,a:b0,b:b1,back:b6,dpdown:h0.4,"
    "dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b8,leftshoulder:b4,leftstick:b9,lefttrigger:a2,"
    "leftx:a0,lefty:a1,rightshoulder:b5,rightstick:b10,righttrigger:a5,rightx:a3,righty:a4,"
    "start:b7,x:b2,y:b3,platform:Linux,\n"
    "050000005e040000130b000009050000,Xbox Series Controller,a:b0,b:b1,back:b10,dpdown:h0.4,"
    "dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b12,leftshoulder:b6,leftstick:b13,lefttrigger:a5,"
    "leftx:a0,lefty:a1,rightshoulder:b7,rightstick:b14,righttrigger:a4,rightx:a2,righty:a3,"
    "start:b11,x:b3,y:b4,platform:Linux,\n";

// Adds kExtraMappings and the lines in $SDL_GAMECONTROLLERCONFIG to GLFW's database.
void AddGamepadMappings() {
  glfwUpdateGamepadMappings(kExtraMappings);
  if (const char* env = std::getenv("SDL_GAMECONTROLLERCONFIG"); env && *env) {
    if (!glfwUpdateGamepadMappings(env))
      std::fprintf(stderr, "SDL_GAMECONTROLLERCONFIG: GLFW rejected a mapping line\n");
  }
}

// The first connected gamepad (GLFW's SDL-style mappings), in the GamepadState convention
// (sticks y-up). `note` explains a joystick that GLFW does not know as a gamepad.
GamepadState ReadGamepad(std::string* name, std::string* note) {
  GamepadState p;
  note->clear();
  for (int jid = GLFW_JOYSTICK_1; jid <= GLFW_JOYSTICK_LAST; ++jid) {
    if (!glfwJoystickPresent(jid)) continue;
    GLFWgamepadstate st;
    if (!glfwJoystickIsGamepad(jid) || !glfwGetGamepadState(jid, &st)) {
      const char* guid = glfwGetJoystickGUID(jid);
      *note = std::string("joystick '") + glfwGetJoystickName(jid) + "' has no gamepad mapping (GUID " +
              (guid ? guid : "?") + "): add its SDL_GameControllerDB line via SDL_GAMECONTROLLERCONFIG";
      continue;
    }
    *name = glfwGetGamepadName(jid);
    p.connected = true;
    p.lx = st.axes[GLFW_GAMEPAD_AXIS_LEFT_X];
    p.ly = -st.axes[GLFW_GAMEPAD_AXIS_LEFT_Y];
    p.rx = st.axes[GLFW_GAMEPAD_AXIS_RIGHT_X];
    p.ry = -st.axes[GLFW_GAMEPAD_AXIS_RIGHT_Y];
    p.lt = 0.5 * (st.axes[GLFW_GAMEPAD_AXIS_LEFT_TRIGGER] + 1.0);
    p.rt = 0.5 * (st.axes[GLFW_GAMEPAD_AXIS_RIGHT_TRIGGER] + 1.0);
    auto b = [&](int k) { return st.buttons[k] == GLFW_PRESS; };
    p.a = b(GLFW_GAMEPAD_BUTTON_A);
    p.b = b(GLFW_GAMEPAD_BUTTON_B);
    p.x = b(GLFW_GAMEPAD_BUTTON_X);
    p.y = b(GLFW_GAMEPAD_BUTTON_Y);
    p.lb = b(GLFW_GAMEPAD_BUTTON_LEFT_BUMPER);
    p.rb = b(GLFW_GAMEPAD_BUTTON_RIGHT_BUMPER);
    p.view = b(GLFW_GAMEPAD_BUTTON_BACK);
    p.menu = b(GLFW_GAMEPAD_BUTTON_START);
    p.dpad_up = b(GLFW_GAMEPAD_BUTTON_DPAD_UP);
    p.dpad_down = b(GLFW_GAMEPAD_BUTTON_DPAD_DOWN);
    p.dpad_left = b(GLFW_GAMEPAD_BUTTON_DPAD_LEFT);
    p.dpad_right = b(GLFW_GAMEPAD_BUTTON_DPAD_RIGHT);
    return p;
  }
  return p;
}

// Body-frame (yaw only) velocity of a world vector.
Vec3 YawFrame(const RobotState& s, const Vec3& v) { return RotZ(s.rpy.z()).transpose() * v; }

}  // namespace

int RunViewer(mjModel* m, const Options& start) {
  if (!glfwInit()) throw std::runtime_error("glfwInit failed (no DISPLAY?)");
  AddGamepadMappings();
  GLFWwindow* window = glfwCreateWindow(1500, 950, "RS06 MPC / WBIC", nullptr, nullptr);
  if (!window) throw std::runtime_error("glfwCreateWindow failed");
  glfwMakeContextCurrent(window);
  glfwSwapInterval(1);

  auto sim = std::make_unique<Simulation>(m, start);

  mjvCamera cam;
  mjvOption vopt;
  mjvScene scn;
  mjrContext con;
  mjv_defaultCamera(&cam);
  mjv_defaultOption(&vopt);
  mjv_defaultScene(&scn);
  mjr_defaultContext(&con);
  mjv_makeScene(m, &scn, 10000);
  mjr_makeContext(m, &con, mjFONTSCALE_150);
  cam.type = mjCAMERA_TRACKING;
  cam.trackbodyid = sim->base_body();
  cam.distance = 2.0;
  cam.azimuth = 135;
  cam.elevation = -20;

  ViewState view;
  view.m = m;
  view.d = sim->d();
  view.cam = &cam;
  view.base_body = sim->base_body();
  glfwSetWindowUserPointer(window, &view);
  // Installed before ImGui so that its backend chains to them.
  glfwSetKeyCallback(window, OnKey);
  glfwSetMouseButtonCallback(window, OnMouseButton);
  glfwSetCursorPosCallback(window, OnMouseMove);
  glfwSetScrollCallback(window, OnScroll);

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::GetIO().IniFilename = nullptr;  // no imgui.ini next to the binary
  ImGui::StyleColorsDark();
  ImGui::GetStyle().WindowRounding = 4.0f;
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL2_Init();

  // Drive settings.
  float vx_max = 0.8f, vy_max = 0.4f, wz_max = 1.0f;  // [m/s], [m/s], [rad/s]
  bool keyboard = true;
  // Cruise: the command while no pad / key is held (starts from --vx / --vy / --yaw-rate).
  float cruise[3] = {float(start.cmd.vx), float(start.cmd.vy), float(start.cmd.yaw_rate)};
  // Test settings.
  float push_force = 150.0f, push_time = 0.1f;  // [N], [s]
  float speed = static_cast<float>(start.speed);
  // Plots (one sample per frame).
  constexpr size_t kPlotN = 300;
  std::vector<float> p_vx_cmd, p_vx, p_vx_est, p_vy_cmd, p_vy, p_wz_cmd, p_wz, p_roll, p_pitch;
  auto clear_plots = [&]() {
    for (auto* v : {&p_vx_cmd, &p_vx, &p_vx_est, &p_vy_cmd, &p_vy, &p_wz_cmd, &p_wz, &p_roll,
                    &p_pitch})
      v->clear();
  };

  // Gamepad / teleop.
  std::string pad_name, pad_note, pad_note_shown;
  bool click_a = false, click_b = false, click_y = false, click_estop = false;
  std::unique_ptr<PadRecorder> recorder;
  std::string record_path;

  bool fallen = false;
  double fallen_at = 0.0;
  // Achieved speed: sim seconds per wall second (smoothed); below the requested speed the
  // computer cannot keep up and the sim runs in slow motion.
  double rt_factor = 1.0, rt_sim = 0.0;
  auto rt_wall = std::chrono::steady_clock::now();
  auto wall_start = std::chrono::steady_clock::now();
  double sim_start = 0.0;
  while (!glfwWindowShouldClose(window) &&
         !(glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS && !ImGui::GetIO().WantCaptureKeyboard)) {
    glfwPollEvents();
    ImGui_ImplOpenGL2_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    int fb_w = 0, fb_h = 0, win_w = 0, win_h = 0;
    glfwGetFramebufferSize(window, &fb_w, &fb_h);
    glfwGetWindowSize(window, &win_w, &win_h);
    const float panel_w = 380.0f;
    Options opt = sim->options();

    // ---------------- Control panel ----------------
    ImGui::SetNextWindowPos(ImVec2(win_w - panel_w - 8.0f, 8.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(panel_w, win_h - 16.0f), ImGuiCond_Always);
    ImGui::Begin("Control", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                         ImGuiWindowFlags_NoCollapse);

    // Gamepad (teleop).
    GamepadState pad = ReadGamepad(&pad_name, &pad_note);
    if (!pad_note.empty() && pad_note != pad_note_shown) {
      std::printf("%s\n", pad_note.c_str());
      pad_note_shown = pad_note;
    }
    const Teleop* tel = sim->teleop();
    click_a = click_b = click_y = click_estop = false;
    if (tel && ImGui::CollapsingHeader("Gamepad", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (pad.connected)
        ImGui::TextColored(ImVec4(0.4f, 1, 0.5f, 1), "pad: %s", pad_name.c_str());
      else
        ImGui::TextColored(ImVec4(1, 0.7f, 0.3f, 1), "no gamepad: panel pads / keyboard below");
      if (!pad_note.empty()) ImGui::TextWrapped("%s", pad_note.c_str());
      const bool estop = tel->mode() == Teleop::Mode::kEStop;
      ImGui::TextColored(estop ? ImVec4(1, 0.3f, 0.3f, 1) : ImVec4(1, 1, 1, 1), "mode: %s",
                         Teleop::ModeName(tel->mode()));
      const CommandLimits lim = tel->limits();
      ImGui::Text("gait: %s   hip motor: %s", tel->gait().c_str(), tel->hip_motor().c_str());
      ImGui::Text("limits: vx %+.1f..%+.1f  vy %.1f  yaw %.1f", -lim.vx_back, lim.vx_fwd, lim.vy,
                  lim.wz);
      ImGui::TextDisabled("A stand up  B sit (sitting: lie down)  Y gait  LB+RB e-stop");
      click_a = ImGui::Button("stand up (A)");
      ImGui::SameLine();
      click_b = ImGui::Button(tel->mode() == Teleop::Mode::kSit ? "lie down (B)" : "sit down (B)");
      ImGui::SameLine();
      click_y = ImGui::Button("gait (Y)");
      ImGui::SameLine();
      click_estop = ImGui::Button("E-STOP");
      if (!recorder) {
        if (ImGui::Button("record pad")) {
          char buf[64];
          const std::time_t now = std::time(nullptr);
          std::strftime(buf, sizeof buf, "runs/mpc/pad_%Y%m%d_%H%M%S.csv", std::localtime(&now));
          record_path = buf;
          recorder = std::make_unique<PadRecorder>(record_path);
        }
      } else {
        if (ImGui::Button("stop recording")) {
          std::printf("recorded %ld rows to %s (replay: --headless --pad-script %s)\n",
                      recorder->rows(), record_path.c_str(), record_path.c_str());
          recorder.reset();
        }
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "REC %s", record_path.c_str());
      }
    }

    // Drive.
    ImVec2 pad_move(0, 0), pad_turn(0, 0);
    if (ImGui::CollapsingHeader(tel ? "Drive without a pad" : "Drive (twist)",
                                ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::TextDisabled("left: vx / vy    right: yaw rate");
      const float r = 62.0f;
      Joystick("##move", r, &pad_move);
      ImGui::SameLine(0.0f, 40.0f);
      ImGui::BeginGroup();
      ImGui::Dummy(ImVec2(0, r * 0.5f));
      Joystick("##turn", r * 0.8f, &pad_turn, true);
      ImGui::EndGroup();
      ImGui::Checkbox("keyboard  W/S A/D Q/E", &keyboard);
      if (!tel) {
        ImGui::SliderFloat("vx max [m/s]", &vx_max, 0.1f, 2.0f, "%.2f");
        ImGui::SliderFloat("vy max [m/s]", &vy_max, 0.05f, 1.0f, "%.2f");
        ImGui::SliderFloat("yaw rate max [rad/s]", &wz_max, 0.1f, 3.0f, "%.2f");
        ImGui::SliderFloat3("cruise vx vy yaw", cruise, -1.0f, 1.0f, "%.2f");
        ImGui::SameLine();
        if (ImGui::Button("0")) cruise[0] = cruise[1] = cruise[2] = 0.0f;
        ImGui::TextDisabled("cruise is the command while nothing is held");
      } else {
        ImGui::TextDisabled("keys: Enter stand up, Backspace sit / lie down, G gait, X e-stop");
      }
    }
    // Twist: a held pad wins, then held keys, otherwise the cruise command; each of the
    // two inputs (vx / vy and yaw rate) separately.
    float jx = pad_move.y, jy = -pad_move.x, jw = -pad_turn.x;
    bool move_held = pad_move.x != 0.0f || pad_move.y != 0.0f, turn_held = pad_turn.x != 0.0f;
    if (keyboard && !ImGui::GetIO().WantCaptureKeyboard) {
      auto key = [&](int k) { return glfwGetKey(window, k) == GLFW_PRESS ? 1.0f : 0.0f; };
      const float kx = key(GLFW_KEY_W) - key(GLFW_KEY_S), ky = key(GLFW_KEY_A) - key(GLFW_KEY_D);
      const float kw = key(GLFW_KEY_Q) - key(GLFW_KEY_E);
      if (!move_held && (kx != 0.0f || ky != 0.0f)) { jx = kx; jy = ky; move_held = true; }
      if (!turn_held && kw != 0.0f) { jw = kw; turn_held = true; }
    }
    Command cmd{move_held ? jx * vx_max : cruise[0], move_held ? jy * vy_max : cruise[1],
                turn_held ? jw * wz_max : cruise[2]};
    if (tel) {
      // Without a pad, the panel pads / keys / buttons act as one (same teleop path).
      if (!pad.connected) {
        pad.connected = true;
        pad.ly = jx;
        pad.lx = -jy;
        pad.rx = -jw;
        if (!move_held) pad.lx = pad.ly = 0.0;
        if (!turn_held) pad.rx = 0.0;
      }
      const bool keys = keyboard && !ImGui::GetIO().WantCaptureKeyboard;
      auto key = [&](int k) { return keys && glfwGetKey(window, k) == GLFW_PRESS; };
      pad.a |= click_a || key(GLFW_KEY_ENTER);
      pad.b |= click_b || key(GLFW_KEY_BACKSPACE);
      pad.y |= click_y || key(GLFW_KEY_G);
      if (click_estop || key(GLFW_KEY_X)) pad.lb = pad.rb = true;
      sim->SetPad(pad);
      if (recorder) recorder->Add(sim->d()->time, pad);
      cmd = sim->teleop_output().cmd;
    } else {
      sim->SetCommand(cmd);
    }

    // Gait and controller.
    if (ImGui::CollapsingHeader("Gait / controller", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (tel) {
        ImGui::Text("gait: %s (Y switches)", tel->gait().c_str());
      } else {
        int gait = 0;
        for (int i = 0; i < kNumGaits; ++i)
          if (opt.gait == kGaits[i]) gait = i;
        if (ImGui::Combo("gait", &gait, kGaits, kNumGaits)) sim->SetGait(kGaits[gait]);
      }

      bool wbic = opt.wbic;
      if (ImGui::Checkbox("WBIC (off: Convex MPC J^T f + bias)", &wbic)) sim->SetWbic(wbic);
      if (wbic) {
        float tkp = float(opt.wbic_task_kp), tkd = float(opt.wbic_task_kd);
        float jkp = float(opt.wbic_joint_kp), jkd = float(opt.wbic_joint_kd);
        bool changed = false;
        changed |= ImGui::SliderFloat("task kp [1/s^2]", &tkp, 25.0f, 1000.0f, "%.0f");
        changed |= ImGui::SliderFloat("task kd [1/s]", &tkd, 2.0f, 100.0f, "%.1f");
        changed |= ImGui::SliderFloat("joint kp [N m/rad]", &jkp, 0.1f, 20.0f, "%.1f");
        changed |= ImGui::SliderFloat("joint kd [N m s/rad]", &jkd, 0.01f, 2.0f, "%.2f");
        if (ImGui::Button("paper (100/10, 3/0.3)")) { tkp = 100; tkd = 10; jkp = 3; jkd = 0.3f; changed = true; }
        ImGui::SameLine();
        if (ImGui::Button("best so far (400/40, 3/0.3)")) { tkp = 400; tkd = 40; jkp = 3; jkd = 0.3f; changed = true; }
        if (changed) sim->SetWbicGains(tkp, tkd, jkp, jkd);
      }
      float mu = float(opt.mu);
      if (ImGui::SliderFloat("mu (MPC / WBIC)", &mu, 0.2f, 1.2f, "%.2f")) sim->SetMu(mu);
    }

    // Sensing and timing.
    if (ImGui::CollapsingHeader("Sensing / timing", ImGuiTreeNodeFlags_DefaultOpen)) {
      bool ce = !opt.true_contact, se = !opt.true_state;
      if (ImGui::Checkbox("contact estimator (off: simulator contact)", &ce))
        sim->SetUseContactEstimator(ce);
      if (ImGui::Checkbox("state estimator (off: simulator body state)", &se))
        sim->SetUseStateEstimator(se);
      int rate = 0;
      for (int i = 0; i < 3; ++i)
        if (std::abs(opt.control_hz - kRateHz[i]) < 1.0) rate = i;
      int delay = int(std::lround(opt.delay_ms));
      int mpc_delay = int(std::lround(opt.mpc_delay_ms));
      bool timing = ImGui::Combo("control rate", &rate, kRates, 3);
      timing |= ImGui::SliderInt("delay [ms]", &delay, 0, 20);
      timing |= ImGui::SliderInt("MPC delay [ms]", &mpc_delay, 0, 30);
      if (timing) sim->SetTiming(kRateHz[rate], delay, mpc_delay);
    }

    // Test.
    if (ImGui::CollapsingHeader("Test", ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::SliderFloat("push force [N]", &push_force, 20.0f, 400.0f, "%.0f");
      ImGui::SliderFloat("push time [s]", &push_time, 0.02f, 0.5f, "%.2f");
      ImGui::TextDisabled("impulse %.1f N s (dv ~ %.2f m/s)", push_force * push_time,
                          push_force * push_time / 18.1f);
      // Directions in the robot's heading frame.
      const Mat3 Rz = RotZ(sim->truth().rpy.z());
      auto push = [&](double x, double y) { sim->Push(Rz * Vec3(x, y, 0.0) * push_force, push_time); };
      ImGui::Dummy(ImVec2(54, 0)); ImGui::SameLine();
      if (ImGui::Button("front", ImVec2(60, 0))) push(1, 0);
      if (ImGui::Button("left", ImVec2(60, 0))) push(0, 1);
      ImGui::SameLine();
      if (ImGui::Button("back", ImVec2(60, 0))) push(-1, 0);
      ImGui::SameLine();
      if (ImGui::Button("right", ImVec2(60, 0))) push(0, -1);
      ImGui::Separator();
      ImGui::Checkbox("pause (Space)", &view.paused);
      ImGui::SameLine();
      if (ImGui::Button("reset (R)")) view.reset = true;
      ImGui::SliderFloat("sim speed", &speed, 0.05f, 2.0f, "%.2fx");
    }

    ImGui::End();

    // ---------------- Status (top left) ----------------
    ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430.0f, 600.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.85f);
    ImGui::Begin("Status");
    {
      const RobotState& tr = sim->truth();
      const RobotState& se = sim->sensed();
      const double t = sim->d()->time;
      if (fallen)
        ImGui::TextColored(ImVec4(1, 0.3f, 0.3f, 1), "FALLEN at %.2f s  -> reset (R)", fallen_at);
      else
        ImGui::Text("t %.2f s   %s%s", t,
                    tel ? Teleop::ModeName(tel->mode()) : sim->walking() ? "walking" : "standing up",
                    view.paused ? "   PAUSED" : "");
      const bool slow = !view.paused && !fallen && rt_factor < 0.9 * speed;
      ImGui::TextColored(slow ? ImVec4(1, 0.6f, 0.2f, 1) : ImVec4(0.6f, 0.6f, 0.6f, 1),
                         "sim speed achieved %.2fx%s", rt_factor,
                         slow ? "  (computer too slow: slow motion)" : "");

      const Command& ramp = sim->controller().command();
      const Vec3 v = YawFrame(tr, tr.vel_world), ve = YawFrame(tr, se.vel_world);
      if (ImGui::BeginTable("vel", 5, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        for (const char* h : {"", "input", "ramped", "actual", "estimated"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        auto row = [&](const char* n, double a, double b, double c, double d) {
          ImGui::TableNextRow();
          ImGui::TableNextColumn(); ImGui::TextUnformatted(n);
          ImGui::TableNextColumn(); ImGui::Text("%+.2f", a);
          ImGui::TableNextColumn(); ImGui::Text("%+.2f", b);
          ImGui::TableNextColumn(); ImGui::Text("%+.2f", c);
          ImGui::TableNextColumn(); ImGui::Text("%+.2f", d);
        };
        row("vx", cmd.vx, ramp.vx, v.x(), ve.x());
        row("vy", cmd.vy, ramp.vy, v.y(), ve.y());
        row("yaw rate", cmd.yaw_rate, ramp.yaw_rate, tr.omega_world.z(), se.omega_world.z());
        ImGui::EndTable();
      }
      ImGui::Text("roll %+5.1f  pitch %+5.1f deg   height %.3f m", tr.rpy.x() * 57.2958,
                  tr.rpy.y() * 57.2958, tr.com.z());

      // Feet: scheduled stance / ground contact (simulator) / estimated contact; saturation.
      static const char* kLeg[kNumLegs] = {"FR", "FL", "RR", "RL"};
      const auto& stance = sim->controller().stance();
      const auto& fz_est = sim->estimated_contact_force();
      const Vec12& tau = sim->tau_applied();
      const Vec12& lim = sim->torque_limit();
      ImGui::TextDisabled("feet: plan / ground / estimate / torque at limit");
      ImDrawList* dl = ImGui::GetWindowDrawList();
      for (int leg = 0; leg < kNumLegs; ++leg) {
        if (leg) ImGui::SameLine(0.0f, 14.0f);
        ImGui::BeginGroup();
        ImGui::TextUnformatted(kLeg[leg]);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        bool sat = false;
        for (int j = 0; j < 3; ++j) sat |= std::abs(tau(3 * leg + j)) >= lim(3 * leg + j) - 1e-6;
        const bool lights[4] = {stance[leg], tr.foot_force_true[leg] >= 8.0, fz_est[leg] >= 8.0, sat};
        const ImU32 on[4] = {kBlue, kGreen, kOrange, kRed};
        for (int i = 0; i < 4; ++i)
          dl->AddCircleFilled(ImVec2(p.x + 7 + 16 * i, p.y + 7), 6.0f, lights[i] ? on[i] : kGrey);
        ImGui::Dummy(ImVec2(64, 14));
        ImGui::EndGroup();
      }
      double fold = 0.0;  // largest knee fold phi [deg]
      for (int leg = 0; leg < kNumLegs; ++leg) {
        const int dof = tr.dof[3 * leg + 2];
        const double q = sim->d()->qpos[m->jnt_qposadr[m->dof_jntid[dof]]];
        fold = std::max(fold, -q * 57.2958);
      }
      ImGui::TextColored(fold > 140.0 ? ImVec4(1, 0.3f, 0.3f, 1) : ImVec4(0.8f, 0.8f, 0.8f, 1),
                         "knee fold max %.1f deg (limit 140)", fold);
      if (sim->pushing()) { ImGui::SameLine(); ImGui::TextColored(ImVec4(1, 0.7f, 0.2f, 1), "  PUSH"); }

      if (!view.paused && !fallen) {
        Push(&p_vx_cmd, float(ramp.vx), kPlotN); Push(&p_vx, float(v.x()), kPlotN);
        Push(&p_vx_est, float(ve.x()), kPlotN);
        Push(&p_vy_cmd, float(ramp.vy), kPlotN); Push(&p_vy, float(v.y()), kPlotN);
        Push(&p_wz_cmd, float(ramp.yaw_rate), kPlotN); Push(&p_wz, float(tr.omega_world.z()), kPlotN);
        Push(&p_roll, float(tr.rpy.x() * 57.2958), kPlotN);
        Push(&p_pitch, float(tr.rpy.y() * 57.2958), kPlotN);
      }
      const float lim_v = std::max(0.5f, vx_max * 1.3f);
      PlotSeries("vx: ramped cmd (white) / actual (blue) / estimated (orange)",
                 {&p_vx_cmd, &p_vx, &p_vx_est}, {kWhite, kBlue, kOrange}, -lim_v, lim_v, 60);
      PlotSeries("vy: cmd / actual", {&p_vy_cmd, &p_vy}, {kWhite, kBlue}, -std::max(0.3f, vy_max * 1.3f),
                 std::max(0.3f, vy_max * 1.3f), 45);
      PlotSeries("yaw rate: cmd / actual", {&p_wz_cmd, &p_wz}, {kWhite, kBlue},
                 -std::max(0.5f, wz_max * 1.3f), std::max(0.5f, wz_max * 1.3f), 45);
      PlotSeries("roll (blue) / pitch (orange) [deg, +-15]", {&p_roll, &p_pitch}, {kBlue, kOrange},
                 -15.0f, 15.0f, 45);
    }
    ImGui::End();

    // ---------------- Reset / step ----------------
    if (view.reset) {
      view.reset = false;
      sim = std::make_unique<Simulation>(m, sim->options());
      view.d = sim->d();
      fallen = false;
      clear_plots();
      wall_start = std::chrono::steady_clock::now();
      sim_start = 0.0;
      rt_sim = 0.0;
      rt_wall = wall_start;
    }
    const double wall =
        sim_start + std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count() * speed;
    int steps = 0;
    while (!view.paused && !fallen && sim->d()->time < wall && steps < 40) {
      if (!sim->Step()) {
        fallen = true;
        fallen_at = sim->d()->time;
        std::printf("FALLEN at t=%.3f s\n", fallen_at);
      }
      ++steps;
    }
    {
      const auto now = std::chrono::steady_clock::now();
      const double dw = std::chrono::duration<double>(now - rt_wall).count();
      if (dw > 0.25) {
        if (!view.paused && !fallen)
          rt_factor = 0.5 * rt_factor + 0.5 * (sim->d()->time - rt_sim) / dw;
        rt_sim = sim->d()->time;
        rt_wall = now;
      }
    }
    // Keep the sim clock tied to the wall clock (after pauses, speed changes, slow frames).
    if (view.paused || fallen || std::abs(wall - sim->d()->time) > 0.05) {
      wall_start = std::chrono::steady_clock::now();
      sim_start = sim->d()->time;
    }
    if (start.duration > 0 && sim->d()->time > start.duration) break;

    // ---------------- Render ----------------
    mjrRect viewport = {0, 0, fb_w, fb_h};
    mjv_updateScene(m, sim->d(), &vopt, nullptr, &cam, mjCAT_ALL, &scn);
    mjr_render(viewport, &scn, &con);
    if (view.help)
      mjr_overlay(mjFONT_NORMAL, mjGRID_BOTTOMLEFT, viewport,
                  "drive: Xbox pad, or W/S A/D Q/E + Enter/Backspace/G/X\nmouse left: orbit  right: pan  wheel: zoom\n"
                  "T: follow <-> free camera   1-5: views\nSpace: pause  R: reset  H: hide help  Esc: quit",
                  "", &con);
    ImGui::Render();
    ResetGlState();
    ImGui_ImplOpenGL2_RenderDrawData(ImGui::GetDrawData());

    glfwSwapBuffers(window);
  }

  ImGui_ImplOpenGL2_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  sim.reset();
  mjr_freeContext(&con);
  mjv_freeScene(&scn);
  glfwDestroyWindow(window);
  glfwTerminate();
  return fallen ? 1 : 0;
}

}  // namespace robost_mpc
