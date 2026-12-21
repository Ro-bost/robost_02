// Interactive viewer: virtual joystick (twist vx, vy, yaw rate), gait and controller
// settings changed live, status panel, pushes and reset.
#pragma once

#include <mujoco/mujoco.h>

#include "simulation.hpp"

namespace robost_mpc {

// Runs until the window closes. `m` is reused for every reset; `opt` is the start setting.
int RunViewer(mjModel* m, const Options& opt);

}  // namespace robost_mpc
