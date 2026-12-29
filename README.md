# robost_02: RS06 quadruped

Simulation, controllers and robot software for the **robost_hw quadruped** (RS06 r11, URDF v15). The repository has three parts:

- **RL on stairs** (Python, MuJoCo, mjlab): a PPO policy that climbs the measured 12 and 18 cm stair course in simulation. See [Simulation](#simulation) and [Training](#training).
- **MPC walking** (C++): Convex MPC on flat ground, with optional WBIC, driven by an Xbox gamepad in a MuJoCo viewer. See [MPC walking](#mpc-walking-c-convex-mpc).
- **Real robot** (C++ and C): the same MPC controller on a Jetson Orin Nano, with two STM32 CAN bridges to the 12 RobStride motors. See [Real robot](#real-robot) and [Single-leg test](#single-leg-test).

Robot and terrain construction are independent of the controller, so RL and MPC use the same scene.

## Preview

### Current robot: robost_hw (RS06 r11, URDF v15)

![robost_hw URDF rendered in MuJoCo in the standing pose](assets/images/robost_hw_robot.png)

The supplied robost_hw URDF v15 (2026-12-15) and STL meshes (2026-11-25 leg with sheet-metal crank and cover, R3 shell torso), rendered in the standing pose.

### Robot and stair scene

![robost_hw at the start of the measured stair map in MuJoCo](assets/images/robost_hw_stairs.png)

The robot at its initial standing pose beside the complete 18 cm stair course, including the raised edge strips. This is a static scene preview.

## Robot and terrain

| Parameter | Default |
|---|---|
| Robot mass, including electronics | 17.363843 kg |
| Actuated joints | 12 |
| Hip / thigh / calf torque limits | 17 / 23 / 30 Nm |
| Lower tread to nosing top / rear riser to nosing tip | 18 / 32 cm |
| Plain tread rise / structural riser spacing | 17.5 / 31.7 cm |
| Stair count | 10 ascending + 10 descending |
| Landing length / stair width | 1.0 / 1.6 m |
| Nosing | 6 cm deep, 3 cm thick, 0.5 cm raised, 0.3 cm overhang |
| Terrain geom sliding friction: ordinary stairs / nosings | 1.0 / 1.25 |
| TPU foot geom friction (sliding / torsional / rolling) | 0.8 / 0.003 m / 0.0001 m |
| TPU foot contact dimensions (`condim`) | 4: normal, two tangential, torsional |

Robot assets are in `assets/robost_hw/`. Terrain dimensions are in `config/courses.json`. The URDF mass, inertia, joint limits and collision geometry are retained.

### Stair course and foot contact

The approved side section is repeated symmetrically on ascent and descent, with
nosings at both ends of the landing. At the default 18 cm setting, the landing's
plain surface is 1.75 m high and its nosing tops are 1.755 m high. The first nosing
starts at x = 0.75 m; the final nosing ends at x = 7.462 m. Nosing geom sliding
friction is 1.25. Explicit foot–terrain pairs ensure the TPU coefficients are
used despite MuJoCo's default maximum-of-geoms friction rule:

| Foot contact surface | Sliding | Torsional | Rolling parameter | `condim` |
|---|---:|---:|---:|---:|
| Floor / ordinary stairs | 0.8 | 0.003 m | 0.0001 m (inactive) | 4 |
| Nosing strips | 1.25 | 0.003 m | 0.0001 m (inactive) | 4 |

`src/robost/simulation/contact.py` defines the foot material and shared contact
pairs for CPU scenes, GPU evaluation and generated training terrain. Other
robot collisions retain their original friction and contact dimensions.
The included policy was independently evaluated on this stair geometry and contact material.

The included RS06 policy completed **12 cm and 18 cm courses in 6/6 independent trials each** on 2026-10-05: seeds 42/43/44, two processes per seed, 0.25 m/s, 60-second limit, no resets. Flat-ground 60-second survival and numerical quality passed 3/3 trials. The same checkpoint serves all heights; **download and run it without training**. Course completion does not establish stair gait quality or hardware safety. Heights other than 12/18 cm have not been revalidated with this checkpoint. See [PROGRESS.md](PROGRESS.md) and [config/rs06_policy.json](config/rs06_policy.json) for trial measurements, provenance and historical results.

### Knee four-bar limit

The knee motor drives the calf through a crossed four-bar (ground 200 mm, crank 25.001 mm, rod 192.226 mm, lever 33.5 mm; `urdf_summary.json` `knee_linkage`, ratio table `knee_linkage.csv`). The knee angle phi is 0° with the leg straight and grows as it folds (phi = −q_calf). The crank and rod line up at phi = 146.66°. That is the fold-side dead point, only 1.7° past the 145° hard stop (13.6° of crank rotation). Near it the ratio d(motor)/d(knee) climbs steeply. If the crank goes past it, the motor–knee relation reverses and position feedback runs away.

| phi | Ratio r | Transmission angle | Crank rotation to dead point |
|---|---:|---:|---:|
| 50° (extension stop) | 1.78 | 152.9° | 24.8° |
| 65.5° (stand) | 1.53 | 132.5° | 49.9° |
| 135° | 1.74 | 61.4° | 37.1° |
| 140° (soft limit) | 2.16 | 57.8° | 27.6° |
| 145° (fold stop) | 4.11 | 54.9° | 13.6° |

The linkage is used as built, with these rules:

- **The knee stays at or below the 140° soft limit** (q ≥ −2.44346, the URDF `safety_controller` limit). Ideally the mechanical stop sits near 140° as well.
- **On hardware, the crank (motor) angle is checked separately from the knee angle.** `knee_linkage.csv` ends at 146°, before the dead point, so a knee angle read through the table stops changing there and cannot show a crank that has gone past it.
- **The MPC simulator enforces the same limit:**
  - `ActuatorModel::Apply` replaces folding torque past 140° with a spring-damper wall (`kKneeWallKp`/`kKneeWallKd`).
  - `MujocoRobot::LegAt` plans no foot that needs more fold.
  - The actuator summary prints the largest knee fold reached and the share of ticks spent past the soft limit.
- **A training environment must apply the same range** to match the hardware.
- **Stand-up from a crouch stays inside the limit.** `rs06_mpc --standup 2 --crouch-deg 135 --gait trot --vx 0.3` starts with every knee at 135°. The robot rises by joint PD with weight feedforward in 2 s, holds for 0.5 s, then hands over to the MPC. `--crouch-deg` accepts 70–140°. At 140° the base is about 0.18 m high, so the robot crouches rather than lying on its belly.
- **Before changing the linkage, measure the knee range each gait actually uses** (flat trot reaches about 83°). Within the 50–145° range, no tested length set kept both a 1.4–1.6 ratio and a better dead-point margin without worsening the transmission angle.

## Installation

Use **Linux x86_64 and Python 3.11**. Both installation options use a Conda environment named **`robost`**. CPU simulation supports robot, terrain and controller development. Policy playback, evaluation and PPO training also require an NVIDIA GPU and a CUDA 13-compatible driver.

### 1. Prepare the system and download the repository

Install Conda first if it is unavailable; follow the [official Linux installation guide](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html). For Bash, run `conda init bash` and reopen the terminal before continuing.

On Ubuntu or Debian, install Git and the graphics libraries used by the desktop viewer and headless renderer:

```bash
sudo apt-get update
sudo apt-get install -y git libgl1 libegl1 libglfw3 libosmesa6

git clone https://github.com/Ro-bost/robost_02.git
cd robost_02
```

URDFs, meshes, maps and policy checkpoints are included in the checkout. Keep the checkout available after installation: the editable package loads assets and configuration from it. Run the commands below from this repository root.

### 2. Create and activate the environment

```bash
conda create -n robost python=3.11.16 pip=26.2.1 -y
conda activate robost
python --version
```

If `robost` already exists with Python 3.11, activate it and skip `conda create`. Activate `robost` again in each new terminal before using the commands in this README.

### 3. Install one dependency stack

**CPU simulation / MPC development** — install MuJoCo, rendering dependencies, this package and development tools:

```bash
python -m pip install --editable '.[simulation,dev]'
python -m pip check
```

**GPU policy execution / RL training** — install the pinned full stack and this package into the same environment:

```bash
nvidia-smi
python -m pip install --requirement config/requirements.txt \
  --extra-index-url https://pypi.nvidia.com/
python -m pip install --no-deps --editable .
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA GPU is unavailable'"
```

`config/requirements.txt` installs the tested MuJoCo, PyTorch, CUDA runtime and mjlab versions. Git is needed for the pinned mjlab revision; a separate `third_party/` checkout is unnecessary. The NVIDIA driver is installed on the host, outside Conda. The [MuJoCo Python package](https://mujoco.readthedocs.io/en/stable/python.html#installation) includes the MuJoCo library.

As an alternative to the manual environment and dependency steps, run `python scripts/setup_environment.py --cpu-only` for CPU simulation, or `python scripts/setup_environment.py` for the full GPU stack, then `conda activate robost`. The helper creates `robost` when absent and checks installed dependencies.

### 4. Check the installation

Both stacks support these checks without opening a window:

```bash
robost-preview --check
robost-scene --check --output runs/scene_check
MUJOCO_GL=osmesa robost-scene --headless --duration 5 \
  --output runs/standing_check
```

Choose a new output directory when repeating a scene command. `glfw` opens the desktop viewer, `egl` provides headless rendering on a supported GPU, and `osmesa` provides headless software rendering. A desktop session is required for the GUI commands below.

### 5. Build the C++ MPC (optional)

Only the [MPC walking](#mpc-walking-c-convex-mpc) and [Real robot](#real-robot) sections need this step. Either Python stack from step 3 works.

```bash
sudo apt-get install -y cmake g++ libeigen3-dev libgl1-mesa-dev

python src/robost/mpc/export_scene.py              # -> runs/mpc/scene_flat.mjb, the default --model
python src/robost/mpc/export_scene.py --hip-motor-extra-kg 0.216 \
  --output runs/mpc/scene_flat_hip06.mjb           # RS06 hip motors (621 g) in place of RS02 (405 g)

cmake -S src/robost/mpc -B src/robost/mpc/build
cmake --build src/robost/mpc/build -j
ctest --test-dir src/robost/mpc/build              # mpc_checks
```

- **Activate `robost` before running `cmake`.** CMake takes the MuJoCo library and headers from the environment's `mujoco` package. To use another copy, pass `-DMUJOCO_DIR=...`.
- **Network access:** the first configure downloads OSQP v1.0.0 and Dear ImGui. Without the `libglfw3-dev` package, it also downloads the GLFW header. Without GLFW, CMake builds `rs06_mpc` without the viewer.
- **The build targets the CPU it runs on** (`-march=native`). For the Jetson, build on the Jetson: `deploy.sh` does this. Do not copy a PC build.
- **Export the scene again** after you change the URDF or `robost.cli.scene`. The robot program also loads `runs/mpc/scene_flat.mjb`, and its MuJoCo version must match.

## Simulation

Preview the robot or run the stair scene with bounded standing control:

```bash
MUJOCO_GL=glfw robost-preview
MUJOCO_GL=glfw robost-scene --duration 30
```

The scene command exports `scene.xml` and `scene.mjb` to a new directory under `runs/`. Standing control is a scene check, not a walking test. To restore the exported standing pose:

```python
mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)
```

Controllers can construct the model directly through `robost.simulation.model.robot_spec()` or obtain the complete robot and terrain through `robost.cli.scene.build_scene()`.

View policy walking in a desktop window:

```bash
MUJOCO_GL=glfw robost-stairs --stairs-cm 12 --play-seconds 60
MUJOCO_GL=glfw robost-stairs --stairs-cm 18 --play-seconds 60
```

Playback ends at the first failure. Omit `--play-seconds` to keep the failed pose visible. Use `--stairs-cm 0` for flat ground.

Evaluate without a window and save a video:

```bash
MUJOCO_GL=egl robost-stairs --stairs-cm 18 --headless --duration 60
```

The default checkpoint is `assets/policies/rs06.pt`, verified against `config/rs06_policy.json`. Every height uses the same checkpoint. Results include `evaluation.json`, `evaluation_1x.mp4`, `telemetry.npz`, `qpos_env0.npy` and `scene.mjb`. Existing output directories are never overwritten.

Evaluate multiple heights and seeds in independent processes:

```bash
MUJOCO_GL=egl robost-evaluate \
  --adapter rs06 --checkpoint assets/policies/rs06.pt \
  --heights 12 18 --seeds 42 43 44 \
  --repeats 2 --speed .25 --duration 60 --output runs/stair_evaluation
MUJOCO_GL=egl robost-evaluate \
  --adapter rs06 --checkpoint assets/policies/rs06.pt \
  --heights 0 --seeds 42 43 44 --repeats 1 \
  --speed .25 --duration 60 --output runs/flat_evaluation
```

Evaluation uses one environment with automatic resets disabled. It stops at the first failure. Completion requires each foot to land on the exit floor, followed by two seconds with all feet beyond x = 7.612 m. Bypassing the stairs fails the trial. The exit boundary comes from the generated course metadata.

## MPC walking (C++ Convex MPC)

`rs06_mpc` walks the robot on flat ground in MuJoCo with a Convex MPC (OSQP), swing-leg control and state and contact estimators. By default the MPC contact forces become joint torques through `Jᵀf + bias`. `--wbic`, or the viewer's checkbox, adds whole-body impulse control on top. Build it first ([Installation step 5](#5-build-the-c-mpc-optional)).

The MPC handles flat ground only. Its stair code was removed on 2026-12-07 so that flat walking could be finished first. [STAIRS.md](src/robost/mpc/STAIRS.md) records what the stair work found and how to recover that code.

```bash
src/robost/mpc/build/rs06_mpc --headless --gait trot --vx 0.5 --duration 10
src/robost/mpc/build/rs06_mpc --headless --cmd-script src/robost/mpc/scenarios/turn_in_place.csv
```

| Option | What it does |
|---|---|
| `--headless` | Runs without a window, for 10 s unless `--duration`, `--cmd-script` or `--pad-script` is given. |
| `--gait G` | `stand`, `trot` (default), `flying_trot`, `bound`, `pace`, `pronk`, `walk` or `gallop`. |
| `--vx`, `--vy`, `--yaw-rate` | A fixed command in m/s and rad/s, used when teleop is off: in headless runs, or in the viewer with `--no-teleop`. |
| `--cmd-script F` | Piecewise-constant commands from a CSV with columns `t,vx,vy,yaw_rate`. Examples are in `src/robost/mpc/scenarios/`. |
| `--duration S` | Simulated time in seconds. |
| `--start-standing`, `--start-lying` | The starting pose. The viewer starts lying by default. |
| `--standup S --crouch-deg D` | Starts crouched with the knees at D (70–140°, default 135) and rises in S seconds. |
| `--wbic` | Turns WBIC on. |
| `--true-state`, `--true-contact` | Gives the controller the simulator's state or contacts instead of the estimators' output. |
| `--hip-motor rs06 --model runs/mpc/scene_flat_hip06.mjb` | RS06 hip motors in place of RS02, as a what-if. |

The timing and motor-frame options are described in [Rates, delays and profiling](#rates-delays-and-profiling) below.

### Xbox gamepad teleop

The MPC viewer starts with the robot lying on the floor and its motors damped, as after power-on. You drive it with an Xbox Series X|S controller:

```bash
src/robost/mpc/build/rs06_mpc                     # viewer, gamepad teleop, lying start
src/robost/mpc/build/rs06_mpc --hip-motor rs06 --model runs/mpc/scene_flat_hip06.mjb  # RS06-hip build
```

| Input | Action |
|---|---|
| Left stick | Forward / back (vx) and sideways (vy) |
| Right stick, left / right | Turn (yaw rate) |
| A | Stand up. From sitting, the body rises straight up over the feet (2 s). From lying or after an e-stop, the robot first tucks its legs and lifts its belly onto them (about 4.5 s). |
| B | Sit down: the body lowers straight down over the feet and the motors hold it there. Works only while the robot stands still. Press B again while sitting to lie down on the belly with the motors damped. |
| Y | Switch the walking gait (trot ↔ walk) |
| LB + RB | Emergency stop. The motors are damped and the robot settles to the floor. |

- **Sitting and rising, as a Go2 does.** The feet stay where they stand while the body moves straight down and up, so they do not slide (about 0.3 cm of slip in simulation). Only lying on the belly and getting up from it slide the feet by 2 to 3 cm: the knees cannot fold far enough to bring the belly down over the feet, so the feet move behind the hips. The robot lies on its belly only after power-on, after an e-stop, or when you press B while it sits.
- **Auto stand.** With the sticks released, the robot stops and stands on four feet.
- **Push recovery.** If a push moves the standing body faster than 0.15 m/s, the robot steps until it is still again. It stops where the push left it and keeps the heading it has, as a Go2 does; it does not walk back. Before standing it steps until every foot is within 3 cm of its spot under the body (at most 2 s more), so it does not stop on slanted legs. In simulation (1 kHz control, 2 ms delay, 0.1 s pushes) it holds 300 N to the side, 300 N forward and 180 N backward; a 200 N backward push tips it over.
- **Speed limits.** They depend on the hip motor and the gait, from the command-grid sweeps (`src/robost/mpc/src/teleop.cpp`, `LimitsFor`):

  | Hip motor | trot | walk |
  |---|---|---|
  | RS02 | vx −0.4…0.8, vy ±0.2, yaw ±0.5 | vx −0.3…0.3, vy ±0.05, yaw ±0.2 |
  | RS06 | vx −0.4…1.0, vy ±0.4, yaw ±0.8 | vx −0.4…0.4, vy ±0.2, yaw ±0.5 |

  The yaw limit shrinks by up to half at full forward speed.
- **Without a gamepad.** Use the panel's pads and buttons, or the keyboard:
  - W/S/A/D/Q/E move and turn.
  - Enter stands up and Backspace lies down.
  - G switches the gait.
  - X is the emergency stop.

**Connecting the controller on Linux.** Over USB it works with the `xpad` kernel driver. Over Bluetooth, use a recent kernel (`hid-microsoft`) or `xpadneo`. The viewer reads the first device that GLFW recognizes as a gamepad. It prints the name and GUID of an unrecognized joystick so that you can add a mapping with `SDL_GAMECONTROLLERCONFIG`.

**Recording and replay.** In the viewer, *record pad* writes the pad input to `runs/mpc/pad_<time>.csv`. Replay a recording, or a hand-written script, without a window:

```bash
src/robost/mpc/build/rs06_mpc --headless --pad-script src/robost/mpc/scenarios/pad/pad_full.csv --delay-ms 2
src/robost/mpc/build/rs06_mpc --headless --pad-script src/robost/mpc/scenarios/pad/pad_full.csv --push 11.5,0,250,0.1
```

- **Pad script format.** Each row is `t,lx,ly,rx,ry,a,b,y,lb,rb`. A row holds until the next one, and `t` is simulation time in seconds.
- **Pushes.** `--push t,fx,fy,seconds` pushes the base in the heading frame, in newtons. The option can be repeated.
- **Code for the robot.** `RobotBrain` (`robot_brain.hpp`) holds everything above the physics: the teleop (`teleop.hpp`), the posture moves (`posture.hpp`), the estimators and the controller. It does not depend on GLFW or the simulator. The simulation and the robot program ([Real robot](#real-robot)) both run it.

### Rates, delays and profiling

Physics runs at 1 kHz. The controller runs at the robot's frame rate, and its frames reach the motors late, as on the robot (Orin → SPI → STM32 → CAN → motors):

```bash
src/robost/mpc/build/rs06_mpc --headless --no-teleop --gait trot --vx 0.5 --control-hz 500 --delay-ms 2 --mpc-delay-ms 5 --profile
src/robost/mpc/build/mpc_checks      # or: ctest --test-dir src/robost/mpc/build
```

- **`--control-hz`** sets the host frame rate. The state and contact estimators run once per frame and use the frame period as their time step.
- **`--delay-ms`** sets the transport delay of each frame.
- **`--mpc-delay-ms`** sets the MPC computing time: a solve's forces take over this long after the state they started from. The viewer has a slider for it. In simulation (500 Hz, 2 ms) trot and walk hold up to 15 ms. Side pushes of 0.1 s between 150 and 320 N hold 18 of 18 forces with 0 ms, 17 of 18 with 5 ms and 16 of 18 with 10 ms.
- **`--mpc-async`** solves the MPC in its own thread, as the robot does. A solve's forces take over when the thread finishes, after its real computing time. Headless runs then keep to real time.
- **Motor frames.**
  - Every frame carries torque feedforward and PD. The motors evaluate the PD every 1 ms from their own encoder.
  - The foot PD of swing legs, and of stance legs still reaching for the ground, runs in the motors.
  - A frame's torque field has the MIT range (hip 17, thigh and knee motors 36 N m) and the motor adds its PD after the cut. When the host's share, the total torque minus the motor PD at the current state, would exceed it, the controller lowers that joint's motor gains until the share fits. Without this, push-recovery steps cut the thigh's feedforward, and only 14 of 35 side pushes of 0.15 s held instead of 28.
  - `transmission.hpp` turns each frame into the motor's own frame, as the robot computer will do. For the knee: the position goes through the four-bar table, the gains are divided by r² and the torque by r, all clipped to the RobStride MIT ranges. The knee motor then runs its PD on the motor angle.
- **`--profile`** prints the controller's `Update` time (mean, p99, max), the MPC split into matrix building and OSQP with the iteration count, and the heap allocations per call. After warm-up there are none. Desktop i7 numbers for trot at 500 Hz: `Update` 2 µs without a solve; with a solve, 1.6 ms (0.14 ms building plus 1.5 ms OSQP, 32 iterations on average). Run the same command on the Orin to size the MPC thread.
- **`mpc_checks`** compares:
  - the closed-form MPC discretization with the matrix exponential
  - the estimators at 1 kHz with 500 Hz
  - the motor-side PD with the joint-side PD

## Real robot

The robot runs the simulation's controller code (`RobotBrain`) at 500 Hz on a Jetson Orin Nano. Two Nucleo-F446RE boards relay its CAN frames to the 12 RobStride motors:

```text
Jetson Orin Nano (rs06_robot) ── SPI ──> Nucleo-F446RE ×2 (CAN bridges) ── CAN ──> 12 RobStride motors
  EBIMU-9DOFV6 (serial), Xbox pad (Bluetooth) or the ssh keyboard
```

| Folder | What |
|---|---|
| [hardware/](hardware/README.md) | how it fits together, wiring, bring-up order |
| [hardware/stm32_spine/](hardware/stm32_spine/README.md) | bridge firmware: CMake and arm-none-eabi-gcc, flashed from the terminal or a VS Code task |
| [hardware/orin/](hardware/orin/README.md) | the robot program, the bring-up tools, `robot.conf`, `deploy.sh`, the Jetson setup |

You edit on the PC. `deploy.sh` copies the changed files to the Jetson and builds them there:

```bash
hardware/orin/deploy.sh orin               # rsync to ~/robost on the Jetson "orin", build, run the tests
hardware/orin/deploy.sh orin --firmware    # also flash the Nucleos plugged into the Jetson
ssh orin
cd ~/robost/hardware/orin/build && ./rs06_robot
```

The robot program also runs on the PC. With `--fake`, a simulated robot stands behind the same interfaces: bridges, MIT frames and IMU frames. Build it with the `robost` environment active (after [Installation step 5](#5-build-the-c-mpc-optional)), then replay the whole gamepad session at real time:

```bash
cmake -S hardware/orin -B hardware/orin/build
cmake --build hardware/orin/build -j
ctest --test-dir hardware/orin/build               # bridge logic, IMU frames, calibration math, MIT frames
hardware/orin/build/rs06_robot --fake --no-rt --pad-script src/robost/mpc/scenarios/pad/pad_full.csv
```

## Single-leg test

`src/robost/leg_test/` tests one leg (FR) on a jig, with its three RobStride motors on a USB-CAN adapter (SocketCAN) and no bridge. It came before the four-leg robot program, which reuses its RobStride frame code (`leg_test/cpp/robstride.*`). Settings are in `config/leg_test.json`: active joints, trajectory, gains, abort limits, CAN channel and motor ids.

```bash
python -m robost.leg_test.run_sim                  # MuJoCo leg, same trajectory and controller
sudo ip link set can1 up type can bitrate 1000000   # the adapter named in real.channel
python -m robost.leg_test.run_real --passive       # zero torque: print angles, check directions
python -m robost.leg_test.run_real --calibrate     # leg held in real.calib_pose: print offsets
python -m robost.leg_test.run_real                 # the test; log to runs/leg_test/real_<time>.csv
python -m robost.leg_test.compare runs/leg_test/real.csv runs/leg_test/sim.csv   # RMS differences
```

The Python loop takes about 0.4 ms per tick, so the 1 kHz swing test runs in C++ (`leg_run`). [src/robost/leg_test/cpp/README.md](src/robost/leg_test/cpp/README.md) covers it, together with the CAN bus benchmark `can_bench`.

## Training

PPO settings are in `config/rs06_training.json`. Adapt the current checkpoint on mixed terrain:

```bash
robost-train --checkpoint assets/policies/rs06.pt \
  --stage mixed --num-envs 256 --iterations 800 --output runs/training
```

Available stages are `flat`, `low`, `stairs`, `target` and `mixed`. The commanded speed is 0.25 m/s. The `target` stage starts across 12, 14, 16 and 18 cm, with 12 cm as its minimum curriculum level. Mixed training retains 25% flat terrain and 25% low stairs, with an adaptive curriculum for the remaining 50%. Actor, critic and observation normalization are loaded; the optimizer starts fresh. The final checkpoint after 800 iterations is `model_799.pt`.

Training resets collect PPO data. Rewards and curriculum promotion are not evidence of course completion. Evaluate each new policy independently, including flat ground.

## Reproduce the selected policy

The bundled `assets/policies/rs06.pt` is the selected `target_v3/model_799.pt`,
SHA-256 `6f8ffe21ab7a148f149233866a05185e8ada56081805a9c389c17bea0e19851d`. Training is optional; normal playback uses these
weights directly. Only this current RS06 weight file is shipped. Intermediate
checkpoints and generated `runs/`, `output/` and `outputs/` directories are ignored.

The adaptation used 512 environments and 24 steps per update, starting from the
previous bundled checkpoint. On the current code, recover that original weight
from Git and run the recorded sequence in fresh output directories:

```bash
mkdir -p runs/reproduce_20261005
git show 2ec824d:assets/policies/rs06.pt > runs/reproduce_20261005/initial_rs06.pt
robost-train --checkpoint runs/reproduce_20261005/initial_rs06.pt \
  --stage target --num-envs 512 --iterations 400 --seed 42 --std .15 \
  --learning-rate .0003 --normalizer-pseudocount 1000000 \
  --output runs/reproduce_20261005/target_v1
robost-train --checkpoint runs/reproduce_20261005/target_v1/model_399.pt \
  --stage target --num-envs 512 --iterations 800 --seed 43 --std .15 \
  --learning-rate .0003 --normalizer-pseudocount 1000000 \
  --output runs/reproduce_20261005/target_v2
robost-train --checkpoint runs/reproduce_20261005/target_v2/model_799.pt \
  --stage target --num-envs 512 --iterations 800 --seed 44 --std .12 \
  --learning-rate .0003 --normalizer-pseudocount 10000000 \
  --output runs/reproduce_20261005/target_v3
# Select this independently validated checkpoint; later files require their own evaluation.
# runs/reproduce_20261005/target_v3/model_799.pt
```

The selected third-stage checkpoint contains 800 updates, for
2,000 additional updates and
24,576,000 transitions across the
selected lineage. Later training files do not replace an independently validated
checkpoint automatically. GPU results are not guaranteed to be bitwise identical;
repeat the independent staircase and flat evaluations above before selecting a
retrained policy. Full settings and source/input hashes are recorded in the policy
manifest. The raised terrain-scan rays start 1 m above the base while preserving
the original observation size and the base-relative height reference.

## Repository and development

```text
robost_02/
├── src/robost/
│   ├── simulation/, cli/, rl/, tools/   Scene, CLI, RL environments and analysis (Python)
│   ├── mpc/                             C++ Convex MPC / WBIC controller, simulator, viewer, scenarios
│   └── leg_test/                        Single-leg test: Python and C++ (RobStride over SocketCAN)
├── hardware/
│   ├── orin/                            Jetson program rs06_robot, bring-up tools, robot.conf, deploy.sh
│   ├── stm32_spine/                     Nucleo-F446RE CAN bridge firmware
│   └── common/                          SPI frame format shared by both
├── tests/           Python model, terrain, policy and evaluation checks
├── assets/          Current URDF, meshes and policy
├── config/          Terrain, policy, training, leg test and environment settings
├── scripts/         Environment installation
├── history/         Minimal RS02 reproduction package
├── README.md        Installation and usage
└── PROGRESS.md      Results and remaining work
```

```bash
make check
make lint
make test-core
make test-rl
ctest --test-dir src/robost/mpc/build     # C++ MPC checks (after Installation step 5)
ctest --test-dir hardware/orin/build      # robot program and bridge logic (after the Real robot build)
```

CPU-only installations support `make check lint test-core`. RL tests require the full environment. Use `make format` to apply the shared Python format. The GitHub workflow runs only the Python checks, so run the two `ctest` commands yourself after changing C++ code.

Add code under `src/`, tests under `tests/` and settings under `config/`. Record any changes to physical parameters or completion criteria when comparing results. Report completion, gait quality and hardware safety separately. Generated runs are excluded from Git.

The historical RS02 URDF, 15/20 cm maps and policies are in `history/`. See [history/README.md](history/README.md) for execution and further training. Third-party and supplied-asset notices are in [NOTICE](NOTICE).
