# rs06_robot: the controller on the Jetson Orin Nano

`rs06_robot` runs the simulation's control code (`robost_mpc::RobotBrain`) on the real
robot. It talks SPI to the two CAN bridges ([../stm32_spine](../stm32_spine/README.md)) and
reads the EBIMU-9DOFV6 and an Xbox pad (or the ssh keyboard). The tools next to it bring the
hardware up one piece at a time. Everything builds and runs on the PC too: `--fake` puts the
MuJoCo-simulated robot behind the same interfaces. That robot has simulated bridges running
the firmware's logic, motors that decode the real MIT frames, and an IMU that sends EBIMU
binary frames.

Wiring and the bring-up order: [../README.md](../README.md).

## Workflow: edit on the PC, `deploy.sh`, run over ssh

Keep one source tree, the git repo on the PC. `deploy.sh` sends only what the robot needs,
with rsync, to `~/robost` on the Jetson (same folder layout), then builds it there for the
Jetson's own CPU. There is no cross-compiling. A second deploy sends only the changed files.

```bash
hardware/orin/deploy.sh orin                 # send + build (+ tests) on the Jetson "orin"
hardware/orin/deploy.sh orin --run "./spine_test"   # ... then run a command there
hardware/orin/deploy.sh orin --firmware      # also flash both Nucleos plugged into the Jetson
hardware/orin/deploy.sh orin --pull-logs     # CSV logs -> runs/robot/
hardware/orin/deploy.sh orin --pull-config   # the Jetson's robot.conf (after calibrate) -> here
```

`orin` is an ssh host, e.g. from `~/.ssh/config`. You can also set `ORIN_HOST`. A deploy
sends these:

- the controller sources (`src/robost/mpc`)
- the RobStride encoder (`src/robost/leg_test/cpp/robstride.*`)
- `hardware/`
- the knee table and the model `runs/mpc/scene_flat.mjb` (88 MB, sent again only when it
  changes)
- the OSQP sources the PC build already fetched, so the Jetson builds without internet

**robot.conf** is the one file the Jetson changes, because `calibrate` writes the offsets
there. A deploy never overwrites a Jetson `robot.conf` that differs from the PC's: it shows the
difference instead. Bring it back with `--pull-config` and commit it, or send the PC's with
`--push-config`, which keeps a `.bak` on the Jetson.

## Jetson setup (once)

JetPack 6 (Ubuntu 22.04):

```bash
sudo apt install cmake g++ libeigen3-dev rsync tmux picocom stlink-tools
```

**MuJoCo 3.11.0.** It must be the version that wrote `scene_flat.mjb` on the PC
(`python -c "import mujoco; print(mujoco.__version__)"`). Unpack
`mujoco-3.11.0-linux-aarch64.tar.gz` from the MuJoCo GitHub releases into `~/opt/`, so that
`~/opt/mujoco-3.11.0/include` exists. `deploy.sh` finds it there. The Python package works
too, since it carries the same library and headers:

```bash
python3 -m venv ~/opt/mjvenv && ~/opt/mjvenv/bin/pip install mujoco==3.11.0
ln -s "$(~/opt/mjvenv/bin/python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))')" ~/opt/mujoco-3.11.0
```

**SPI.**

1. Run `sudo /opt/nvidia/jetson-io/jetson-io.py`. Choose "Configure Jetson 40pin Header",
   then "Configure header pins manually", and tick spi1 and spi3. Save, and reboot.
2. Load the spidev driver now and at every boot:

   ```bash
   sudo modprobe spidev && echo spidev | sudo tee /etc/modules-load.d/spidev.conf
   ls -l /dev/spidev*       # two devices: put their names into spi.board0 / spi.board1
   ```

**Permissions** (log out and back in afterwards):

```bash
sudo groupadd -f gpio                       # JetPack normally has it already
sudo usermod -aG dialout,input,gpio $USER   # IMU serial port, pad, SPI
# if /dev/spidev* still belongs to root only:
echo 'KERNEL=="spidev*", GROUP="gpio", MODE="0660"' | sudo tee /etc/udev/rules.d/99-spidev.rules
# real-time scheduling and locked memory without sudo (survives rebuilds, unlike setcap):
printf '%s - rtprio 95\n%s - memlock unlimited\n' $USER $USER | sudo tee /etc/security/limits.d/99-robost.conf
```

**Steady CPU speed:** choose the fastest power mode with `sudo nvpmodel -m <id>`. The modes
are listed in `/etc/nvpmodel.conf`, and `nvpmodel -q` shows the current one. Then run
`sudo jetson_clocks`. The loop runs on CPU 5 and the MPC on CPU 4 (`rt.*`). To
keep the kernel off those CPUs, add `isolcpus=4,5` to the kernel line in
`/boot/extlinux/extlinux.conf`. This is optional; measure first.

**Pad:** pair the Xbox pad with `bluetoothctl` (scan on, pair, trust, connect), or use its USB
dongle. `pad_test` shows what arrives.

**ssh from the PC:** run `ssh-copy-id <user>@<jetson>` once, then add a `Host orin` entry to
`~/.ssh/config`.

## Running

Run the robot inside tmux, so that a dropped ssh connection does not stop it. Without tmux,
a dropped connection is a stop signal: the motors are damped, then switched off.

```bash
ssh orin
tmux new -A -s robot
cd ~/robost/hardware/orin/build
./rs06_robot                 # the robot lying on its belly, motor power on
```

At start, `rs06_robot` runs these checks:

1. Bridges: echo test and board numbers.
2. IMU: rate, gravity check, the robot lying level.
3. Motors: all 12 answer, and every joint is inside its range with the calibration.
4. It loads the bridges' watchdog frames, enables the motors damped, and waits for the pad.

| Pad | Keyboard (ssh terminal) | Does |
|---|---|---|
| A | Enter | stand up (from lying, sitting, or after an e-stop) |
| B | Backspace | sit down (standing still); B again: lie down |
| left stick | w / s, a / d | walk forward / back, left / right (capitals: full speed) |
| right stick x | q / e | turn |
| Y | g | next gait (trot ↔ walk) |
| LB + RB | space or x | emergency stop: motors damped, the robot sinks to its belly |
| | Ctrl+C | stop: damped 1.5 s, then the motors off and the bridges disarmed |

Lie down (B, B) before Ctrl+C. A second Ctrl+C quits at once, and then the bridges'
watchdog damps the motors and turns them off.

A status line appears once a second: mode and gait, the commanded speed, the loop period
(p99 / max), compute time, bad SPI replies, and the hottest motor. At the end the program
prints why it stopped, timing quantiles, bridge counters and the log path.

| Option | Use |
|---|---|
| `--dry-run` | motors enabled but sent zero torque: sensors, timing, mode flow |
| `--hang` | robot hung in the air: gains and torques × 0.3 (`--torque-scale K` for another K) |
| `--duration S` | stop after S seconds |
| `--set key=value` | override a `robot.conf` line for this run (e.g. `--set control.gait=walk`) |
| `--fake` | the simulated robot (no hardware); `--pad-script CSV` plays a recorded pad session |
| `--no-log`, `--no-keyboard`, `--no-rt` | no CSV log / ignore the keys / no real-time priority |
| `--config FILE` | another robot.conf (default `../config/robot.conf` next to the build folder) |

## Tools

| Tool | Checks |
|---|---|
| `spine_test [--seconds S] [--board 0\|1\|both]` | SPI link: echo patterns at 500 Hz (default 10 s), error rate, transfer time, bridge counters. Want < 0.1 % |
| `motor_check --scan` | which motor ids answer on which bus (parameter reads; motors stay off) |
| `motor_check --leg FR` | zero torque: joint angles [deg] and raw motor angles while you move the leg by hand (directions, calibration) |
| `calibrate --leg FR` | hold the leg in `calib.pose`, press Enter: offsets from 1 s of raw angles, written into robot.conf after `y` |
| `imu_test [--raw] [--setup]` | IMU rate, roll / pitch / yaw, gyro, acceleration, gravity check; `--raw` the incoming lines (hex for binary output); `--setup` sends `imu.setup`, one command at a time, and shows each `<ok>` |
| `pad_test [--keyboard]` | raw evdev codes and the mapped pad state |

All of them take `--config`, `--set` and `--fake`.

## robot.conf

[`config/robot.conf`](config/robot.conf), with a comment on every line. It sets these:

- the SPI devices, and which board and bus each leg is on
- each motor's CAN id, model, direction and zero offset
- the IMU port and axes
- the pad's evdev codes
- the controller rate and gait
- CPU pinning
- the safety limits

`nan` offsets (legs not calibrated yet) keep `rs06_robot` from starting.

**IMU format:** `imu.format = ascii` reads the sensor as
[Ro-bost/robost_sensors](https://github.com/Ro-bost/robost_sensors/tree/main/EBIMU-9DOFV6) sets
it up: `<soc1>` ASCII lines `*qz,qy,qx,qw,gx,gy,gz,ax,ay,az,ms` (deg/s, g, ms). `imu.baud` must
be the sensor's current baud (921600). `binary` (`<soc2>`) reads the 0x55 0x55 frames instead.

**IMU axes:** `imu.axes` names the IMU axis along body x (forward), y (left) and z (up), for
example `-y x z`.

- The gravity check catches a wrong world frame or quaternion convention (`imu.world`,
  `imu.quat_axes`, `imu.quat`, `imu.acc_sign`).
- The EBIMU-9DOFV6 sends its quaternion z-down (world and body) and its gyro and acceleration
  z-up: `imu.world = z_down`, `imu.quat_axes = x -y -z`. Read as z-up, roll agrees but pitch
  and yaw flip sign, and the gravity check reads twice the tilt.
- A sensor mounted rotated shows only when the robot tilts: in `imu_test`, nose down must
  raise pitch, and right side down must raise roll. A robot that reads tilted while lying
  flat at start is refused.

## Safety

Any of these stops the robot. The motors are damped for 1.5 s, then switched off.

- **Motors:**
  - a motor silent for more than 20 ms
  - a fault report, or a fault flag (undervoltage, overcurrent, overtemperature, encoder,
    stall)
  - a motor that left run mode
  - hotter than 80 °C
- **Joints:**
  - more than 0.05 rad past the URDF range
  - a knee folded past 142° while the controller holds the legs
- **Body:** tilted more than 50°.
- **IMU:** silent for more than 20 ms.
- **Bridges:**
  - more than 5 bad SPI replies in a row
  - a bridge restart, or its watchdog frames gone
  - bus-off
  - its watchdog fired, which means this loop stalled for 50 ms
- **Operator:** Ctrl+C, SIGTERM, or the ssh connection dropping (SIGHUP).

Below the program, more layers stop the motors:

- the bridges' watchdog: damping after 50 ms of silence, disable after 2 s
- the motors' own CAN timeout: 0.1 s without a frame
- the physical emergency switch on the motor power

## Logs

One CSV row per control period goes to `files.log_dir`, which is `hardware/orin/logs/` on
the Jetson. A writer thread does the file I/O, so the control loop never waits. Fetch the
files with `deploy.sh --pull-logs`. The columns:

- time; loop period; compute time; phase and teleop mode
- the command; IMU roll / pitch / yaw, gyro and acceleration
- the body position and velocity (estimated while walking)
- per joint: angle, speed, torque, target and feedforward torque
- the estimated foot forces
- bad SPI replies, the oldest motor state, the hottest motor

## On the PC

```bash
conda activate robost                              # cmake takes MuJoCo from its Python package
cmake -S hardware/orin -B hardware/orin/build
cmake --build hardware/orin/build -j
ctest --test-dir hardware/orin/build               # bridge logic, IMU frames, calibration math, MIT frames
hardware/orin/build/rs06_robot --fake --no-rt --pad-script src/robost/mpc/scenarios/pad/pad_full.csv
```

The last command plays the whole pad session through the full robot program at real time:
stand up, trot, gait change, walk, sit, rise, sit, lie down. It checks the program end to end
before it meets the robot. Without `--pad-script`, `--fake` takes the pad or the keyboard,
like the robot.

## Files

| File | What |
|---|---|
| `src/rs06_robot.cpp` | main: start-up checks, control loop, stop sequence, status line |
| `src/hardware.*` | bridge checks, watchdog frames, motor setup / enable / disable, exchanges |
| `src/spine_link.*` | SPI transactions (spidev), sequence numbers, reply checks |
| `src/motors.*` | the 12 motors: ids, calibration, joint ↔ motor angles (knee linkage), MIT frames, status replies |
| `src/imu_ebimu.*` | EBIMU ASCII lines (default) or binary frames, axis mapping, reader thread |
| `src/gamepad.*` | evdev pad, ssh keyboard, pad scripts |
| `src/robot_model.*` | the MuJoCo model filled from the sensors (RobotState for the controller) |
| `src/safety.*`, `src/logger.*`, `src/config.*`, `src/rt.*`, `src/app.*` | checks, CSV log, robot.conf, real-time helpers, shared CLI |
| `src/fake_robot.*` | `--fake`: simulated bridges, motors and IMU around MuJoCo |
| `tools/` | spine_test, motor_check, calibrate, imu_test, pad_test |
| `tests/test_robot_hw.cpp` | PC checks of the pieces above |
