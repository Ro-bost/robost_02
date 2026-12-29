# leg_test C++: RobStride over SocketCAN

C++ port of the part of the RobStride Python SDK (`robstride_dynamics`) that the leg
test uses, plus a CAN loop benchmark. The frames match the SDK byte for byte
(`test_robstride`; RS06 MIT range from the manual, 50 rad/s and 36 N m).

This is the single-leg bench on a USB-CAN adapter. The four-leg robot does not use
SocketCAN: its Jetson reaches the motors over SPI through two CAN bridges
([hardware/](../../../../hardware/README.md)). `hardware/orin` builds `robstride.*` from this
folder, so check the robot program's tests (`ctest --test-dir hardware/orin/build`) after you
change it.

```bash
cmake -S src/robost/leg_test/cpp -B src/robost/leg_test/cpp/build && cmake --build src/robost/leg_test/cpp/build -j
src/robost/leg_test/cpp/build/test_robstride          # frame encoding vs the SDK
```

## can_bench

Sends each motor a constant MIT frame (kp 0, torque 0, `--kd` damping, default 0:
limp) at a fixed rate and reports whether the bus, adapter and host keep up.

```bash
sudo ip link set can0 up type can bitrate 1000000
B=src/robost/leg_test/cpp/build
$B/can_bench --bus can0=17:rs-06,18:rs-06 --rate 1000 --duration 10            # async (default)
$B/can_bench --bus can0=17:rs-06,18:rs-06 --rate 1000 --duration 10 --mode sync
sudo $B/can_bench --bus can0=17:rs-06,18:rs-06 --rate 1000 --fifo 80 --cpu 3 --csv /tmp/bench.csv
$B/can_bench --bus can0=16:rs-02,17:rs-06,18:rs-06 --bus can1=...   # one --bus per adapter
```

- `async`: each tick reads the replies already received, then sends (never waits).
- `sync`: each tick sends, then waits for every reply (like run_real's pipelined mode).

Output: loop period / wake lateness / work per tick, ticks overrun, the share of ticks
each motor answered, reply latency (kernel receive stamp minus send time), bus error
frames and send drops (kernel queue full).

Without motors, on a virtual bus (checks the logic, not the bus timing):

```bash
sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up
$B/fake_motors vcan0 17,18 --delay-us 100 &
$B/can_bench --bus vcan0=17:rs-06,18:rs-06 --rate 1000 --duration 5
```

## leg_run: the swing test at 1 kHz

`run_real`'s swing test (`trajectory.type = swing`) with the loop in C++: Python spends
~0.4 ms per tick on the controller alone (PC), leg_run ~8 us. Python still builds the
model and the swing path (IK) once:

```bash
python -m robost.leg_test.export_cpp           # -> runs/leg_test/cpp_plan/{plan.txt, model.mjb}
B=src/robost/leg_test/cpp/build; P=runs/leg_test/cpp_plan
$B/leg_run $P --fake                           # MuJoCo leg; same log as run_sim (compare.py)
$B/leg_run $P --passive 30                     # zero torque: print angles, check directions
$B/leg_run $P --calibrate                      # leg held at calib_pose: print offset_rad
sudo $B/leg_run $P --fifo 80 --cpu 5           # the test; log real_<time>.csv in $P
```

Options: `--channel can1` (default real.channel), `--duration S`, `--output CSV`.
Any config change (offsets, gains, rate) needs a new export.

Each tick, as `real.async_exchange`: wake, take the replies that came in since the last
tick (a motor without one keeps its last state; 20 ms of silence aborts), run the
controller, send. The state is ~1-2 periods old: `sim.action_delay_s` 0.002 at 1 kHz.
The same aborts as run_real (safe range, knee crank window, motor PD torque, torque
saturation); every enabled motor is disabled at the end, also on Ctrl+C or an error.

`--fake` runs the run_sim plant (LegSim) on the C++ controller in the same order; the
log matches `python -m robost.leg_test.run_sim` to the printed digits.

Needs Eigen (`apt install libeigen3-dev`) and the MuJoCo that exported the model
(3.11.0): CMake takes `libmujoco.so` from the `mujoco` wheel of the Python it finds,
or `-DMUJOCO_DIR=...`. On the Jetson, for example:

```bash
sudo apt install libeigen3-dev
python3 -m venv ~/mj && ~/mj/bin/pip install mujoco==3.11.0
cmake -S . -B build -DPython3_EXECUTABLE=$HOME/mj/bin/python && cmake --build build -j
```
