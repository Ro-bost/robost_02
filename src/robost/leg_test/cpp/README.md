# leg_test C++: RobStride over SocketCAN

C++ port of the part of the RobStride Python SDK (`robstride_dynamics`) that the leg
test uses, plus a CAN loop benchmark. The frames match the SDK byte for byte
(`test_robstride`; RS06 MIT range from the manual, 50 rad/s and 36 N m).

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
# Jetson, four legs: one --bus per adapter
$B/can_bench --bus can0=16:rs-02,17:rs-06,18:rs-06 --bus can1=... --bus can2=... --bus can3=...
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
