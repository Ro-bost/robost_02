# Real robot

The walking controller that runs in the simulation also runs on the robot: the same
`RobotBrain`, which covers teleop, posture moves, estimators and the MPC/WBIC controller. On the robot,
the motor replies and the IMU take the place of MuJoCo's physics. A Jetson Orin Nano runs
the controller at 500 Hz. Two Nucleo-F446RE boards relay its CAN frames to the 12 RobStride
motors.

| Folder | What | Where it runs |
|---|---|---|
| [`orin/`](orin/README.md) | `rs06_robot` (controller) and the bring-up tools, `deploy.sh` | Jetson Orin Nano; also on the PC with `--fake` |
| [`stm32_spine/`](stm32_spine/README.md) | CAN bridge firmware ("spine"), CMake + arm-none-eabi-gcc | 2 × Nucleo-F446RE |
| [`common/spine_protocol.h`](common/spine_protocol.h) | SPI frame format shared by both | both |

## How it fits together

```
Jetson Orin Nano                                   Nucleo-F446RE x2 (same firmware)
  control thread, 500 Hz, SCHED_FIFO, CPU 5          SPI3 slave + DMA, 168-byte frames
    SPI exchange with both bridges  ---- SPI1 ---->  board 0: CAN1 FR leg, CAN2 FL leg
    -> joint state, IMU, safety      ---- SPI3 ---->  board 1: CAN1 RR leg, CAN2 RL leg
    -> MuJoCo model of the robot                     watchdog: Jetson silent 50 ms -> motors
    -> RobotBrain -> RobStride MIT frames              damped, after 2 s -> motors disabled
  MPC thread (CPU 4), IMU / pad / log threads
  EBIMU-9DOFV6 (UART), Xbox pad (evdev) or the ssh keyboard
```

The robot's control period runs like this:

1. One SPI transaction per bridge. The frames computed in the last period go out, and the
   motors' answers to the frames before them come back.
2. The program decodes the motor angles, speeds and torques.
3. It reads the IMU orientation, gyro and acceleration.
4. It runs the safety checks.
5. It fills the MuJoCo model of the robot from the sensors (no physics: kinematics and dynamics terms).
6. It runs `RobotBrain`: teleop, contact estimate, body state estimate, then the controller.
7. The knee linkage turns the joint commands into motor commands, which become MIT frames
   for the next exchange.

A frame takes about 4 ms from measurement to motor. Control runs at 500 Hz and plans for that
delay (`control.delay_ms = auto`). With `spi.exchanges = 2` the delay drops to about 2 ms.

## Wiring

### Nucleo-F446RE (both boards the same)

| Signal | Pin | Nucleo header | Goes to |
|---|---|---|---|
| CAN1 RX | PB8 | CN10-3 (D15) | transceiver 1 RXD |
| CAN1 TX | PB9 | CN10-5 (D14) | transceiver 1 TXD |
| CAN2 RX | PB12 | CN10-16 | transceiver 2 RXD |
| CAN2 TX | PB13 | CN10-30 | transceiver 2 TXD |
| SPI3 SCK | PC10 | CN7-1 | Jetson SCK |
| SPI3 MISO | PC11 | CN7-2 | Jetson MISO |
| SPI3 MOSI | PC12 | CN7-3 | Jetson MOSI |
| SPI3 NSS | PA15 | CN7-17 | Jetson CS0 |
| Board number | PC0 | CN7-38 (A5) | open = board 0, wire to the board's own GND = board 1 (reset after changing it) |
| GND | | CN7-8 / CN7-19 / CN10-9 | Jetson GND, transceiver GND |
| 5 V in | | E5V, CN7-6 (JP5 on E5V) | Jetson 5 V, pin 2 or 4 |
| Log (115200 8N1) | PA2 / PA3 | ST-LINK USB | `/dev/ttyACM*` |
| LED | PA5 | LD2 | short blink: idle, 1 Hz: running, 10 Hz: watchdog fired |

**Power.** On the robot each Nucleo takes 5 V from the Jetson header (pin 2 or 4) on
**E5V (CN7-6), with jumper JP5 on E5V**. A USB cable from each ST-LINK to the Jetson carries
the firmware upload (`deploy.sh --firmware`) and the serial log.

- **Do not feed 5 V into VIN (CN7-24).** VIN needs 7–12 V. At 5 V, LD3 lights, but the MCU
  and the ST-LINK stay off, and `st-info --probe` reads chip id 0x000.
- **Powering the board from USB alone** (on the bench, without the Jetson's 5 V) needs JP5 on U5V. With JP5 on E5V and no supply on E5V,
  flashing fails with "Failed to enter SWD mode".

### CAN

- **Transceiver:** a 3.3 V CAN transceiver (SN65HVD230 or similar) for each bus, with
  3.3 V from the Nucleo (CN7-16). On the Seengreat SN65HVD230 modules used here, wire the Nucleo's CAN TX
  pin to the module's CTX pin and CAN RX to CRX. The two lines do not cross.
- **Bus layout:** one bus per leg: transceiver, then hip, thigh and calf motors in a chain.
  Twist CAN_H and CAN_L together.
- **Termination:** 120 Ω at both ends of each bus, one at the transceiver and one at the last
  motor. Check with the motors off: CAN_H to CAN_L should read about 60 Ω.
- **Speed:** 1 Mbit/s.
- **Motor ids** (`robot.conf`): FR uses 0x10, 0x11, 0x12 from the leg test. The other legs
  hold placeholders that `motor_check --scan` checks. Distinct ids per leg (0x20.., 0x30..,
  0x40..) let a leg move to another bus without a clash.

### Jetson Orin Nano 40-pin header

| Signal | Board 0 (SPI1) | Board 1 (SPI3) |
|---|---|---|
| MOSI | pin 19 | pin 37 |
| MISO | pin 21 | pin 22 |
| SCK | pin 23 | pin 13 |
| CS0 | pin 24 | pin 18 |
| GND | pin 25 | pin 20 |

- **Enable the SPI pins:** they are SPI only after `sudo /opt/nvidia/jetson-io/jetson-io.py`
  (enable spi1 and spi3, then reboot).
- **Check the devices:** `ls /dev/spidev*` shows them. If the names differ from
  `/dev/spidev0.0` and `/dev/spidev1.0`, set `spi.board0` and `spi.board1`.
- **Wires:** keep the SPI wires short (under 20 cm) and run a ground wire with each group. If
  `spine_test` reports errors, lower `spi.hz`.

### IMU and pad

- **EBIMU-9DOFV6:** connect it through a USB-UART adapter (`/dev/ttyUSB0`, 921600 baud), or
  to the header UART on pins 8 and 10 (`/dev/ttyTHS1`, 3.3 V levels).
- **IMU mounting:** mount it rigidly on the body. `imu.axes` tells which way it faces.
- **Pad:** an Xbox pad over Bluetooth or its USB dongle. Without a pad, the keys of the ssh
  terminal work too.

### Emergency stop

Put a physical switch that cuts motor power within reach. Software stops (LB+RB, Ctrl+C,
safety checks) need a working Jetson, and the bridge watchdog needs a working bridge.

## Bring-up order

Do these in order. Each step needs the ones before it.

1. **Bridges:** flash both Nucleos (`stm32_spine/README.md`). The log on `/dev/ttyACM*`
   shows the board number, and LD2 blinks briefly each second.
2. **Jetson:** one-time setup, then `deploy.sh` from the PC (`orin/README.md`).
3. **SPI link:** `./spine_test --seconds 60`: < 0.1 % errors at 500 Hz on both boards.
4. **Motors:** `./motor_check --scan` lists the 12 ids. Then `./motor_check --leg FR` (and
   each leg): turn every joint by hand and check that its angle grows in the positive
   direction. If it doesn't, flip `dir`.
5. **Calibration:** `./calibrate --leg XX` for each leg, with the leg held in `calib.pose`.
   Then `deploy.sh --pull-config` and commit `robot.conf`.
6. **IMU:** `./imu_test --raw` first: ASCII lines `*qz,qy,qx,qw,gx,gy,gz,ax,ay,az,ms`, the
   format set up in [Ro-bost/robost_sensors](https://github.com/Ro-bost/robost_sensors/tree/main/EBIMU-9DOFV6).
   Then `./imu_test`: about 500 frames/s with `<sor2>`. Pitch must grow nose down and roll
   must grow right side down. The gravity check should stay under 3°.
7. **Pad:** `./pad_test`. Every button and stick should map as expected.
8. **Timing:** `./rs06_robot --fake` on the Jetson measures the loop and compute time
   without motors.
9. **Hung in the air:** `./rs06_robot --hang` (gains and torques × 0.3). Stand up and sit down.
10. **On the floor, with a safety rope:** `./rs06_robot`. Press A to stand up, walk slowly,
    B to sit, B to lie down, then Ctrl+C.
