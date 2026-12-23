# spine: CAN bridge firmware for the Nucleo-F446RE

Each of the two Nucleo boards connects the Jetson (SPI master) with two CAN buses (one leg each). The Jetson
builds the RobStride frames. The bridge sends them on CAN1 or CAN2, collects the motors' answers, and returns
them in the next SPI transaction. If the Jetson goes silent, the bridge's watchdog damps the
motors, then disables them. Both boards run the same firmware. A jumper on PC0 makes one of
them board 1. Wiring: [../README.md](../README.md#wiring).

The firmware uses registers only: CMSIS headers, no HAL, about 11 KB of flash. The bridge
logic is in [`src/spine_core.c`](src/spine_core.c), which has no hardware access, so it also
runs on the PC: in the test, and behind the Jetson program's `--fake` bridges.

## Tools (once)

```bash
sudo apt install cmake gcc-arm-none-eabi libnewlib-arm-none-eabi stlink-tools
# optional, for debugging: sudo apt install openocd gdb-multiarch
```

`stlink-tools` installs udev rules for the ST-LINK. Unplug the board and plug it back in
after installing them. Another toolchain also works: put its `bin/` in `PATH`, or pass
`-DARM_TOOLCHAIN_DIR=<folder>`.

## Build and flash (terminal)

```bash
cd hardware/stm32_spine
cmake --preset default                # once: configures build/, downloads the CMSIS headers
cmake --build --preset default        # -> build/spine.elf, spine.bin, spine.hex (+ size)
cmake --build --preset flash          # the one connected board (st-flash over ST-LINK USB)
cmake --build --preset flash-all      # every connected board, one after the other
```

- `scripts/flash.sh --list` prints the ST-LINK serial numbers.
  `STLINK_SERIAL=<serial> cmake --build --preset flash` picks one board.
- Without `st-flash`, `flash.sh` falls back to OpenOCD.
- **Boards plugged into the Jetson:** from the PC, run
  `hardware/orin/deploy.sh --firmware <jetson>`. It builds here, copies `spine.bin` and
  flashes both boards there.
- **No internet:** the first configure downloads 9 CMSIS files, checked by SHA-256. On a
  machine without internet, copy them into one folder and pass `-DCMSIS_DIR=<folder>`
  ([cmake/cmsis.cmake](cmake/cmsis.cmake) lists them).

## VS Code

Open `hardware/stm32_spine` as a folder (or add it to the workspace). CMake Tools picks up
`CMakePresets.json`. `.vscode/tasks.json` has these tasks:

- **build** (Ctrl+Shift+B)
- **flash**
- **flash all**
- **serial log**

`.vscode/launch.json` debugs over the ST-LINK. It needs the Cortex-Debug extension and
OpenOCD.

## What it says

Serial log on the ST-LINK USB port (`/dev/ttyACM0`, 115200 8N1; e.g.
`picocom -b 115200 /dev/ttyACM0`):

```
robost spine bridge: board 0, protocol 1
clock: 180 MHz from the ST-LINK 8 MHz
reset: power on
CAN1 on the bus, CAN2 on the bus (1 Mbit/s)
wd run +damp +off | cmd 500 rep 500 | spi err 0 (short 0, unarmed 0) | can1 tx 1500 rx 1500 ... | can2 ...
```

- **One line per second:** watchdog state (+damp / +off: the Jetson loaded the safe frames),
  commands and replies in that second, SPI errors, and per bus the frames sent and received,
  drops, aborted sends, and the error counters (tec / rec).
- **`waiting for an idle bus`:** a CAN bus without a transceiver, or one stuck dominant. The
  bus joins as soon as it is idle.
- **Unexpected restart:** `reset:` names the cause (watchdog, brown-out, ...).

LED LD2:

| Pattern | Meaning |
|---|---|
| 80 ms blink each second | waiting for the Jetson (or a clean stop) |
| 1 Hz, half on | commands arriving |
| 10 Hz | the Jetson went silent: motors damped (after 50 ms), then disabled (after 2 s) |

## Protocol and watchdog

[`../common/spine_protocol.h`](../common/spine_protocol.h) defines the protocol.

- **Transactions:** every SPI transaction is 168 bytes each way, SPI mode 0, 8 MHz by
  default (`spi.hz`).
  - The Jetson sends a command: up to 4 CAN frames per bus, how many answers to wait for,
    and a deadline. It is sealed with CRC-32.
  - It receives the reply prepared after its previous command: the motors' answers (up to 4
    per bus), the watchdog state, and the error counters.
- **Command types:**

  | Type | Purpose |
  |---|---|
  | `NORMAL` | send frames |
  | `SET_DAMP` / `SET_OFF` | store the watchdog's damping / disable frames |
  | `ECHO` | link test |
  | `DISARM` | clean stop: watchdog off |
- **Watchdog:**
  1. 50 ms without a normal command: the damping frames (kp 0, kd only) go out every 5 ms.
  2. After 2 s: the disable frames.
  3. If the MCU itself hangs, its own watchdog (IWDG, ~100 ms) resets it, and the motors stop
     by their CAN timeout (0x7028 = 0.1 s).

PC test of the bridge logic: `ctest --test-dir hardware/orin/build -R spine_core` (it builds
with the Jetson program).
