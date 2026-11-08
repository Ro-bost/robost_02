"""Single-leg test on the RobStride motors (MIT frame, kp = kd = 0: torque only).

  python -m robost.leg_test.run_real --passive     # zero torque, print angles (check directions)
  python -m robost.leg_test.run_real --calibrate   # leg held in real.calib_pose: print offsets
  python -m robost.leg_test.run_real               # the test; log to runs/leg_test/real_<time>.csv
  python -m robost.leg_test.run_real --fake        # same code, MuJoCo leg instead of the motors

Before running: `sudo ip link set can0 up type can bitrate 1000000`, base on the
jig with the feet free, an e-stop within reach. Only the joints marked in config
`active` are enabled; the others must be held mechanically at `fixed_q`.

Timing: the motor returns its state only as the reply to a command, so the
torque computed from one reply goes out with the next frame, one control period
later. Set sim.action_delay_s to about 1 / rate_hz for the sim to match.

With real.async_exchange the loop no longer waits for the replies: each tick reads
the replies that arrived since the last one, then sends the new frames. The loop
period is then bounded by the bus time, not by the round trip, but the state is one
period older (set sim.action_delay_s to about 2 / rate_hz).

1 kHz: Python spends ~0.4 ms per tick on the controller alone, so the swing test at
1000 Hz runs in C++ (cpp/leg_run, plan from export_cpp); see cpp/README.md.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from robost.leg_test.control import (
    LOG_DIR,
    Command,
    PARTS,
    Log,
    SaturationGuard,
    VelocityFilter,
    active_mask,
    joint_range,
    load_config,
    safe_range,
    soft_range,
    stand_pose,
    with_fixed,
)
from robost.leg_test.leg_model import GravityModel, LegSim
from robost.leg_test.swing import make_controller
from robost.leg_test.transmission import Transmission

REPLY_TIMEOUT_S = 0.02  # pipelined exchange: all replies due within this


class MotorIO:
    """The active motors of the leg on one CAN bus, through the vendor SDK.

    Inactive joints are not on the bus; their replies are filled in at fixed_q.
    """

    realtime = True

    def __init__(self, cfg: dict, transmission: Transmission):
        from robstride_dynamics import Motor, ParameterType, RobstrideBus
        from robstride_dynamics import table
        from robstride_dynamics.protocol import CommunicationType

        # The SDK scales MIT frames with these module-level tables; correct them from the
        # manual before any frame goes out (bus.py holds references to the same dicts).
        for model, rng in cfg["real"]["mit_range"].items():
            table.MODEL_MIT_VELOCITY_TABLE[model] = rng["velocity"]
            table.MODEL_MIT_TORQUE_TABLE[model] = rng["torque"]
        motors = cfg["real"]["motors"]
        self.active = active_mask(cfg)
        self.parts = [p for p, on in zip(PARTS, self.active) if on]
        missing = [p for p in self.parts if motors[p]["id"] is None]
        if missing:
            raise SystemExit(f"config real.motors: set the CAN id of {', '.join(missing)}")
        self.pipeline = bool(cfg["real"].get("pipeline", False))
        self.async_exchange = bool(cfg["real"].get("async_exchange", False))
        # async: abort when a motor has not replied for REPLY_TIMEOUT_S worth of ticks
        self.stale_limit = max(1, int(np.ceil(REPLY_TIMEOUT_S * cfg["rate_hz"])))
        self.last_reply = None
        self.stale = np.zeros(3, int)  # consecutive ticks without a new reply, per joint
        self.stale_total = np.zeros(3, int)
        self.polls = 0
        self.tables = table
        self.model = [motors[p]["model"] for p in PARTS]
        self.column_of_id = {int(motors[p]["id"]): i for i, p in enumerate(PARTS) if self.active[i]}
        self.OPERATION_STATUS = CommunicationType.OPERATION_STATUS
        self.FAULT_REPORT = CommunicationType.FAULT_REPORT
        self.vel_limit = np.array(
            [
                table.MODEL_MIT_VELOCITY_TABLE[motors[p]["model"]] if on else np.inf
                for p, on in zip(PARTS, self.active)
            ]
        )
        q_fixed = with_fixed(cfg, np.zeros(3))
        self.fixed_reply = np.stack(
            [transmission.to_motor_position(q_fixed), np.zeros(3), np.zeros(3), np.full(3, np.nan)]
        )
        self.bus = RobstrideBus(
            cfg["real"]["channel"],
            {p: Motor(id=int(motors[p]["id"]), model=motors[p]["model"]) for p in self.parts},
        )
        self.bus.connect()
        self.enabled = []
        try:
            for part in self.parts:
                self.bus.write(part, ParameterType.MODE, 0)  # operation control (MIT)
                if cfg["real"]["can_timeout_raw"]:
                    # Manual 3.3.6: no frame for this long (20000 = 1 s) -> reset mode.
                    timeout = int(cfg["real"]["can_timeout_raw"])
                    self.bus.write(part, ParameterType.CAN_TIMEOUT, timeout)
                self.bus.enable(part)
                self.enabled.append(part)
        except BaseException:
            self.close()
            raise

    def exchange(self, frame: np.ndarray):
        """Send one MIT frame per active motor; return (pos, vel, tau, temp) x 3.

        `frame` rows: position, velocity, kp, kd, torque (Transmission.to_motor_frame)."""
        if self.async_exchange:
            return self._exchange_async(frame)
        if self.pipeline:
            return self._exchange_pipelined(frame)
        replies = self.fixed_reply.copy()
        for i, part in enumerate(PARTS):
            if not self.active[i]:
                continue
            self._drain()
            self._write(part, frame[:, i])
            replies[:, i] = self.bus.read_operation_frame(part)
        return replies

    def _write(self, part, fields):
        pos, vel, kp, kd, tau = (float(x) for x in fields)
        self.bus.write_operation_frame(part, pos, kp, kd, vel, tau)

    def _exchange_pipelined(self, frame):
        """All frames out first, then the replies in whatever order they come, matched to
        the motor by the device id in each reply: one bus round trip instead of one per
        motor. The SDK's reader takes the next frame as the addressed motor's reply, so
        the replies are decoded here with the same scaling."""
        replies = self.fixed_reply.copy()
        self._drain()
        self._send(frame)
        waiting = set(self.column_of_id.values())
        deadline = time.perf_counter() + REPLY_TIMEOUT_S
        while waiting:
            msg = self.bus.channel_handler.recv(timeout=max(deadline - time.perf_counter(), 0.0))
            if msg is None:
                names = ", ".join(PARTS[i] for i in sorted(waiting))
                raise RuntimeError(f"no reply from {names} within {REPLY_TIMEOUT_S * 1e3:.0f} ms")
            decoded = self._decode(msg)
            if decoded is None or decoded[0] not in waiting:
                continue  # a late reply to an earlier frame, or another device
            column, values = decoded
            waiting.discard(column)
            replies[:, column] = values
        return replies

    def _exchange_async(self, frame):
        """Take the replies that arrived since the last tick (no waiting), then send the
        new frames. A motor whose reply has not come in keeps its last state; one that
        stays silent for REPLY_TIMEOUT_S aborts the run. The first call waits for all
        replies so the loop starts from a measured state."""
        if self.last_reply is None:
            self.last_reply = self._exchange_pipelined(frame)
            return self.last_reply.copy()
        fresh = set()
        while (msg := self.bus.channel_handler.recv(timeout=0)) is not None:
            decoded = self._decode(msg)
            if decoded is not None:
                column, values = decoded
                self.last_reply[:, column] = values  # later replies overwrite earlier ones
                fresh.add(column)
        self._send(frame)
        self.polls += 1
        for column in self.column_of_id.values():
            if column in fresh:
                self.stale[column] = 0
            else:
                self.stale[column] += 1
                self.stale_total[column] += 1
        if np.any(self.stale > self.stale_limit):
            names = ", ".join(PARTS[i] for i in np.flatnonzero(self.stale > self.stale_limit))
            raise RuntimeError(f"no reply from {names} within {REPLY_TIMEOUT_S * 1e3:.0f} ms")
        return self.last_reply.copy()

    def _send(self, frame):
        for i, part in enumerate(PARTS):
            if self.active[i]:
                self._write(part, frame[:, i])

    def _decode(self, msg):
        """(column, (pos, vel, tau, temp)) of a status reply from one of our motors; None
        for anything else. Fault frames raise."""
        if not msg.is_extended_id:
            return None  # type-0 frames of a motor that reconnects
        kind = (msg.arbitration_id >> 24) & 0x1F
        extra = (msg.arbitration_id >> 8) & 0xFFFF
        column = self.column_of_id.get(extra & 0xFF)
        if column is None:
            return None  # another device
        part = PARTS[column]
        if kind == self.FAULT_REPORT:
            raise RuntimeError(f"fault frame from {part}: {bytes(msg.data).hex()}")
        if kind != self.OPERATION_STATUS:
            raise RuntimeError(f"unexpected frame type {kind} from {part}")
        if extra & 0x3F00:  # uncalibrated, stall, encoder, temperature, current, voltage
            print(f"WARNING: {part} status flags 0x{(extra >> 8) & 0x3F:02x}")
        model = self.model[column]
        pos, vel, tau, temp = struct.unpack(">HHHH", msg.data)
        return column, (
            (pos / 0x7FFF - 1.0) * self.tables.MODEL_MIT_POSITION_TABLE[model],
            (vel / 0x7FFF - 1.0) * self.tables.MODEL_MIT_VELOCITY_TABLE[model],
            (tau / 0x7FFF - 1.0) * self.tables.MODEL_MIT_TORQUE_TABLE[model],
            temp * 0.1,
        )

    def _drain(self):
        """Drop replies left in the receive queue (a run cut off between a frame and its
        reply), so the next read gets the reply of the motor just addressed; the SDK
        only warns about a reply from the wrong motor."""
        while self.bus.channel_handler.recv(timeout=0) is not None:
            pass

    def clock(self) -> float:
        return time.perf_counter()

    def close(self):
        for part in self.enabled:
            try:
                self._drain()
                self.bus.disable(part)
            except Exception as error:  # keep disabling the others
                print(f"disable {part} failed: {error}")
        self.enabled = []
        if self.bus.is_connected:
            self.bus.disconnect(disable_torque=False)


class FakeIO:
    """MuJoCo leg behind the motor interface, to test run_real without hardware."""

    realtime = False

    def __init__(self, cfg: dict, transmission: Transmission):
        # The one-period delay already comes from the run_test loop.
        fake_cfg = {**cfg, "sim": {**cfg["sim"], "action_delay_s": 0.0}}
        self.sim = LegSim(fake_cfg, stand_pose(cfg))
        self.tr = transmission
        self.vel_limit = np.array([44.0, 50.0, 50.0])

    def exchange(self, frame):
        q, _ = self.sim.state()
        self.sim.step(self.tr.from_motor_frame(frame, q, self.tr.to_motor_position(q)))
        q, qd = self.sim.state()
        r = self.tr.ratio(q)
        tau = self.tr.to_motor_torque(q, self.sim.tau_applied)
        pos = self.tr.to_motor_position(q)
        return np.stack([pos, self.tr.direction * r * qd, tau, np.full(3, np.nan)])

    def clock(self) -> float:
        return self.sim.time

    def close(self):
        pass


def velocity_scale(times, pos, vel):
    """Reported / differentiated motor speed per motor while it moves (1.0 = scaling right)."""
    t, pos, vel = np.asarray(times), np.asarray(pos), np.asarray(vel)
    if len(t) < 3:
        return np.full(3, np.nan)
    fd = np.diff(np.unwrap(pos, period=8 * np.pi, axis=0), axis=0) / np.diff(t)[:, None]
    v = 0.5 * (vel[1:] + vel[:-1])
    scale = np.full(3, np.nan)
    for j in range(3):
        moving = np.abs(fd[:, j]) > 0.3
        if moving.sum() > 20:
            scale[j] = np.dot(v[moving, j], fd[moving, j]) / np.dot(fd[moving, j], fd[moving, j])
    return scale


def print_exchange_time(io, exchange_s):
    """Time of one CAN exchange (all frames out, all replies in) over a run."""
    if not exchange_s:
        return
    ex = np.array(exchange_s) * 1e3
    if getattr(io, "async_exchange", False):
        kind = "async: read arrived replies + send, no waiting"
    else:
        kind = "pipelined" if getattr(io, "pipeline", False) else "sequential"
    print(
        f"CAN exchange ({kind}): mean {ex.mean():.2f} ms, p99 {np.percentile(ex, 99):.2f} ms, "
        f"max {ex.max():.2f} ms"
    )
    if getattr(io, "async_exchange", False) and io.polls:
        stale = ", ".join(
            f"{PARTS[c]} {100 * io.stale_total[c] / io.polls:.2f} %"
            for c in sorted(io.column_of_id.values())
        )
        print(f"ticks without a new reply (state reused): {stale}")


def run_passive(io, tr: Transmission, seconds: float, calib_q=None, knee_soft=None):
    """Zero torque. Prints joint angles; with calib_q, averages the raw angles for offsets.

    Also compares the reported motor speed with the differentiated angle: move each
    joint by hand, and a ratio far from 1 means the MIT velocity scaling is wrong.
    """
    times, raw_pos, raw_vel, exchange_s = [], [], [], []
    raw_tau, start, last_print = np.zeros(3), io.clock(), -1.0
    # Knee fold soft limit (phi 140 deg) on the crank: flag a leg folded past it by hand.
    crank_fold = tr.crank_window(knee_soft)[1] if knee_soft is not None else np.inf
    raw = io.exchange(tr.torque_frame(raw_tau, np.zeros(3)))
    try:
        while io.clock() - start < seconds:
            sent = time.perf_counter()
            raw = io.exchange(tr.torque_frame(raw_tau, raw[0]))
            exchange_s.append(time.perf_counter() - sent)
            t = io.clock() - start
            times.append(t)
            raw_pos.append(raw[0])
            raw_vel.append(raw[1])
            q, _, _ = tr.to_joint(raw[0], raw[1], raw[2])
            if t - last_print >= 0.1:
                last_print = t
                folded = tr.raw_to_rel(raw[0])[2] > crank_fold
                print(
                    f"t={t:5.1f}  q(hip, thigh, calf) = {np.round(q, 3)} rad   raw = {np.round(raw[0], 3)}"
                    + ("   KNEE PAST FOLD SOFT LIMIT (140 deg)" if folded else "")
                )
            if io.realtime:
                time.sleep(0.005)
    except KeyboardInterrupt:  # Ctrl+C ends the run early; the summary still prints
        print("\nstopped (Ctrl+C)")
    print_exchange_time(io, exchange_s)
    scale = velocity_scale(times, raw_pos, raw_vel)
    print(
        "\nreported / measured motor speed (hip, thigh, calf; nan = joint not moved):",
        np.round(scale, 2),
    )
    if calib_q is not None:
        raw_mean = np.mean(raw_pos, axis=0)
        offsets = tr.offsets_for(raw_mean, calib_q)
        spread = np.round(np.ptp(raw_pos, axis=0), 4)
        print("raw angle spread (should be ~0, leg held still):", spread)
        print("offset_rad for config real.motors (with the current directions):")
        print(json.dumps({p: round(float(o), 5) for p, o in zip(PARTS, offsets)}))


def run_test(cfg: dict, io, tr: Transmission, controller, output: Path):
    period = 1.0 / cfg["rate_hz"]
    raw = io.exchange(tr.torque_frame(np.zeros(3), np.zeros(3)))
    q, qd, tau_meas = tr.to_joint(raw[0], raw[1], raw[2])
    lo_hi = safe_range(cfg, q)
    # Second check on the knee, on the crank angle itself: the fold-side linkage dead point
    # (phi 146.66 deg) is past the end of the knee table, so a crank beyond it would still
    # read as a knee inside the range.
    crank_lo_hi = tr.crank_window(lo_hi[2]) if active_mask(cfg)[2] else None
    controller.start(q)
    # With motor_pd the motor pulls towards q_des itself between frames: a target far from
    # the leg means a wrong calibration or a runaway command, so stop.
    active = active_mask(cfg)
    target_abort = cfg.get("target_abort_rad", 0.15)
    cmd_prev = Command.torque_only(q, np.zeros(3), np.zeros(3))
    guard = SaturationGuard(cfg)
    speed_filter = VelocityFilter(cfg)
    log = Log(output)
    vel_warned = np.zeros(3, bool)
    overruns, ticks, dt_sum, dt_max = 0, 0, 0.0, 0.0
    exchange_s = []  # time of each CAN exchange (frames out, replies in)
    try:
        start = io.clock()
        t, t_prev, next_tick = 0.0, 0.0, start
        while t < cfg["duration_s"]:
            if np.any(q < lo_hi[:, 0]) or np.any(q > lo_hi[:, 1]):
                print(f"ABORT t={t:.3f} s: joint left the safe range, q={np.round(q, 3)}")
                break
            crank = tr.raw_to_rel(raw[0])[2]
            if crank_lo_hi is not None and not crank_lo_hi[0] <= crank <= crank_lo_hi[1]:
                print(
                    f"ABORT t={t:.3f} s: knee crank angle {crank:.3f} rad outside "
                    f"{np.round(crank_lo_hi, 3)}"
                )
                break
            far = np.abs(cmd_prev.q_des - q) * (cmd_prev.kp > 0)
            if np.any(far[active] > target_abort):
                print(
                    f"ABORT t={t:.3f} s: the motor's target is {np.round(far, 3)} rad from the "
                    f"leg > {target_abort} (wrong calibration or runaway target)"
                )
                break
            hot = np.abs(raw[1]) > 0.95 * io.vel_limit
            if np.any(hot & ~vel_warned):
                print(f"WARNING t={t:.3f} s: motor speed near the MIT range {np.round(raw[1], 1)}")
                vel_warned |= hot
            # The controller sees the filtered speed; the log keeps the measured one.
            qd_seen = speed_filter(qd)
            cmd = controller(t, q, qd_seen)
            tau = cmd.torque(q, qd_seen)  # with motor_pd: the motor's torque at this instant
            log.write(t, t - t_prev, cmd.q_des, cmd.qd_des, q, qd, tau, tau_meas, raw[3])
            if guard(tau):  # this torque is not sent; main's finally disables the motors
                print(
                    f"ABORT t={t:.3f} s: torque at the limit for half of the last 0.1 s "
                    f"(oscillation?), tau={np.round(tau, 2)}"
                )
                break
            if ticks:
                dt_sum, dt_max = dt_sum + (t - t_prev), max(dt_max, t - t_prev)
            ticks += 1
            if io.realtime:
                next_tick += period
                wait = next_tick - io.clock()
                if wait > 0:
                    time.sleep(wait)
                else:
                    overruns += 1
                    next_tick = io.clock()
            sent = time.perf_counter()
            raw = io.exchange(tr.to_motor_frame(cmd, q, raw[0]))
            cmd_prev = cmd
            exchange_s.append(time.perf_counter() - sent)
            t_prev, t = t, io.clock() - start
            q, qd, tau_meas = tr.to_joint(raw[0], raw[1], raw[2])
    except KeyboardInterrupt:  # motors are disabled by main's finally
        print(f"\nstopped (Ctrl+C) at t={t:.3f} s")
    finally:
        log.close()
    if ticks > 1:
        print(
            f"loop: target {period * 1e3:.2f} ms, mean {dt_sum / (ticks - 1) * 1e3:.2f} ms, "
            f"max {dt_max * 1e3:.2f} ms, overran {overruns} of {ticks} "
            f"({100 * overruns / ticks:.1f} %)"
        )
    print_exchange_time(io, exchange_s)
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--passive", type=float, nargs="?", const=30.0, metavar="SECONDS")
    mode.add_argument("--calibrate", action="store_true")
    parser.add_argument("--fake", action="store_true", help="MuJoCo leg instead of the motors")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    tr = Transmission(cfg["real"]["motors"], joint_range(cfg))
    # Build the models before enabling the motors: with can_timeout set, a pause this long
    # between frames would put them in reset mode.
    testing = args.passive is None and not args.calibrate
    controller = make_controller(cfg, GravityModel(cfg)) if testing else None
    io = FakeIO(cfg, tr) if args.fake else MotorIO(cfg, tr)
    try:
        if args.passive is not None:
            run_passive(io, tr, args.passive, knee_soft=soft_range(cfg)[2])
        elif args.calibrate:
            calib_q = with_fixed(cfg, cfg["real"]["calib_pose"])
            print(f"Hold the leg at q = {np.round(calib_q, 4)} rad (hip, thigh, calf)")
            run_passive(io, tr, 2.0, calib_q, knee_soft=soft_range(cfg)[2])
        else:
            name = f"{'fake' if args.fake else 'real'}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            run_test(cfg, io, tr, controller, args.output or LOG_DIR / name)
    finally:
        io.close()


if __name__ == "__main__":
    main()
