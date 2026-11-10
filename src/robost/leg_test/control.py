"""Shared by run_sim and run_real: config, trajectory, joint PD and the CSV log.

Everything that decides the torque lives here, so both sides send the motors the
same command for the same measured state.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from robost.paths import CONFIG, ROOT
from robost.simulation.hardware import JOINT_NAMES, get_hardware

PARTS = ("hip", "thigh", "calf")
LOG_DIR = ROOT / "runs" / "leg_test"
LOG_FIELDS = ["t", "loop_dt"] + [
    f"{name}_{part}"
    for name in ("q_des", "qd_des", "q", "qd", "tau_cmd", "tau_meas", "temp")
    for part in PARTS
]


def load_config(path: Path | None = None) -> dict:
    cfg = json.loads((path or CONFIG / "leg_test.json").read_text())
    if cfg["leg"] not in ("FR", "FL", "RR", "RL"):
        raise ValueError(f"leg must be FR, FL, RR or RL, got {cfg['leg']!r}")
    return cfg


def joint_names(cfg: dict) -> list[str]:
    return [f"{cfg['leg']}_{part}_joint" for part in PARTS]


def active_mask(cfg: dict) -> np.ndarray:
    """Joints the test drives; the others are held at fixed_q (mechanically on the robot)."""
    return np.array(cfg["active"], dtype=bool)


def with_fixed(cfg: dict, q) -> np.ndarray:
    """q with the inactive joints replaced by their fixed_q."""
    q = np.array(q, dtype=float)
    inactive = ~active_mask(cfg)
    q[inactive] = np.array(cfg["fixed_q"], dtype=float)[inactive]
    return q


def stand_pose(cfg: dict) -> np.ndarray:
    pose = get_hardware().standing_joint_positions
    return with_fixed(cfg, [pose[name] for name in joint_names(cfg)])


def joint_range(cfg: dict) -> np.ndarray:
    """Hard URDF joint limits of the tested leg, (3, 2)."""
    index = [JOINT_NAMES.index(name) for name in joint_names(cfg)]
    return get_hardware().joint_ranges[index].copy()


START_SLACK = 0.02  # [rad] a start pose outside the margin may move this much further out
LIMIT_TOLERANCE = 0.1  # [rad] start pose beyond a hard limit by more: calibration is off


def soft_range(cfg: dict) -> np.ndarray:
    """Soft URDF joint limits of the tested leg, (3, 2). The knee's fold limit, phi 140 deg
    (q -2.44346), keeps the four-bar 27.6 deg of crank rotation from its dead point at
    phi 146.66 deg; the hard stop at 145 deg leaves only 13.6."""
    index = [JOINT_NAMES.index(name) for name in joint_names(cfg)]
    return get_hardware().soft_joint_ranges[index].copy()


def safe_range(cfg: dict, q0=None) -> np.ndarray:
    """Soft URDF joint range shrunk by limit_margin_rad; leaving it aborts a run.

    A leg at rest hangs against the knee's extension stop, inside the margin. With the
    start pose q0 the range widens to include it, so a run can start there and move in.
    """
    lo_hi = soft_range(cfg)
    lo_hi[:, 0] += cfg["limit_margin_rad"]
    lo_hi[:, 1] -= cfg["limit_margin_rad"]
    if q0 is not None:
        hard = joint_range(cfg)
        off = (q0 < hard[:, 0] - LIMIT_TOLERANCE) | (q0 > hard[:, 1] + LIMIT_TOLERANCE)
        if np.any(off & active_mask(cfg)):
            raise SystemExit(f"start pose {np.round(q0, 3)} is past the joint limits: recalibrate")
        lo_hi[:, 0] = np.minimum(lo_hi[:, 0], q0 - START_SLACK)
        lo_hi[:, 1] = np.maximum(lo_hi[:, 1], q0 + START_SLACK)
    lo_hi[~active_mask(cfg)] = [-np.inf, np.inf]  # not measured on the robot
    return lo_hi


class Trajectory:
    """Blended in from the start pose q0 over ramp_s, then one of (trajectory.type):

    sine:  center + amplitude sin(2 pi f t + phase)
    sweep: constant-speed triangle between sweep.high and sweep.low, starting at high,
           for gravity / friction identification (identify.py). Slow enough that the
           joint torque is gravity plus friction; the joint with the largest span moves
           at speed_rad_s, the others proportionally.
    sequence: one joint at a time (sequence.order), the others held at the center pose:
           each joint goes center -> center + offsets... -> center along quintic segments
           (zero end speed and acceleration) at about speed_rad_s, pause_s between
           joints, the whole order repeats times.
    """

    def __init__(self, cfg: dict, q0: np.ndarray):
        traj = cfg["trajectory"]
        self.kind = traj.get("type", "sine")
        self.ramp = cfg["ramp_s"]
        self.q0 = np.asarray(q0, dtype=float).copy()
        if self.kind == "sequence":
            self._build_sequence(cfg, traj["sequence"])
            return
        if self.kind == "sweep":
            sweep = traj["sweep"]
            self.high = with_fixed(cfg, sweep["high"])
            self.span = (with_fixed(cfg, sweep["low"]) - self.high) * active_mask(cfg)
            self.period = 2 * np.abs(self.span).max() / sweep["speed_rad_s"]
            return
        center = stand_pose(cfg) if traj["center"] == "stand" else traj["center"]
        self.center = with_fixed(cfg, center)
        self.amp = np.array(traj["amplitude_rad"]) * active_mask(cfg)
        self.omega = 2 * np.pi * np.array(traj["frequency_hz"])
        self.phase = np.array(traj["phase_rad"])

    def _build_sequence(self, cfg: dict, seq: dict):
        center = stand_pose(cfg) if seq.get("center", "stand") == "stand" else seq["center"]
        self.center = with_fixed(cfg, center)
        active = active_mask(cfg)
        self.segments = []  # (start, duration, joint, from, to), from the end of the ramp
        t = 0.0
        for _ in range(int(seq["repeats"])):
            for part in seq["order"]:
                j = PARTS.index(part)
                if not active[j]:
                    continue
                points = [0.0, *seq["offsets"][part], 0.0]
                for a, b in zip(points[:-1], points[1:]):
                    d = max(abs(b - a) / seq["speed_rad_s"], seq["min_segment_s"])
                    self.segments.append((t, d, j, self.center[j] + a, self.center[j] + b))
                    t += d
                t += seq["pause_s"]
        self.length = t  # [s] after the ramp

    def _sequence_target(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        q, qd = self.center.copy(), np.zeros(3)
        tt = t - self.ramp
        for start, d, j, a, b in self.segments:
            if start <= tt < start + d:
                x = (tt - start) / d
                q[j] = a + (b - a) * x**3 * (10 - 15 * x + 6 * x**2)
                qd[j] = (b - a) * 30 * x**2 * (1 - x) ** 2 / d
                break
        return q, qd

    def target(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "sequence":
            return self._sequence_target(t)
        if self.kind == "sweep":
            phase = (max(t - self.ramp, 0.0) / self.period) % 1.0
            s, ds = (2 * phase, 2.0) if phase < 0.5 else (2 - 2 * phase, -2.0)
            moving = t >= self.ramp
            return self.high + self.span * s, self.span * ds / self.period * moving
        q = self.center + self.amp * np.sin(self.omega * t + self.phase)
        qd = self.amp * self.omega * np.cos(self.omega * t + self.phase)
        return q, qd

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        q, qd = self.target(t)
        if t >= self.ramp:
            return q, qd
        x = max(t, 0.0) / self.ramp
        s, ds = 3 * x**2 - 2 * x**3, (6 * x - 6 * x**2) / self.ramp  # smoothstep
        return self.q0 + s * (q - self.q0), s * qd + ds * (q - self.q0)


class Command(NamedTuple):
    """One tick's joint command, joint units. The motor itself computes

        tau = tau_ff + kp (q_des - q) + kd (qd_des - qd)

    every cycle of its own loop (MIT frame), from its own encoder, with no CAN delay.
    With kp = kd = 0 the host's tau_ff is the whole torque (torque-only control)."""

    q_des: np.ndarray
    qd_des: np.ndarray
    tau_ff: np.ndarray
    kp: np.ndarray
    kd: np.ndarray

    def torque(self, q, qd) -> np.ndarray:
        return self.tau_ff + self.kp * (self.q_des - q) + self.kd * (self.qd_des - qd)

    def clipped(self, q, qd, limit) -> "Command":
        """tau_ff shifted so the torque at the host's (q, qd) stays within +-limit; the
        motor's own PD can still move it until the next frame."""
        total = self.torque(q, qd)
        return self._replace(tau_ff=self.tau_ff + np.clip(total, -limit, limit) - total)

    @staticmethod
    def torque_only(q_des, qd_des, tau) -> "Command":
        zero = np.zeros(3)
        return Command(np.asarray(q_des), np.asarray(qd_des), np.asarray(tau), zero, zero)

    @staticmethod
    def blend(a: "Command", b: "Command", w: float) -> "Command":
        """(1 - w) a + w b; the torque blends the same way when a and b share q_des, qd_des."""
        return Command(*((1 - w) * x + w * y for x, y in zip(a, b)))


ZERO_COMMAND = Command(*(np.zeros(3) for _ in range(5)))


class JointPd:
    """tau = kp (q_des - q) + kd (qd_des - qd) + gravity(q), clipped to torque_limit.

    Inactive joints get zero torque (their limit is 0). With motor_pd the PD part runs in
    the motor (Command.kp / kd); the host sends the gravity torque as tau_ff.
    """

    def __init__(self, cfg: dict, gravity=None):
        self.kp, self.kd = np.array(cfg["kp"]), np.array(cfg["kd"])
        self.limit = np.array(cfg["torque_limit"]) * active_mask(cfg)
        self.gravity = gravity if cfg["gravity_comp"] else None
        self.motor_pd = bool(cfg.get("motor_pd", False))
        self.active = active_mask(cfg)

    def __call__(self, q, qd, q_des, qd_des) -> np.ndarray:
        return self.command(q, qd, q_des, qd_des).torque(q, qd)

    def command(self, q, qd, q_des, qd_des) -> Command:
        ff = self.gravity(q) if self.gravity is not None else np.zeros(3)
        cmd = Command(
            np.asarray(q_des), np.asarray(qd_des), ff, self.kp * self.active, self.kd * self.active
        )
        if not self.motor_pd:
            cmd = Command.torque_only(q_des, qd_des, cmd.torque(q, qd))
        return cmd.clipped(q, qd, self.limit)


class VelocityFilter:
    """First-order low-pass on the joint speed the controller sees (velocity_filter_hz).

    The motor's speed report is noisy (~0.09 rad/s on the thigh), and the swing law's
    damping turns that into torque chatter. The filter adds lag (~1 / (2 pi f_c)), so
    sim and real both use it to keep their dynamics alike. null: no filter.
    """

    def __init__(self, cfg: dict):
        cutoff = cfg.get("velocity_filter_hz")
        self.alpha = 1.0 if not cutoff else 1.0 - np.exp(-2 * np.pi * cutoff / cfg["rate_hz"])
        self.value = None

    def __call__(self, qd) -> np.ndarray:  # host side only; the motor's PD uses its own speed
        qd = np.asarray(qd, dtype=float)
        self.value = (
            qd.copy() if self.value is None else self.value + self.alpha * (qd - self.value)
        )
        return self.value.copy()


class SaturationGuard:
    """Trips when a joint's torque sat at its limit in at least half of the last
    `window_s`: the sign of an oscillating controller pinned at +- the limit."""

    def __init__(self, cfg: dict, window_s: float = 0.1):
        self.limit = np.array(cfg["torque_limit"]) * active_mask(cfg)
        self.history = np.zeros((max(int(window_s * cfg["rate_hz"]), 2), 3), dtype=bool)
        self.i = 0

    def __call__(self, tau) -> bool:
        self.history[self.i % len(self.history)] = (np.abs(tau) >= self.limit - 1e-9) & (
            self.limit > 0
        )
        self.i += 1
        return self.i >= len(self.history) and bool(
            np.any(self.history.sum(axis=0) >= len(self.history) // 2)
        )


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(LOG_FIELDS)

    def write(self, t, loop_dt, q_des, qd_des, q, qd, tau_cmd, tau_meas, temp=None):
        temp = np.full(3, np.nan) if temp is None else temp
        row = [t, loop_dt]
        for values in (q_des, qd_des, q, qd, tau_cmd, tau_meas, temp):
            row.extend(float(v) for v in values)
        self._writer.writerow(f"{v:.6g}" for v in row)

    def close(self):
        self._file.close()


def read_log(path: Path) -> dict[str, np.ndarray]:
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def log_triplet(log: dict, name: str) -> np.ndarray:
    """(N, 3) array of one quantity, e.g. log_triplet(log, 'q')."""
    return np.stack([log[f"{name}_{part}"] for part in PARTS], axis=1)
