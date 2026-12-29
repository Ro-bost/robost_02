"""Joint (URDF) <-> motor (RobStride MIT frame) conversion for one leg.

hip / thigh are direct drive:   raw = offset + direction * q
calf goes through the four-bar: raw = offset + direction * motor_rel(q)

motor_rel(q) and the ratio r(q) = d motor_rel / dq come from knee_linkage.csv.
Velocity and torque follow from r: raw_vel = direction * r * qd and, by virtual
work, tau_joint = r * tau_motor, so raw_tau = direction * tau_joint / r.
`direction` and `offset_rad` per joint are measured on the robot (run_real
--passive / --calibrate); the SDK's own calibration is not used.
"""

from __future__ import annotations

import csv
from functools import lru_cache

import numpy as np

from robost.leg_test.control import PARTS
from robost.paths import ROBOST_HW


@lru_cache(maxsize=1)
def _knee_table():
    with (ROBOST_HW / "knee_linkage.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    q = np.array([float(r["q_calf_rad"]) for r in rows])
    motor = np.array([float(r["motor_rel_rad"]) for r in rows])
    ratio = np.array([float(r["ratio"]) for r in rows])
    order = np.argsort(q)
    return q[order], motor[order], ratio[order]


def knee_motor_rel(q):
    table_q, table_motor, _ = _knee_table()
    return np.interp(q, table_q, table_motor)


def knee_ratio(q):
    table_q, _, table_ratio = _knee_table()
    return np.interp(q, table_q, table_ratio)


def knee_from_motor_rel(motor):
    table_q, table_motor, _ = _knee_table()
    order = np.argsort(table_motor)  # motor_rel is monotonic in q
    return np.interp(motor, table_motor[order], table_q[order])


class Transmission:
    """`joint_range` (3 x 2, URDF limits) picks which turn of the motor angle is meant:
    the motor reports its angle modulo 2 pi at power-on (RS06 manual 4.2.2) and wraps at
    +-4 pi (4.2.3); every joint's motor-side range is narrower than one turn."""

    def __init__(self, motors_cfg: dict, joint_range: np.ndarray):
        self.direction = np.array([float(motors_cfg[p]["direction"]) for p in PARTS])
        self.offset = np.array([float(motors_cfg[p]["offset_rad"]) for p in PARTS])
        if not np.all(np.abs(self.direction) == 1):
            raise ValueError("motor direction must be +1 or -1")
        self.center_rel = self.motor_rel(np.mean(joint_range, axis=1))

    def ratio(self, q):
        return np.array([1.0, 1.0, knee_ratio(q[2])])

    def motor_rel(self, q):
        """Motor-side angle before offset/direction (identity except the knee)."""
        return np.array([q[0], q[1], knee_motor_rel(q[2])])

    def raw_to_rel(self, raw_pos):
        """Motor-side angles (the knee's crank angle) from the raw ones, without the table:
        past the end of knee_linkage.csv the knee reading saturates, this does not."""
        rel = self.direction * (np.asarray(raw_pos) - self.offset)
        return self.center_rel + (rel - self.center_rel + np.pi) % (2 * np.pi) - np.pi

    def crank_window(self, knee_lo_hi):
        """Crank angle range (low, high) matching the knee range (low, high) [rad]."""
        return np.sort(knee_motor_rel(np.asarray(knee_lo_hi, dtype=float)))

    def to_joint(self, raw_pos, raw_vel, raw_tau):
        rel = self.raw_to_rel(raw_pos)
        q = np.array([rel[0], rel[1], knee_from_motor_rel(rel[2])])
        r = self.ratio(q)
        qd = self.direction * np.asarray(raw_vel) / r
        tau = self.direction * np.asarray(raw_tau) * r
        return q, qd, tau

    def to_motor_torque(self, q, tau_joint):
        return self.direction * np.asarray(tau_joint) / self.ratio(q)

    def to_motor_position(self, q):
        return self.offset + self.direction * self.motor_rel(q)

    def to_motor_frame(self, cmd, q, raw_pos_now) -> np.ndarray:
        """MIT frame fields per motor, rows (position, velocity, kp, kd, torque), for a joint
        Command at the leg state q. The target position is put on the turn the motor
        reports now (raw_pos_now). Through the knee the motor turns r times the joint, so
        joint gains become kp / r^2, kd / r^2 at the motor (tau_joint = r tau_motor)."""
        r = self.ratio(q)
        rel_now = self.raw_to_rel(raw_pos_now)
        pos = np.asarray(raw_pos_now) + self.direction * (self.motor_rel(cmd.q_des) - rel_now)
        vel = self.direction * r * np.asarray(cmd.qd_des)
        tau = self.to_motor_torque(q, cmd.tau_ff)
        return np.stack([pos, vel, np.asarray(cmd.kp) / r**2, np.asarray(cmd.kd) / r**2, tau])

    def from_motor_frame(self, frame, q, raw_pos_now):
        """The joint Command an MIT frame carries (inverse of to_motor_frame), for FakeIO."""
        from robost.leg_test.control import Command

        pos, vel, kp, kd, tau = np.asarray(frame)
        r = self.ratio(q)
        rel = self.raw_to_rel(raw_pos_now) + self.direction * (pos - np.asarray(raw_pos_now))
        q_des = np.array([rel[0], rel[1], knee_from_motor_rel(rel[2])])
        return Command(
            q_des, self.direction * vel / r, self.direction * tau * r, kp * r**2, kd * r**2
        )

    @staticmethod
    def torque_frame(raw_tau, raw_pos) -> np.ndarray:
        """A torque-only MIT frame (kp = kd = 0; the position field carries no command)."""
        zero = np.zeros(3)
        return np.stack(
            [np.asarray(raw_pos, dtype=float), zero, zero, zero, np.asarray(raw_tau, dtype=float)]
        )

    def offsets_for(self, raw_pos, q_ref):
        """Offsets that make the raw angles read as q_ref (calibration pose)."""
        return np.asarray(raw_pos) - self.direction * self.motor_rel(q_ref)
