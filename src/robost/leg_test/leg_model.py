"""Fixed-base MuJoCo model of the robot for the single-leg test.

The base is welded to the world (the robot hangs on a jig, feet in the air), so
each leg is an independent 3-DOF chain. The tested leg's active joints are driven
by the shared controller; its inactive joints (config fixed_q) and the other
three legs are held in place. The same model gives
the gravity torque the controller compensates, on both the sim and the real side.
"""

from __future__ import annotations

from collections import deque

import mujoco
import numpy as np

from robost.leg_test.control import (
    ZERO_COMMAND,
    Command,
    active_mask,
    joint_names,
    stand_pose,
    with_fixed,
)
from robost.simulation.hardware import JOINT_NAMES, get_hardware, update_reflected_inertia
from robost.simulation.model import robot_spec

HOLD_KP, HOLD_KD = 60.0, 2.0  # other legs, sim only


def build_model(cfg: dict) -> mujoco.MjModel:
    hardware = get_hardware()
    spec = robot_spec(floating=False)
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.radians(cfg["base_rpy_deg"]), "xyz")
    spec.body("base").quat = quat
    # With the base welded to the world, MuJoCo's parent filter no longer drops base-hip
    # contacts (the base's weld body is the world), and the hip cages touch the base's roll
    # modules at every angle: their friction held a driven hip in place. The floating
    # robot filters these pairs; do the same here.
    for leg in ("FR", "FL", "RR", "RL"):
        spec.add_exclude(bodyname1="base", bodyname2=f"{leg}_hip")
    # Tested leg's joint friction / damping; null keeps the URDF value (0.02 / 0.05).
    for name, friction, damping in zip(
        joint_names(cfg), cfg["sim"]["joint_friction"], cfg["sim"]["joint_damping"]
    ):
        if friction is not None:
            spec.joint(name).frictionloss = friction
        if damping is not None:
            spec.joint(name).damping = [damping, 0.0, 0.0]  # per-DOF array; a hinge uses [0]
    for name, limit in zip(JOINT_NAMES, hardware.effort_limits):
        spec.add_actuator(
            name=name + "_motor",
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            gainprm=[1.0] + [0.0] * 9,
            ctrllimited=True,
            ctrlrange=(-limit, limit),
            forcelimited=True,
            forcerange=(-limit, limit),
        )
    model = spec.compile()
    model.opt.timestep = 1.0 / cfg["sim"]["physics_hz"]
    return model


class _Indices:
    def __init__(self, model: mujoco.MjModel, cfg: dict):
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.vadr = np.array([model.joint(n).dofadr[0] for n in JOINT_NAMES])
        self.act = np.array([model.actuator(n + "_motor").id for n in JOINT_NAMES])
        self.leg = np.array([JOINT_NAMES.index(n) for n in joint_names(cfg)])  # into the 12
        self.stand = np.array([get_hardware().standing_joint_positions[n] for n in JOINT_NAMES])


class GravityModel:
    """Gravity torque on the tested leg's joints at angles q (base on the jig)."""

    def __init__(self, cfg: dict, model: mujoco.MjModel | None = None):
        self.model = model or build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.idx = _Indices(self.model, cfg)
        self.data.qpos[self.idx.qadr] = self.idx.stand

    def __call__(self, q: np.ndarray) -> np.ndarray:
        self.data.qpos[self.idx.qadr[self.idx.leg]] = q
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.data.qfrc_bias[self.idx.vadr[self.idx.leg]].copy()


class LegSim:
    """The tested leg in MuJoCo, stepped once per control tick.

    Like the C++ ActuatorModel: the knee's reflected rotor inertia follows the
    linkage ratio, and the torque is clipped to the motor envelope. A command
    reaches the joint `action_delay_s` after it is sent (CAN latency). The motor's
    own PD (Command.kp / kd) then runs on the current state every physics step.
    """

    def __init__(self, cfg: dict, q0: np.ndarray):
        self.model = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.idx = _Indices(self.model, cfg)
        self.hardware = get_hardware()
        self.period = 1.0 / cfg["rate_hz"]
        self._t_next = 0.0  # end of the current control period
        delay = round(cfg["sim"]["action_delay_s"] * cfg["sim"]["physics_hz"])
        self._pending = deque([ZERO_COMMAND] * delay)
        self.active = active_mask(cfg)
        q0 = with_fixed(cfg, q0)
        self.hold = self.idx.stand.copy()  # sim-only hold: other legs, inactive joints
        self.hold[self.idx.leg] = q0
        self.data.qpos[self.idx.qadr] = self.hold
        mujoco.mj_forward(self.model, self.data)
        self.tau_applied = np.zeros(3)

    @property
    def time(self) -> float:
        return self.data.time

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        leg = self.idx.leg
        return (
            self.data.qpos[self.idx.qadr[leg]].copy(),
            self.data.qvel[self.idx.vadr[leg]].copy(),
        )

    def step(self, cmd: Command | np.ndarray) -> None:
        """Advance one control period with `cmd` on the tested leg (a bare torque array
        means torque only).

        The number of physics steps per period follows the clock, so a rate that does not
        divide physics_hz (e.g. 350 Hz) keeps sim time and control time together.
        """
        m, d, idx = self.model, self.data, self.idx
        if not isinstance(cmd, Command):
            cmd = Command.torque_only(np.zeros(3), np.zeros(3), np.asarray(cmd, dtype=float))
        self._t_next += self.period
        steps = max(1, round((self._t_next - d.time) / m.opt.timestep))
        applied = []
        for _ in range(steps):
            self._pending.append(cmd)
            q, qd = d.qpos[idx.qadr], d.qvel[idx.vadr]
            tau_leg = self._pending.popleft().torque(q[idx.leg], qd[idx.leg])
            tau = HOLD_KP * (self.hold - q) - HOLD_KD * qd
            envelope = self.hardware.torque_envelope(q, qd)[idx.leg]
            leg = np.where(self.active, np.clip(tau_leg, -envelope, envelope), 0.0)
            driven = idx.leg[self.active]
            tau[driven] = leg[self.active]
            d.ctrl[idx.act] = tau
            d.qfrc_applied[idx.vadr] = -update_reflected_inertia(m, d, self.hardware)
            mujoco.mj_step(m, d)
            applied.append(leg)
        self.tau_applied = np.mean(applied, axis=0)


def initial_pose(cfg: dict, init_log: dict | None) -> np.ndarray:
    """Start where the real run started, so both sides follow the same ramp."""
    if init_log is None:
        return stand_pose(cfg)
    return np.array([init_log[f"q_{part}"][0] for part in ("hip", "thigh", "calf")])
