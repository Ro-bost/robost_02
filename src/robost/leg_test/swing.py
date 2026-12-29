"""The robot's swing-leg controller on the test leg, slowed down (trajectory.type = swing).

The joint log columns q_des / qd_des hold the IK of the foot reference.

Ported from the C++ MPC so the hanging leg runs the same swing as the walking robot:

  path        LevelSwing (mpc/include/robost_mpc/swing.hpp): quintic Bezier in x, z up to
              the apex and back down, zero end velocity and acceleration; the touchdown
              point is touchdown_depth below the liftoff height.
  controller  locomotion_controller.cpp (Di Carlo et al. eq. 1-3), body frame:
              tau = J^T [Kp (p_ref - p) + Kd (v_ref - v) + Lambda (a_ref - J_dot qd)] + bias
              with Lambda = (J M^-1 J^T)^-1 and Kp = omega^2 diag(Lambda).

With the hip fixed (config active) the foot moves in the leg's x-z plane and only those
two rows are controlled; with the hip active all three rows are, and the foot is held at
its standing y. After each swing the foot returns along the ground line (the stance stroke
seen from the body) and the next swing starts.

motor_pd: the swing law's stiffness and damping, mapped to the joints (J^T Kp J and
J^T Kd J), go to the motors as MIT kp / kd for their diagonal; the host sends the rest
(off-diagonal terms, the Cartesian nonlinearity, feedforward, bias) as tau_ff. With no
delay the torque equals the host-only law; with delay the motor's part acts on the
current state (real_20261104_002338: ~5 ms of loop delay left damping ratio ~0.2).
"""

from __future__ import annotations

import mujoco
import numpy as np

from robost.leg_test.control import (
    Command,
    JointPd,
    Trajectory,
    active_mask,
    stand_pose,
    with_fixed,
)
from robost.leg_test.leg_model import _Indices, build_model
from robost.simulation.hardware import get_hardware, update_reflected_inertia

PLANE = [0, 2]  # x, z rows of the foot Jacobian (hip fixed)
SPACE = [0, 1, 2]  # all three rows (hip active)
# MIT frame gain ranges at the motor (manuals; the SDK table has the same): kp, kd max.
MIT_GAIN_MAX = {"rs-02": (500.0, 5.0), "rs-06": (5000.0, 100.0)}


def foot_rows(cfg: dict) -> list[int]:
    """Rows of the foot position the swing controls: x, z, plus y when the hip moves."""
    return SPACE if active_mask(cfg)[0] else PLANE


def joint_gain_max(cfg: dict, ratio) -> tuple[np.ndarray, np.ndarray]:
    """Largest joint kp / kd an MIT frame can carry (motor range times r^2)."""
    motors = cfg["real"]["motors"]
    gain = np.array([MIT_GAIN_MAX[motors[p]["model"]] for p in ("hip", "thigh", "calf")])
    r2 = np.asarray(ratio, dtype=float) ** 2
    return gain[:, 0] * r2, gain[:, 1] * r2


def smooth(s: float):
    """Quintic 0,0,0,1,1,1 Bezier: value, d/ds, d2/ds2 (swing.hpp Smooth)."""
    u = 1.0 - s
    return s**3 * (10 - 15 * s + 6 * s**2), 30 * s**2 * u**2, 60 * s * u * (1 - 2 * s)


def level_swing(p0, pf, z_apex: float, p: float, t_swing: float):
    """Foot position, velocity, acceleration at swing progress p (swing.hpp LevelSwing)."""
    b, db, ddb = smooth(p)
    pos, vel, acc = p0 + (pf - p0) * b, (pf - p0) * db / t_swing, (pf - p0) * ddb / t_swing**2
    rising = p < 0.5
    z_from, z_to = (p0[2], z_apex) if rising else (z_apex, pf[2])
    b, db, ddb = smooth(2 * p if rising else 2 * p - 1)
    pos[2] = z_from + (z_to - z_from) * b
    vel[2] = (z_to - z_from) * db * 2 / t_swing
    acc[2] = (z_to - z_from) * ddb * 4 / t_swing**2
    return pos, vel, acc


class LegKinematics:
    """Foot kinematics and leg dynamics of the tested leg from the MuJoCo model, body frame.

    Used as a calculator on both sides (the real leg's angles go in). The knee's rotor
    inertia follows the linkage ratio, as in the simulation.
    """

    def __init__(self, cfg: dict):
        self.model = build_model(cfg)
        self.data = mujoco.MjData(self.model)
        self.idx = _Indices(self.model, cfg)
        self.hardware = get_hardware()
        self.site = self.model.site(cfg["leg"]).id
        self.data.qpos[self.idx.qadr] = self.idx.stand
        mujoco.mj_kinematics(self.model, self.data)
        base = self.model.body("base").id
        self.R = self.data.xmat[base].reshape(3, 3).copy()  # base -> world, fixed
        self.base_pos = self.data.xpos[base].copy()
        self._jacp = np.zeros((3, self.model.nv))
        self._jdot = np.zeros((3, self.model.nv))
        self._M = np.zeros((self.model.nv, self.model.nv))

    def update(self, q, qd):
        """(foot, J, J_dot qd, M, bias) of the leg, body frame, joints in hip/thigh/calf order."""
        m, d, leg = self.model, self.data, self.idx.leg
        dof = self.idx.vadr[leg]
        d.qpos[self.idx.qadr[leg]] = q
        d.qvel[:] = 0.0
        d.qvel[dof] = qd
        update_reflected_inertia(m, d, self.hardware)  # sets the knee armature for q
        mujoco.mj_forward(m, d)
        foot = self.R.T @ (d.site_xpos[self.site] - self.base_pos)
        mujoco.mj_jacSite(m, d, self._jacp, None, self.site)
        mujoco.mj_jacDot(m, d, self._jdot, None, d.site_xpos[self.site], m.site_bodyid[self.site])
        mujoco.mj_fullM(m, d, self._M)
        J = self.R.T @ self._jacp[:, dof]
        jdot_qd = self.R.T @ (self._jdot[:, dof] @ qd)
        return foot, J, jdot_qd, self._M[np.ix_(dof, dof)].copy(), d.qfrc_bias[dof].copy()

    def ratio(self, q) -> np.ndarray:
        """d(motor angle) / d(joint angle) per joint (the knee through its linkage)."""
        return np.array([1.0, 1.0, float(self.hardware.knee_ratio(q[2]))])

    def ik(self, foot, q_guess, active, rows=PLANE):
        """Joint angles of the active joints that put the foot at `foot` in the given rows."""
        q = np.array(q_guess, dtype=float)
        for _ in range(50):
            p, J, *_ = self.update(q, np.zeros(3))
            err = (foot - p)[rows]
            if np.linalg.norm(err) < 1e-7:
                break
            Ja = J[np.ix_(rows, active)]
            q[active] += np.linalg.solve(Ja.T @ Ja + 1e-9 * np.eye(len(active)), Ja.T @ err)
        return q


class SwingPath:
    """Repeating swing + return stroke of the foot, body frame, starting at the liftoff point.

    Also tabulates the joint angles along it (IK), for the ramp target and the log.
    """

    def __init__(self, cfg: dict, kin: LegKinematics):
        sw = cfg["trajectory"]["swing"]
        self.active = np.flatnonzero(active_mask(cfg))
        self.rows = foot_rows(cfg)
        stand = stand_pose(cfg)
        foot_stand, *_ = kin.update(stand, np.zeros(3))
        half = np.array([sw["step_length"] / 2, 0.0, 0.0])
        self.p0 = foot_stand - half  # liftoff, behind the standing foot
        self.pf = foot_stand + half - np.array([0.0, 0.0, sw["touchdown_depth"]])
        self.z_apex = max(self.p0[2], self.pf[2]) + sw["height"]
        self.t_swing, self.t_return = sw["t_swing"], sw["t_return"]
        self.period = self.t_swing + self.t_return
        self.times = np.arange(0.0, self.period + 1e-9, 0.005)
        q, table = stand, []
        for t in self.times:
            q = kin.ik(self.foot(t)[0], q, self.active, self.rows)
            table.append(q)
        self.q_table = np.array(table)
        self.qd_table = np.gradient(self.q_table, self.times, axis=0)

    def foot(self, t: float):
        t = t % self.period
        if t < self.t_swing:
            return level_swing(self.p0, self.pf, self.z_apex, t / self.t_swing, self.t_swing)
        b, db, ddb = smooth((t - self.t_swing) / self.t_return)  # back along the ground
        d = self.p0 - self.pf
        return self.pf + d * b, d * db / self.t_return, d * ddb / self.t_return**2

    def joints(self, t: float):
        t = t % self.period
        q = np.array([np.interp(t, self.times, self.q_table[:, j]) for j in range(3)])
        qd = np.array([np.interp(t, self.times, self.qd_table[:, j]) for j in range(3)])
        return q, qd


class SwingController:
    """Joint PD to the liftoff pose, a hand-over there, then the robot's swing controller.

      [0, ramp_s)                 joint PD from the start pose to the liftoff pose
      [ramp_s, ramp_s + blend_s)  hold the liftoff point; torque fades from the joint PD
                                  to the swing controller (a hard switch kicks the leg:
                                  the joint PD leaves ~0.01 rad against friction)
      after                       swing / return cycles with the swing controller

    The swing controller is not used from the start pose: with the hip fixed and the
    knee at its extension stop, the leg's x inertia Lambda_xx reaches ~1.75 kg (the knee
    rotor behind its linkage), so Kp = omega^2 Lambda is ~5x the 1500 N/m of the
    standing design, and with 200 Hz and one period of delay it oscillates.
    """

    def __init__(self, cfg: dict, gravity):
        sw = cfg["trajectory"]["swing"]
        self.kin = LegKinematics(cfg)
        self.path = SwingPath(cfg, self.kin)
        self.joint_pd = JointPd(cfg, gravity)
        self.ramp, self.blend = cfg["ramp_s"], sw["blend_s"]
        self.rows = foot_rows(cfg)
        self.omega2 = np.array(sw["omega"])[self.rows] ** 2
        self.kd = np.array(sw["kd"])[self.rows]
        self.feedforward = sw["feedforward"]
        self.active = self.path.active
        self.limit = np.array(cfg["torque_limit"]) * active_mask(cfg)
        self.motor_pd = bool(cfg.get("motor_pd", False))
        # The motor holds a frame's target until the next one, from about one delay after
        # it is sent: aim it at the middle of that window, or its kp drags on the motion.
        self.lead = cfg["sim"]["action_delay_s"] + 0.5 / cfg["rate_hz"]
        self.cfg = cfg

    def start(self, q0):
        self.q0 = with_fixed(self.cfg, q0)
        self.q_lift = self.path.joints(0.0)[0]

    def __call__(self, t: float, q, qd) -> Command:
        if t < self.ramp:
            x = max(t, 0.0) / self.ramp
            s, ds = 3 * x**2 - 2 * x**3, (6 * x - 6 * x**2) / self.ramp
            q_des = self.q0 + s * (self.q_lift - self.q0)
            qd_des = ds * (self.q_lift - self.q0)
            return self.joint_pd.command(q, qd, q_des, qd_des)
        tp = t - self.ramp - self.blend
        if tp < 0.0:  # hand-over at the liftoff point
            q_des, qd_des = self.q_lift, np.zeros(3)
            w = smooth((t - self.ramp) / self.blend)[0]
            joint = self.joint_pd.command(q, qd, q_des, qd_des)
            swing = self._swing(q, qd, self.path.p0, np.zeros(3), np.zeros(3), q_des, qd_des)
            return Command.blend(joint, swing, w).clipped(q, qd, self.limit)
        p_ref, v_ref, a_ref = self.path.foot(tp)
        q_des, qd_des = self.path.joints(tp)
        return self._swing(
            q, qd, p_ref, v_ref, a_ref, q_des, qd_des, self.path.joints(tp + self.lead)
        )

    def _swing(self, q, qd, p_ref, v_ref, a_ref, q_des, qd_des, target=None) -> Command:
        """locomotion_controller.cpp swing law in the leg's x-z plane, clipped.

        q_des / qd_des (the IK of p_ref / v_ref) anchor the motor's share of it: the host
        takes out the motor's part at its own state, and the motor gets `target`, the
        reference `lead` ahead (default: q_des / qd_des), for the time it applies the frame."""
        foot, J, jdot_qd, M, bias = self.kin.update(q, qd)
        a, rows = self.active, self.rows
        Jp = J[np.ix_(rows, a)]
        lam = np.linalg.inv(Jp @ np.linalg.solve(M[np.ix_(a, a)], Jp.T))
        kp = self.omega2 * np.diag(lam)
        force = kp * (p_ref - foot)[rows] + self.kd * (v_ref[rows] - Jp @ qd[a])
        if self.feedforward:
            force = force + lam @ (a_ref - jdot_qd)[rows]
        tau = np.zeros(3)
        tau[a] = Jp.T @ force + bias[a]
        if not self.motor_pd:
            return Command.torque_only(q_des, qd_des, tau).clipped(q, qd, self.limit)
        kp_joint, kd_joint = np.zeros(3), np.zeros(3)
        kp_joint[a] = np.diag(Jp.T @ np.diag(kp) @ Jp)
        kd_joint[a] = np.diag(Jp.T @ np.diag(self.kd) @ Jp)
        # The motor clips kp / kd to its MIT range (rs-02: kd 5); keep the motor's share
        # within it, so the rest stays in the host's tau_ff.
        kp_max, kd_max = joint_gain_max(self.cfg, self.kin.ratio(q))
        kp_joint, kd_joint = np.minimum(kp_joint, kp_max), np.minimum(kd_joint, kd_max)
        motor_part = kp_joint * (q_des - q) + kd_joint * (qd_des - qd)
        q_target, qd_target = target if target is not None else (q_des, qd_des)
        cmd = Command(
            np.asarray(q_target), np.asarray(qd_target), tau - motor_part, kp_joint, kd_joint
        )
        return cmd.clipped(q, qd, self.limit)


class JointController:
    """Joint-space trajectory (sine / sweep) with the joint PD."""

    def __init__(self, cfg: dict, gravity):
        self.cfg = cfg
        self.pd = JointPd(cfg, gravity)

    def start(self, q0):
        self.traj = Trajectory(self.cfg, q0)

    def __call__(self, t: float, q, qd) -> Command:
        q_des, qd_des = self.traj(t)
        return self.pd.command(q, qd, q_des, qd_des)


def make_controller(cfg: dict, gravity):
    """The controller for trajectory.type; build it before enabling the motors (slow)."""
    if cfg["trajectory"].get("type", "sine") == "swing":
        return SwingController(cfg, gravity)
    return JointController(cfg, gravity)
