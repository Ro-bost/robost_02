"""Export the swing test for the C++ real-time loop (cpp/leg_run).

  python -m robost.leg_test.export_cpp                 # -> runs/leg_test/cpp_plan/
  python -m robost.leg_test.export_cpp --output DIR

Writes DIR/model.mjb (the fixed-base leg_test MuJoCo model, the calculator for the
foot kinematics and leg dynamics) and DIR/plan.txt: every config value the loop needs,
the knee linkage table and the swing path with its joint table (IK done here, so the
loop never solves it). One line per entry, `key value value ...`.

The model is a MuJoCo binary: leg_run must link the same MuJoCo version (3.11.0).
Only trajectory.type = swing runs in C++; sine / sweep stay in run_real.

Faster swings without editing the config (staged runs towards the robot's 0.165 s trot
swing; the plan goes to runs/leg_test/cpp_plan_<ms>ms unless --output is given):

  python -m robost.leg_test.export_cpp --swing-s 0.5 --cycles 5 --torque-limit 5 5 5
  python -m robost.leg_test.export_cpp --stages      # the staged set, see STAGES
  python -m robost.leg_test.export_cpp --stages --torque-only   # motor_pd off: cpp_plan_tq_<ms>ms
  python -m robost.leg_test.export_cpp --rate 500 --sequence    # hip, thigh, knee one by one
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from robost.leg_test.control import (
    LIMIT_TOLERANCE,
    Trajectory,
    LOG_DIR,
    PARTS,
    START_SLACK,
    active_mask,
    joint_range,
    load_config,
    soft_range,
    stand_pose,
    with_fixed,
)
from robost.leg_test.leg_model import HOLD_KD, HOLD_KP
from robost.leg_test.swing import MIT_GAIN_MAX, SwingController
from robost.leg_test.transmission import Transmission, _knee_table
from robost.simulation.hardware import JOINT_NAMES, get_hardware


def _line(key: str, values) -> str:
    if isinstance(values, (str, int, float, np.floating, np.integer, bool)):
        values = [values]
    out = []
    for v in np.asarray(values, dtype=object).ravel():
        if isinstance(v, (bool, np.bool_)):
            out.append(str(int(v)))
        elif isinstance(v, str):
            if not v or any(c.isspace() for c in v):
                raise ValueError(f"plan value {v!r} for {key} has spaces")
            out.append(v)
        else:
            out.append(repr(float(v)))
    return f"{key} {' '.join(out)}"


def plan_lines(cfg: dict, controller: SwingController) -> list[str]:
    hw = get_hardware()
    kin, path = controller.kin, controller.path
    idx = kin.idx
    motors = cfg["real"]["motors"]
    knee_q, knee_motor, knee_ratio = _knee_table()
    tr = Transmission(motors, joint_range(cfg))
    leg = idx.leg  # into the 12
    sw = cfg["trajectory"]["swing"]
    cutoff = cfg.get("velocity_filter_hz")
    alpha = 1.0 if not cutoff else 1.0 - np.exp(-2 * np.pi * cutoff / cfg["rate_hz"])
    entries = {
        "leg": cfg["leg"],
        "rate_hz": cfg["rate_hz"],
        "duration_s": cfg["duration_s"],
        "ramp_s": cfg["ramp_s"],
        "blend_s": sw["blend_s"],
        "active": active_mask(cfg),
        "fixed_q": with_fixed(cfg, np.zeros(3)),
        "stand_q": stand_pose(cfg),
        "rows": controller.rows,
        "omega2": controller.omega2,
        "swing_kd": controller.kd,
        "feedforward": bool(controller.feedforward),
        "motor_pd": bool(controller.motor_pd),
        "lead_s": controller.lead,
        "kp": cfg["kp"],
        "kd": cfg["kd"],
        "gravity_comp": bool(cfg["gravity_comp"]),
        "torque_limit": cfg["torque_limit"],
        "target_abort_rad": cfg.get("target_abort_rad", 0.15),
        "velocity_alpha": alpha,
        "limit_margin_rad": cfg["limit_margin_rad"],
        "start_slack_rad": START_SLACK,
        "limit_tolerance_rad": LIMIT_TOLERANCE,
        "soft_range": soft_range(cfg),
        "hard_range": joint_range(cfg),
        "calib_q": with_fixed(cfg, cfg["real"]["calib_pose"]),
        # motors (hip, thigh, calf)
        "channel": cfg["real"]["channel"],
        "motor_id": [int(motors[p]["id"]) for p in PARTS],
        "motor_model": [motors[p]["model"] for p in PARTS],
        "motor_kp_max": [MIT_GAIN_MAX[motors[p]["model"]][0] for p in PARTS],
        "motor_kd_max": [MIT_GAIN_MAX[motors[p]["model"]][1] for p in PARTS],
        "direction": tr.direction,
        "offset_rad": tr.offset,
        "center_rel": tr.center_rel,
        "can_timeout_raw": int(cfg["real"]["can_timeout_raw"] or 0),
        # knee linkage, ascending q
        "knee_q": knee_q,
        "knee_motor_rel": knee_motor,
        "knee_ratio": knee_ratio,
        # MuJoCo calculator: indices into the model, fixed base pose
        "qadr12": idx.qadr,
        "vadr12": idx.vadr,
        "act12": idx.act,
        "leg_index": leg,
        "stand12": idx.stand,
        "foot_site": kin.site,
        "base_R": kin.R,
        "base_pos": kin.base_pos,
        "armature": hw.armatures[:3],  # hip, thigh, calf (calf replaced by 0.012 r^2)
        "knee_rotor_inertia": 0.012,
        # fake leg (--fake): the run_sim plant
        "physics_hz": cfg["sim"]["physics_hz"],
        "action_delay_s": cfg["sim"]["action_delay_s"],
        "hold_kp": HOLD_KP,
        "hold_kd": HOLD_KD,
        "effort_limit": hw.effort_limits[leg],
        "velocity_limit": hw.velocity_limits[leg],
        # swing path
        "p0": path.p0,
        "pf": path.pf,
        "z_apex": path.z_apex,
        "t_swing": path.t_swing,
        "t_return": path.t_return,
        "path_times": path.times,
        "path_q": path.q_table,
        "path_qd": path.qd_table,
        "mode": cfg["trajectory"].get("type", "swing"),
    }
    if entries["mode"] == "sequence":  # joint table after the ramp, 1 ms steps
        traj = Trajectory(cfg, stand_pose(cfg))
        times = np.arange(0.0, traj.length + 1e-9, 0.001)
        targets = [traj.target(t + cfg["ramp_s"]) for t in times]
        entries["seq_times"] = times
        entries["seq_q"] = np.array([q for q, _ in targets])
        entries["seq_qd"] = np.array([qd for _, qd in targets])
    if list(JOINT_NAMES[i] for i in leg) != [f"{cfg['leg']}_{p}_joint" for p in PARTS]:
        raise RuntimeError("leg joint order mismatch")
    return [_line(k, v) for k, v in entries.items()]


# Staged swing speeds: (swing = return time [s], torque_limit hip/thigh/calf [N m]). Limits about 1.3x the peak torque in sim (real run start pose, 4 ms of
# delay; at 0.165 s the knee needs ~16-18 N m).
STAGES = (
    (1.0, (5.0, 4.0, 4.0)),
    (0.5, (5.0, 5.0, 5.0)),
    (0.33, (5.0, 8.0, 8.0)),
    (0.25, (6.0, 10.0, 12.0)),
    (0.165, (8.0, 18.0, 24.0)),
)


def with_swing(cfg: dict, swing_s=None, cycles=None, torque_limit=None, target_abort=None) -> dict:
    """A copy of cfg with the swing / return time, the number of cycles (duration_s =
    ramp_s + blend_s + cycles x period), the torque limit and target_abort_rad replaced."""
    cfg = json.loads(json.dumps(cfg))
    sw = cfg["trajectory"]["swing"]
    if swing_s is not None:
        sw["t_swing"] = sw["t_return"] = float(swing_s)
    if cycles is not None:
        period = sw["t_swing"] + sw["t_return"]
        cfg["duration_s"] = cfg["ramp_s"] + sw["blend_s"] + cycles * period
    if torque_limit is not None:
        cfg["torque_limit"] = [float(v) for v in torque_limit]
    if target_abort is not None:
        cfg["target_abort_rad"] = float(target_abort)
    return cfg


def export(cfg: dict, output: Path) -> Path:
    if cfg["trajectory"].get("type", "sine") not in ("swing", "sequence"):
        raise SystemExit("export_cpp: only trajectory.type swing / sequence run in C++")
    from robost.leg_test.leg_model import GravityModel

    uncalibrated = [
        p
        for p, on in zip(PARTS, active_mask(cfg))
        if on and cfg["real"]["motors"][p]["offset_rad"] == 0.0
    ]
    if uncalibrated:
        print(
            f"WARNING: offset_rad of {', '.join(uncalibrated)} is 0.0 (not calibrated?): run "
            "leg_run --passive / --calibrate, set real.motors, export again before the test"
        )
    controller = SwingController(cfg, GravityModel(cfg))
    output.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(controller.kin.model, str(output / "model.mjb"), None)
    (output / "plan.txt").write_text("\n".join(plan_lines(cfg, controller)) + "\n")
    print(f"Saved {output / 'plan.txt'} and {output / 'model.mjb'} (MuJoCo {mujoco.__version__})")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--swing-s", type=float, help="swing and return time [s]")
    parser.add_argument("--cycles", type=int, help="swing cycles (sets duration_s)")
    parser.add_argument("--torque-limit", type=float, nargs=3, metavar=("HIP", "THIGH", "CALF"))
    parser.add_argument("--target-abort", type=float, help="target_abort_rad [rad]")
    parser.add_argument("--stages", action="store_true", help="export every entry of STAGES")
    parser.add_argument(
        "--torque-only",
        action="store_true",
        help="motor_pd false: kp = kd = 0 in the MIT frames, the host sends the whole torque",
    )
    parser.add_argument(
        "--rate",
        type=float,
        help="control rate [Hz] (sets sim.action_delay_s = 2 / rate, the async state age); "
        "plans go to cpp_plan_r<rate>_...",
    )
    parser.add_argument(
        "--sequence",
        action="store_true",
        help="trajectory.type sequence (hip, thigh, knee one at a time): cpp_plan_..._seq",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    tag = "cpp_plan_"
    if args.rate:
        cfg["rate_hz"] = float(args.rate)
        cfg["sim"]["action_delay_s"] = 2.0 / args.rate
        tag = f"cpp_plan_r{round(args.rate)}_"
    if args.torque_only:
        cfg["motor_pd"] = False
        tag += "tq_"
    if args.sequence:
        cfg["trajectory"]["type"] = "sequence"
        length = Trajectory(cfg, stand_pose(cfg)).length
        cfg["duration_s"] = cfg["ramp_s"] + length + 1.0
        if args.torque_limit:
            cfg["torque_limit"] = [float(v) for v in args.torque_limit]
        export(cfg, args.output or LOG_DIR / f"{tag}seq")
        return
    if args.stages:
        for swing_s, limit in STAGES:
            staged = with_swing(cfg, swing_s, args.cycles or 5, limit, args.target_abort)
            export(staged, LOG_DIR / f"{tag}{round(swing_s * 1000)}ms")
        return
    staged = with_swing(cfg, args.swing_s, args.cycles, args.torque_limit, args.target_abort)
    default = tag.rstrip("_") if args.swing_s is None else f"{tag}{round(args.swing_s * 1000)}ms"
    export(staged, args.output or LOG_DIR / default)


if __name__ == "__main__":
    main()
