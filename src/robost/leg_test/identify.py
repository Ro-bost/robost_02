"""Gravity and friction of the swept joint from sweep logs (trajectory.type = sweep).

  python -m robost.leg_test.identify runs/leg_test/real_<time>.csv [runs/leg_test/sim_<time>.csv]

At constant slow speed the joint torque is the holding (gravity) torque plus friction,
which opposes the motion. Per angle bin, with the sweep direction from the target speed:

  gravity  = (tau_up + tau_down) / 2     compared with the model's gravity torque
  friction = (tau_up - tau_down) / 2

The model gravity uses each bin's mean measured pose (incl. the held joint).

Bins follow the target angle, not the measured one: a real joint sticks and slips
(steps of ~0.04 rad), and measured-angle bins near that size alternately catch the
stuck and the slipping part. A target bin spans a fixed time, several stick-slip cycles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robost.leg_test.control import LOG_DIR, PARTS, load_config, log_triplet, read_log
from robost.leg_test.leg_model import GravityModel

BIN = 0.1  # [rad] of target angle: 1 s at 0.1 rad/s
END_TRIM = 0.05  # [rad] target this close to a reversal is dropped (stick at the turn)


def identify(log: dict, gravity: GravityModel, ramp_s: float, torque: str = "tau_cmd"):
    """Rows (angle, gravity, friction, model gravity, samples) for the swept joint.

    The ramp from the start pose (first ramp_s) is left out: it accelerates, and it can
    move another joint faster than the sweep does.
    """
    q, q_des, qd_des, tau = (log_triplet(log, k) for k in ("q", "q_des", "qd_des", torque))
    sweeping = log["t"] >= ramp_s
    joint = int(np.argmax(np.abs(qd_des[sweeping]).max(axis=0)))
    up = sweeping & (qd_des[:, joint] > 0)
    down = sweeping & (qd_des[:, joint] < 0)
    if not up.any() or not down.any():
        raise SystemExit("no sweep in this log: run with trajectory.type = sweep")
    target = q_des[:, joint]
    swept = target[up | down]
    edges = np.arange(swept.min() + END_TRIM, swept.max() - END_TRIM - BIN / 2, BIN)
    rows = []
    for lo in edges:
        inside = (target >= lo) & (target < lo + BIN)
        t_up, t_down = tau[inside & up, joint], tau[inside & down, joint]
        if len(t_up) < 5 or len(t_down) < 5:
            continue
        pose = q[inside & (up | down)].mean(axis=0)
        model = gravity(pose)[joint]
        g, f = (t_up.mean() + t_down.mean()) / 2, (t_up.mean() - t_down.mean()) / 2
        rows.append((pose[joint], g, f, model, inside.sum()))
    return PARTS[joint], np.array(rows)


def report(name: str, part: str, rows: np.ndarray):
    angle, g, f, model = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    print(f"\n{name}  ({part}, {len(rows)} bins)")
    print("   angle   gravity   model   diff   friction")
    for a, gi, mi, fi in zip(angle, g, model, f):
        print(f"  {a:+.3f}   {gi:+.3f}   {mi:+.3f}  {gi - mi:+.3f}   {fi:+.3f}")
    scale, offset = np.polyfit(model, g, 1)
    print(f"  mean gravity diff (measured - model) {np.mean(g - model):+.3f} N m")
    print(f"  fit: measured = {scale:.2f} x model {offset:+.3f} N m")
    print(f"  friction mean {np.mean(f):.3f} N m (min {f.min():.3f}, max {f.max():.3f})")


def plot(results, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_g, ax_f) = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (name, part, rows) in enumerate(results):
        ax_g.plot(rows[:, 0], rows[:, 1], "o-", ms=3, label=f"{name} measured")
        if i == 0:
            ax_g.plot(rows[:, 0], rows[:, 3], "k--", label="model")
        ax_f.plot(rows[:, 0], rows[:, 2], "o-", ms=3, label=name)
    part = results[0][1]
    ax_g.set(xlabel=f"{part} angle [rad]", ylabel="holding torque [N m]", title="gravity")
    ax_f.set(xlabel=f"{part} angle [rad]", ylabel="torque [N m]", title="friction")
    for ax in (ax_g, ax_f):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"\nSaved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--torque",
        choices=("tau_cmd", "tau_meas"),
        default="tau_cmd",
        help="commanded torque, or the motor's own estimate (real logs)",
    )
    parser.add_argument("--output", type=Path, default=LOG_DIR / "identify.png")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    gravity = GravityModel(cfg)
    results = []
    for path in args.logs:
        part, rows = identify(read_log(path), gravity, cfg["ramp_s"], args.torque)
        report(path.stem, part, rows)
        results.append((path.stem, part, rows))
    plot(results, args.output)


if __name__ == "__main__":
    main()
