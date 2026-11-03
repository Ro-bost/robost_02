"""Overlay a real and a sim single-leg log; print RMS differences.

python -m robost.leg_test.compare runs/leg_test/real.csv runs/leg_test/sim.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robost.leg_test.control import LOG_DIR, PARTS, load_config, log_triplet, read_log

ROWS = (("q", "angle [rad]"), ("qd", "speed [rad/s]"), ("tau_cmd", "torque cmd [N m]"))


def resample(log: dict, t: np.ndarray, name: str) -> np.ndarray:
    values = log_triplet(log, name)
    return np.stack([np.interp(t, log["t"], values[:, j]) for j in range(3)], axis=1)


def summary(a: dict, b: dict) -> dict[str, np.ndarray]:
    """RMS of (b - a) per joint on a's time grid, over the time both logs cover."""
    t = a["t"][a["t"] <= b["t"][-1]]
    return {
        name: np.sqrt(np.mean((resample(b, t, name) - resample(a, t, name)) ** 2, axis=0))
        for name in ("q", "qd", "tau_cmd")
    }


def plot(a: dict, b: dict, labels, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(ROWS), 3, figsize=(15, 9), sharex=True)
    for row, (name, ylabel) in enumerate(ROWS):
        for j, part in enumerate(PARTS):
            ax = axes[row, j]
            if name == "q":
                ax.plot(a["t"], a[f"q_des_{part}"], color="0.6", ls="--", lw=1, label="target")
            ax.plot(a["t"], a[f"{name}_{part}"], lw=1.2, label=labels[0])
            ax.plot(b["t"], b[f"{name}_{part}"], lw=1.2, label=labels[1])
            if row == 0:
                ax.set_title(part)
            if j == 0:
                ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    axes[0, 0].legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    print(f"Saved {output}")


def foot_paths(logs, cfg):
    """Foot (body frame, x and z) of each log's measured and reference joint angles."""
    from robost.leg_test.swing import LegKinematics

    kin = LegKinematics(cfg)

    def feet(q):
        return np.array([kin.update(qi, np.zeros(3))[0] for qi in q])[:, [0, 2]]

    return [(feet(log_triplet(log, "q")), feet(log_triplet(log, "q_des"))) for log in logs]


def plot_feet(a, b, labels, cfg, output: Path):
    """Swing test: foot path in the x-z plane and foot error against the reference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = foot_paths((a, b), cfg)
    fig, (ax_p, ax_e) = plt.subplots(1, 2, figsize=(14, 5))
    ax_p.plot(*paths[0][1].T * 1e3, color="0.6", ls="--", lw=1, label="reference")
    for (foot, ref), log, label in zip(paths, (a, b), labels):
        ax_p.plot(*foot.T * 1e3, lw=1.2, label=label)
        err = np.linalg.norm(foot - ref, axis=1) * 1e3
        ax_e.plot(log["t"], err, lw=1, label=label)
        swing = log["t"] >= cfg["ramp_s"] + cfg["trajectory"]["swing"]["blend_s"]
        rms = np.sqrt(np.mean(err[swing] ** 2))
        print(
            f"  foot error after hand-over, {label}: rms {rms:.2f} mm, max {err[swing].max():.2f} mm"
        )
    ax_p.set(xlabel="foot x [mm] (forward)", ylabel="foot z [mm]", title="foot path (body frame)")
    ax_p.set_aspect("equal")
    ax_e.set(xlabel="t [s]", ylabel="|foot - reference| [mm]", title="foot error")
    for ax in (ax_p, ax_e):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=120)
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("first", type=Path, help="usually the real log")
    parser.add_argument("second", type=Path, help="usually the sim log")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=LOG_DIR / "compare.png")
    args = parser.parse_args(argv)
    a, b = read_log(args.first), read_log(args.second)
    labels = (args.first.stem, args.second.stem)
    print(f"RMS difference {labels[1]} - {labels[0]}:      hip    thigh     calf")
    for name, rms in summary(a, b).items():
        print(f"  {name:8s} {rms[0]:8.4f} {rms[1]:8.4f} {rms[2]:8.4f}")
    plot(a, b, labels, args.output)
    cfg = load_config(args.config)
    if cfg["trajectory"].get("type") == "swing":
        plot_feet(a, b, labels, cfg, args.output.with_name(args.output.stem + "_foot.png"))


if __name__ == "__main__":
    main()
