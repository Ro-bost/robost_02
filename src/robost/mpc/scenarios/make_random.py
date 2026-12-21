#!/usr/bin/env python3
"""Write a gamepad-like random command script (CSV for rs06_mpc --cmd-script).

Each stick axis follows a low-pass filtered random signal: it holds for a random time,
then moves to a new random target (often zero, as a thumb released), and the output is
smoothed like a thumb moving the stick. Values are clipped to the limits and a small
deadzone snaps near-zero values to 0.
"""

import argparse
from pathlib import Path

import numpy as np


def make(seed, duration, vx_max, vy_max, wz_max, dt=0.1, tau=0.3):
    rng = np.random.default_rng(seed)
    limits = np.array([vx_max, vy_max, wz_max])
    zero_prob = np.array([0.25, 0.5, 0.4])  # vy and yaw are released more often
    target = np.zeros(3)
    value = np.zeros(3)
    hold = np.zeros(3)
    rows = [(0.0, 0.0, 0.0, 0.0)]
    t = 2.0  # stand still for the first 2 s of the gait
    alpha = dt / (tau + dt)
    while t < duration:
        for i in range(3):
            hold[i] -= dt
            if hold[i] <= 0:
                hold[i] = rng.uniform(0.8, 3.0)
                target[i] = 0.0 if rng.random() < zero_prob[i] else rng.uniform(-1, 1) * limits[i]
        value += alpha * (target - value)
        out = np.where(np.abs(value) < 0.05 * limits, 0.0, value)
        rows.append((round(t, 2), *np.round(out, 3)))
        t += dt
    rows.append((round(t, 2), 0.0, 0.0, 0.0))
    # Drop rows that repeat the previous command.
    kept = [rows[0]]
    for r in rows[1:]:
        if r[1:] != kept[-1][1:]:
            kept.append(r)
    return kept


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=30.0, help="[s] of commands")
    parser.add_argument("--vx-max", type=float, default=0.6)
    parser.add_argument("--vy-max", type=float, default=0.3)
    parser.add_argument("--wz-max", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    rows = make(args.seed, args.duration, args.vx_max, args.vy_max, args.wz_max)
    output = args.output or Path(__file__).parent / f"random_seed{args.seed}.csv"
    with output.open("w") as f:
        f.write(
            f"# Gamepad-like random commands: seed {args.seed}, limits vx {args.vx_max} "
            f"vy {args.vy_max} yaw {args.wz_max} (make_random.py)\n"
        )
        f.write("t,vx,vy,yaw_rate\n")
        for r in rows:
            f.write(",".join(f"{v:g}" for v in r) + "\n")
    print(f"Saved {output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
