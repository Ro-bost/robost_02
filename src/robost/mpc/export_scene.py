#!/usr/bin/env python3
"""Export the RS06 MuJoCo scene (robot + flat ground + torque motors) for the C++ MPC.

Reuses robost.cli.scene.build_scene, so the C++ side sees exactly the same
robot, effort limits and "stand" keyframe as the Python tools.
"""

import argparse
from pathlib import Path

import mujoco

from robost.cli.scene import build_scene
from robost.paths import ROOT
from robost.simulation.terrain import Terrain


def add_hip_motor_mass(spec, extra_kg):
    """Weld a point-like mass (a 4 cm radius, 5 cm long cylinder) to the base at each roll joint:
    the roll motor's housing is part of the base, its output turns the hip link."""
    base = spec.body("base")
    r, h = 0.04, 0.05
    ixx = 0.5 * extra_kg * r * r  # roll axis along x
    iyy = extra_kg * (3 * r * r + h * h) / 12
    for leg in ("FR", "FL", "RR", "RL"):
        hip = spec.body(f"{leg}_hip")
        # The roll axis runs along x through the hip frame; the RS02 housing sits at
        # x = +-180.5 mm (assets/robost_hw/README.md), inboard of the hip frame.
        pos = (0.1805 if hip.pos[0] > 0 else -0.1805, hip.pos[1], hip.pos[2])
        body = base.add_body(name=f"{leg}_hip_motor_extra", pos=pos)
        body.mass = extra_kg
        body.ipos = (0.0, 0.0, 0.0)
        body.inertia = (ixx, iyy, iyy)
        body.explicitinertial = True
    return spec.compile()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--hip-motor-extra-kg",
        type=float,
        default=0.0,
        help="what-if: add this mass at each hip (roll) motor housing on the base, e.g. "
        "0.216 for an RS06 (621 g) in place of the RS02 (405 g)",
    )
    args = parser.parse_args(argv)
    spec, model, _ = build_scene(terrain=Terrain("flat"))
    if args.hip_motor_extra_kg:
        model = add_hip_motor_mass(spec, args.hip_motor_extra_kg)
    output = args.output or ROOT / "runs" / "mpc" / "scene_flat.mjb"
    output.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(model, str(output), None)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
