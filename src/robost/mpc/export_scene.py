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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    _, model, _ = build_scene(terrain=Terrain("flat"))
    output = args.output or ROOT / "runs" / "mpc" / "scene_flat.mjb"
    output.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(model, str(output), None)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
