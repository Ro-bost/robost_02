"""Single-leg test in MuJoCo, same trajectory and controller as run_real.

python -m robost.leg_test.run_sim                     # start at the standing pose
python -m robost.leg_test.run_sim --init-log runs/leg_test/real_<time>.csv   # start like the real run
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from robost.leg_test.control import (
    LOG_DIR,
    Log,
    SaturationGuard,
    VelocityFilter,
    active_mask,
    load_config,
    read_log,
    safe_range,
)
from robost.leg_test.leg_model import GravityModel, LegSim, initial_pose
from robost.leg_test.swing import make_controller


def run(cfg: dict, output: Path, init_log: dict | None = None) -> Path:
    sim = LegSim(cfg, initial_pose(cfg, init_log))
    controller = make_controller(cfg, GravityModel(cfg, sim.model))
    controller.start(sim.state()[0])
    lo_hi = safe_range(cfg, sim.state()[0])
    guard = SaturationGuard(cfg)
    speed_filter = VelocityFilter(cfg)
    active = active_mask(cfg)
    target_abort = cfg.get("target_abort_rad", 0.15)
    period = 1.0 / cfg["rate_hz"]
    log = Log(output)
    try:
        for k in range(round(cfg["duration_s"] * cfg["rate_hz"])):
            t = k * period
            q, qd = sim.state()
            if np.any(q < lo_hi[:, 0]) or np.any(q > lo_hi[:, 1]):
                print(
                    f"t={t:.3f} s: joint left the safe range, q={np.round(q, 3)} (real run would abort)"
                )
                break
            # The controller sees the filtered speed; the log keeps the measured one.
            qd_seen = speed_filter(qd)
            cmd = controller(t, q, qd_seen)
            far = np.abs(cmd.q_des - q) * (cmd.kp > 0)
            if np.any(far[active] > target_abort):
                print(
                    f"t={t:.3f} s: motor target {np.round(far, 3)} rad from the leg "
                    f"> {target_abort} (real run would abort)"
                )
                break
            tau = cmd.torque(q, qd_seen)  # with motor_pd: the motor's torque at this instant
            log.write(t, period, cmd.q_des, cmd.qd_des, q, qd, tau, sim.tau_applied)
            if guard(tau):
                print(
                    f"t={t:.3f} s: torque at the limit for half of the last 0.1 s (real run would abort)"
                )
                break
            sim.step(cmd)
    finally:
        log.close()
    print(f"Saved {output}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--init-log", type=Path, help="real log whose first sample gives the start pose"
    )
    parser.add_argument("--output", type=Path, help="default: the init log's name with sim_")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    output = args.output or LOG_DIR / "sim.csv"
    if args.init_log and not args.output:  # real_20261102_221500.csv -> sim_20261102_221500.csv
        output = args.init_log.with_name("sim_" + args.init_log.name.split("_", 1)[-1])
    run(cfg, output, read_log(args.init_log) if args.init_log else None)


if __name__ == "__main__":
    main()
