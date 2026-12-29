#!/usr/bin/env python3
"""Command-tracking sweeps for the RS06 MPC (rs06_mpc --cmd-script).

  scenarios  run the scripts in scenarios/ under each controller configuration
  grid       hold each (vx, vy, yaw_rate) of a grid for a few seconds and judge it,
             to find the command limits for the gamepad

Configurations combine --gait, --wbic (off / on), --wbic-task (kp / kd), --timing
(control Hz / delay ms) and --mu.
Runs go in parallel; every run writes its per-segment CSV into --out.

Pass criteria for a held command (grid): no fall, settled, steady error within
max(0.05 m/s, 15 %) / max(0.1 rad/s, 15 %), roll and pitch rms below --att-max deg,
peak torque below --tau-max of the envelope (motor peak with its T-N curve, knee 30 N m),
motor-side torque rms over the hold below --rms-max of the rated (continuous) torque
(RS02 6 N m, RS06 11 N m; heat), knee fold below 140 deg.
"""

import argparse
import csv
import itertools
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BINARY = HERE / "build" / "rs06_mpc"
KNEE_SOFT_DEG = 140.0
MARK = {
    "fall": "F",
    "settle": "S",
    "speed": "V",
    "yaw": "Y",
    "attitude": "A",
    "torque": "T",
    "rms": "R",
    "knee": "K",
}


def configs(args):
    """Every combination of the configuration options, as (name, extra CLI args)."""
    out = []
    for gait, wbic, timing, mu in itertools.product(args.gait, args.wbic, args.timing, args.mu):
        hz, delay = (float(x) for x in timing.split("/"))
        for task in args.wbic_task if wbic == "on" else [None]:
            ctrl = "mpc" if task is None else f"wbic{task.replace('/', '-')}"
            name = f"{gait}_{ctrl}_{hz:g}hz_{delay:g}ms_mu{mu:g}"
            extra = ["--gait", gait, "--control-hz", f"{hz:g}", "--delay-ms", f"{delay:g}"]
            extra += ["--mu", f"{mu:g}"] + args.sim_args.split()
            if args.tag:
                name += f"_{args.tag}"
            if task is not None:
                kp, kd = task.split("/")
                extra += ["--wbic", "--wbic-task-kp", kp, "--wbic-task-kd", kd]
            out.append((name, extra))
    return out


def run(script, csv_out, extra, seed=0):
    cmd = [str(BINARY), "--headless", "--cmd-script", str(script), "--metrics-csv", str(csv_out)]
    cmd += extra + (["--seed", str(seed)] if seed else [])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if not csv_out.exists():
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{proc.stdout[-2000:]}{proc.stderr}")
    with csv_out.open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def held_ok(row, args):
    """Pass / fail of one held-command segment, with the first failed check."""
    v = math.hypot(row["cmd_vx"], row["cmd_vy"])
    tol_v, tol_w = max(0.05, 0.15 * v), max(0.1, 0.15 * abs(row["cmd_wz"]))
    checks = [
        ("fall", row["fell"] == 0),
        ("settle", not math.isnan(row["settle"])),
        ("speed", math.hypot(row["err_vx"], row["err_vy"]) <= tol_v),
        ("yaw", abs(row["err_wz"]) <= tol_w),
        ("attitude", max(row["roll_rms_deg"], row["pitch_rms_deg"]) <= args.att_max),
        ("torque", row["tau_ratio"] <= args.tau_max),
        ("rms", row["rms_ratio"] <= args.rms_max),
        ("knee", row["knee_phi_deg"] < KNEE_SOFT_DEG),
    ]
    for name, ok in checks:
        if not ok:
            return False, name
    return True, ""


def cmd_scenarios(args):
    scripts = (
        sorted(Path(p) for p in args.scripts)
        if args.scripts
        else sorted((HERE / "scenarios").glob("*.csv"))
    )
    jobs = [(s, c) for c in configs(args) for s in scripts]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def job(item):
        script, (name, extra) = item
        return script, name, run(script, out / f"{name}__{script.stem}.csv", extra, args.seed)

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(job, jobs))
    print(
        f"{'config':40s} {'scenario':16s} {'fell':>4s} {'settle max':>10s} "
        f"{'|err v| max':>11s} {'|err w| max':>11s} {'rms v':>6s} {'rms w':>6s} "
        f"{'att max':>7s} {'slip':>5s} {'drag':>5s} {'tau':>5s} {'rms':>5s} {'knee':>5s}"
    )
    for script, name, rows in results:
        segs = [r for r in rows if r["segment"] >= 0]
        whole = next(r for r in rows if r["segment"] < 0)
        settles = [r["settle"] for r in segs]
        settle = (
            "never"
            if any(math.isnan(x) for x in settles) and not whole["fell"]
            else (f"{max(x for x in settles if not math.isnan(x)):.2f}" if settles else "-")
        )
        if len(segs) > 30:
            settle = "-"  # random scripts: segments are 0.1 s apart
        err_v = max(math.hypot(r["err_vx"], r["err_vy"]) for r in segs) if len(segs) <= 30 else 0
        err_w = max(abs(r["err_wz"]) for r in segs) if len(segs) <= 30 else 0
        print(
            f"{name:40s} {script.stem:16s} {'YES' if whole['fell'] else 'no':>4s} "
            f"{settle:>10s} {err_v:11.3f} {err_w:11.3f} "
            f"{math.hypot(whole['err_vx'], whole['err_vy']):6.3f} {whole['err_wz']:6.3f} "
            f"{max(whole['roll_rms_deg'], whole['pitch_rms_deg']):7.2f} "
            f"{whole['slip_rms']:5.3f} {whole['drag']:5.2f} {whole['tau_ratio']:5.2f} "
            f"{whole['rms_ratio']:5.2f} "
            f"{whole['knee_phi_deg']:5.1f}"
        )


def cmd_grid(args):
    out = Path(args.out)
    (out / "scripts").mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(args.vx, args.vy, args.wz))
    jobs = []
    for vx, vy, wz in grid:
        script = out / "scripts" / f"hold_{vx:g}_{vy:g}_{wz:g}.csv"
        script.write_text(
            f"t,vx,vy,yaw_rate\n0,0,0,0\n1,{vx:g},{vy:g},{wz:g}\n{1 + args.hold:g},0,0,0\n"
        )
        for name, extra in configs(args):
            for seed in range(args.seeds):
                jobs.append((vx, vy, wz, name, extra, script, seed + 1 if args.seeds > 1 else 0))

    def job(item):
        vx, vy, wz, name, extra, script, seed = item
        rows = run(script, out / f"{name}__{script.stem}_s{seed}.csv", extra, seed)
        held = next((r for r in rows if r["segment"] == 1), None)
        if held is None:
            return item, False, "fall"
        if next(r for r in rows if r["segment"] < 0)["fell"]:
            return item, False, "fall"
        ok, why = held_ok(held, args)
        return item, ok, why

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(job, jobs))
    summary = out / "grid_summary.csv"
    with summary.open("w") as f:
        f.write("config,vx,vy,wz,seed,pass,reason\n")
        for (vx, vy, wz, name, _, _, seed), ok, why in results:
            f.write(f"{name},{vx:g},{vy:g},{wz:g},{seed},{int(ok)},{why}\n")
    # Per configuration: one line per (vy, wz) with a mark per vx (all seeds must pass).
    by = {}
    for (vx, vy, wz, name, _, _, _), ok, why in results:
        prev = by.get((name, vy, wz, vx), (True, ""))
        by[(name, vy, wz, vx)] = (prev[0] and ok, prev[1] or why)
    for name, _ in configs(args):
        print(
            f"\n{name}   (o = pass, letter = first failed check: "
            "F fall, S settle, V speed, Y yaw, A attitude, T peak torque, R torque rms, K knee)"
        )
        print(f"{'vy':>6s} {'wz':>6s} | " + " ".join(f"{vx:>5g}" for vx in args.vx))
        for vy, wz in itertools.product(args.vy, args.wz):
            marks = []
            for vx in args.vx:
                ok, why = by[(name, vy, wz, vx)]
                marks.append("o" if ok else MARK[why])
            print(f"{vy:6g} {wz:6g} | " + " ".join(f"{m:>5s}" for m in marks))
    print(f"\nSaved {summary}")


def floats(text):
    return [float(x) for x in text.split(",")]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("scenarios", "grid"):
        p = sub.add_parser(name)
        p.add_argument("--gait", nargs="+", default=["trot"])
        p.add_argument("--wbic", nargs="+", default=["off", "on"], choices=["off", "on"])
        p.add_argument("--timing", nargs="+", default=["1000/0"], help="control Hz / delay ms")
        p.add_argument("--wbic-task", nargs="+", default=["100/10"], help="WBIC task kp / kd")
        p.add_argument("--mu", nargs="+", type=float, default=[0.6])
        p.add_argument(
            "--sim-args", default="", help='extra rs06_mpc options, e.g. "--hip-motor rs06"'
        )
        p.add_argument("--tag", default="", help="suffix for the configuration names")
        p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        p.add_argument("--out", default=str(ROOT / "runs" / "mpc" / f"sweep_{name}"))
    sub.choices["scenarios"].add_argument("scripts", nargs="*", help="default: scenarios/*.csv")
    sub.choices["scenarios"].add_argument("--seed", type=int, default=0)
    g = sub.choices["grid"]
    g.add_argument("--vx", type=floats, default=floats("-0.4,-0.2,0,0.2,0.4,0.6,0.8,1.0"))
    g.add_argument("--vy", type=floats, default=floats("0,0.2,0.4"))
    g.add_argument("--wz", type=floats, default=floats("0,0.5,1.0,1.5"))
    g.add_argument("--hold", type=float, default=6.0, help="[s] each command is held")
    g.add_argument("--seeds", type=int, default=1, help="repeat with this many start pushes")
    g.add_argument("--att-max", type=float, default=3.0, help="[deg] roll / pitch rms limit")
    g.add_argument("--tau-max", type=float, default=0.9, help="peak torque / envelope")
    g.add_argument("--rms-max", type=float, default=1.0, help="torque rms / rated torque")
    args = parser.parse_args(argv)
    if not BINARY.exists():
        raise SystemExit(f"{BINARY} not built")
    (cmd_scenarios if args.mode == "scenarios" else cmd_grid)(args)


if __name__ == "__main__":
    main()
