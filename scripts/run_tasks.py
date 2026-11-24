"""Run RoboLiszt tasks (1-6): trajectories (.npz) + metrics (data/metrics.json) + optional figures.

Examples:
    python scripts/run_tasks.py                               # all tasks 1-6 + plots
    python scripts/run_tasks.py --tasks 5 6 --no-plots        # only scale & Fra Martino
    python scripts/run_tasks.py --tasks 5 --hands left        # only left-hand scale
    python scripts/run_tasks.py --tasks 2 --fingers middle    # single finger
    python scripts/run_tasks.py --tasks 1 2 3 4 --no-variants # base tasks without variants
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from hand_robot.tasks.common import FINGER_ORDER, Scene
from hand_robot.tasks.registry import build_jobs
from hand_robot.visualization.figures import FigureManager


def _clean(d: dict) -> dict:
    return {
        k: (float(v) if isinstance(v, (np.floating, float))
            else int(v) if isinstance(v, (np.integer,)) and not isinstance(v, bool)
            else v)
        for k, v in d.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", "--task", dest="tasks", type=int, nargs="+",
                    default=[1, 2, 3, 4, 5, 6, 7], choices=range(1, 8))
    ap.add_argument("--fingers", nargs="+", default=list(FINGER_ORDER), choices=FINGER_ORDER)
    ap.add_argument("--hands", nargs="+", default=["left", "right"], choices=["left", "right"],
                    help="hands to run for task 5 (scale)")
    ap.add_argument("--no-variants", action="store_true", help="skip task 3 variants and second hand in task 5")
    ap.add_argument("--no-plots", action="store_true", help="skip generating task figures")
    ap.add_argument("--out", default=str(ROOT / "data" / "trajectories"))
    a = ap.parse_args()

    scene = Scene()
    fm = None if a.no_plots else FigureManager(ROOT / "docs" / "images")
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mpath = ROOT / "data" / "metrics.json"
    report = json.loads(mpath.read_text()) if mpath.exists() else {}

    jobs = build_jobs(a.tasks, fingers=a.fingers, hands=a.hands, include_variants=not a.no_variants)
    for job in jobs:
        t0 = time.time()
        results = job.runner(scene)
        for res in results:
            res.save(out_dir / f"{res.name}.npz")
            report[res.name] = _clean(res.metrics)
            print(f"[{res.name}] ({len(res.t)} samples, {res.t[-1]:.2f} s, {time.time() - t0:.1f} s)", flush=True)
            for k, v in res.metrics.items():
                fmt = f"{v:.4g}" if isinstance(v, (float, int, np.floating)) and not isinstance(v, bool) else str(v)
                print(f"    {k:34s} {fmt}")
        if fm is not None and job.plotter is not None:
            job.plotter(scene, results, fm)

    mpath.parent.mkdir(exist_ok=True)
    mpath.write_text(json.dumps(report, indent=2))
    print(f"\ntrajectories -> {out_dir}\nmetrics      -> {mpath}")
    if fm is not None:
        print(f"figures      -> {ROOT / 'docs' / 'images' / 'tasks'}")


if __name__ == "__main__":
    main()