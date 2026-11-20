"""Run the tasks 1-4 in Python and save every TaskResult as data/trajectories/<name>.npz (+ data/task_metrics.json).

    python scripts/export_trajectories.py                         # tasks 1-4, task 2 for the five fingers, rolled chord
    python scripts/export_trajectories.py --tasks 2 --fingers middle
    python scripts/export_trajectories.py --tasks 3 4 --no-variants

The task modules are found by name in hand_robot.tasks (task1_*, task2_*, task3_*, task4_*), so the file names do not have to be
known here.  Task 5 is produced by scripts/run_tasks.py (simplified model) and scripts/run_task5_rigid.py (rigid-body model).
"""
from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find_module(pkg, n):
    names = [m.name for m in pkgutil.iter_modules(pkg.__path__) if m.name.startswith(f"task{n}_")]
    if len(names) != 1:
        raise SystemExit(f"task {n}: expected exactly one module task{n}_* in hand_robot.tasks, found {names}")
    return importlib.import_module(f"{pkg.__name__}.{names[0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, nargs="*", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--fingers", nargs="*", default=["thumb", "index", "middle", "ring", "little"])
    ap.add_argument("--no-variants", action="store_true", help="skip the rolled chord (task 3)")
    ap.add_argument("--out", default=str(ROOT / "data" / "trajectories"))
    a = ap.parse_args()

    import hand_robot.tasks as pkg
    from hand_robot.tasks.common import Scene                       # <-- adapt the package path if your tasks live elsewhere
    scene = Scene()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in a.tasks:
        mod = find_module(pkg, n)
        if n == 2:
            jobs += [(f"task 2 ({f})", lambda m=mod, f=f: m.run(scene, finger=f)) for f in a.fingers]
        elif n == 3:
            jobs.append(("task 3 (chord)", lambda m=mod: m.run(scene)))
            if not a.no_variants:
                jobs.append(("task 3 (rolled chord)", lambda m=mod: m.run(scene, stagger=0.06)))
        else:
            jobs.append((f"task {n}", lambda m=mod: m.run(scene)))

    metrics_path = ROOT / "data" / "task_metrics.json"
    allm = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for label, fn in jobs:
        t0 = time.time()
        for res in fn():
            p = res.save(out / f"{res.name}.npz")
            allm[res.name] = {k: v for k, v in res.metrics.items()}
            print(f"{label:<22} -> {Path(p).name}  ({len(res.t)} samples, {res.t[-1]:.2f} s, {time.time() - t0:.1f} s)", flush=True)
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(json.dumps(allm, indent=1, default=float))
    print("metrics ->", metrics_path)


if __name__ == "__main__":
    main()
