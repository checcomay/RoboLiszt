"""Whole-hand inverse dynamics of a task trajectory (tasks 1-4), with key contact load and actuator limits.

    python scripts/dynamics_task.py data/trajectories/task2_press_middle_E4.npz
    python scripts/dynamics_task.py data/trajectories/task4_octave_jump_7.npz --save
    python scripts/dynamics_task.py data/trajectories/task2_press_middle_E4.npz --tau-finger 0.25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_robot.dynamics.analysis import BRANCH_TO_FINGER, all_joint_limits, trajectory_inverse_dynamics
from hand_robot.tasks.common import Scene, TaskResult


def summarize(scene: Scene, res: TaskResult, D: dict[str, np.ndarray], lim: np.ndarray) -> dict:
    dt = float(res.t[1] - res.t[0])
    tau, qd = D["tau_req"], D["qd"]
    n_j = tau.shape[1]
    util = np.abs(tau) / lim
    P = tau * qd  # per-joint mechanical power [W]
    over = util > 1.0
    names = list(scene.robot.branches)
    return {
        "duration_s": float(res.t[-1]),
        "tau_peak_Nm": {f"j{j + 1}": float(np.abs(tau[:, j]).max()) for j in range(n_j)},
        "utilization_peak": {f"j{j + 1}": float(util[:, j].max()) for j in range(n_j)},
        "utilization_peak_wrist": float(util[:, :2].max()),
        "utilization_peak_fingers": float(util[:, 2:].max()),
        "joints_over_limit": [f"j{j + 1}" for j in np.where(over.any(axis=0))[0]],
        "time_over_limit_pct": float(100.0 * over.any(axis=1).mean()),
        "tau_limit_Nm": {"wrist": float(lim[0]), "finger": float(lim[2])},
        "power_peak_W": float(P.sum(axis=1).max()),
        "energy_positive_J": float(np.sum(np.maximum(P, 0.0)) * dt),
        "energy_abs_J": float(np.sum(np.abs(P)) * dt),
        "contact_force_peak_N": {BRANCH_TO_FINGER[n]: float(D["F_tip"][:, j].max()) for j, n in enumerate(names)},
        "contact_torque_peak_Nm": float(np.abs(D["tau_contact"]).max()),
        "gravity_torque_peak_Nm": float(np.abs(D["tau_grav"]).max()),
        "carriage_force_peak_N": float(np.linalg.norm(D["f_base"], axis=1).max()),
        "carriage_force_z_range_N": [float(D["f_base"][:, 2].min()), float(D["f_base"][:, 2].max())],
        "carriage_moment_peak_Nm": float(np.linalg.norm(D["n_base"], axis=1).max()),
        "carriage_accel_peak_m_s2": float(np.linalg.norm(D["bdd"], axis=1).max()),
        "n_samples": int(len(res.t)),
    }


def print_summary(m: dict, res: TaskResult) -> None:
    print(f"\n{res.name}: {m['duration_s']:.2f} s, {m['n_samples']} samples")
    print(f"  torque limits: wrist {m['tau_limit_Nm']['wrist']:g} N m, finger {m['tau_limit_Nm']['finger']:g} N m")
    print(f"  peak utilisation: wrist {m['utilization_peak_wrist']:.2f}, fingers {m['utilization_peak_fingers']:.2f}   (1.0 = at the limit)")
    top = sorted(m["utilization_peak"].items(), key=lambda kv: -kv[1])[:5]
    print("  most loaded joints:", ", ".join(f"{k} {v:.2f}" for k, v in top))
    print(f"  over the limit: {m['joints_over_limit'] or 'none'}  ({m['time_over_limit_pct']:.1f}% of the time)")
    contacts = ", ".join(f"{k} {v:.2f}" for k, v in m["contact_force_peak_N"].items() if v > 0)
    print(f"  contact force peak [N]: {contacts or 'no contact'}")
    print(f"  gravity torque peak {m['gravity_torque_peak_Nm']:.3f} N m; contact torque peak {m['contact_torque_peak_Nm']:.3f} N m")
    print(f"  mechanical power peak {m['power_peak_W']:.3f} W; energy {m['energy_positive_J']:.3f} J (positive work)")
    print(
        f"  carriage: force peak {m['carriage_force_peak_N']:.2f} N "
        f"(z {m['carriage_force_z_range_N'][0]:.2f} .. {m['carriage_force_z_range_N'][1]:.2f}), "
        f"moment peak {m['carriage_moment_peak_Nm']:.3f} N m, "
        f"acceleration peak {m['carriage_accel_peak_m_s2']:.2f} m/s^2\n"
    )


def plot(scene: Scene, res: TaskResult, D: dict[str, np.ndarray], lim: np.ndarray):
    import matplotlib.pyplot as plt

    t, names = res.t, list(scene.robot.branches)
    util = np.abs(D["tau_req"]) / lim
    n_j = util.shape[1]

    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    a = ax[0, 0]
    top = sorted(range(n_j), key=lambda j: -util[:, j].max())[:6]
    for j in top:
        a.plot(t, util[:, j], label=f"j{j + 1}")
    a.axhline(1.0, color="r", ls="--", lw=1)
    a.set(ylabel="|tau| / tau_max", title="torque utilisation (6 most loaded joints; red = limit)")
    a.legend(ncol=3, fontsize=8)

    a = ax[0, 1]
    for j, n in enumerate(names):
        if D["F_tip"][:, j].max() > 0:
            a.plot(t, D["F_tip"][:, j], label=BRANCH_TO_FINGER[n])
    a.set(ylabel="key force on the fingertip [N]", title="contact (spring + damper + end stop)")
    a.legend(fontsize=8)

    a = ax[1, 0]
    a.plot(t, (D["tau_req"] * D["qd"]).sum(axis=1), label="total mechanical power")
    a.set(xlabel="t [s]", ylabel="[W]", title="power")
    a.legend(fontsize=8)

    a = ax[1, 1]
    for k, c in enumerate("xyz"):
        a.plot(t, D["f_base"][:, k], label=f"F_{c}")
    a.set(xlabel="t [s]", ylabel="[N]", title="force the carriage exerts on the hand (weight + inertia + key reactions)")
    a.legend(fontsize=8)

    for x in ax.ravel():
        x.grid(alpha=0.3)
    fig.suptitle(res.name)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--win", type=int, default=11, help="Savitzky-Golay window (samples, odd)")
    ap.add_argument("--tau-finger", type=float, default=None)
    ap.add_argument("--tau-wrist", type=float, default=None)
    ap.add_argument("--save", action="store_true", help="JSON in data/dynamics, figure in docs/images/tasks")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    scene = Scene()
    res = TaskResult.load(a.npz)
    lim = all_joint_limits(scene, a.tau_finger, a.tau_wrist)
    D = trajectory_inverse_dynamics(scene, res, win=a.win, include_contact=True, decompose=False, use_base_acc=True)
    m = summarize(scene, res, D, lim)
    print_summary(m, res)

    if a.save:
        out = ROOT / "data" / "dynamics"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{res.name}.json").write_text(json.dumps(m, indent=1))

    if not a.no_plot:
        import matplotlib
        if a.save:
            matplotlib.use("Agg")
        fig = plot(scene, res, D, lim)
        if a.save:
            img = ROOT / "docs" / "images" / "tasks"
            img.mkdir(parents=True, exist_ok=True)
            fig.savefig(img / f"{res.name}_dynamics.png", dpi=150, bbox_inches="tight")
        else:
            import matplotlib.pyplot as plt
            plt.show()


if __name__ == "__main__":
    main()