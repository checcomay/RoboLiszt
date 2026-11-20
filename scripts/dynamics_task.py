"""Whole-hand inverse dynamics of a task trajectory (tasks 1-4), with the key contact load and the actuator limits.

    python scripts/dynamics_task.py data/trajectories/task2_press_middle_E4.npz
    python scripts/dynamics_task.py data/trajectories/task4_octave_jump_7.npz --save
    python scripts/dynamics_task.py data/trajectories/task2_press_middle_E4.npz --tau-finger 0.25     # other actuator limit

For every sample the torques that realise the planned motion are computed with the recursive Newton-Euler of
hand_robot.dynamics.rigid_body (gravity, inertia, Coriolis, viscous friction, carriage acceleration):

    tau_req = RNEA(q, qd, qdd; base_acc) - sum_f J_f^T F_f          F_f = [0, 0, N_f]  (key force on fingertip f)

N_f is the same unilateral spring-damper with end stop of Keyboard.contact_force (the model of task 5).  Because tasks 1-4 are
position-controlled kinematic plans, this answers: "which torques would the actuators need, and do they fit |tau_i| <= tau_max_i?".
qd and qdd come from a Savitzky-Golay differentiation of the planned q (window --win samples), the carriage acceleration
from the same filter on the base path.  The carriage wrench (force the carriage exerts on the hand) includes the key reactions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_result(npz_path):
    """TaskResult from a data/trajectories/*.npz (keys t, q, base, phase)."""
    from hand_robot.tasks.common import TaskResult            # <-- adapt the package path if your tasks live elsewhere
    d = np.load(npz_path, allow_pickle=True)
    t, q, base = np.asarray(d["t"]), np.asarray(d["q"]), np.asarray(d["base"])
    phase = [str(x) for x in d["phase"]] if "phase" in d.files else ["task"] * len(t)
    return TaskResult(Path(npz_path).stem, t, q, base, phase)


NAMES = {"finger_1": "little", "finger_2": "ring", "finger_3": "middle", "finger_4": "index", "finger_5": "thumb"}


def smooth_derivs(x, dt, win, poly=3):
    n = len(x)
    win = min(win | 1, n if n % 2 else n - 1)                           # odd and not longer than the signal
    d0 = savgol_filter(x, win, poly, axis=0)
    d1 = savgol_filter(x, win, poly, deriv=1, delta=dt, axis=0)
    d2 = savgol_filter(x, win, poly, deriv=2, delta=dt, axis=0)
    return d0, d1, d2


def limits(scene, tau_finger=None, tau_wrist=None):
    act = scene.config["actuators"]
    tw = float(act["tau_max_wrist"]) if tau_wrist is None else tau_wrist
    tf = float(act["tau_max_finger"]) if tau_finger is None else tau_finger
    lim = np.full(20, tf)
    lim[:2] = tw
    return lim


def compute(scene, res, win=11):
    from hand_robot.dynamics.rigid_body import RigidBodyDynamics
    from hand_robot.kinematics.jacobian import position_jacobian
    rb, kb, dt = scene.robot, scene.kb, float(res.t[1] - res.t[0])
    rbd = RigidBodyDynamics(rb, scene.config)
    q, qd, qdd = smooth_derivs(res.q, dt, win)
    b, bd, bdd = smooth_derivs(res.base, dt, win)
    tips = scene.tip_traj(res)
    _, vz, _ = smooth_derivs(tips[:, :, 2], dt, win)                  # fingertip vertical velocity (contact damper)
    names, n = list(rb.branches), len(res.t)
    out = {k: np.zeros((n, 20)) for k in ("tau_req", "tau_free", "tau_contact", "tau_grav")}
    out["F_tip"], out["f_base"], out["n_base"] = np.zeros((n, len(names))), np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(n):
        T = rb.forward_kinematics(q[k])
        tau, f0, n0 = rbd.inverse_dynamics(q[k], qd[k], qdd[k], T=T, base_acc=bdd[k], return_base_wrench=True)
        tc, F_sum, M_sum = np.zeros(20), np.zeros(3), np.zeros(3)
        for j, nm in enumerate(names):
            x = tips[k, j, 0]
            if kb.front_x - 0.002 <= x <= kb.front_x + kb.depth + 0.002:
                F = kb.contact_force(float(tips[k, j, 2]), float(vz[k, j]))
                if F > 0.0:
                    Jz = position_jacobian(rb, q[k], nm, T)[2]            # J^T [0, 0, F] = J[2, :] F
                    tc += Jz * F
                    Fv = np.array([0.0, 0.0, F])
                    F_sum += Fv
                    M_sum += np.cross(tips[k, j] - b[k], Fv)
                    out["F_tip"][k, j] = F
        out["tau_free"][k] = tau
        out["tau_contact"][k] = tc
        out["tau_req"][k] = tau - tc
        out["tau_grav"][k] = rbd.inverse_dynamics(q[k], None, None, gravity=True, friction=False, T=T)
        out["f_base"][k], out["n_base"][k] = f0 - F_sum, n0 - M_sum          # what the carriage must supply
    out.update(q=q, qd=qd, qdd=qdd, bdd=bdd, tips=tips)
    return out


def summarize(scene, res, D, lim):
    dt = float(res.t[1] - res.t[0])
    tau, qd = D["tau_req"], D["qd"]
    util = np.abs(tau) / lim
    P = tau * qd                                                          # per-joint mechanical power
    over = util > 1.0
    names = list(scene.robot.branches)
    active = sorted({j for k in range(len(res.t)) for j in np.where(util[k] > 0.05)[0]})
    m = {
        "duration_s": float(res.t[-1]),
        "tau_peak_Nm": {f"j{j + 1}": float(np.abs(tau[:, j]).max()) for j in range(20)},
        "utilization_peak": {f"j{j + 1}": float(util[:, j].max()) for j in range(20)},
        "utilization_peak_wrist": float(util[:, :2].max()),
        "utilization_peak_fingers": float(util[:, 2:].max()),
        "joints_over_limit": [f"j{j + 1}" for j in np.where(over.any(axis=0))[0]],
        "time_over_limit_pct": float(100 * over.any(axis=1).mean()),
        "tau_limit_Nm": {"wrist": float(lim[0]), "finger": float(lim[2])},
        "power_peak_W": float(P.sum(axis=1).max()),
        "energy_positive_J": float(np.sum(np.maximum(P, 0.0)) * dt),
        "energy_abs_J": float(np.sum(np.abs(P)) * dt),
        "contact_force_peak_N": {NAMES[n]: float(D["F_tip"][:, j].max()) for j, n in enumerate(names)},
        "contact_torque_peak_Nm": float(np.abs(D["tau_contact"]).max()),
        "gravity_torque_peak_Nm": float(np.abs(D["tau_grav"]).max()),
        "carriage_force_peak_N": float(np.linalg.norm(D["f_base"], axis=1).max()),
        "carriage_force_z_range_N": [float(D["f_base"][:, 2].min()), float(D["f_base"][:, 2].max())],
        "carriage_moment_peak_Nm": float(np.linalg.norm(D["n_base"], axis=1).max()),
        "carriage_accel_peak_m_s2": float(np.linalg.norm(D["bdd"], axis=1).max()),
        "n_samples": int(len(res.t)),
    }
    return m


def print_summary(m, res):
    print(f"\n{res.name}: {m['duration_s']:.2f} s, {m['n_samples']} samples")
    print(f"  torque limits: wrist {m['tau_limit_Nm']['wrist']:g} N m, finger {m['tau_limit_Nm']['finger']:g} N m")
    print(f"  peak utilisation: wrist {m['utilization_peak_wrist']:.2f}, fingers {m['utilization_peak_fingers']:.2f}   (1.0 = at the limit)")
    top = sorted(m["utilization_peak"].items(), key=lambda kv: -kv[1])[:5]
    print("  most loaded joints:", ", ".join(f"{k} {v:.2f}" for k, v in top))
    print(f"  over the limit: {m['joints_over_limit'] or 'none'}  ({m['time_over_limit_pct']:.1f}% of the time)")
    print(f"  contact force peak [N]: " + ", ".join(f"{k} {v:.2f}" for k, v in m["contact_force_peak_N"].items() if v > 0) or "  no contact")
    print(f"  gravity torque peak {m['gravity_torque_peak_Nm']:.3f} N m; contact torque peak {m['contact_torque_peak_Nm']:.3f} N m")
    print(f"  mechanical power peak {m['power_peak_W']:.3f} W; energy {m['energy_positive_J']:.3f} J (positive work)")
    print(f"  carriage: force peak {m['carriage_force_peak_N']:.2f} N (z {m['carriage_force_z_range_N'][0]:.2f} .. {m['carriage_force_z_range_N'][1]:.2f}), "
          f"moment peak {m['carriage_moment_peak_Nm']:.3f} N m, acceleration peak {m['carriage_accel_peak_m_s2']:.2f} m/s^2\n")


def plot(scene, res, D, lim, m):
    import matplotlib.pyplot as plt
    t, names = res.t, list(scene.robot.branches)
    util = np.abs(D["tau_req"]) / lim
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    a = ax[0, 0]
    top = sorted(range(20), key=lambda j: -util[:, j].max())[:6]
    for j in top:
        a.plot(t, util[:, j], label=f"j{j + 1}")
    a.axhline(1.0, color="r", ls="--", lw=1); a.set(ylabel="|tau| / tau_max", title="torque utilisation (6 most loaded joints; red = limit)"); a.legend(ncol=3, fontsize=8)
    a = ax[0, 1]
    for j, n in enumerate(names):
        if D["F_tip"][:, j].max() > 0:
            a.plot(t, D["F_tip"][:, j], label=NAMES[n])
    a.set(ylabel="key force on the fingertip [N]", title="contact (spring + damper + end stop)"); a.legend(fontsize=8)
    a = ax[1, 0]
    a.plot(t, (D["tau_req"] * D["qd"]).sum(axis=1), label="total mechanical power")
    a.set(xlabel="t [s]", ylabel="[W]", title="power"); a.legend(fontsize=8)
    a = ax[1, 1]
    for k, c in enumerate("xyz"):
        a.plot(t, D["f_base"][:, k], label=f"F_{c}")
    a.set(xlabel="t [s]", ylabel="[N]", title="force the carriage exerts on the hand (weight + inertia + key reactions)"); a.legend(fontsize=8)
    for x in ax.ravel():
        x.grid(alpha=0.3)
    fig.suptitle(res.name); fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--win", type=int, default=11, help="Savitzky-Golay window (samples, odd)")
    ap.add_argument("--tau-finger", type=float, default=None)
    ap.add_argument("--tau-wrist", type=float, default=None)
    ap.add_argument("--save", action="store_true", help="JSON in data/dynamics, figure in docs/images/tasks")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    from hand_robot.tasks.common import Scene                          # <-- adapt the package path if your tasks live elsewhere
    scene = Scene()
    res = load_result(a.npz)
    lim = limits(scene, a.tau_finger, a.tau_wrist)
    D = compute(scene, res, a.win)
    m = summarize(scene, res, D, lim)
    print_summary(m, res)
    if a.save:
        out = ROOT / "data" / "dynamics"; out.mkdir(parents=True, exist_ok=True)
        (out / f"{res.name}.json").write_text(json.dumps(m, indent=1))
    if not a.no_plot:
        import matplotlib
        if a.save:
            matplotlib.use("Agg")
        fig = plot(scene, res, D, lim, m)
        if a.save:
            img = ROOT / "docs" / "images" / "tasks"; img.mkdir(parents=True, exist_ok=True)
            fig.savefig(img / f"{res.name}_dynamics.png", dpi=150, bbox_inches="tight")
        else:
            import matplotlib.pyplot as plt
            plt.show()


if __name__ == "__main__":
    main()