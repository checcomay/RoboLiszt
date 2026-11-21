"""Post-processing for the report: manipulability ellipsoids, inverse dynamics, optional kineto-statics, and IK validation.

    python scripts/run_analysis.py      (needs data/trajectories/*.npz from scripts/run_tasks.py)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from hand_robot.control.statics import compensation_torque
from hand_robot.dynamics.analysis import trajectory_inverse_dynamics
from hand_robot.dynamics.rigid_body import RigidBodyDynamics
from hand_robot.kinematics import manipulability as mp
from hand_robot.kinematics.singularity import active_joints, branch_jacobian
from hand_robot.tasks.common import FINGERS, Scene, TaskResult
from hand_robot.tasks.task2_single_key import DEFAULT_NOTES
from hand_robot.visualization.figures import FigureManager

TRAJ = ROOT / "data" / "trajectories"
Z = np.array([0.0, 0.0, 1.0])


def load_task(name: str) -> TaskResult:
    return TaskResult.load(TRAJ / f"{name}.npz")


def main() -> None:
    sc = Scene()
    rb = sc.robot
    n_joints = len(rb.dh)
    rbd = RigidBodyDynamics(rb, sc.config)
    fm = FigureManager(ROOT / "docs" / "images")
    out: dict = {"model": {"total_mass_kg": rbd.total_mass()}}

    # ------------------------------------------------------------------ ellipsoids (2.5, 3.5)
    act_cfg = sc.config["actuators"]

    def tmax(br: str) -> list[float]:
        return [float(act_cfg["tau_max_wrist"])] * 2 + [float(act_cfg["tau_max_finger"])] * len(rb.branches[br])

    ell = {}
    for f, note in DEFAULT_NOTES.items():
        res = load_task(f"task2_press_{f}_{note}")
        k0, k1 = 0, res.phase.index("hold")
        br = FINGERS[f]
        row = {}
        for tag, k in (("hover", k0), ("pressed", k1)):
            q = res.q[k]
            for wr in (True, False):
                J = branch_jacobian(rb, q, br, wr)
                _, s = mp.velocity_ellipsoid(J)
                key = f"{tag}_{'wrist' if wr else 'finger'}"
                row[key] = {
                    "sigma": s.tolist(),
                    "w": float(np.prod(s)),
                    "cond": float(s[0] / s[-1]),
                    "v_z": mp.directional_velocity(J, Z),
                    "f_z": mp.directional_force(J, Z),
                }
            G, _, _ = mp.dynamic_matrix(rb, rbd, q, br, True, tmax(br))
            sg = np.linalg.svd(G, compute_uv=False)
            row[f"{tag}_dyn"] = {
                "sigma": sg.tolist(),
                "a_z": mp.directional_acceleration(G, Z),
                "cond": float(sg[0] / sg[-1]),
            }
        ell[f] = row
    out["ellipsoids"] = ell

    # Figure: velocity / force / acceleration ellipsoids of the middle finger
    res_mid = load_task("task2_press_middle_E4")
    k_hold_mid = res_mid.phase.index("hold")
    fig = plt.figure(figsize=(13, 4.4))
    scale = {"vel": 0.25, "force": 0.0022, "acc": 0.00005}
    titles = {
        "vel": "ellissoide di velocità\n(|q̇|≤1, scala 0,25 m per m/s)",
        "force": "ellissoide di forza\n(|τ|≤1 N·m, scala 2,2 mm per N)",
        "acc": "ellissoide dinamico (accelerazione)\n(|τ_i/τ_max,i|≤1, scala 0,05 mm per m/s²)",
    }
    tips_mid = [rb.end_effectors(res_mid.q[k])["finger_3"][:3, 3] + res_mid.base[k] for k in (0, k_hold_mid)]
    c0, h = 0.5 * (tips_mid[0] + tips_mid[1]), 0.045

    for pi, kind in enumerate(("vel", "force", "acc")):
        ax = fig.add_subplot(1, 3, pi + 1, projection="3d")
        for k, col in ((0, "tab:blue"), (k_hold_mid, "tab:red")):
            q = res_mid.q[k]
            tip = rb.end_effectors(q)["finger_3"][:3, 3] + res_mid.base[k]
            J = branch_jacobian(rb, q, "finger_3", True)
            if kind == "vel":
                U, r = mp.velocity_ellipsoid(J)
            elif kind == "force":
                U, r = mp.force_ellipsoid(J)
            else:
                G, _, _ = mp.dynamic_matrix(rb, rbd, q, "finger_3", True, tmax("finger_3"))
                U, r, _ = np.linalg.svd(G, full_matrices=False)
            X, Y, Zs = mp.ellipsoid_surface(tip, U, r * scale[kind])
            ax.plot_surface(X, Y, Zs, color=col, alpha=0.45, linewidth=0)
            ax.scatter(*tip, color=col, s=20)
            ax.quiver(*tip, *(U[:, 2] * r[2] * scale[kind]), color="k", lw=1)  # weakest direction
        ax.set_xlim(c0[0] - h, c0[0] + h)
        ax.set_ylim(c0[1] - h, c0[1] + h)
        ax.set_zlim(c0[2] - h, c0[2] + h)
        ax.set_title(titles[kind], fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_box_aspect([1, 1, 1])
        ax.view_init(elev=22, azim=-55)
    fig.suptitle("Dito medio: a riposo (blu) e a fondo corsa (rosso); freccia nera = direzione principale più debole", fontsize=10)
    fig.tight_layout()
    fm.save(fig, "ellipsoids_middle", "analysis")

    # Figure: vertical (z) transmission of the five fingers
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    names = list(DEFAULT_NOTES)
    x = np.arange(len(names))
    wd = 0.38
    for a, (key, lab, unit) in zip(
        ax,
        (("v_z", "massima velocità verticale", "m/s per (rad/s)"),
         ("f_z", "massima forza verticale", "N per (N·m)")),
    ):
        a.bar(x - wd / 2, [ell[f]["hover_wrist"][key] for f in names], wd, label="a riposo")
        a.bar(x + wd / 2, [ell[f]["pressed_wrist"][key] for f in names], wd, label="a fondo corsa")
        a.set_xticks(x)
        a.set_xticklabels(names, fontsize=8)
        a.set_ylabel(unit)
        a.set_title(lab, fontsize=9)
    ax[0].legend(fontsize=8)
    ax[2].bar(x - wd / 2, [ell[f]["hover_dyn"]["a_z"] for f in names], wd)
    ax[2].bar(x + wd / 2, [ell[f]["pressed_dyn"]["a_z"] for f in names], wd)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(names, fontsize=8)
    ax[2].set_ylabel("m/s² (|τ/τmax|≤1)")
    ax[2].set_title("massima accelerazione verticale", fontsize=9)
    fig.tight_layout()
    fm.save(fig, "vertical_transmission", "analysis")

    # ------------------------------------------------------------------ inverse dynamics (5.2)
    def run_id(name: str, fingers_for_active: list[str], use_base: bool = False):
        res = load_task(name)
        D = trajectory_inverse_dynamics(
            sc, res, win=21, poly=4, include_contact=False, decompose=True, use_base_acc=use_base
        )
        comp = {
            "total": D["tau_free"],
            "inertial": D["tau_inertial"],
            "coriolis": D["tau_coriolis"],
            "gravity": D["tau_grav"],
            "friction": D["tau_friction"],
        }
        fb = D["f_base"]
        act = sorted({j - 1 for f in fingers_for_active for j in active_joints(rb, FINGERS[f])})
        rms = {c: float(np.sqrt(np.mean(comp[c][:, act] ** 2))) for c in comp}
        peak = np.abs(comp["total"]).max(0)
        top = [int(i) for i in np.argsort(-peak)[:5]]
        summary = {
            "rms_N_m": rms,
            "peak_total_N_m": {f"J{i + 1}": float(peak[i]) for i in top},
            "gravity_share_pct": float(100.0 * rms["gravity"] / (rms["gravity"] + rms["inertial"] + rms["coriolis"] + 1e-12)),
        }
        if use_base:
            summary["carriage_force_peak_N"] = [float(np.abs(fb[:, i]).max()) for i in range(3)]
            summary["carriage_force_static_z_N"] = float(rbd.total_mass() * 9.81)
        return res, comp, fb, summary

    ids = {}
    for key, name, fing, ub in (
        ("task2_middle", "task2_press_middle_E4", ["middle"], False),
        ("task3_triad", "task3_chord_C4E4G4", ["thumb", "middle", "little"], False),
        ("task4_octave", "task4_octave_jump_7", ["thumb", "middle", "little"], True),
    ):
        res, comp, fb, summary = run_id(name, fing, ub)
        ids[key] = (res, comp, fb)
        out.setdefault("inverse_dynamics", {})[key] = summary

    # Figure 5.2: torque decomposition (triad) + carriage force (octave)
    res_triad, comp, _ = ids["task3_triad"]
    t = res_triad.t
    labels_it = {"total": "totale", "inertial": "inerziale", "coriolis": "Coriolis", "gravity": "gravità"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, j, ttl in ((axs[0], 2, "flessione polso  J2"), (axs[1], 11, "medio  J11"), (axs[2], 5, "mignolo  J5")):
        for c, ls in (("total", "-"), ("inertial", "--"), ("coriolis", ":"), ("gravity", "-.")):
            ax.plot(t, 1e3 * comp[c][:, j - 1], ls, label=labels_it[c])
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("tempo [s]")
        ax.set_ylabel("coppia [mN·m]")
    axs[0].legend(fontsize=7)
    fig.suptitle("Task 3 (triade): dinamica inversa, componenti della coppia", fontsize=10)
    fig.tight_layout()
    fm.save(fig, "id_task3", "analysis")

    res_oct, comp, fb = ids["task4_octave"]
    t = res_oct.t
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, lab in enumerate("xyz"):
        axs[0].plot(t, fb[:, i], label=f"F{lab}")
    axs[0].set_xlabel("tempo [s]")
    axs[0].set_ylabel("forza sulla mano [N]")
    axs[0].set_title("forza del carrello", fontsize=9)
    axs[0].legend(fontsize=8)
    axs[1].plot(t, 1e3 * comp["total"][:, 1], label="J2 totale")
    axs[1].plot(t, 1e3 * comp["inertial"][:, 1], "--", label="J2 inerziale")
    axs[1].plot(t, 1e3 * comp["gravity"][:, 1], "-.", label="J2 gravità")
    axs[1].set_xlabel("tempo [s]")
    axs[1].set_ylabel("mN·m")
    axs[1].legend(fontsize=8)
    axs[1].set_title("flessione del polso", fontsize=9)
    fig.suptitle("Task 4 (salto d'ottava): dinamica inversa con accelerazione della base", fontsize=10)
    fig.tight_layout()
    fm.save(fig, "id_task4", "analysis")

    # ------------------------------------------------------------------ kineto-statics (optional)
    touch_sources = (("pp", "task5rb_pp"), ("mf", "task5rb_mf"), ("ff", "task5rb_ff_tau0.25"))
    if all((TRAJ / f"{fname}.npz").exists() for _, fname in touch_sources):
        stat = {}
        fig, axs = plt.subplots(2, 3, figsize=(13, 6), sharex="col")
        act = [j - 1 for j in active_joints(rb, "finger_3")]
        for col, (prof, fname) in enumerate(touch_sources):
            res_t = load_task(fname)
            sl = slice(0, None, 5)
            q, Fz, t = res_t.q[sl], res_t.extras["Fz"][sl], res_t.t[sl]
            tc = np.array([compensation_torque(rb, q[k], "finger_3", [0, 0, Fz[k]]) for k in range(len(q))])
            tg = np.array([rbd.gravity_torque(q[k]) for k in range(0, len(q), 20)])
            axs[0, col].plot(t, Fz, "k")
            axs[0, col].set_title(f"tocco {prof}")
            axs[0, col].set_ylabel("forza di contatto [N]" if col == 0 else "")
            for j in act:
                axs[1, col].plot(t, 1e3 * tc[:, j], label=f"J{j + 1}")
            axs[1, col].set_xlabel("tempo [s]")
            axs[1, col].set_ylabel("coppia di compensazione [mN·m]" if col == 0 else "")
            kpk = int(np.argmax(Fz))
            peak = np.abs(tc).max(0)
            stat[prof] = {
                "source": fname,
                "peak_force_N": float(Fz.max()),
                "peak_comp_torque_mNm": {f"J{j + 1}": float(1e3 * peak[j]) for j in act},
                "wrist_pitch_share_pct_of_norm": float(100.0 * np.abs(tc[kpk, 1]) / np.linalg.norm(tc[kpk, act])),
                "max_gravity_torque_active_mNm": float(1e3 * np.abs(tg[:, act]).max()),
            }
        axs[1, 0].legend(fontsize=7, ncol=2)
        fig.suptitle("Cineto-statica del contatto con il tasto: τ = −Jᵀ F  (giunti attivi: J1, J2 e J10–J12 del medio)", fontsize=10)
        fig.tight_layout()
        fm.save(fig, "statics_touch", "analysis")
        out["statics"] = stat
    else:
        print("kineto-statics skipped: Task 5 trajectories not present")

    # ------------------------------------------------------------------ IK validation (5.1)
    track = {}
    for key, name in (
        ("task2_middle", "task2_press_middle_E4"),
        ("task2_little", "task2_press_little_G4"),
        ("task3_triad", "task3_chord_C4E4G4"),
    ):
        res = load_task(name)
        tg = res.extras["target_tips"]
        tips = sc.tip_traj(res)
        e = np.linalg.norm(tips - tg, axis=2)
        e = e[:, ~np.all(np.isnan(e), axis=0)]
        track[key] = {
            "mean_mm": float(1e3 * np.nanmean(e)),
            "rms_mm": float(1e3 * np.sqrt(np.nanmean(e ** 2))),
            "max_mm": float(1e3 * np.nanmax(e)),
            "n_samples": int(len(e)),
        }
    out["tracking_error"] = track

    rng = np.random.default_rng(11)
    ok_n, its, tms = 0, [], []
    for _ in range(100):
        qt = rng.uniform(0.8 * sc.q_min, 0.8 * sc.q_max)
        tips = rb.end_effectors(qt)
        tg = {b: tips[b][:3, 3] for b in ("finger_5", "finger_3", "finger_1")}
        t0 = time.time()
        r = sc.ik.solve_multi(tg, np.zeros(n_joints), max_iterations=600)
        tms.append(time.time() - t0)
        ok_n += int(r.success)
        its.append(r.iterations)
    out["ik_random_targets"] = {
        "trials": 100,
        "success": ok_n,
        "mean_iterations": float(np.mean(its)),
        "mean_time_ms": float(1e3 * np.mean(tms)),
        "max_iterations_setting": 600,
    }

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "analysis.json").write_text(json.dumps(out, indent=2))
    print(f"analysis -> {ROOT / 'data' / 'analysis.json'}")


if __name__ == "__main__":
    main()