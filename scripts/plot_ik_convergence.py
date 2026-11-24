"""Generate the DLS inverse-kinematics convergence plot (log scale).

Usage:
    python scripts/plot_ik_convergence.py
Output:
    docs/images/kinematics/ik_convergence.png
"""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np

from hand_robot.config.loader import joint_limits
from hand_robot.tasks.common import FINGERS, Scene


def _call_ik(ik, targets: dict[str, np.ndarray], q0: np.ndarray, max_iter: int | None = None):
    """Call multi-chain (or single-chain) IK compatibly with solver signature."""
    fn = getattr(ik, "solve_multi", None)
    if fn is None:
        if len(targets) == 1:
            branch, target = next(iter(targets.items()))
            return ik.solve(branch, target, q0=q0)
        fn = ik.solve

    sig = inspect.signature(fn)
    kwargs = {}
    if "q0" in sig.parameters:
        kwargs["q0"] = q0
    if max_iter is not None and "max_iterations" in sig.parameters:
        kwargs["max_iterations"] = max_iter
    return fn(targets, **kwargs)


def _tip_positions(robot, q: np.ndarray, branches: list[str]) -> dict[str, np.ndarray]:
    if hasattr(robot, "tip_positions"):
        pts = robot.tip_positions(q)
        return {b: np.asarray(pts[b], dtype=float) for b in branches}
    if hasattr(robot, "end_effectors"):
        ee = robot.end_effectors(q)
        return {b: np.asarray(ee[b][:3, 3], dtype=float) for b in branches}
    T = robot.forward_kinematics(q)
    return {b: np.asarray(T[robot.branches[b][-1]][:3, 3], dtype=float) for b in branches}


def main() -> None:
    sc = Scene()
    rb = sc.robot
    ik = sc.ik
    tol_mm = float(sc.config["control"]["ik_tolerance"]) * 1e3
    lo, hi = joint_limits(sc.config)

    triad_branches = [FINGERS["thumb"], FINGERS["middle"], FINGERS["little"]]
    mid_branch = FINGERS["middle"]
    q_zero = np.zeros(20)

    # --- Pannello A: casi operativi (cold start vs warm start) ---
    base = np.asarray(getattr(sc, "play_base", getattr(sc, "base", np.array([0.0, 0.0, 0.05]))), dtype=float)
    q_ready = getattr(sc, "q_ready", None)
    if q_ready is None:
        q_ready = np.zeros(20)

    # Target E4 (dito medio a fondo corsa) e triade C4-E4-G4 nel frame mano
    if hasattr(sc.kb, "press_target"):
        p_e4 = np.asarray(sc.kb.press_target("E4", "middle", -sc.kb.press_depth), dtype=float) - base
        p_c4 = np.asarray(sc.kb.press_target("C4", "thumb", -sc.kb.press_depth), dtype=float) - base
        p_g4 = np.asarray(sc.kb.press_target("G4", "little", -sc.kb.press_depth), dtype=float) - base
    else:
        # Fallback da configurazione valida entro i limiti se la firma della tastiera differisce
        rng_tmp = np.random.default_rng(7)
        q_ref = 0.5 * (lo + hi) + 0.3 * (hi - lo) * rng_tmp.uniform(-1.0, 1.0, size=20)
        pts = _tip_positions(rb, q_ref, triad_branches)
        p_c4, p_e4, p_g4 = pts[triad_branches[0]], pts[triad_branches[1]], pts[triad_branches[2]]

    res_single_cold = _call_ik(ik, {mid_branch: p_e4}, q0=q_zero)
    triad_targets = {triad_branches[0]: p_c4, triad_branches[1]: p_e4, triad_branches[2]: p_g4}
    res_triad_cold = _call_ik(ik, triad_targets, q0=q_zero)

    # Warm start: piccolo spostamento di 2 mm lungo z rispetto alla soluzione appena trovata
    triad_warm_targets = {k: v + np.array([0.0, 0.0, 0.002]) for k, v in triad_targets.items()}
    res_triad_warm = _call_ik(ik, triad_warm_targets, q0=res_triad_cold.q)

    # --- Pannello B: benchmark 100 target casuali (pollice, medio, mignolo, 80% limiti) ---
    rng = np.random.default_rng(42)
    mid_lim = 0.5 * (lo + hi)
    half_span = 0.4 * (hi - lo)  # 80% dell'escursione totale

    histories = []
    iters = []
    n_trials = 100
    for _ in range(n_trials):
        q_rand = mid_lim + rng.uniform(-1.0, 1.0, size=20) * half_span
        targets = _tip_positions(rb, q_rand, triad_branches)
        res = _call_ik(ik, targets, q0=q_zero, max_iter=600)
        h_mm = np.asarray(res.history, dtype=float) * 1e3
        histories.append(h_mm)
        iters.append(len(h_mm))

    print(
        f"Benchmark {n_trials} target casuali -> iterazioni medie: {np.mean(iters):.1f}, "
        f"mediana: {np.median(iters):.1f}, max: {np.max(iters)}"
    )

    max_len = int(np.percentile(iters, 95))
    max_len = max(max_len, 25)
    # Pad delle curve già arrivate a convergenza con il proprio errore finale
    mat = np.zeros((n_trials, max_len))
    for i, h in enumerate(histories):
        L = min(len(h), max_len)
        mat[i, :L] = h[:L]
        if L < max_len:
            mat[i, L:] = h[-1]

    x_bench = np.arange(1, max_len + 1)
    q25 = np.percentile(mat, 25, axis=0)
    q50 = np.percentile(mat, 50, axis=0)
    q75 = np.percentile(mat, 75, axis=0)

    # --- Figura ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)

    # Pannello A
    for label, res, color, ls, mk in [
        (f"Dito medio E4 (cold start, {len(res_single_cold.history)} it.)", res_single_cold, "#1f77b4", "-", "o"),
        (f"Triade C4–E4–G4 (cold start, {len(res_triad_cold.history)} it.)", res_triad_cold, "#d62728", "-", "s"),
        (f"Triade C4–E4–G4 (warm start, {len(res_triad_warm.history)} it.)", res_triad_warm, "#2ca02c", "--", "^"),
    ]:
        h_mm = np.asarray(res.history, dtype=float) * 1e3
        k = np.arange(1, len(h_mm) + 1)
        ax1.semilogy(k, h_mm, color=color, ls=ls, lw=2.0, marker=mk, ms=4, markevery=max(1, len(k) // 10), label=label)

    ax1.axhline(tol_mm, color="k", ls=":", lw=1.2, label=rf"Tolleranza $\varepsilon = {tol_mm:g}$ mm")
    ax1.set_title("Convergenza DLS: cold start vs warm start", fontsize=10)
    ax1.set_xlabel("Iterazione $h$")
    ax1.set_ylabel(r"Norma dell'errore $\|\boldsymbol{e}_h\|$ [mm]")
    ax1.grid(True, which="both", alpha=0.28)
    ax1.legend(fontsize=8, loc="upper right")

    # Pannello B
    for h in histories:
        k = np.arange(1, len(h) + 1)
        ax2.semilogy(k, h, color="#9ecae1", lw=0.6, alpha=0.35)
    ax2.fill_between(x_bench, q25, q75, color="#1f77b4", alpha=0.25, label="Intervallo interquartile (25°–75°)")
    ax2.semilogy(x_bench, q50, color="#08519c", lw=2.2, label=f"Mediana (media {np.mean(iters):.1f} it.)")
    ax2.axhline(tol_mm, color="k", ls=":", lw=1.2, label=rf"Tolleranza $\varepsilon = {tol_mm:g}$ mm")
    ax2.set_xlim(1, max_len)
    ax2.set_title("Benchmark multi-catena (100 target casuali, 3 dita)", fontsize=10)
    ax2.set_xlabel("Iterazione $h$")
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out = ROOT / "docs" / "images" / "kinematics" / "ik_convergence.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Salvata: {out}")


if __name__ == "__main__":
    main()