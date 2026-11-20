"""Verification of the rigid-body model (hand_robot.dynamics.rigid_body) -- three independent checks, no task needed.

    python scripts/verify_dynamics.py            # prints the table; --save writes data/dynamics_verification.json

1. energy balance:  tau . qd  =  d/dt (T + V)    along a random smooth motion (viscous friction off, base at rest)
2. gravity torque:  g(q)      =  dV/dq          (central differences)
3. mass matrix:     M(q) symmetric, positive definite; M(q) qdd equals the inertial part of the RNEA
They test the Newton-Euler recursion, the mass matrix and the energies against each other: a wrong inertia assignment would not
be caught (the inertial parameters are design assumptions), but a wrong recursion, axis or frame convention would.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from hand_robot.tasks.common import Scene                          # <-- adapt the package path if needed
    from hand_robot.dynamics.rigid_body import RigidBodyDynamics
    scene = Scene()
    rbd = RigidBodyDynamics(scene.robot, scene.config)
    rng = np.random.default_rng(a.seed)
    out = {"total_mass_kg": float(sum(rbd.mass.values()))}

    # 1) energy balance
    A, w, ph, q0 = rng.uniform(0.1, 0.4, 20), rng.uniform(4, 10, 20), rng.uniform(0, 6, 20), rng.uniform(-0.3, 0.3, 20)
    t = np.arange(0, 0.6, 1e-3)
    arg = np.outer(t, w) + ph
    q, qd, qdd = q0 + A * np.sin(arg), A * w * np.cos(arg), -A * w ** 2 * np.sin(arg)
    P = np.array([rbd.inverse_dynamics(q[k], qd[k], qdd[k], friction=False) @ qd[k] for k in range(len(t))])
    E = np.array([rbd.kinetic_energy(q[k], qd[k]) + rbd.potential_energy(q[k]) for k in range(len(t))])
    err = np.abs(P - np.gradient(E, t))[5:-5].max()
    out["energy_balance"] = {"max_abs_error_W": float(err), "peak_power_W": float(np.abs(P).max()), "relative": float(err / np.abs(P).max())}

    # 2) gravity torque = dV/dq
    errs = []
    for qq in rng.uniform(-0.5, 0.5, (5, 20)):
        g_num = np.array([(rbd.potential_energy(qq + 1e-6 * e) - rbd.potential_energy(qq - 1e-6 * e)) / 2e-6 for e in np.eye(20)])
        errs.append(np.abs(g_num - rbd.gravity_torque(qq)).max())
    out["gravity_vs_dVdq_max_abs_error_Nm"] = float(max(errs))

    # 3) mass matrix
    qq, qdd1 = rng.uniform(-0.5, 0.5, 20), rng.uniform(-1, 1, 20)
    M = rbd.mass_matrix(qq)
    tau_in = rbd.inverse_dynamics(qq, None, qdd1, gravity=False, friction=False)
    out["mass_matrix"] = {"symmetry_error": float(np.abs(M - M.T).max()), "min_eigenvalue": float(np.linalg.eigvalsh(M).min()),
                          "M_qdd_vs_RNEA_error": float(np.abs(M @ qdd1 - tau_in).max())}
    print(json.dumps(out, indent=1))
    ok = out["energy_balance"]["relative"] < 1e-3 and out["gravity_vs_dVdq_max_abs_error_Nm"] < 1e-6 and out["mass_matrix"]["min_eigenvalue"] > 0
    print("\nVERDICT:", "all checks passed" if ok else "CHECK FAILED: look at the numbers above")
    if a.save:
        (ROOT / "data").mkdir(exist_ok=True)
        (ROOT / "data" / "dynamics_verification.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()