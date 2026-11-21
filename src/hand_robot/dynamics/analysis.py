"""Inverse dynamics along planned trajectories (shared by dynamics_task.py and run_analysis.py)."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from hand_robot.dynamics.rigid_body import RigidBodyDynamics
from hand_robot.kinematics.jacobian import position_jacobian
from hand_robot.tasks.common import FINGERS, Scene, TaskResult

BRANCH_TO_FINGER = {v: k for k, v in FINGERS.items()}


def smooth_derivs(x: np.ndarray, dt: float, win: int = 11, poly: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    win = min(win | 1, n if n % 2 else n - 1)
    poly = min(poly, win - 1)
    return (
        savgol_filter(x, win, poly, axis=0),
        savgol_filter(x, win, poly, deriv=1, delta=dt, axis=0),
        savgol_filter(x, win, poly, deriv=2, delta=dt, axis=0),
    )


def all_joint_limits(scene: Scene, tau_finger: float | None = None, tau_wrist: float | None = None) -> np.ndarray:
    act = scene.config["actuators"]
    tw = float(act["tau_max_wrist"] if tau_wrist is None else tau_wrist)
    tf = float(act["tau_max_finger"] if tau_finger is None else tau_finger)
    lim = np.full(scene.robot.N_JOINTS, tf, dtype=float)
    lim[:2] = tw
    return lim


def trajectory_inverse_dynamics(
    scene: Scene,
    res: TaskResult,
    win: int = 11,
    poly: int = 3,
    include_contact: bool = True,
    decompose: bool = False,
    use_base_acc: bool = True,
) -> dict[str, np.ndarray]:
    """Compute RNEA torques along a TaskResult, optionally with key contact and term decomposition."""
    rb, kb = scene.robot, scene.kb
    n_j = rb.N_JOINTS
    dt = float(res.t[1] - res.t[0])
    rbd = RigidBodyDynamics(rb, scene.config)

    q, qd, qdd = smooth_derivs(res.q, dt, win, poly)
    b, _, bdd = smooth_derivs(res.base, dt, win, poly)
    if not use_base_acc:
        bdd = np.zeros_like(bdd)
    tips = scene.tip_traj(res)
    _, vz, _ = smooth_derivs(tips[:, :, 2], dt, win, poly)

    names, n = list(rb.branches), len(res.t)
    out = {
        "q": q, "qd": qd, "qdd": qdd, "bdd": bdd, "tips": tips,
        "tau_req": np.zeros((n, n_j)),
        "tau_free": np.zeros((n, n_j)),
        "tau_contact": np.zeros((n, n_j)),
        "tau_grav": np.zeros((n, n_j)),
        "F_tip": np.zeros((n, len(names))),
        "f_base": np.zeros((n, 3)),
        "n_base": np.zeros((n, 3)),
    }
    if decompose:
        out["tau_inertial"] = np.zeros((n, n_j))
        out["tau_coriolis"] = np.zeros((n, n_j))
        out["tau_friction"] = np.zeros((n, n_j))

    for k in range(n):
        T = rb.forward_kinematics(q[k])
        tau, f0, n0 = rbd.inverse_dynamics(q[k], qd[k], qdd[k], T=T, base_acc=bdd[k], return_base_wrench=True)
        tc, F_sum, M_sum = np.zeros(n_j), np.zeros(3), np.zeros(3)
        if include_contact:
            for j, nm in enumerate(names):
                x = tips[k, j, 0]
                if kb.front_x - 0.002 <= x <= kb.front_x + kb.depth + 0.002:
                    F = kb.contact_force(float(tips[k, j, 2]), float(vz[k, j]))
                    if F > 0.0:
                        tc += position_jacobian(rb, q[k], nm, T)[2] * F
                        Fv = np.array([0.0, 0.0, F])
                        F_sum += Fv
                        M_sum += np.cross(tips[k, j] - b[k], Fv)
                        out["F_tip"][k, j] = F

        out["tau_free"][k] = tau
        out["tau_contact"][k] = tc
        out["tau_req"][k] = tau - tc
        out["tau_grav"][k] = rbd.inverse_dynamics(q[k], None, None, gravity=True, friction=False, T=T)
        out["f_base"][k], out["n_base"][k] = f0 - F_sum, n0 - M_sum
        if decompose:
            out["tau_inertial"][k] = rbd.inverse_dynamics(q[k], None, qdd[k], gravity=False, friction=False, T=T, base_acc=bdd[k])
            out["tau_coriolis"][k] = rbd.inverse_dynamics(q[k], qd[k], None, gravity=False, friction=False, T=T)
            out["tau_friction"][k] = rbd.B * qd[k]

    return out