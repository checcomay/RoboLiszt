"""Shared types, actuator limits, and operational-space algebra for controllers."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from hand_robot.dynamics.reduced import ReducedRigidBody

APPROACH, FORCE, RETRACT = 0, 1, 2


@dataclass
class TouchProfile:
    """How the key is touched: approach speed sets the 'dynamics' (loudness), force the hold level."""
    name: str
    v_approach: float      # m/s, descent speed before contact
    f_hold: float          # N, desired normal force once in contact
    t_attack: float        # s, force ramp-up after contact
    t_hold: float = 0.25   # s
    t_release: float = 0.15
    v_retract: float = 0.10


def actuator_limits(
    model: ReducedRigidBody,
    config: dict,
    tau_max_finger: float | None = None,
    tau_max_wrist: float | None = None,
) -> np.ndarray:
    """Per-active-joint torque bounds [Nm] from config (with optional overrides)."""
    act = config["actuators"]
    tw = float(act["tau_max_wrist"] if tau_max_wrist is None else tau_max_wrist)
    tf = float(act["tau_max_finger"] if tau_max_finger is None else tau_max_finger)
    return np.array([tw if j in (1, 2) else tf for j in model.active], dtype=float)


def opspace_matrices(
    M: np.ndarray, J: np.ndarray, reg: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Lambda, Jbar) using a linear solve instead of explicit M^-1."""
    Minv_JT = np.linalg.solve(M, J.T)
    Lam = np.linalg.inv(J @ Minv_JT + reg * np.eye(J.shape[0]))
    Jbar = Minv_JT @ Lam
    return Lam, Jbar


def nullspace_posture_torque(
    M: np.ndarray,
    J: np.ndarray,
    Jbar: np.ndarray,
    qa: np.ndarray,
    qd: np.ndarray,
    q_ref: np.ndarray,
    wn: float,
    zeta: float,
) -> np.ndarray:
    """Dynamically consistent null-space posture torque: N^T M a0."""
    a0 = wn ** 2 * (q_ref - qa) - 2.0 * zeta * wn * qd
    N_T = np.eye(M.shape[0]) - J.T @ Jbar.T
    return N_T @ (M @ a0)


def clamp_torque(tau: np.ndarray, tau_max: np.ndarray) -> tuple[np.ndarray, bool]:
    """Clamp joint torques to [-tau_max, tau_max] and report saturation."""
    saturated = bool(np.any(np.abs(tau) > tau_max))
    return np.clip(tau, -tau_max, tau_max), saturated