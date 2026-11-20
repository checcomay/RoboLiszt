"""Python keybed: fingertip trajectories -> key motion -> note events (no Gazebo).

Each white key is a 1-DOF body (mass m, spring k, damper c, end stop) with a unilateral contact against the fingertips:

    m d'' = -k d - c d' - k_stop (d - d_max)+  +  N          (d = depression, positive down, N >= 0 contact force)
    constraint:  d >= d_tip(t) = max over the tips above the key of (z_surface - z_tip)+

While a tip is below the key top the key follows it (kinematic contact: the tasks 1-4 are position-controlled); once the tip
leaves, the key returns on its own dynamics (spring + damper), so the release lags a fast finger lift like a real key.
The depression of every touched key is then fed to the same KeyPressDetector used by the Gazebo sound node
(note = key, intensity = descent speed between motion_depth and trigger_depth), sampled at 2 kHz.
Black keys are not modelled (the tasks only play white keys).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from hand_robot.audio.detector import KeyPressDetector, pair_events

WHITE_NAMES = [f"{n}{o}" for o in range(2, 7) for n in "CDEFGAB"]


@dataclass
class KeyBedParams:
    mass: float = 0.03            # kg   white key (same value as the Gazebo world)
    dt: float = 0.0005            # s    integration / detector sample time (2 kHz)
    x_margin: float = 0.002       # m    tolerance on the key footprint along x


@dataclass
class KeyBedResult:
    t: np.ndarray                          # (T,) fine time grid
    depth: dict[int, np.ndarray]           # midi -> depression [m]
    force: dict[int, np.ndarray]           # midi -> load the fingertip must sustain: spring + damper + end stop [N]
    names: dict[int, str]                  # midi -> note name
    events: list = field(default_factory=list)   # KeyEvent, time ordered
    notes: list = field(default_factory=list)    # [(t_on, midi, velocity, t_off)] from pair_events


class KeyBed:
    def __init__(self, kb, midi_of, cfg: dict, params: KeyBedParams | None = None):
        """kb: Keyboard (width, front_x, depth, press_depth, z_surface, key_y(note), white_index(note), k_key, c_key);
        midi_of: note name -> MIDI number; cfg: robot.yaml dict (sound.* thresholds)."""
        self.kb, self.cfg, self.p = kb, cfg, params or KeyBedParams()
        self.k, self.c = float(kb.k_key), float(kb.c_key)
        self.k_stop = float(cfg["piano"].get("key_stop_stiffness", 8000.0))
        self.d_max = float(kb.press_depth)
        self.w = float(kb.width)
        self.x0, self.x1 = float(kb.front_x), float(kb.front_x + kb.depth)
        self.y_ref, self.wi_ref = float(kb.key_y("C4")), int(kb.white_index("C4"))
        self.by_wi = {int(kb.white_index(n)): (n, int(midi_of(n))) for n in WHITE_NAMES}

    # ------------------------------------------------------------------------------------------ simulation
    def run(self, t, tips) -> KeyBedResult:
        """t (N,), tips (N, F, 3): fingertip (TCP) positions in the keyboard frame, z = 0 at the key tops."""
        t = np.asarray(t, float)
        tf = np.arange(t[0], t[-1] + 1e-12, self.p.dt)
        P = PchipInterpolator(t, tips.reshape(len(t), -1), axis=0)(tf).reshape(len(tf), tips.shape[1], 3)
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        inx = (x >= self.x0 - self.p.x_margin) & (x <= self.x1 + self.p.x_margin)
        wi = self.wi_ref + np.rint((y - self.y_ref) / self.w).astype(int)
        d_tip = np.where(inx, np.clip(self.kb.z_surface - z, 0.0, None), 0.0)          # (T, F) penetration below the key top
        res = KeyBedResult(tf, {}, {}, {})
        touched = sorted({int(k) for k in np.unique(wi[d_tip > 0.0]) if int(k) in self.by_wi})
        for k0 in touched:
            name, m = self.by_wi[k0]
            dk = np.where(wi == k0, d_tip, 0.0).max(axis=1)
            res.depth[m], res.force[m] = self._key_dynamics(dk)
            res.names[m] = name
        det = KeyPressDetector.from_config(self.cfg)
        ev = []
        for m, d in res.depth.items():
            for i in range(len(tf)):
                ev += det.update(float(tf[i]), m, -float(d[i]))
        res.events = sorted(ev, key=lambda e: e.t)
        res.notes = pair_events(res.events)
        return res

    def _key_dynamics(self, d_tip):
        n, dt, m = len(d_tip), self.p.dt, self.p.mass
        d, v = 0.0, 0.0
        depth, force = np.zeros(n), np.zeros(n)
        for i in range(n):
            f_free = -self.k * d - self.c * v - (self.k_stop * (d - self.d_max) if d > self.d_max else 0.0)
            v_new = v + f_free / m * dt
            d_new = d + v_new * dt
            if d_new < d_tip[i]:                                   # the fingertip pushes the key: kinematic contact
                v_new = (d_tip[i] - d_tip[i - 1]) / dt if i else 0.0
                d_new = d_tip[i]
                force[i] = max(self.k * d_new + self.c * v_new + (self.k_stop * (d_new - self.d_max) if d_new > self.d_max else 0.0), 0.0)
            if d_new < 0.0:
                d_new, v_new = 0.0, 0.0
            d, v = d_new, v_new
            depth[i] = d
        return depth, force

    # ------------------------------------------------------------------------------------------ results
    def table(self, res: KeyBedResult) -> list[dict]:
        rows = []
        for t_on, m, vel, t_off in res.notes:
            sel = res.t >= t_on
            end = res.t[-1] if t_off is None else t_off
            seg = sel & (res.t <= end)
            ev = next(e for e in res.events if e.on and e.midi == m and abs(e.t - t_on) < 1e-9)
            rows.append(dict(note=res.names[m], midi=m, t_on=float(t_on), t_off=None if t_off is None else float(t_off),
                             hold_s=float(end - t_on), velocity=int(vel), speed_m_s=float(ev.speed),
                             depth_max_mm=float(1e3 * res.depth[m][seg].max()), force_max_N=float(res.force[m][seg].max())))
        return rows