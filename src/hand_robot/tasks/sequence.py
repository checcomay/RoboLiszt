"""Fingered note sequences (scales, melodies) in Python: press strokes, hand shifts by the carriage, thumb-under / finger-over crossing.

A sequence is a list of Note(note, finger, beats).  For every note the planner builds one press stroke of its finger
(hover -> key bottom -> hover, quintic, the key-top crossing speed ``v_cross`` sets the MIDI velocity), and moves the hand base
(the carriage y) only when the finger would have to reach more than ``reach_tol`` keys from its neutral position:

    neutral position of finger f  =  base_y + off[f]          (off: -2 .. +2 keys, from the READY five-finger position)

THUMB CROSSING.  When the thumb has to travel two or more keys (thumb UNDER the other fingers, e.g. the left-hand descent A -> G
with fingers 3 -> 1) only the share (1 - thumb_under_share) of the distance is covered by the carriage: the rest is a real reach
of the thumb under the palm, while the other fingers are lifted to ``z_cross``.  When another finger passes OVER the thumb (the
ascent G -> A, fingers 1 -> 3) the hand shifts completely and the thumb is lowered.  The clearance between the thumb and the other
fingers (capsule model, radii R_THUMB / R_FINGER) is measured along the whole run and inside the crossing windows.

LEFT HAND.  The robot is a right hand.  ``hand="left"`` mirrors the pitch axis of the keyboard (Keyboard mirror=True): the same robot
then plays like a left hand (thumb on the highest note of the position).  Kinematics, dynamics and sound are exact for the mirror
image; the viewers mirror the picture back.  Times are simulation times.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from hand_robot.piano.keyboard import Keyboard
from hand_robot.planning import trajectory as tj
from .common import Scene, TaskResult, FINGERS

READY = {
    "right": {"thumb": "C4", "index": "D4", "middle": "E4", "ring": "F4", "little": "G4"},
    "left": {"little": "C3", "ring": "D3", "middle": "E3", "index": "F3", "thumb": "G3"},
}
FINGER_NUM = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "little": 5}
NUM_FINGER = {v: k for k, v in FINGER_NUM.items()}
R_THUMB, R_FINGER = 0.0098, 0.0065            # capsule radii for the clearance check [m]


@dataclass
class Note:
    note: str
    finger: str
    beats: float = 1.0


def notes_from(spec) -> list[Note]:
    """[("C3", 5, 1.0), ("D3", 4, 1.0), ...] -> [Note]  (finger given as the usual number 1..5, 1 = thumb)."""
    return [Note(n, NUM_FINGER[f], b) for n, f, b in spec]


@dataclass
class SeqParams:
    bpm: float = 60.0
    v_cross: float = 0.10          # m/s  key-top crossing speed of the finger (-> MIDI velocity ~ 90)
    t_up: float = 0.18             # s    lift after the release
    legato: float = 0.9            # fraction of the beat during which the key is held
    min_bottom: float = 0.04       # s    minimum time at the key bottom
    lead: float = 0.5              # s    still time before the first stroke
    reach_tol: float = 1.0         # keys a finger may reach from its neutral position without moving the hand
    thumb_under_share: float = 0.4 # share of a thumb-under travel done by the thumb itself (the rest by the carriage)
    shift_min: float = 0.35        # s    shortest hand shift
    z_cross: float = 0.040         # m    height of the other fingers while the thumb goes under
    thumb_low: float = 0.010       # m    thumb height while a finger passes over it
    wrist_weight: float = 3.0
    w_hover: float = 0.25


@dataclass
class Ev:
    note: str
    finger: str
    beats: float
    y_key: float
    t_on: float = 0.0
    T: float = 0.0
    t_s: float = 0.0
    t_r: float = 0.0
    t_e: float = 0.0
    kind: str = ""
    shift: tuple | None = None
    t_b0: float = 0.0


def hand_scene(scene: Scene, hand: str) -> Scene:
    """Scene copy with the keyboard of the chosen hand (left = mirrored pitch axis) and the hand base at its READY position."""
    s = copy.copy(scene)
    cfg = copy.deepcopy(scene.config)
    cfg["piano"]["mirror"] = (hand == "left")
    cfg["piano"]["home_note"] = READY[hand]["middle"]
    s.config = cfg
    s.kb = Keyboard(cfg)
    s.base_home = s.kb.base_home()
    s.base_rest = s.kb.base_home(play=False)
    return s


def is_left_hand(res: TaskResult) -> bool:
    val = res.extras.get("hand_left")
    return bool(val is not None and int(np.asarray(val).ravel()[0]))


def scene_for_result(scene: Scene, res: TaskResult) -> Scene:
    """Return a mirrored Scene if ``res`` was planned for the left hand, otherwise ``scene``."""
    return hand_scene(scene, "left") if is_left_hand(res) else scene


# ------------------------------------------------------------------------------------------------ schedule
def schedule(kb, hand: str, notes: list[Note], p: SeqParams, v_max: float = 1.0, a_max: float = 12.0):
    spb, w = 60.0 / p.bpm, kb.width
    off = {f: kb.key_y(READY[hand][f]) - kb.key_y(READY[hand]["middle"]) for f in READY[hand]}
    zh, zp = kb.hover_height, -kb.press_depth
    tau = np.linspace(0.0, 1.0, 4001)
    ts = float(tau[int(np.argmax(zh + (zp - zh) * tj.quintic(tau) <= 0.0))])      # stroke fraction at the key-top crossing
    T_down = (zh - zp) * 30.0 * ts ** 2 * (1 - ts) ** 2 / p.v_cross               # crossing speed = D * s'(ts) / T
    t_pre = ts * T_down
    evs, warns, y_cur, last_end, prev = [], [], kb.base_home()[1], 0.0, None
    t_on = p.lead + t_pre
    for n in notes:
        e = Ev(n.note, n.finger, n.beats, kb.key_y(n.note), t_on=t_on, T=T_down, t_s=t_on - t_pre)
        e.t_r = max(t_on + p.legato * n.beats * spb, e.t_s + T_down + p.min_bottom)
        e.t_e = e.t_r + p.t_up
        mis = e.y_key - (y_cur + off[n.finger])
        if abs(mis) > p.reach_tol * w + 1e-9:
            e.kind = "jump"
            if prev is not None and n.finger == "thumb" and prev.finger != "thumb":
                # thumb UNDER: it lands beyond the previous finger, on the side where that finger normally is
                if np.sign(off[prev.finger] - off["thumb"]) * (e.y_key - prev.y_key) > 0.9 * w:
                    e.kind = "under"
            elif prev is not None and prev.finger == "thumb" and n.finger != "thumb":
                # finger OVER the thumb: it lands beyond the thumb, on the thumb side
                if np.sign(off["thumb"] - off[n.finger]) * (e.y_key - prev.y_key) > 0.9 * w:
                    e.kind = "over"
            y_new = y_cur + (1.0 - (p.thumb_under_share if e.kind == "under" else 0.0)) * mis
            d = abs(y_new - y_cur)
            T_sh = max(p.shift_min, 1.875 * d / v_max, float(np.sqrt(5.7735 * d / a_max)))
            t_b, t_a = e.t_s, max(e.t_s - T_sh, last_end, 0.0)
            if t_b - t_a < 0.7 * T_sh:
                warns.append(f"{n.note}: hand shift of {1e3 * d:.0f} mm compressed to {t_b - t_a:.2f} s (tempo too high)")
            e.shift, e.t_b0, last_end, y_cur = (t_a, t_b, y_cur, y_new), t_a, t_b, y_new
            for q in evs:                                                        # the previous keys are released before the hand moves
                if q.t_r > t_a:
                    q.t_r = max(q.t_s + q.T + p.min_bottom, t_a)
                    q.t_e = q.t_r + p.t_up
        else:
            e.t_b0 = e.t_s - 0.25
        for q in reversed(evs):                                                  # the same finger must be up before its next stroke
            if q.finger == n.finger:
                if e.t_s < q.t_e:
                    q.t_r = max(q.t_s + q.T + p.min_bottom, e.t_s - p.t_up)
                    q.t_e = q.t_r + p.t_up
                    if e.t_s < q.t_e - 1e-9:
                        warns.append(f"{n.note}: same finger re-strikes before it is up (tempo too high)")
                break
        evs.append(e)
        prev, t_on = e, t_on + n.beats * spb
    wins = []                                                                    # (fingers, t0, t1, height change)
    for e in evs:
        if e.kind == "under":
            wins.append(([f for f in FINGER_NUM if f != "thumb"], e.shift[0], e.t_on + 0.15, p.z_cross - zh))
        elif e.kind == "over":
            wins.append((["thumb"], e.shift[0], e.t_on + 0.15, p.thumb_low - zh))
    return evs, wins, warns, off


def build_targets(kb, evs, wins, off, p: SeqParams, dt: float):
    zh, zp = kb.hover_height, -kb.press_depth
    t_end = max(e.t_e for e in evs) + 0.5
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    N = len(t)
    y0 = kb.base_home()[1]
    yb = np.full(N, y0)
    for e in evs:
        if e.shift:
            ta, tb, ya, yb1 = e.shift
            yb = yb + (yb1 - ya) * tj.quintic((t - ta) / (tb - ta))
    names = list(FINGER_NUM)
    Z = {f: np.full(N, zh) for f in names}
    HARD = {f: np.zeros(N, bool) for f in names}
    YK = {f: np.zeros(N) for f in names}
    BETA = {f: np.zeros(N) for f in names}
    for e in evs:
        z = np.full(N, zh)
        m = (t >= e.t_s) & (t < e.t_s + e.T)
        z[m] = zh + (zp - zh) * tj.quintic((t[m] - e.t_s) / e.T)
        m = (t >= e.t_s + e.T) & (t < e.t_r)
        z[m] = zp
        m = (t >= e.t_r) & (t < e.t_e)
        z[m] = zp + (zh - zp) * tj.quintic((t[m] - e.t_r) / p.t_up)
        Z[e.finger] += z - zh
        HARD[e.finger] |= (t >= e.t_s) & (t < e.t_e)
        act = (t >= e.t_b0) & (t < e.t_e + 0.10)
        beta = tj.quintic((t - e.t_b0) / (e.t_s - e.t_b0 + 1e-9)) * (1.0 - tj.quintic((t - e.t_r) / (e.t_e + 0.10 - e.t_r)))
        YK[e.finger][act], BETA[e.finger][act] = e.y_key, beta[act]
    for fs, t0, t1, dz in wins:
        wv = tj.quintic((t - t0) / 0.2) * (1.0 - tj.quintic((t - t1) / 0.2))
        for f in fs:
            Z[f] = Z[f] + dz * wv
    tg = []
    for k in range(N):
        d = {}
        for f in names:
            yn = yb[k] + off[f]
            d[FINGERS[f]] = np.array([kb.x_for(f), yn + BETA[f][k] * (YK[f][k] - yn), kb.z_surface + Z[f][k]])
        tg.append(d)
    hard = [{FINGERS[f]: bool(HARD[f][k]) for f in names} for k in range(N)]
    shifting = np.zeros(N, bool)
    for e in evs:
        if e.shift:
            shifting |= (t >= e.shift[0]) & (t < e.shift[1])
    return t, yb, tg, hard, shifting


# ------------------------------------------------------------------------------------------------ thumb clearance
def _seg_dist(p0, p1, q0, q1):
    u, v, w0 = p1 - p0, q1 - q0, p0 - q0
    a, b, c, d, e = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1), (u * w0).sum(-1), (v * w0).sum(-1)
    den = a * c - b * b
    s = np.where(den > 1e-12, np.clip((b * e - c * d) / np.maximum(den, 1e-12), 0, 1), 0.0)
    t = np.clip(np.where(c > 1e-12, (b * s + e) / np.maximum(c, 1e-12), 0.0), 0, 1)
    s = np.where(a > 1e-12, np.clip((b * t - d) / np.maximum(a, 1e-12), 0, 1), 0.0)
    return np.linalg.norm((p0 + s[..., None] * u) - (q0 + t[..., None] * v), axis=-1)


def thumb_clearance(robot, q) -> float:
    """Smallest gap [m] between the thumb and any other finger (capsules along the joint polylines); negative = interpenetration."""
    _, fp, _ = robot.chains(q)
    th = np.asarray(fp["finger_5"])
    a0, a1 = th[:-1], th[1:]
    best = np.inf
    for name, pts in fp.items():
        if name == "finger_5":
            continue
        pts = np.asarray(pts)
        b0, b1 = pts[:-1], pts[1:]
        d = _seg_dist(a0[:, None], a1[:, None], b0[None], b1[None])
        best = min(best, float(d.min()) - R_THUMB - R_FINGER)
    return best


# ------------------------------------------------------------------------------------------------ the task
def run_sequence(scene: Scene, name: str, hand: str, notes: list[Note], p: SeqParams | None = None, clearance_step: int = 4) -> list[TaskResult]:
    p = p or SeqParams()
    sc = hand_scene(scene, hand)
    kb = sc.kb
    car = sc.carriage
    evs, wins, warns, off = schedule(kb, hand, notes, p, float(car.get("max_speed", 1.0)), float(car.get("max_accel", 12.0)))
    t, yb, tg, hard, shifting = build_targets(kb, evs, wins, off, p, sc.dt)
    base0 = sc.base_home
    q0 = sc.ready_posture(READY[hand])
    w = np.ones(len(sc.robot.dh))
    w[:2] = p.wrist_weight
    qs, q = np.zeros((len(t), len(sc.robot.dh))), q0.copy()
    for k in range(len(t)):
        tw = {b: (1.0 if h else p.w_hover) for b, h in hard[k].items()}
        r = sc.solve_robust(tg[k], q, np.array([base0[0], yb[k], base0[2]]), weights=w, q_rest=q0, k_null=0.2, task_weights=tw, min_iterations=25)
        if not r.success:
            raise RuntimeError(f"IK failed at t = {t[k]:.2f} s (error {r.error_norm:.2e} m, per finger {r.errors}); "
                               f"a gentler tempo, thumb_under_share or reach_tol may help")
        q = r.q
        qs[k] = q
    bases = np.column_stack([np.full(len(t), base0[0]), yb, np.full(len(t), base0[2])])
    phase = ["shift" if s else "play" for s in shifting]
    res = sc.assemble(name, [(phase, qs, bases)])
    n_run = len(t)
    res = sc.return_to_ready(res, q_ready=q0, base_ready=base0, duration=0.8)

    # ---- metrics (after the return move)
    tips = sc.tip_traj(res)
    bnames = list(sc.robot.branches)
    perr = []
    for e in evs:
        k = int(np.argmin(np.abs(res.t - 0.5 * (e.t_s + e.T + e.t_r))))
        perr.append(np.linalg.norm(tips[k, bnames.index(FINGERS[e.finger])] - kb.pressed_point(e.note, e.finger)))
    idx = np.arange(0, n_run, clearance_step)
    clear = np.array([thumb_clearance(sc.robot, qs[i]) for i in idx])
    tc = t[idx]
    cross = [e for e in evs if e.kind in ("under", "over")]
    cwin = []
    for e in cross:
        sel = (tc >= e.shift[0]) & (tc <= e.t_on + 0.3)
        cwin.append(1e3 * float(clear[sel].min()) if sel.any() else float("nan"))
    shifts = [e for e in evs if e.shift]
    res.metrics = {
        **sc.common_metrics(res),
        "n_notes": len(evs),
        "tempo_bpm": p.bpm,
        "press_error_mm_max": 1e3 * float(max(perr)),
        "n_hand_shifts": len(shifts),
        "hand_shift_max_mm": 1e3 * max([abs(e.shift[3] - e.shift[2]) for e in shifts], default=0.0),
        "n_thumb_under": sum(e.kind == "under" for e in evs),
        "n_finger_over_thumb": sum(e.kind == "over" for e in evs),
        "thumb_clearance_min_mm": 1e3 * float(clear.min()),
        "thumb_under_clearance_min_mm": min([c for c, e in zip(cwin, cross) if e.kind == "under"], default=float("nan")),
        "finger_over_clearance_min_mm": min([c for c, e in zip(cwin, cross) if e.kind == "over"], default=float("nan")),
        "n_warnings": len(warns),
    }
    res.extras.update(event_t_on=np.array([e.t_on for e in evs]), event_finger=np.array([FINGER_NUM[e.finger] for e in evs]),
                      event_white_index=np.array([kb.white_index(e.note) for e in evs]), event_kind=np.array([("", "under", "over", "jump").index(e.kind) for e in evs]),
                      cross_clearance_mm=np.array(cwin), q_ready=q0, hand_left=np.array([1 if hand == "left" else 0]))
    res.warnings = warns
    for wmsg in warns:
        print("WARNING:", wmsg)
    return [res]