"""Fingered note sequences (scales, melodies) in Python: press strokes, hand shifts, legato & thumb crossing.

LEGATO, OPEN-HAND SPACING AND THUMB CROSSING.  A finger stays on its key until the next key reaches the key top
(``release_lag`` later), so notes overlap (legato); only a real hand jump releases the key early.
To prevent non-thumb fingers (index, middle, ring, little) from overlapping when playing shifted phrases
(e.g. G4-A4-G4-F4-E4 with fingers 4-5-4-3-2), idle fingers hold their lateral spread for ``open_hold`` s
before relaxing smoothly over ``open_return`` s, and adjacent non-thumb fingers maintain at least
``min_finger_gap`` key widths of lateral separation.

LEFT HAND.  The robot is a right hand.  ``hand="left"`` mirrors the keyboard pitch axis (``Keyboard mirror=True``), which puts
low notes on the left and high notes on the right as seen by the pianist.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from hand_robot.piano.keyboard import Keyboard
from hand_robot.planning import trajectory as tj
from .common import FINGERS, Scene, TaskResult

READY = {
    "right": {"thumb": "C4", "index": "D4", "middle": "E4", "ring": "F4", "little": "G4"},
    "left": {"little": "C3", "ring": "D3", "middle": "E3", "index": "F3", "thumb": "G3"},
}
FINGER_NUM = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "little": 5}
NUM_FINGER = {v: k for k, v in FINGER_NUM.items()}

# Ordered by increasing y in keyboard/robot frame for BOTH right and mirrored-left keyboards
NON_THUMB = ("index", "middle", "ring", "little")
R_THUMB, R_FINGER = 0.0098, 0.0065  # capsule radii for the clearance check [m]


@dataclass
class Note:
    note: str
    finger: str
    beats: float = 1.0


def notes_from(spec) -> list[Note]:
    """[("C3", 5, 1.0), ("D3", 4, 1.0), ...] -> [Note] (finger 1..5, 1 = thumb)."""
    return [Note(n, NUM_FINGER[f], b) for n, f, b in spec]


@dataclass
class SeqParams:
    bpm: float = 60.0
    v_cross: float = 0.10           # m/s  key-top crossing speed (-> MIDI velocity ~ 90)
    t_up: float = 0.18              # s    lift after release
    legato: float = 0.9             # beat fraction held for last note and before a hand jump
    legato_full: bool = True        # overlap adjacent notes unless the hand jumps
    release_lag: float = 0.02       # s    release delay after next key reaches key top
    same_key_gap: float = 0.20      # s    re-articulation gap when the same note is repeated
    min_bottom: float = 0.04        # s    minimum hold at key bottom
    lead: float = 0.5               # s    still time before first stroke
    reach_tol: float = 1.0          # keys reachable from neutral without moving carriage
    thumb_under_share: float = 0.4  # share of thumb-under travel covered by thumb reach
    legato_over: bool = True        # keep thumb down while a finger passes over it
    twist_deg: float = 15.0         # deg  wrist deviation (J1) twist during crossing (0 = none)
    lock_deviation: bool = True     # lock J1 to the planned twist profile
    shift_min: float = 0.35         # s    shortest hand jump
    shift_min_cross: float = 0.30   # s    shortest crossing shift
    z_cross: float = 0.040          # m    clearance height during crossing
    thumb_low: float = 0.010        # m    thumb height while a finger passes over it (when legato_over=False)
    floor_height: float = 0.010     # m    minimum height above keys for idle fingers (IK floor)
    min_finger_gap: float = 1.0     # keys minimum lateral spacing between adjacent non-thumb fingers (2-3-4-5)
    open_hold: float = 0.65         # s    keep a laterally opened finger open before relaxing to neutral
    open_return: float = 0.25       # s    smooth quintic return duration from opened posture to neutral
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
    shifts: list = field(default_factory=list)  # [(t_a, t_b, y_from, y_to)]
    t_b0: float = 0.0
    prev_finger: str = ""
    cross: tuple | None = None                  # (start, end) of crossing
    twist: float = 0.0                          # deg
    tw: tuple | None = None                     # twist window (ta, tb, tc, td)


def hand_scene(scene: Scene, hand: str) -> Scene:
    """Scene copy configured for the chosen hand (left = mirrored pitch axis) at its READY pose."""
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


def is_dual_hand(res: TaskResult) -> bool:
    val = res.extras.get("dual_hand")
    return bool(val is not None and int(np.asarray(val).ravel()[0]))


def task_scene_and_tips(scene: Scene, res: TaskResult) -> tuple[Scene, np.ndarray]:
    """Return (keyboard_scene, tips) in a single consistent frame.

    For dual-hand tasks, returns the pianist-frame scene (``hand='left'``, ``pitch_sign=-1``,
    low notes on the left / high notes on the right) and ``tips`` of shape ``(N, 10, 3)``
    with left-hand tips ``[:, :5]`` and y-reflected right-hand tips ``[:, 5:]``.
    """
    if is_dual_hand(res):
        sc_l = hand_scene(scene, "left")
        sc_r = hand_scene(scene, "right")
        res_l = TaskResult(res.name + "_L", res.t, res.extras["q_left"], res.extras["base_left"], res.phase)
        res_r = TaskResult(res.name + "_R", res.t, res.extras["q_right"], res.extras["base_right"], res.phase)
        tips_l = sc_l.tip_traj(res_l)
        tips_r = sc_r.tip_traj(res_r)
        tips_r = tips_r * np.array([1.0, -1.0, 1.0])  # map RH (+y = high) -> pianist frame (-y = high)
        return sc_l, np.concatenate([tips_l, tips_r], axis=1)
    sc = scene_for_result(scene, res)
    return sc, sc.tip_traj(res)


def _quintic_crossing_fraction(zh: float, zp: float) -> float:
    """Exact fraction ts in (0, 1) where zh + (zp - zh) * quintic(ts) = 0 (Newton-Raphson)."""
    target = zh / (zh - zp)
    u = 0.5
    for _ in range(8):
        s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        ds = 30.0 * u * u * (1.0 - u) * (1.0 - u)
        u = float(np.clip(u - (s - target) / max(ds, 1e-12), 1e-6, 1.0 - 1e-6))
    return u


# -------------------------------------------------------------------------------------- schedule
def schedule(kb: Keyboard, hand: str, notes: list[Note], p: SeqParams, v_max: float = 1.0, a_max: float = 12.0):
    spb, w = 60.0 / p.bpm, kb.width
    off = {f: kb.key_y(READY[hand][f]) - kb.key_y(READY[hand]["middle"]) for f in READY[hand]}
    zh, zp = kb.hover_height, -kb.press_depth
    ts = _quintic_crossing_fraction(zh, zp)
    T_down = (zh - zp) * 30.0 * ts ** 2 * (1.0 - ts) ** 2 / p.v_cross
    t_pre = ts * T_down

    def shift_time(d: float, t_min: float) -> float:
        return max(t_min, 1.875 * d / v_max, float(np.sqrt(5.7735 * d / a_max)))

    evs: list[Ev] = []
    warns: list[str] = []
    y_cur, last_end, prev = float(kb.base_home()[1]), 0.0, None
    t_on = p.lead + t_pre

    for n in notes:
        e = Ev(
            n.note, n.finger, n.beats, kb.key_y(n.note),
            t_on=t_on, T=T_down, t_s=t_on - t_pre,
            prev_finger=prev.finger if prev else "",
        )
        e.t_r = max(t_on + p.legato * n.beats * spb, e.t_s + T_down + p.min_bottom)
        e.t_e = e.t_r + p.t_up
        mis = e.y_key - (y_cur + off[n.finger])
        hold_prev = False
        e.t_b0 = e.t_s - 0.25

        if abs(mis) > p.reach_tol * w + 1e-9:
            e.kind = "jump"
            if prev is not None and n.finger == "thumb" and prev.finger != "thumb":
                if np.sign(off[prev.finger] - off["thumb"]) * (e.y_key - prev.y_key) > 0.9 * w:
                    e.kind = "under"
            elif prev is not None and prev.finger == "thumb" and n.finger != "thumb":
                if np.sign(off["thumb"] - off[n.finger]) * (e.y_key - prev.y_key) > 0.9 * w:
                    e.kind = "over"

            if e.kind == "under" or (e.kind == "over" and p.legato_over):
                # Legato crossing: previous finger stays down; hand twists and shifts in two parts
                hold_prev = True
                rho = p.thumb_under_share if e.kind == "under" else 0.0
                pre_mag = min((1.0 - rho) * abs(mis), p.reach_tol * w)
                pre = float(np.sign(mis) * pre_mag)
                post = float(mis - pre)
                if pre_mag > 1e-6:
                    t_req = shift_time(pre_mag, p.shift_min_cross)
                    t_b = e.t_s
                    t_a = max(t_b - t_req, last_end, prev.t_s + prev.T + 0.05, 0.0)
                    if t_b - t_a < 0.7 * t_req:
                        warns.append(f"{n.note}: approach shift compressed to {t_b - t_a:.2f} s (tempo too high)")
                    e.shifts.append((t_a, t_b, y_cur, y_cur + pre))
                    e.t_b0 = t_a
                else:
                    e.t_b0 = e.t_s - 0.3

                t_next_s = t_on + n.beats * spb - t_pre
                t_c = t_on + 0.12
                t_d = t_c + shift_time(abs(post), p.shift_min_cross)
                if t_d > t_next_s - 0.05:
                    warns.append(f"{n.note}: realignment after crossing compressed (tempo too high)")
                    t_d = max(t_c + 0.15, t_next_s - 0.05)
                e.shifts.append((t_c, t_d, y_cur + pre, y_cur + mis))
                e.cross, last_end, y_cur = (e.t_b0, t_d), t_d, y_cur + mis
                if p.twist_deg:
                    e.twist = float(np.sign(mis) * p.twist_deg)  # +q1 swings fingers towards +y
                    e.tw = (e.t_b0, max(e.t_s, e.t_b0 + 0.05), t_c, t_d)
            else:
                # Hand jump: release previous keys before moving the carriage
                y_new = y_cur + (1.0 - (p.thumb_under_share if e.kind == "under" else 0.0)) * mis
                d = abs(y_new - y_cur)
                T_sh = shift_time(d, p.shift_min)
                t_b, t_a = e.t_s, max(e.t_s - T_sh, last_end, 0.0)
                if t_b - t_a < 0.7 * T_sh:
                    warns.append(f"{n.note}: hand shift of {1e3 * d:.0f} mm compressed to {t_b - t_a:.2f} s (tempo too high)")
                e.shifts.append((t_a, t_b, y_cur, y_new))
                e.t_b0, last_end, y_cur = t_a, t_b, y_new
                e.cross = (t_a, t_b)
                for q_ev in evs:
                    if q_ev.t_r > t_a:
                        q_ev.t_r = max(q_ev.t_s + q_ev.T + p.min_bottom, t_a)
                        q_ev.t_e = q_ev.t_r + p.t_up
                        if q_ev.t_r > t_a + 1e-9:
                            warns.append(
                                f"{q_ev.note}: key still down while the hand starts to move before {n.note} (tempo too high)"
                            )
        elif prev is not None and p.legato_full and prev.finger != n.finger:
            hold_prev = True

        if hold_prev:
            prev.t_r = max(prev.t_s + prev.T + p.min_bottom, e.t_on + p.release_lag)
            prev.t_e = prev.t_r + p.t_up

        # Repeated note: force a clean release so the key rises before being re-struck.
        # If the finger also changes (substitution, e.g. G4(5) -> G4(4)), release early enough
        # for the outgoing finger to clear the key and glide aside in sync with the incoming finger.
        if prev is not None and prev.note == n.note:
            if prev.finger != n.finger:
                prev.t_r = max(prev.t_s + prev.T + p.min_bottom, min(e.t_on - p.same_key_gap, e.t_s - 0.22))
                prev.t_e = prev.t_r + p.t_up
                t_clear = prev.t_r + 0.45 * p.t_up
                e.t_b0 = max(e.t_b0, min(t_clear, e.t_s - 0.08))
            else:
                prev.t_r = max(prev.t_s + prev.T + p.min_bottom, e.t_on - p.same_key_gap)
                prev.t_e = prev.t_r + p.t_up

        # Same finger must be up before its next stroke
        for q_ev in reversed(evs):
            if q_ev.finger == n.finger:
                if e.t_s < q_ev.t_e:
                    q_ev.t_r = max(q_ev.t_s + q_ev.T + p.min_bottom, e.t_s - p.t_up)
                    q_ev.t_e = q_ev.t_r + p.t_up
                    if e.t_s < q_ev.t_e - 1e-9:
                        warns.append(f"{n.note}: same finger re-strikes before it is up (tempo too high)")
                break

        evs.append(e)
        prev, t_on = e, t_on + n.beats * spb

    wins = []  # (fingers, t0, t1, height change)
    for e in evs:
        if not (e.cross and e.kind in ("under", "over")):
            continue
        if e.kind == "under":
            wins.append(([f for f in FINGER_NUM if f not in ("thumb", e.prev_finger)], e.cross[0], e.t_on + 0.15, p.z_cross - zh))
        elif p.legato_over:
            wins.append(([e.finger], e.cross[0], e.t_s - 0.05, p.z_cross - zh))
        else:
            wins.append((["thumb"], e.cross[0], e.t_on + 0.15, p.thumb_low - zh))

    return evs, wins, warns, off


def build_targets(kb: Keyboard, evs: list[Ev], wins: list, off: dict[str, float], p: SeqParams, dt: float):
    zh, zp = kb.hover_height, -kb.press_depth
    t_end = max(e.t_e for e in evs) + 0.5
    t = np.arange(0.0, t_end + 0.5 * dt, dt)
    N = len(t)
    yb = np.full(N, kb.base_home()[1])
    shifting = np.zeros(N, dtype=bool)
    twist = np.zeros(N)
    shift_spans = sorted((ta, tb) for e in evs for ta, tb, _, _ in e.shifts)

    for e in evs:
        for ta, tb, ya, yb1 in e.shifts:
            yb = yb + (yb1 - ya) * tj.quintic((t - ta) / max(tb - ta, 1e-9))
            shifting |= (t >= ta) & (t < tb)
        if e.tw:
            ta, tb, tc, td = e.tw
            m = (t >= ta) & (t < td)
            if m.any():
                tm = t[m]
                twist[m] += (
                    np.deg2rad(e.twist)
                    * tj.quintic((tm - ta) / (tb - ta + 1e-9))
                    * (1.0 - tj.quintic((tm - tc) / (td - tc + 1e-9)))
                )

    def next_shift_after(t0: float, t_limit: float) -> tuple[float, float] | None:
        for ta, tb in shift_spans:
            if tb > t0 + 1e-6 and ta < t_limit:
                return (ta, tb)
        return None

    names = list(FINGER_NUM)
    Z = {f: np.full(N, zh) for f in names}
    HARD = {f: np.zeros(N, dtype=bool) for f in names}
    PINNED = {f: np.zeros(N, dtype=bool) for f in names}
    YK = {f: np.zeros(N) for f in names}
    BETA = {f: np.zeros(N) for f in names}

    for e in evs:
        zf = Z[e.finger]
        m = (t >= e.t_s) & (t < e.t_s + e.T)
        zf[m] += (zp - zh) * tj.quintic((t[m] - e.t_s) / e.T)
        m = (t >= e.t_s + e.T) & (t < e.t_r)
        zf[m] += zp - zh
        m = (t >= e.t_r) & (t < e.t_e)
        zf[m] += (zp - zh) * (1.0 - tj.quintic((t[m] - e.t_r) / p.t_up))
        HARD[e.finger] |= (t >= e.t_s) & (t < e.t_e)
        # Laterally pinned while pressing/holding and until cleared above the key surface
        PINNED[e.finger] |= (t >= e.t_s) & (t <= e.t_r + 0.45 * p.t_up)

    # Per-finger lateral reach with open-hand hold before relaxing back to neutral
    ret_hold = max(p.open_hold, 0.0)
    ret_dur = max(p.open_return, 0.05)
    for f in names:
        fevs = [e for e in evs if e.finger == f]
        if not fevs:
            continue
        yk_f, b_f = YK[f], BETA[f]
        for idx, e in enumerate(fevs):
            t_pin_end = e.t_r + 0.45 * p.t_up
            m_hold = (t >= e.t_s) & (t <= t_pin_end)
            yk_f[m_hold] = e.y_key
            b_f[m_hold] = 1.0

            if idx == 0:
                m_pre = (t >= e.t_b0) & (t < e.t_s)
                if m_pre.any():
                    yk_f[m_pre] = e.y_key
                    b_f[m_pre] = tj.quintic((t[m_pre] - e.t_b0) / max(e.t_s - e.t_b0, 1e-9))

            if idx + 1 < len(fevs):
                nxt = fevs[idx + 1]
                sh = next_shift_after(t_pin_end, nxt.t_s)
                t_relax_start = e.t_e + ret_hold
                t_relax_end = t_relax_start + ret_dur
                if sh is not None:
                    # A carriage shift occurs before the next note: relax smoothly during the shift
                    ta, tb = sh
                    t0 = max(t_pin_end, min(t_relax_start, ta))
                    t1 = min(t0 + ret_dur, tb, nxt.t_s)
                    if t1 <= t0 + 1e-6:
                        t1 = 0.5 * (t_pin_end + nxt.t_s)
                        t0 = t_pin_end
                    m_stay = (t > t_pin_end) & (t <= t0)
                    yk_f[m_stay] = e.y_key
                    b_f[m_stay] = 1.0
                    m_ret = (t > t0) & (t < t1)
                    if m_ret.any():
                        yk_f[m_ret] = e.y_key
                        b_f[m_ret] = 1.0 - tj.quintic((t[m_ret] - t0) / max(t1 - t0, 1e-9))
                    t_app0 = max(t1, nxt.t_b0)
                    m_pre = (t >= t_app0) & (t < nxt.t_s)
                    if m_pre.any():
                        yk_f[m_pre] = nxt.y_key
                        b_f[m_pre] = tj.quintic((t[m_pre] - t_app0) / max(nxt.t_s - t_app0, 1e-9))
                elif nxt.t_b0 >= t_relax_end:
                    # Wide gap without carriage shift: hold open, relax, then approach next note
                    m_stay = (t > t_pin_end) & (t <= t_relax_start)
                    yk_f[m_stay] = e.y_key
                    b_f[m_stay] = 1.0
                    m_ret = (t > t_relax_start) & (t < t_relax_end)
                    if m_ret.any():
                        yk_f[m_ret] = e.y_key
                        b_f[m_ret] = 1.0 - tj.quintic((t[m_ret] - t_relax_start) / ret_dur)
                    m_pre = (t >= nxt.t_b0) & (t < nxt.t_s)
                    if m_pre.any():
                        yk_f[m_pre] = nxt.y_key
                        b_f[m_pre] = tj.quintic((t[m_pre] - nxt.t_b0) / max(nxt.t_s - nxt.t_b0, 1e-9))
                else:
                    # Same phrase without carriage shift: stay open and glide smoothly in the air
                    m_gap = (t > t_pin_end) & (t < nxt.t_s)
                    if m_gap.any():
                        s = tj.quintic((t[m_gap] - t_pin_end) / max(nxt.t_s - t_pin_end, 1e-9))
                        yk_f[m_gap] = e.y_key + (nxt.y_key - e.y_key) * s
                        b_f[m_gap] = 1.0
            else:
                # Last note of this finger: hold open unless a carriage shift arrives earlier
                t_relax_start = e.t_e + ret_hold
                t_relax_end = t_relax_start + ret_dur
                sh = next_shift_after(t_pin_end, t_relax_end)
                if sh is not None:
                    ta, tb = sh
                    t0 = max(t_pin_end, min(t_relax_start, ta))
                    t1 = min(t0 + ret_dur, tb)
                    if t1 <= t0 + 1e-6:
                        t1 = t0 + ret_dur
                else:
                    t0, t1 = t_relax_start, t_relax_end
                m_stay = (t > t_pin_end) & (t <= t0)
                yk_f[m_stay] = e.y_key
                b_f[m_stay] = 1.0
                m_ret = (t > t0) & (t < t1)
                if m_ret.any():
                    yk_f[m_ret] = e.y_key
                    b_f[m_ret] = 1.0 - tj.quintic((t[m_ret] - t0) / max(t1 - t0, 1e-9))

    for fs, t0, t1, dz in wins:
        m = (t >= t0) & (t < t1 + 0.2)
        if m.any():
            tm = t[m]
            wv = tj.quintic((tm - t0) / 0.2) * (1.0 - tj.quintic((tm - t1) / 0.2))
            for f in fs:
                Z[f][m] += dz * wv

    # Compute lateral targets for all fingers
    Y_raw = {f: (yb + off[f]) + BETA[f] * (YK[f] - (yb + off[f])) for f in names}
    Y = {f: Y_raw[f].copy() for f in names}

    # Open-hand spacing constraint across non-thumb fingers (index < middle < ring < little in y)
    if p.min_finger_gap > 0.0:
        gap = p.min_finger_gap * kb.width
        max_reach = 2.5 * kb.width
        for i in range(len(NON_THUMB) - 1):
            lo, hi = NON_THUMB[i], NON_THUMB[i + 1]
            free = ~PINNED[hi]
            pushed = np.minimum(Y[lo] + gap, yb + off[hi] + max_reach)
            Y[hi] = np.where(free, np.maximum(Y[hi], pushed), Y[hi])
        for i in range(len(NON_THUMB) - 2, -1, -1):
            lo, hi = NON_THUMB[i], NON_THUMB[i + 1]
            free = ~PINNED[lo]
            pushed = np.maximum(Y[hi] - gap, yb + off[lo] - max_reach)
            Y[lo] = np.where(free, np.minimum(Y[lo], pushed), Y[lo])

    # Smooth IK weight boost for idle fingers actively displaced by the spacing constraint
    w_push_max = 0.75
    push_w = {}
    for f in names:
        disp = np.abs(Y[f] - Y_raw[f])
        frac = np.clip(disp / (0.25 * kb.width), 0.0, 1.0)
        push_w[FINGERS[f]] = p.w_hover + (w_push_max - p.w_hover) * frac

    pts_by_branch = {}
    for f in names:
        zf = kb.z_surface + Z[f]
        xf = np.full(N, kb.x_for(f))
        pts_by_branch[FINGERS[f]] = np.column_stack((xf, Y[f], zf))

    branches = [FINGERS[f] for f in names]
    tg = [{b: pts_by_branch[b][k] for b in branches} for k in range(N)]
    hard = [{FINGERS[f]: bool(HARD[f][k]) for f in names} for k in range(N)]
    return t, yb, tg, hard, shifting, twist, push_w


# ------------------------------------------------------------------------------- thumb clearance
def _seg_dist(p0, p1, q0, q1):
    u, v, w0 = p1 - p0, q1 - q0, p0 - q0
    a, b, c = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
    d, e = (u * w0).sum(-1), (v * w0).sum(-1)
    den = a * c - b * b
    s = np.where(den > 1e-12, np.clip((b * e - c * d) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    t = np.clip(np.where(c > 1e-12, (b * s + e) / np.maximum(c, 1e-12), 0.0), 0.0, 1.0)
    s = np.where(a > 1e-12, np.clip((b * t - d) / np.maximum(a, 1e-12), 0.0, 1.0), 0.0)
    return np.linalg.norm((p0 + s[..., None] * u) - (q0 + t[..., None] * v), axis=-1)


def thumb_clearance(robot, q) -> float:
    """Smallest gap [m] between free phalanges of the thumb and any other finger (capsule model);
    negative = interpenetration. Excludes the rigid palm metacarpals rooted at the shared wrist joint J2."""
    def _phalange_segs(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(pts, float)[1:]  # drop J2 -> knuckle/CMC metacarpal segment inside the palm
        s0, s1 = p[:-1], p[1:]
        keep = np.linalg.norm(s1 - s0, axis=1) > 1e-6  # skip zero-length coincident joints (a = 0)
        return (s0[keep], s1[keep]) if keep.any() else (s0[-1:], s1[-1:])

    _, fp, _ = robot.chains(q)
    a0, a1 = _phalange_segs(fp["finger_5"])
    best = np.inf
    for name, pts in fp.items():
        if name == "finger_5":
            continue
        b0, b1 = _phalange_segs(pts)
        d = _seg_dist(a0[:, None], a1[:, None], b0[None], b1[None])
        best = min(best, float(d.min()) - R_THUMB - R_FINGER)
    return best


# -------------------------------------------------------------------------------------- the task
def run_sequence(
    scene: Scene,
    name: str,
    hand: str,
    notes: list[Note],
    p: SeqParams | None = None,
    clearance_step: int = 4,
) -> list[TaskResult]:
    p = p or SeqParams()
    sc = hand_scene(scene, hand)
    kb = sc.kb
    car = sc.carriage
    evs, wins, warns, off = schedule(
        kb, hand, notes, p, float(car.get("max_speed", 1.0)), float(car.get("max_accel", 12.0))
    )
    t, yb, tg, hard, shifting, twist, push_w = build_targets(kb, evs, wins, off, p, sc.dt)

    base0 = sc.base_home
    q0 = sc.ready_posture(READY[hand])
    n_j = len(sc.robot.dh)
    w = np.ones(n_j)
    w[:2] = p.wrist_weight

    bases = np.column_stack([np.full(len(t), base0[0]), yb, np.full(len(t), base0[2])])
    qs = np.zeros((len(t), n_j))
    q = q0.copy()
    qin = q0.copy()
    n_fallback = 0

    for k in range(len(t)):
        tw = {b: (1.0 if h else float(push_w[b][k])) for b, h in hard[k].items()}
        bk = bases[k]
        kw = dict(weights=w, q_rest=q0, k_null=0.2, task_weights=tw, min_iterations=25)
        idle = {b: kb.z_surface + p.floor_height for b, h in hard[k].items() if not h}
        if idle:
            kw["floors"] = idle

        if p.lock_deviation:  # wrist deviation follows the planned twist
            qin[:] = q
            qin[0] = q0[0] + twist[k]
            r = sc.solve_robust(tg[k], qin, bk, locked=(1,), **kw)
            if not r.success:  # fall back to free wrist rather than abort
                n_fallback += 1
                r = sc.solve_robust(tg[k], q, bk, **kw)
        else:
            r = sc.solve_robust(tg[k], q, bk, **kw)
        if not r.success:
            raise RuntimeError(
                f"IK failed at t = {t[k]:.2f} s (error {r.error_norm:.2e} m, per finger {r.errors}); "
                f"a gentler tempo, thumb_under_share, twist_deg or reach_tol may help"
            )
        q = r.q
        qs[k] = q

    phase = ["shift" if s else "play" for s in shifting]
    res = sc.assemble(name, [(phase, qs, bases)])
    n_run = len(t)
    res = sc.return_to_ready(res, q_ready=q0, base_ready=base0, duration=0.8)

    # Metrics (single tip_traj pass for press accuracy + idle-finger clearance + inter-finger spacing)
    tips = sc.tip_traj(res)
    bnames = list(sc.robot.branches)
    perr = []
    for e in evs:
        k = int(np.argmin(np.abs(res.t - 0.5 * (e.t_s + e.T + e.t_r))))
        perr.append(np.linalg.norm(tips[k, bnames.index(FINGERS[e.finger])] - kb.pressed_point(e.note, e.finger)))

    H = np.array([[hard[k][b] for b in bnames] for k in range(n_run)])
    zi = tips[:n_run, :, 2]
    idle_min = float(np.where(~H, zi, np.inf).min())
    n_idle = int(((~H) & (zi < kb.z_surface + 0.002)).any(axis=1).sum())

    non_thumb_idx = [bnames.index(FINGERS[f]) for f in NON_THUMB]
    adj_gap_min = float(np.diff(tips[:n_run, non_thumb_idx, 1], axis=1).min())

    idx = np.arange(0, n_run, clearance_step)
    clear = np.array([thumb_clearance(sc.robot, qs[i]) for i in idx])
    tc = t[idx]
    cross = [e for e in evs if e.kind in ("under", "over") and e.cross is not None]
    cwin = []
    for e in cross:
        sel = (tc >= e.cross[0]) & (tc <= e.t_on + 0.3)
        cwin.append(1e3 * float(clear[sel].min()) if sel.any() else float("nan"))
    segs = [sg for e in evs for sg in e.shifts]

    res.metrics = {
        **sc.common_metrics(res),
        "n_notes": len(evs),
        "tempo_bpm": p.bpm,
        "press_error_mm_max": 1e3 * float(max(perr)),
        "idle_min_height_mm": 1e3 * idle_min,
        "n_idle_key_contacts": n_idle,
        "adjacent_finger_gap_min_mm": 1e3 * adj_gap_min,
        "n_hand_shifts": len(segs),
        "hand_shift_max_mm": 1e3 * max([abs(sg[3] - sg[2]) for sg in segs], default=0.0),
        "wrist_twist_deg_max": float(np.rad2deg(np.abs(qs[:, 0] - q0[0]).max())),
        "n_ik_fallbacks": n_fallback,
        "n_thumb_under": sum(e.kind == "under" for e in evs),
        "n_finger_over_thumb": sum(e.kind == "over" for e in evs),
        "thumb_clearance_min_mm": 1e3 * float(clear.min()),
        "thumb_under_clearance_min_mm": min([c for c, e in zip(cwin, cross) if e.kind == "under"], default=float("nan")),
        "finger_over_clearance_min_mm": min([c for c, e in zip(cwin, cross) if e.kind == "over"], default=float("nan")),
        "n_warnings": len(warns),
    }
    res.extras.update(
        event_t_on=np.array([e.t_on for e in evs]),
        event_finger=np.array([FINGER_NUM[e.finger] for e in evs]),
        event_white_index=np.array([kb.white_index(e.note) for e in evs]),
        event_kind=np.array([("", "under", "over", "jump").index(e.kind) for e in evs]),
        cross_clearance_mm=np.array(cwin),
        q_ready=q0,
        hand_left=np.array([1 if hand == "left" else 0]),
    )
    res.warnings = warns
    for wmsg in warns:
        print("WARNING:", wmsg)
    return [res]