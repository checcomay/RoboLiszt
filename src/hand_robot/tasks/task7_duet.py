"""Task 7 - Brano a due mani sincronizzate in tempo ternario (3/4, Andante = 108 BPM).

- Mano sinistra: valzer classico (basso sul 1o movimento col mignolo, bicordi/accordi staccati ~50% sui movimenti 2 e 3;
  eccezione in battuta 11: note non staccate e accordo finale tenuto a lungo).
- Mano destra: melodia cantabile in legato continuo, con accordo finale C5-E5-G5-C6 arpeggiato e tenuto a lungo.
- Sistema globale: la mano sinistra e' pianificata sul frame del pianista (pitch_sign = -1, note gravi a sinistra e acute a
  destra); la mano destra e' pianificata sul frame nativo (pitch_sign = +1) e riflessa lungo y nella scena globale per
  keybed, audio, rendering 3D e controllo collisioni mano-mano (capsule-to-capsule).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hand_robot.planning import trajectory as tj
from .common import FINGERS, Scene, TaskResult
from .sequence import (
    FINGER_NUM,
    NON_THUMB,
    NUM_FINGER,
    R_FINGER,
    R_THUMB,
    READY,
    _quintic_crossing_fraction,
    _seg_dist,
    hand_scene,
)


@dataclass
class ChordItem:
    beat: float                                 # start beat (0-based, 3 beats per bar)
    beats: float                                # musical duration in beats
    notes: list[tuple[str, int]]                # [(note_name, finger 1..5), ...]
    anchor: str                                 # note under middle finger (sets carriage y)
    anchor_end: str | None = None               # optional smooth carriage glide during hold
    staccato: bool = False                      # True -> ~50% beat duration
    legato: bool = False                        # True -> overlap slightly into next event
    hold_beats: float | None = None             # explicit duration override (e.g. final sustain)
    arpeggio_s: float = 0.0                     # > 0 -> rolled chord [s] between consecutive notes
    release_first_on_glide: bool = False        # for wide arpeggiated final chord (e.g. C5-E5-G5-C6)


@dataclass
class Stroke:
    note: str
    finger: str
    y_key: float
    t_on: float
    T: float
    t_s: float
    t_r: float
    t_e: float
    t_b0: float


@dataclass
class DuetParams:
    bpm: float = 108.0                          # 3/4 Andante (quarter note = 108)
    lead: float = 0.6                           # s before bar 1 beat 1
    v_cross_left: float = 0.14                  # m/s LH key-top crossing speed
    v_cross_right: float = 0.16                 # m/s RH key-top crossing speed
    t_up: float = 0.11                          # s lift after release
    staccato_frac: float = 0.48                 # LH staccato fraction of beat
    release_lag: float = 0.02                   # s legato overlap after next key-top crossing
    same_key_gap: float = 0.14                  # s re-articulation gap for repeated key/finger
    min_bottom: float = 0.04                    # s minimum hold at key bottom
    floor_height: float = 0.010                 # m IK unilateral floor for idle fingers
    min_finger_gap: float = 1.0                 # keys minimum lateral gap between fingers 2-3-4-5
    open_hold: float = 0.55                     # s keep laterally opened finger before relaxing
    open_return: float = 0.22                   # s smooth return to neutral
    wrist_weight: float = 3.0
    w_hover: float = 0.25
    final_hold_beats: float = 2.6               # beats held on bar 11 beat 3
    max_wrist_dev_deg: float = 8.0              # deg maximum wrist deviation allowed on wide chords/octaves
    octave_fan_z: float = 0.004                 # m extra lift of middle fingers when fanned open on an octave


# -------------------------------------------------------------------------------- musical score
def build_left_score(final_hold: float = 2.6) -> list[ChordItem]:
    """11 bars of 3/4 waltz accompaniment (staccato ~50%, except bar 11 non-staccato + long final hold)."""
    items: list[ChordItem] = []

    def waltz(bar: int, bass: tuple[str, int], chord: list[tuple[str, int]], anchor: str):
        b0 = 3.0 * (bar - 1)
        items.append(ChordItem(b0 + 0.0, 1.0, [bass], anchor, staccato=True))
        items.append(ChordItem(b0 + 1.0, 1.0, chord, anchor, staccato=True))
        items.append(ChordItem(b0 + 2.0, 1.0, chord, anchor, staccato=True))

    for b in (1, 2, 3, 4):
        waltz(b, ("C3", 5), [("E3", 3), ("G3", 1)], "E3")
    waltz(5, ("F3", 5), [("A3", 3), ("C4", 1)], "A3")
    waltz(6, ("C3", 5), [("E3", 3), ("G3", 1)], "E3")
    waltz(7, ("F2", 5), [("A2", 4), ("C3", 2), ("D3", 1)], "B2")
    waltz(8, ("G2", 5), [("C3", 3), ("E3", 1)], "C3")
    waltz(9, ("G2", 5), [("B2", 3), ("D3", 1)], "B2")

    # Bar 10: C3 | F2-F3 | G2-G3 (centred anchors so wrist stays straight)
    b10 = 27.0
    items.append(ChordItem(b10 + 0.0, 1.0, [("C3", 3)], "C3", staccato=True))
    items.append(ChordItem(b10 + 1.0, 1.0, [("F2", 5), ("F3", 1)], "B2", staccato=True))
    items.append(ChordItem(b10 + 2.0, 1.0, [("G2", 5), ("G3", 1)], "C3", staccato=True))

    # Bar 11 (EXCEPTION: non-staccato; C4 voiced by RH thumb on beat 1; beat 3 C2-C3 centred on F2, held long)
    b11 = 30.0
    items.append(ChordItem(b11 + 0.0, 1.0, [("C3", 5)], "E3", staccato=False, hold_beats=0.92))
    items.append(ChordItem(b11 + 2.0, 1.0, [("C2", 5), ("C3", 1)], "F2", staccato=False, hold_beats=final_hold))
    return items


def build_right_score(final_hold: float = 2.6) -> list[ChordItem]:
    """11 bars of 3/4 legato melody (bar 1 rest; bar 2 1.5-beat rest + G4-A4-B4; bar 11 arpeggiated final chord)."""
    items: list[ChordItem] = [
        # Bar 2 (aligned to 3/4: 1.5 beats rest + three eighth notes G4 A4 B4)
        ChordItem(4.5, 0.5, [("G4", 1)], "B4", legato=True),
        ChordItem(5.0, 0.5, [("A4", 2)], "B4", legato=True),
        ChordItem(5.5, 0.5, [("B4", 3)], "B4", legato=True),
        # Bar 3: C5* B4 C5 D5 (release C5(4) cleanly before B4(2) so middle finger is never squeezed)
        ChordItem(6.0, 1.5, [("C5", 4)], "B4", anchor_end="C5", legato=False, hold_beats=1.02),
        ChordItem(7.5, 0.5, [("B4", 2)], "C5", legato=True),
        ChordItem(8.0, 0.5, [("C5", 3)], "C5", legato=True),
        ChordItem(8.5, 0.5, [("D5", 4)], "C5", legato=True),
        # Bar 4: E5* C5 E5 G5 (keep C5 on anchor D5 so E5(5) never stretches -2 keys before release)
        ChordItem(9.0, 1.5, [("E5", 5)], "C5", anchor_end="D5", legato=True),
        ChordItem(10.5, 0.5, [("C5", 1)], "D5", legato=True),
        ChordItem(11.0, 0.5, [("E5", 2)], "F5", legato=True),
        ChordItem(11.5, 0.5, [("G5", 3)], "G5", legato=True),
        # Bar 5: A5* A5 C6 A5
        ChordItem(12.0, 1.5, [("A5", 4)], "G5", legato=True),
        ChordItem(13.5, 0.5, [("A5", 3)], "A5", legato=True),
        ChordItem(14.0, 0.5, [("C6", 5)], "A5", legato=True),
        ChordItem(14.5, 0.5, [("A5", 3)], "A5", legato=True),
        # Bar 6: G5* G5 E5 C5
        ChordItem(15.0, 1.5, [("G5", 2)], "A5", anchor_end="G5", legato=True),
        ChordItem(16.5, 0.5, [("G5", 5)], "E5", legato=True),
        ChordItem(17.0, 0.5, [("E5", 3)], "E5", legato=True),
        ChordItem(17.5, 0.5, [("C5", 1)], "E5", legato=True),
        # Bar 7: D5* B4 C5 D5
        ChordItem(18.0, 1.5, [("D5", 2)], "E5", anchor_end="D5", legato=True),
        ChordItem(19.5, 0.5, [("B4", 1)], "D5", legato=True),
        ChordItem(20.0, 0.5, [("C5", 2)], "D5", legato=True),
        ChordItem(20.5, 0.5, [("D5", 3)], "D5", legato=True),
        # Bar 8: E5* D5 E5 F5
        ChordItem(21.0, 1.5, [("E5", 4)], "D5", legato=True),
        ChordItem(22.5, 0.5, [("D5", 3)], "D5", legato=True),
        ChordItem(23.0, 0.5, [("E5", 4)], "D5", legato=True),
        ChordItem(23.5, 0.5, [("F5", 5)], "D5", legato=True),
        # Bar 9: D5* G4 A4 B4
        ChordItem(24.0, 1.5, [("D5", 4)], "D5", anchor_end="B4", legato=True),
        ChordItem(25.5, 0.5, [("G4", 1)], "B4", legato=True),
        ChordItem(26.0, 0.5, [("A4", 2)], "B4", legato=True),
        ChordItem(26.5, 0.5, [("B4", 3)], "B4", legato=True),
        # Bar 10: C5 | D4-F4-A4-C5 | D4-F4-G4-B4 (clean release before next 4-note chord -> no overlap / no B4 spike)
        ChordItem(27.0, 1.0, [("C5", 4)], "B4", anchor_end="G4", legato=True),
        ChordItem(28.0, 1.0, [("D4", 1), ("F4", 2), ("A4", 4), ("C5", 5)], "G4", legato=False, hold_beats=0.46),
        ChordItem(29.0, 1.0, [("D4", 1), ("F4", 2), ("G4", 3), ("B4", 5)], "G4", legato=False, hold_beats=0.46),
        # Bar 11: C4-E4-G4-C5 & C5-E5-G5-C6 rolled with +1 key glide (F->G) so every finger stays within +-1 key at J1=0
        ChordItem(
            30.0, 1.0, [("C4", 1), ("E4", 2), ("G4", 3), ("C5", 5)], "F4", anchor_end="G4",
            legato=False, hold_beats=0.92, arpeggio_s=0.105, release_first_on_glide=True,
        ),
        ChordItem(
            32.0, 1.0, [("C5", 1), ("E5", 2), ("G5", 3), ("C6", 5)], "F5", anchor_end="G5",
            legato=False, hold_beats=final_hold, arpeggio_s=0.105, release_first_on_glide=True,
        ),
    ]
    return items


# --------------------------------------------------------------------------- chord reachability
def _can_reach_chord(
    sc: Scene,
    q0: np.ndarray,
    off: dict[str, float],
    notes: list[tuple[str, int]],
    anchor_y: float,
    p: DuetParams,
) -> bool:
    """Check if the robot IK can press all notes simultaneously with a straight wrist (<= max_wrist_dev_deg)."""
    kb = sc.kb
    base = np.array([sc.base_home[0], anchor_y, sc.base_home[2]])
    pressed = {NUM_FINGER[fi]: n for n, fi in notes}
    fan_y: dict[str, float] = {}
    if "thumb" in pressed and "little" in pressed:
        y_th, y_li = kb.key_y(pressed["thumb"]), kb.key_y(pressed["little"])
        for fname, frac in (("index", 0.27), ("middle", 0.51), ("ring", 0.75)):
            if fname not in pressed:
                fan_y[fname] = y_th + frac * (y_li - y_th)

    tg, tw, idle = {}, {}, {}
    for f in FINGER_NUM:
        b = FINGERS[f]
        if f in pressed:
            tg[b] = kb.pressed_point(pressed[f], f)
            tw[b] = 1.0
        else:
            y_des = fan_y.get(f, anchor_y + off[f])
            z_des = kb.z_surface + kb.hover_height + (p.octave_fan_z if f in fan_y else 0.0)
            tg[b] = np.array([kb.x_for(f), y_des, z_des])
            tw[b] = 0.45 if f in fan_y else p.w_hover
            idle[b] = kb.z_surface + p.floor_height

    n_j = len(sc.robot.dh)
    w = np.ones(n_j)
    w[:2] = p.wrist_weight
    # First require convergence with wrist strictly straight (J1 locked at q0[0])
    r = sc.solve_robust(
        tg, q0, base, locked=(1,), weights=w, q_rest=q0, k_null=0.25,
        task_weights=tw, floors=idle or None, min_iterations=40,
    )
    if r.success:
        return True
    w_fb = w.copy()
    w_fb[0] = 35.0
    r = sc.solve_robust(
        tg, q0, base, weights=w_fb, q_rest=q0, k_null=0.35,
        task_weights=tw, floors=idle or None, min_iterations=40,
    )
    wrist_dev = abs(float(r.q[0] - q0[0]))
    return bool(r.success and wrist_dev <= np.deg2rad(p.max_wrist_dev_deg))


# --------------------------------------------------------------------------- single-hand planner
def _plan_hand(
    scene: Scene,
    hand: str,
    score: list[ChordItem],
    p: DuetParams,
    t_grid: np.ndarray,
    t0_beat: float | None = None,
) -> tuple[Scene, np.ndarray, np.ndarray, list[Stroke], list[bool], np.ndarray, list[str], int]:
    sc = hand_scene(scene, hand)
    kb = sc.kb
    off = {f: kb.key_y(READY[hand][f]) - kb.key_y(READY[hand]["middle"]) for f in READY[hand]}
    zh, zp = kb.hover_height, -kb.press_depth
    v_cross = p.v_cross_left if hand == "left" else p.v_cross_right
    ts = _quintic_crossing_fraction(zh, zp)
    T_down = (zh - zp) * 30.0 * ts ** 2 * (1.0 - ts) ** 2 / v_cross
    t_pre = ts * T_down
    spb = 60.0 / p.bpm

    q0 = sc.ready_posture(READY[hand])
    t0_beat = (p.lead + t_pre) if t0_beat is None else t0_beat

    # 1. Normalize 4-note RH octave chords to 1-2-4-5 (matches planar index-ring 2-key spacing -> 0 deg wrist twist)
    #    and resolve wide chords dynamically: simultaneous if reachable with straight wrist, else clean pianist roll.
    score_eff: list[ChordItem] = []
    resolved_arps: list[float] = []
    rolled_notes: list[str] = []
    for item in score:
        it = ChordItem(**item.__dict__)
        it.notes = list(item.notes)

        if hand == "right" and len(it.notes) == 4:
            fnums = [f for _, f in it.notes]
            span4 = kb.white_index(it.notes[-1][0]) - kb.white_index(it.notes[0][0])
            if fnums in ([1, 2, 3, 5], [1, 2, 4, 5]) and span4 >= 7:
                it.notes[2] = (it.notes[2][0], 3)
                it.anchor = kb.transpose(it.notes[0][0], 3)  # F4 / F5 -> thumb at -1 key
                it.anchor_end = kb.transpose(it.notes[0][0], 4)  # G4 / G5 -> little at +1 key
                if it.arpeggio_s <= 0.0:
                    it.arpeggio_s = 0.105
                    it.release_first_on_glide = True
                    rolled_notes.append("+".join(n for n, _ in it.notes))

        if it.arpeggio_s > 0.0:
            resolved_arps.append(it.arpeggio_s)
        elif len(it.notes) >= 2:
            span = max(kb.white_index(n) for n, _ in it.notes) - min(kb.white_index(n) for n, _ in it.notes)
            if span >= 6:
                y_mid = 0.5 * (kb.key_y(it.anchor) + kb.key_y(it.anchor_end or it.anchor))
                if _can_reach_chord(sc, q0, off, it.notes, y_mid, p):
                    resolved_arps.append(0.0)
                else:
                    it.release_first_on_glide = True
                    step_s = 0.13 if len(it.notes) == 2 else 0.090
                    resolved_arps.append(step_s)
                    rolled_notes.append("+".join(n for n, _ in it.notes))
            else:
                resolved_arps.append(0.0)
        else:
            resolved_arps.append(0.0)
        score_eff.append(it)
    score = score_eff

    # 2. Build carriage trajectory yb(t) and individual finger strokes
    N = len(t_grid)
    y_init = kb.key_y(score[0].anchor)
    yb = np.full(N, y_init)
    shifting = np.zeros(N, dtype=bool)
    shift_spans: list[tuple[float, float]] = []
    strokes: list[Stroke] = []

    y_cur = y_init
    prev_end_t = 0.0
    prev_item_strokes: list[Stroke] = []

    for idx, item in enumerate(score):
        t_on_base = t0_beat + item.beat * spb
        t_s_base = t_on_base - t_pre
        y_start = kb.key_y(item.anchor)
        y_end = kb.key_y(item.anchor_end) if item.anchor_end else y_start
        arp_s = resolved_arps[idx]

        # Shift carriage smoothly to y_start before this event starts
        if abs(y_start - y_cur) > 1e-6:
            d = abs(y_start - y_cur)
            t_req = max(0.14, 1.875 * d / 1.0, float(np.sqrt(5.7735 * d / 14.0)))
            t_b = t_s_base
            gap_free = t_b - prev_end_t
            if gap_free >= 0.08:
                t_a = max(t_b - t_req, prev_end_t - 0.04, 0.0)
            else:
                t_a = max(t_b - t_req, 0.0)
            if t_b <= t_a + 0.03:
                t_a = max(0.0, t_b - 0.12)
            yb = yb + (y_start - y_cur) * tj.quintic((t_grid - t_a) / max(t_b - t_a, 1e-9))
            shifting |= (t_grid >= t_a) & (t_grid < t_b)
            shift_spans.append((t_a, t_b))
            y_cur = y_start

        # Optional carriage glide DURING the event (for held notes / rolled octaves)
        t_ga_cur = None
        if abs(y_end - y_cur) > 1e-6:
            if arp_s > 0.0 and len(item.notes) >= 4 and item.release_first_on_glide:
                t_ga = t_on_base + 0.12
                t_gb = t_on_base + max(3.0 * arp_s - 0.015, 0.26)
            elif arp_s > 0.0:
                t_ga = t_on_base + 0.02
                t_gb = t_on_base + max(arp_s * (len(item.notes) - 1) + 0.03, 0.12)
            else:
                t_ga = t_on_base + 0.06
                dur_h = (item.hold_beats if item.hold_beats is not None else item.beats) * spb
                t_gb = min(t_on_base + max(dur_h - 0.12, 0.18), t_on_base + dur_h)
            t_ga_cur = t_ga
            yb = yb + (y_end - y_cur) * tj.quintic((t_grid - t_ga) / max(t_gb - t_ga, 1e-9))
            shifting |= (t_grid >= t_ga) & (t_grid < t_gb)
            shift_spans.append((t_ga, t_gb))
            y_cur = y_end

        # Determine nominal release time for this chord
        next_item = score[idx + 1] if idx + 1 < len(score) else None
        next_t_on = (t0_beat + next_item.beat * spb) if next_item else None
        is_contiguous = (next_item is not None) and (abs(next_item.beat - (item.beat + item.beats)) < 1e-6)

        if item.hold_beats is not None:
            t_r_nom = t_on_base + item.hold_beats * spb
        elif item.staccato:
            t_r_nom = t_on_base + p.staccato_frac * item.beats * spb
        elif item.legato and is_contiguous and next_t_on is not None:
            t_r_nom = next_t_on + p.release_lag
        else:
            t_r_nom = t_on_base + 0.88 * item.beats * spb

        cur_strokes: list[Stroke] = []
        for j, (nname, fnum) in enumerate(item.notes):
            fname = NUM_FINGER[fnum]
            t_on_j = t_on_base + j * arp_s
            t_s_j = t_on_j - t_pre
            if arp_s > 0.0 and j == 0 and (
                item.release_first_on_glide or len(item.notes) == 2 or abs(y_end - y_start) > 1e-6
            ):
                t_r_j = max(t_s_j + T_down + 0.015, min(t_r_nom, t_on_j + max(0.06, 0.85 * arp_s)))
            else:
                t_r_j = max(t_s_j + T_down + p.min_bottom, t_r_nom)
            t_e_j = t_r_j + p.t_up
            t_b0_j = max(0.0, t_s_j - 0.16)
            if t_ga_cur is not None and arp_s > 0.0 and j == len(item.notes) - 1:
                t_b0_j = max(t_b0_j, t_ga_cur - 0.02)
            st = Stroke(nname, fname, kb.key_y(nname), t_on_j, T_down, t_s_j, t_r_j, t_e_j, t_b0_j)
            cur_strokes.append(st)

            # Clean re-articulation against previous strokes on the same key OR same finger
            for st in cur_strokes:
                for prev_st in reversed(strokes):
                    if prev_st.note == st.note:
                        if prev_st.finger != st.finger:
                            cap_r = max(
                                prev_st.t_s + prev_st.T + p.min_bottom,
                                min(st.t_on - p.same_key_gap, st.t_s - 0.18),
                            )
                            if prev_st.t_r > cap_r:
                                prev_st.t_r = cap_r
                                prev_st.t_e = prev_st.t_r + p.t_up
                            t_clear = prev_st.t_r + 0.45 * p.t_up
                            st.t_b0 = max(st.t_b0, min(t_clear, st.t_s - 0.06))
                        else:
                            cap_r = max(prev_st.t_s + prev_st.T + p.min_bottom, st.t_on - p.same_key_gap)
                            if prev_st.t_r > cap_r:
                                prev_st.t_r = cap_r
                                prev_st.t_e = prev_st.t_r + p.t_up
                        break
                for prev_st in reversed(strokes):
                    if prev_st.finger == st.finger:
                        if st.t_s < prev_st.t_e:
                            prev_st.t_r = max(prev_st.t_s + prev_st.T + p.min_bottom, st.t_s - p.t_up)
                            prev_st.t_e = prev_st.t_r + p.t_up
                        break

        # If a large jump (> 1.5 keys) happens immediately after previous strokes, release them before the shift
        if prev_item_strokes and shift_spans:
            last_ta, _ = shift_spans[-1]
            if last_ta > prev_item_strokes[0].t_on and abs(
                y_start - kb.key_y(score[idx - 1].anchor_end or score[idx - 1].anchor)
            ) > 1.5 * kb.width:
                for ps in prev_item_strokes:
                    if ps.t_r > last_ta:
                        ps.t_r = max(ps.t_s + ps.T + p.min_bottom, last_ta)
                        ps.t_e = ps.t_r + p.t_up

        strokes.extend(cur_strokes)
        prev_item_strokes = cur_strokes
        prev_end_t = max(s.t_e for s in cur_strokes)

    # 3. Build Z, HARD, PINNED and open-hand lateral targets Y
    names = list(FINGER_NUM)
    Z = {f: np.full(N, zh) for f in names}
    HARD = {f: np.zeros(N, dtype=bool) for f in names}
    PINNED = {f: np.zeros(N, dtype=bool) for f in names}
    YK = {f: np.zeros(N) for f in names}
    BETA = {f: np.zeros(N) for f in names}

    for st in strokes:
        zf = Z[st.finger]
        m = (t_grid >= st.t_s) & (t_grid < st.t_s + st.T)
        zf[m] += (zp - zh) * tj.quintic((t_grid[m] - st.t_s) / st.T)
        m = (t_grid >= st.t_s + st.T) & (t_grid < st.t_r)
        zf[m] += zp - zh
        m = (t_grid >= st.t_r) & (t_grid < st.t_e)
        zf[m] += (zp - zh) * (1.0 - tj.quintic((t_grid[m] - st.t_r) / p.t_up))
        HARD[st.finger] |= (t_grid >= st.t_s) & (t_grid < st.t_e)
        PINNED[st.finger] |= (t_grid >= st.t_s) & (t_grid <= st.t_r + 0.45 * p.t_up)

    shift_spans.sort()

    def next_shift_after(t0: float, t_lim: float):
        for ta, tb in shift_spans:
            if tb > t0 + 1e-6 and ta < t_lim:
                return (ta, tb)
        return None

    for f in names:
        fevs = sorted([s for s in strokes if s.finger == f], key=lambda s: s.t_s)
        if not fevs:
            continue
        yk_f, b_f = YK[f], BETA[f]
        for i, e in enumerate(fevs):
            t_pin_end = e.t_r + 0.45 * p.t_up
            m_hold = (t_grid >= e.t_s) & (t_grid <= t_pin_end)
            yk_f[m_hold] = e.y_key
            b_f[m_hold] = 1.0
            if i == 0:
                m_pre = (t_grid >= e.t_b0) & (t_grid < e.t_s)
                if m_pre.any():
                    yk_f[m_pre] = e.y_key
                    b_f[m_pre] = tj.quintic((t_grid[m_pre] - e.t_b0) / max(e.t_s - e.t_b0, 1e-9))
            if i + 1 < len(fevs):
                nxt = fevs[i + 1]
                sh = next_shift_after(t_pin_end, nxt.t_s)
                t_rel0 = e.t_e + p.open_hold
                t_rel1 = t_rel0 + p.open_return
                if sh is not None:
                    ta, tb = sh
                    t0 = max(t_pin_end, min(t_rel0, ta))
                    t1 = min(t0 + p.open_return, tb, nxt.t_s)
                    if t1 <= t0 + 1e-6:
                        t0, t1 = t_pin_end, 0.5 * (t_pin_end + nxt.t_s)
                    m_stay = (t_grid > t_pin_end) & (t_grid <= t0)
                    yk_f[m_stay], b_f[m_stay] = e.y_key, 1.0
                    m_ret = (t_grid > t0) & (t_grid < t1)
                    if m_ret.any():
                        yk_f[m_ret] = e.y_key
                        b_f[m_ret] = 1.0 - tj.quintic((t_grid[m_ret] - t0) / max(t1 - t0, 1e-9))
                    t_a0 = max(t1, nxt.t_b0)
                    m_pre = (t_grid >= t_a0) & (t_grid < nxt.t_s)
                    if m_pre.any():
                        yk_f[m_pre] = nxt.y_key
                        b_f[m_pre] = tj.quintic((t_grid[m_pre] - t_a0) / max(nxt.t_s - t_a0, 1e-9))
                elif nxt.t_b0 >= t_rel1:
                    m_stay = (t_grid > t_pin_end) & (t_grid <= t_rel0)
                    yk_f[m_stay], b_f[m_stay] = e.y_key, 1.0
                    m_ret = (t_grid > t_rel0) & (t_grid < t_rel1)
                    if m_ret.any():
                        yk_f[m_ret] = e.y_key
                        b_f[m_ret] = 1.0 - tj.quintic((t_grid[m_ret] - t_rel0) / p.open_return)
                    m_pre = (t_grid >= nxt.t_b0) & (t_grid < nxt.t_s)
                    if m_pre.any():
                        yk_f[m_pre] = nxt.y_key
                        b_f[m_pre] = tj.quintic((t_grid[m_pre] - nxt.t_b0) / max(nxt.t_s - nxt.t_b0, 1e-9))
                else:
                    m_gap = (t_grid > t_pin_end) & (t_grid < nxt.t_s)
                    if m_gap.any():
                        s_q = tj.quintic((t_grid[m_gap] - t_pin_end) / max(nxt.t_s - t_pin_end, 1e-9))
                        yk_f[m_gap] = e.y_key + (nxt.y_key - e.y_key) * s_q
                        b_f[m_gap] = 1.0
            else:
                t0, t1 = e.t_e + p.open_hold, e.t_e + p.open_hold + p.open_return
                m_stay = (t_grid > t_pin_end) & (t_grid <= t0)
                yk_f[m_stay], b_f[m_stay] = e.y_key, 1.0
                m_ret = (t_grid > t0) & (t_grid < t1)
                if m_ret.any():
                    yk_f[m_ret] = e.y_key
                    b_f[m_ret] = 1.0 - tj.quintic((t_grid[m_ret] - t0) / p.open_return)

    Y_raw = {f: (yb + off[f]) + BETA[f] * (YK[f] - (yb + off[f])) for f in names}
    Y = {f: Y_raw[f].copy() for f in names}

    # 3b. Open-hand lift on octaves / wide thumb+little chords:
    # keep idle central planar fingers (index, middle, ring) aligned with their natural palm spacing
    # (yb + off[f]) so they never pull on the wrist, while lifting them gently over the keys.
    for item in score:
        fdict = {NUM_FINGER[fi]: nname for nname, fi in item.notes}
        if "thumb" not in fdict or "little" not in fdict:
            continue
        span = abs(kb.white_index(fdict["little"]) - kb.white_index(fdict["thumb"]))
        if span < 5:
            continue
        t_on_b = t0_beat + item.beat * spb
        dur_h = (
            item.hold_beats if item.hold_beats is not None
            else (p.staccato_frac * item.beats if item.staccato else item.beats)
        ) * spb
        t0_f = max(0.0, t_on_b - t_pre - 0.14)
        t1_f = t_on_b - t_pre + 0.04
        t2_f = t_on_b + dur_h
        t3_f = t2_f + p.t_up + 0.14
        w_fan = tj.quintic((t_grid - t0_f) / max(t1_f - t0_f, 1e-9)) * (
            1.0 - tj.quintic((t_grid - t2_f) / max(t3_f - t2_f, 1e-9))
        )
        for fname in ("index", "middle", "ring"):
            if fname in fdict:
                continue
            free_f = (~HARD[fname]) & (w_fan > 1e-4)
            if free_f.any():
                wf = w_fan[free_f]
                Y[fname][free_f] = (1.0 - wf) * Y[fname][free_f] + wf * (yb[free_f] + off[fname])
                Z[fname][free_f] += wf * p.octave_fan_z

    # 3c. Open-hand spacing constraint across non-thumb fingers (index < middle < ring < little in y)
    if p.min_finger_gap > 0.0:
        gap = p.min_finger_gap * kb.width
        max_reach = 2.5 * kb.width
        for i in range(len(NON_THUMB) - 1):
            lo, hi = NON_THUMB[i], NON_THUMB[i + 1]
            Y[hi] = np.where(~PINNED[hi], np.maximum(Y[hi], np.minimum(Y[lo] + gap, yb + off[hi] + max_reach)), Y[hi])
        for i in range(len(NON_THUMB) - 2, -1, -1):
            lo, hi = NON_THUMB[i], NON_THUMB[i + 1]
            if i > 0:
                prev_f = NON_THUMB[i - 1]
                squeezed = (~PINNED[lo]) & PINNED[prev_f] & PINNED[hi] & ((Y[hi] - Y[prev_f]) < 1.8 * gap)
                y_back = np.maximum(Y[hi] - gap, yb + off[lo] - max_reach)
                y_mid = 0.5 * (Y[prev_f] + Y[hi])
                Y[lo] = np.where(squeezed, y_mid, np.where(~PINNED[lo], np.minimum(Y[lo], y_back), Y[lo]))
                Z[lo] = np.where(squeezed, Z[lo] + 0.012, Z[lo])
            else:
                Y[lo] = np.where(
                    ~PINNED[lo], np.minimum(Y[lo], np.maximum(Y[hi] - gap, yb + off[lo] - max_reach)), Y[lo]
                )

    # Smooth IK weight boost for idle fingers actively displaced by the spacing constraint
    push_w = {}
    for f in names:
        disp = np.abs(Y[f] - Y_raw[f])
        frac = np.clip(disp / (0.25 * kb.width), 0.0, 1.0)
        push_w[FINGERS[f]] = p.w_hover + (0.75 - p.w_hover) * frac

    # 4. Solve IK along the trajectory (prioritize straight wrist J1 = q0[0] before ever unlocking J1)
    n_j = len(sc.robot.dh)
    w = np.ones(n_j)
    w[:2] = p.wrist_weight
    w_fb = w.copy()
    w_fb[0] = 28.0  # keep palm straight even when J1 must be unlocked
    max_dev = np.deg2rad(p.max_wrist_dev_deg)

    base0 = sc.base_home
    bases = np.column_stack([np.full(N, base0[0]), yb, np.full(N, base0[2])])
    qs = np.zeros((N, n_j))
    q = q0.copy()
    qin = q0.copy()
    n_fb = 0

    z_floor = kb.z_surface + p.floor_height

    def _ik_acceptable(res, active_keys: list[str], bk: np.ndarray, tol_active: float = 1.0e-4) -> bool:
        if res.success:
            return True
        if not active_keys:
            return res.error_norm < 1.0e-3
        if max(res.errors.get(b, 0.0) for b in active_keys) >= tol_active:
            return False
        if max(res.errors.values()) >= 8.0e-3:
            return False
        ee = sc.robot.end_effectors(res.q)
        return all(
            (ee[b][2, 3] + bk[2]) >= z_floor - 5.0e-4
            for b in sc.robot.branches
            if b not in active_keys
        )

    for k in range(N):
        tg = {FINGERS[f]: np.array([kb.x_for(f), Y[f][k], kb.z_surface + Z[f][k]]) for f in names}
        tw = {FINGERS[f]: (1.0 if HARD[f][k] else float(push_w[FINGERS[f]][k])) for f in names}
        idle = {FINGERS[f]: z_floor for f in names if not HARD[f][k]}
        active_keys = [FINGERS[f] for f in names if HARD[f][k]]
        active_tg = {b: tg[b] for b in active_keys}
        bk = bases[k]
        q_rest_k = 0.80 * q + 0.20 * q0
        kw = dict(weights=w, q_rest=q_rest_k, k_null=0.2, task_weights=tw, floors=idle or None, min_iterations=25)

        qin[:] = q
        qin[0] = q0[0]
        # 1) Full targets, wrist strictly straight (J1 = 0 deg)
        r = sc.solve_robust(tg, qin, bk, locked=(1,), **kw)
        if not _ik_acceptable(r, active_keys, bk):
            # 2) Relax idle hover weights while keeping continuity with previous frame (q_rest=q) and J1 = 0 deg
            n_fb += 1
            tw_soft = {FINGERS[f]: (1.0 if HARD[f][k] else 0.08) for f in names}
            r = sc.solve_robust(
                tg, qin, bk, locked=(1,), weights=w, q_rest=q_rest_k, k_null=0.25,
                task_weights=tw_soft, floors=idle or None, min_iterations=35,
            )
        if not _ik_acceptable(r, active_keys, bk) and active_tg:
            # 3) Active fingers + unilateral floors only, continuous from q, still keeping J1 = 0 deg
            n_fb += 1
            r = sc.solve_robust(
                active_tg, qin, bk, locked=(1,), weights=w, q_rest=q_rest_k, k_null=0.30,
                floors=idle or None, min_iterations=40,
            )
        if not _ik_acceptable(r, active_keys, bk):
            # 4) Unlock J1 with heavy penalty; clamp to +-max_dev if exceeded
            n_fb += 1
            r = sc.solve_robust(
                active_tg or tg, q, bk, weights=w_fb, q_rest=q_rest_k, k_null=0.35,
                floors=idle or None, min_iterations=35,
            )
            if r.success and abs(float(r.q[0] - q0[0])) > max_dev:
                qin_c = q.copy()
                qin_c[0] = q0[0] + float(np.sign(r.q[0] - q0[0])) * max_dev
                r_c = sc.solve_robust(
                    active_tg or tg, qin_c, bk, locked=(1,), weights=w, q_rest=q, k_null=0.30,
                    floors=idle or None, min_iterations=40,
                )
                if r_c.success:
                    r = r_c
        if not _ik_acceptable(r, active_keys, bk, tol_active=1.0e-3):
            raise RuntimeError(
                f"Task 7 ({hand} hand) IK failed at t = {t_grid[k]:.2f} s "
                f"(error {r.error_norm:.2e} m, per finger {r.errors})"
            )
        q = r.q
        qs[k] = q

    b_hard = np.column_stack([HARD[next(fn for fn, bn in FINGERS.items() if bn == b)] for b in sc.robot.branches])
    return sc, qs, bases, strokes, shifting.tolist(), b_hard, rolled_notes, n_fb


# ----------------------------------------------------------------------- inter-hand collision
def inter_hand_clearance(robot, q_l: np.ndarray, b_l: np.ndarray, q_r: np.ndarray, b_r: np.ndarray) -> float:
    """Minimum capsule clearance [m] between all links of left hand and right hand in the global pianist frame."""
    _, fp_l, _ = robot.chains(q_l)
    _, fp_r, _ = robot.chains(q_r)
    flip = np.array([1.0, -1.0, 1.0])
    segs_l = [(np.asarray(pts) + b_l, R_THUMB if name == "finger_5" else R_FINGER) for name, pts in fp_l.items()]
    segs_r = [((np.asarray(pts) + b_r) * flip, R_THUMB if name == "finger_5" else R_FINGER) for name, pts in fp_r.items()]
    best = np.inf
    for pl, rl in segs_l:
        a0, a1 = pl[:-1], pl[1:]
        for pr, rr in segs_r:
            b0, b1 = pr[:-1], pr[1:]
            d = _seg_dist(a0[:, None], a1[:, None], b0[None], b1[None])
            best = min(best, float(d.min()) - rl - rr)
    return best


# -------------------------------------------------------------------------------------- task run
def run(scene: Scene, bpm: float = 108.0, params: DuetParams | None = None, clearance_step: int = 5) -> list[TaskResult]:
    p = params if params is not None else DuetParams(bpm=bpm)
    left_score = build_left_score(p.final_hold_beats)
    right_score = build_right_score(p.final_hold_beats)

    spb = 60.0 / p.bpm
    t_end = p.lead + (32.0 + p.final_hold_beats) * spb + 0.65
    t_play = np.arange(0.0, t_end + 0.5 * scene.dt, scene.dt)

    sc_l, qs_l, bases_l, st_l, sh_l, h_l, roll_l, fb_l = _plan_hand(scene, "left", left_score, p, t_play)
    sc_r, qs_r, bases_r, st_r, sh_r, h_r, roll_r, fb_r = _plan_hand(scene, "right", right_score, p, t_play)

    kb0 = scene.kb
    ts0 = _quintic_crossing_fraction(kb0.hover_height, -kb0.press_depth)
    t_pre_max = ts0 * (kb0.hover_height + kb0.press_depth) * 30.0 * ts0 ** 2 * (1.0 - ts0) ** 2 / min(p.v_cross_left,
                                                                                                      p.v_cross_right)
    t0_beat = p.lead + t_pre_max

    sc_l, qs_l, bases_l, st_l, sh_l, h_l, roll_l, fb_l = _plan_hand(scene, "left", left_score, p, t_play,
                                                                    t0_beat=t0_beat)
    sc_r, qs_r, bases_r, st_r, sh_r, h_r, roll_r, fb_r = _plan_hand(scene, "right", right_score, p, t_play,
                                                                    t0_beat=t0_beat)

    # Smooth return of both hands to their initial home positions
    q0_l, b0_l = sc_l.ready_posture(READY["left"]), np.array([sc_l.base_home[0], sc_l.kb.key_y("E3"), sc_l.base_home[2]])
    q0_r, b0_r = sc_r.ready_posture(READY["right"]), np.array([sc_r.base_home[0], sc_r.kb.key_y("B4"), sc_r.base_home[2]])
    n_ret = max(2, int(round(0.8 / scene.dt)))
    s_ret = tj.quintic(np.linspace(0.0, 1.0, n_ret + 1))[1:, None]
    qs_l_full = np.vstack([qs_l, qs_l[-1] + s_ret * (q0_l - qs_l[-1])])
    bs_l_full = np.vstack([bases_l, bases_l[-1] + s_ret * (b0_l - bases_l[-1])])
    qs_r_full = np.vstack([qs_r, qs_r[-1] + s_ret * (q0_r - qs_r[-1])])
    bs_r_full = np.vstack([bases_r, bases_r[-1] + s_ret * (b0_r - bases_r[-1])])

    t_full = np.arange(len(qs_r_full)) * scene.dt
    phase = ["shift" if (a or b) else "play" for a, b in zip(sh_l, sh_r)] + ["return"] * n_ret

    res = TaskResult("task7_duet", t_full, qs_r_full, bs_r_full, phase)
    res.extras.update(
        dual_hand=np.array([1]),
        q_left=qs_l_full,
        base_left=bs_l_full,
        q_right=qs_r_full,
        base_right=bs_r_full,
        q_ready_left=q0_l,
        q_ready_right=q0_r,
    )

    # Metrics: press accuracy, idle clearance, adjacent spacing, and inter-hand clearance
    n_run = len(t_play)
    res_l = TaskResult("left", t_full, qs_l_full, bs_l_full, phase)
    res_r = TaskResult("right", t_full, qs_r_full, bs_r_full, phase)
    tips_l = sc_l.tip_traj(res_l)
    tips_r = sc_r.tip_traj(res_r)
    bnames = list(sc_l.robot.branches)
    nt_idx = [bnames.index(FINGERS[f]) for f in NON_THUMB]

    perr_l = [
        np.linalg.norm(tips_l[int(np.argmin(np.abs(t_full - 0.5 * (e.t_s + e.T + e.t_r)))), bnames.index(FINGERS[e.finger])]
                       - sc_l.kb.pressed_point(e.note, e.finger))
        for e in st_l
    ]
    perr_r = [
        np.linalg.norm(tips_r[int(np.argmin(np.abs(t_full - 0.5 * (e.t_s + e.T + e.t_r)))), bnames.index(FINGERS[e.finger])]
                       - sc_r.kb.pressed_point(e.note, e.finger))
        for e in st_r
    ]

    zl, zr = tips_l[:n_run, :, 2], tips_r[:n_run, :, 2]
    n_idle_l = int(((~h_l) & (zl < sc_l.kb.z_surface + 0.002)).any(axis=1).sum())
    n_idle_r = int(((~h_r) & (zr < sc_r.kb.z_surface + 0.002)).any(axis=1).sum())
    adj_l = float(np.diff(tips_l[:n_run, nt_idx, 1], axis=1).min())
    adj_r = float(np.diff(tips_r[:n_run, nt_idx, 1], axis=1).min())

    idx = np.arange(0, len(t_full), clearance_step)
    ih_clear = np.array([inter_hand_clearance(sc_l.robot, qs_l_full[i], bs_l_full[i], qs_r_full[i], bs_r_full[i]) for i in idx])

    m_l = sc_l.common_metrics(res_l)
    m_r = sc_r.common_metrics(res_r)
    res.metrics = {
        "duration_s": float(t_full[-1]),
        "tempo_bpm": p.bpm,
        "n_notes_left": len(st_l),
        "n_notes_right": len(st_r),
        "n_notes_total": len(st_l) + len(st_r),
        "press_error_mm_max": 1e3 * float(max(max(perr_l), max(perr_r))),
        "max_joint_speed_rad_s": float(max(m_l["max_joint_speed_rad_s"], m_r["max_joint_speed_rad_s"])),
        "min_joint_margin_deg": float(min(m_l["min_joint_margin_deg"], m_r["min_joint_margin_deg"])),
        "sigma_min_min": float(min(m_l["sigma_min_min"], m_r["sigma_min_min"])),
        "n_idle_key_contacts_left": n_idle_l,
        "n_idle_key_contacts_right": n_idle_r,
        "adjacent_gap_min_left_mm": 1e3 * adj_l,
        "adjacent_gap_min_right_mm": 1e3 * adj_r,
        "inter_hand_clearance_min_mm": 1e3 * float(ih_clear.min()),
        "n_ik_fallbacks": fb_l + fb_r,
        "rolled_chords": ", ".join(roll_l + roll_r) or "none",
        "wrist_dev_max_left_deg": float(np.rad2deg(np.abs(qs_l[:, 0] - q0_l[0]).max())),
        "wrist_dev_max_right_deg": float(np.rad2deg(np.abs(qs_r[:, 0] - q0_r[0]).max())),
    }
    return [res]