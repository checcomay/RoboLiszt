"""Task 3 - esecuzione di un accordo (coordinazione multi-catena, IK impilata con polso condiviso)."""
from __future__ import annotations

import numpy as np

from .common import Scene, TaskResult, PressTiming
from .task2_single_key import DEFAULT_NOTES

TRIAD = ("thumb", "middle", "little")          # fingering 1-3-5: C4 - E4 - G4


def run(scene: Scene, pressed: tuple[str, ...] = TRIAD, notes: dict | None = None,
        stagger: float = 0.0, timing: PressTiming | None = None, mode: str = "floor", wrist_weight: float = 3.0,
        t_return: float = 0.50) -> list[TaskResult]:
    """``stagger`` > 0 gives a rolled chord: each pressed finger starts ``stagger`` s after the previous."""
    notes = notes or DEFAULT_NOTES
    q0 = scene.ready_posture(notes)
    base = scene.base_home
    delays = {f: i * stagger for i, f in enumerate(pressed)}
    qs, phase = scene.press_sequence(notes, pressed, q0, base, timing, delays, mode=mode, wrist_weight=wrist_weight)
    n_press = len(qs)
    target = scene.last_target_tips                                   # (n_press, 5, 3), NaN = finger not constrained
    pre_return_gap = float(np.rad2deg(np.abs(qs[-1] - q0).max()))     # drift of the posture before the return move
    tag = "".join(notes[f] for f in pressed)
    res = scene.assemble(f"task3_chord_{tag}" + ("_roll" if stagger else "") + ("" if mode == "floor" else f"_{mode}"),
                         [(phase, qs, scene.const_base(n_press, base))])
    res = scene.return_to_ready(res, q_ready=q0, duration=t_return)

    # metrics AFTER the return move (duration, speeds, margins and hover clearance cover the whole trajectory)
    res.metrics = scene.common_metrics(res, pressed, notes)
    res.metrics["wrist_deviation_deg"] = float(np.rad2deg(np.abs(res.q[:, :2] - q0[:2]).max()))
    res.metrics["pre_return_gap_deg"] = pre_return_gap
    pad = np.full((len(res.t) - n_press,) + target.shape[1:], np.nan)  # the return tail has no Cartesian target
    res.extras.update(notes=notes, pressed=pressed, q_ready=q0, target_tips=np.concatenate([target, pad]))
    return [res]