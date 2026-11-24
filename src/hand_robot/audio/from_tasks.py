"""Unified offline piano pipeline: TaskResult (.npz) -> KeyBed (2 kHz) -> note events -> WAV."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from hand_robot.audio.synth import PianoSynth, render_events, write_wav
from hand_robot.piano.keybed import KeyBed, KeyBedResult
from hand_robot.tasks.common import Scene, TaskResult
from hand_robot.tasks.sequence import task_scene_and_tips


def analyse_task(scene: Scene, res: TaskResult) -> tuple[KeyBed, KeyBedResult, list[dict]]:
    """Run the 1-DOF keybed dynamics and press detector on a single- or dual-hand TaskResult."""
    sc, tips = task_scene_and_tips(scene, res)
    bed = KeyBed(sc.kb, sc.config)
    kres = bed.run(res.t, tips)
    return bed, kres, bed.table(kres)


def render_notes_wav(
    notes: list[tuple[float, int, int, float | None]],
    cfg: dict,
    wav_path: str | Path | None = None,
    tail: float = 1.5,
    zero_origin: bool = False,
) -> tuple[np.ndarray, int]:
    """Render paired note events [(t_on, midi, vel, t_off)] to float32 audio (and optionally save WAV)."""
    s = cfg["sound"]
    synth = PianoSynth(int(s["sample_rate"]), float(s["a4"]))
    if not notes:
        x = np.zeros(1, np.float32)
    else:
        t0 = min(a for a, *_ in notes) if zero_origin else 0.0
        shifted = [(a - t0, m, v, None if b is None else b - t0) for a, m, v, b in notes]
        x = render_events(shifted, synth, float(s["release_time"]), tail, float(s["master_gain"]))
    if wav_path is not None:
        wav_path = Path(wav_path)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(wav_path, x, synth.sr)
    return x, synth.sr


def render_task_wav(
    scene: Scene,
    npz_path: str | Path,
    wav_path: str | Path | None = None,
    tail: float = 1.5,
) -> tuple[list, np.ndarray]:
    """Convenience entry point: .npz -> KeyBed -> WAV."""
    res = TaskResult.load(npz_path)
    _, kres, _ = analyse_task(scene, res)
    x, _ = render_notes_wav(kres.notes, scene.config, wav_path=wav_path, tail=tail)
    return kres.notes, x