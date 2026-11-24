"""Task 5 - scala di DO maggiore, DO -> DO dell'ottava successiva (salita e discesa), con il passaggio del pollice.

Legato: ogni dito resta sul tasto finche' il tasto successivo non arriva in fondo alla corsa utile (rilascio 20 ms dopo).
Nel passaggio del pollice sotto il dito 3 resta abbassato mentre la mano si torce (deviazione del polso, +15 gradi) e il carrello
si sposta in due tempi; il dito 3 si stacca non appena il pollice abbassa il suo tasto.
Parametri in SeqParams: twist_deg, thumb_under_share, release_lag, legato_over.

Mano sinistra (default; il robot e' una mano destra: l'asse delle altezze della tastiera e' invertito, cioe' una tastiera
normale vista dal pianista): salita 5-4-3-2-1-3-2-1 (il 3 passa SOPRA il pollice G -> A), discesa 1-2-3-1-2-3-4-5
(il pollice passa SOTTO il 3: A -> G).
Mano destra: salita 1-2-3-1-2-3-4-5 (pollice sotto il 3: E -> F), discesa 5-4-3-2-1-3-2-1 (il 3 sopra il pollice: F -> E).
"""
from __future__ import annotations

from .common import Scene, TaskResult
from .sequence import SeqParams, notes_from, run_sequence

# (nota, dito 1..5)
LEFT_UP = [("C3", 5), ("D3", 4), ("E3", 3), ("F3", 2), ("G3", 1), ("A3", 3), ("B3", 2), ("C4", 1)]
LEFT_DOWN = [("B3", 2), ("A3", 3), ("G3", 1), ("F3", 2), ("E3", 3), ("D3", 4), ("C3", 5)]
RIGHT_UP = [("C4", 1), ("D4", 2), ("E4", 3), ("F4", 1), ("G4", 2), ("A4", 3), ("B4", 4), ("C5", 5)]
RIGHT_DOWN = [("B4", 4), ("A4", 3), ("G4", 2), ("F4", 1), ("E4", 3), ("D4", 2), ("C4", 1)]


def scale_notes(hand: str, direction: str) -> list[tuple[str, int, float]]:
    up, down = (LEFT_UP, LEFT_DOWN) if hand == "left" else (RIGHT_UP, RIGHT_DOWN)
    seq = (up if direction in ("up", "updown") else []) + (down if direction in ("down", "updown") else [])
    if direction == "down":  # start from the top note
        seq = [up[-1]] + down
    return [(n, f, 1.0) for n, f in seq[:-1]] + [(seq[-1][0], seq[-1][1], 2.0)]


def run(
    scene: Scene,
    hand: str = "left",
    direction: str = "updown",
    bpm: float = 60.0,
    params: SeqParams | None = None,
) -> list[TaskResult]:
    p = params if params is not None else SeqParams(bpm=bpm)
    name = f"task5_scale_{hand}" + ("" if direction == "updown" else f"_{direction}")
    return run_sequence(scene, name, hand, notes_from(scale_notes(hand, direction)), p)
