"""Task 6 - "Fra Martino" (Frere Jacques), mano destra, tonalita' di DO.

    C D E C | C D E C | E F G- | E F G- | G A G F E C | G A G F E C | C G3 C- | C G3 C-
La mano resta nella posizione DO-SOL; per il LA il 5 si estende di un tasto, e per il SOL3 la mano si sposta di tre tasti
(pollice su SOL3, 4 sul DO).  Durate in battiti: 1 = semiminima, 0.5 = croma, 2 = minima.
"""
from __future__ import annotations

from .common import Scene, TaskResult
from .sequence import SeqParams, notes_from, run_sequence

BAR12 = [("C4", 1, 1), ("D4", 2, 1), ("E4", 3, 1), ("C4", 1, 1)]
BAR34 = [("E4", 3, 1), ("F4", 4, 1), ("G4", 5, 2)]
BAR56 = [("G4", 4, 0.5), ("A4", 5, 0.5), ("G4", 4, 0.5), ("F4", 3, 0.5), ("E4", 2, 1), ("C4", 1, 1)]
BAR78 = [("C4", 4, 1), ("G3", 1, 1), ("C4", 4, 2)]
FRA_MARTINO = BAR12 * 2 + BAR34 * 2 + BAR56 * 2 + BAR78 * 2


def run(scene: Scene, bpm: float = 60.0, params: SeqParams | None = None) -> list[TaskResult]:
    p = params or SeqParams(bpm=bpm)
    return run_sequence(scene, "task6_fra_martino", "right", notes_from(FRA_MARTINO), p)