"""Central registry for RoboLiszt tasks (single source of truth for CLI, Makefile, tests)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .common import FINGER_ORDER, Scene, TaskResult
from . import (
    task1_wave,
    task2_single_key,
    task3_chord,
    task4_octave_jump,
    task5_scale,
    task6_fra_martino,
    task7_duet,
)


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    label: str
    runner: Callable[[Scene], list[TaskResult]]
    plotter: Callable[[Scene, list[TaskResult], object], None] | None = None
    is_variant: bool = False


def _plot_wave(scene: Scene, rs: list[TaskResult], fm) -> None:
    from hand_robot.visualization import task_plots as tp
    tp.plot_wave(scene, rs[0], fm)


def _plot_task2_middle(scene: Scene, rs: list[TaskResult], fm) -> None:
    from hand_robot.visualization import task_plots as tp
    r = rs[0]
    tp.plot_tips_height(scene, r, fm)
    k = next(i for i, p in enumerate(r.phase) if p == "hold")
    tp.plot_hand_on_keyboard(scene, r.q[k], r.base[k], fm, "task2_pose_middle", r.extras["notes"], ("middle",))


def _plot_task3_triad(scene: Scene, rs: list[TaskResult], fm) -> None:
    from hand_robot.visualization import task_plots as tp
    r = rs[0]
    tp.plot_tips_height(scene, r, fm)
    k = next(i for i, p in enumerate(r.phase) if p == "hold")
    tp.plot_hand_on_keyboard(scene, r.q[k], r.base[k], fm, "task3_pose_triad", r.extras["notes"], r.extras["pressed"])


def _plot_octave(scene: Scene, rs: list[TaskResult], fm) -> None:
    from hand_robot.visualization import task_plots as tp
    tp.plot_octave(scene, rs[0], fm)


def build_jobs(
    tasks: list[int] | None = None,
    fingers: list[str] | None = None,
    hands: list[str] | None = None,
    include_variants: bool = True,
) -> list[TaskSpec]:
    """Return the ordered list of TaskSpec jobs to execute (Tasks 1-6)."""
    selected = set(tasks or [1, 2, 3, 4, 5, 6, 7])
    fingers = fingers or list(FINGER_ORDER)
    hands = hands or ["left", "right"]
    jobs: list[TaskSpec] = []

    if 1 in selected:
        jobs.append(TaskSpec(1, "task 1 (wave)", lambda s: task1_wave.run(s), _plot_wave))

    if 2 in selected:
        for f in fingers:
            jobs.append(TaskSpec(
                2, f"task 2 ({f})",
                lambda s, f=f: task2_single_key.run(s, finger=f),
                _plot_task2_middle if f == "middle" else None,
            ))

    if 3 in selected:
        jobs.append(TaskSpec(3, "task 3 (triad)", lambda s: task3_chord.run(s), _plot_task3_triad))
        if include_variants:
            jobs.append(TaskSpec(3, "task 3 (rolled)", lambda s: task3_chord.run(s, stagger=0.04), is_variant=True))
            jobs.append(TaskSpec(3, "task 3 (wrist_assist)", lambda s: task3_chord.run(s, mode="wrist_assist"), is_variant=True))
            jobs.append(TaskSpec(3, "task 3 (5-finger)", lambda s: task3_chord.run(s, pressed=tuple(FINGER_ORDER)), is_variant=True))

    if 4 in selected:
        jobs.append(TaskSpec(4, "task 4 (octave jump)", lambda s: task4_octave_jump.run(s), _plot_octave))

    if 5 in selected:
        sel_hands = hands if include_variants else hands[:1]
        for idx, h in enumerate(sel_hands):
            jobs.append(TaskSpec(
                5, f"task 5 (scale {h})",
                lambda s, h=h: task5_scale.run(s, hand=h),
                is_variant=(idx > 0),
            ))

    if 6 in selected:
        jobs.append(TaskSpec(6, "task 6 (Fra Martino)", lambda s: task6_fra_martino.run(s)))

    if 7 in selected:
        jobs.append(TaskSpec(7, "task 7 (duet 3/4)", lambda s: task7_duet.run(s)))

    return jobs