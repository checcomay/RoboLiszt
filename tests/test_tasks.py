"""Unit and regression tests for RoboLiszt Tasks 1–7."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hand_robot.tasks import (
    sequence,
    task1_wave,
    task2_single_key,
    task3_chord,
    task4_octave_jump,
    task5_scale,
    task6_fra_martino,
    task7_duet,
)
from hand_robot.tasks.common import Scene, TaskResult

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "data" / "metrics.json"
RUN_SLOW = os.environ.get("ROBOLISZT_SLOW_TESTS") == "1"


@pytest.fixture(scope="module")
def scene() -> Scene:
    return Scene()


def _check_result_shapes(res: TaskResult) -> None:
    n = len(res.t)
    assert n > 10
    assert res.q.shape == (n, 20)
    assert res.base.shape == (n, 3)
    assert len(res.phase) == n
    assert np.all(np.diff(res.t) > 0.0)
    assert np.isfinite(res.q).all()
    assert np.isfinite(res.base).all()


# --------------------------------------------------------------------------- Tasks 1–4 (fast execution)


def test_task1_wave(scene: Scene) -> None:
    results = task1_wave.run(scene)
    assert len(results) == 1
    res = results[0]
    _check_result_shapes(res)
    m = res.metrics
    assert m["wave_dev_clipped"] is False
    assert m["min_joint_margin_deg"] > 10.0
    assert m["return_error_deg"] < 1e-6
    assert m["return_base_error_mm"] < 1e-6


def test_task2_single_key_all_fingers(scene: Scene) -> None:
    for finger in ("thumb", "index", "middle", "ring", "little"):
        results = task2_single_key.run(scene, finger=finger)
        assert len(results) == 1
        res = results[0]
        _check_result_shapes(res)
        m = res.metrics
        assert m["press_error_mm"] < 0.1
        assert m["min_hover_clearance_mm"] > 5.0
        assert m["min_joint_margin_deg"] > 10.0
        assert m["sigma_min_min"] > 0.02


def test_task3_chord_variants_and_ablation(scene: Scene) -> None:
    res_sim = task3_chord.run(scene)[0]
    res_roll = task3_chord.run(scene, stagger=0.04)[0]
    res_ablation = task3_chord.run(scene, mode="wrist_assist")[0]

    for res in (res_sim, res_roll):
        _check_result_shapes(res)
        assert res.metrics["press_error_mm"] < 0.1
        assert res.metrics["min_hover_clearance_mm"] > 5.0
        assert res.metrics["min_joint_margin_deg"] > 20.0

    # Removing unilateral floors causes idle fingers to penetrate below the keyboard surface
    assert res_ablation.metrics["press_error_mm"] < 0.1
    assert res_ablation.metrics["min_hover_clearance_mm"] < 0.0


def test_task4_octave_jump_and_carriage_primitives(scene: Scene) -> None:
    d, v_max, a_max = 0.1645, 1.0, 12.0
    T = task4_octave_jump.jump_time(d, v_max, a_max)
    assert 1.875 * d / T <= v_max + 1e-9
    assert 5.7735 * d / (T ** 2) <= a_max + 1e-9

    path = task4_octave_jump.carriage_jump(scene, scene.base_home, d, lift=0.035, duration=T)
    assert np.allclose(path[0], scene.base_home)
    assert np.allclose(path[-1], scene.base_home + np.array([0.0, d, 0.0]))
    assert path[:, 2].max() - scene.base_home[2] == pytest.approx(0.035, abs=1e-3)

    res = task4_octave_jump.run(scene)[0]
    _check_result_shapes(res)
    m = res.metrics
    assert m["jump_distance_mm"] == pytest.approx(164.5, abs=0.5)
    assert m["min_tip_height_in_flight_mm"] >= 15.0
    assert m["landing_error_mm"] < 0.5
    assert m["wrist_only_max_reachable_steps"] <= 4


# --------------------------------------------------------------------------- Shared primitives (Tasks 5–7)


def test_task_result_save_and_load_roundtrip(scene: Scene, tmp_path: Path) -> None:
    res = task1_wave.run(scene)[0]
    out = res.save(tmp_path / "roundtrip.npz")
    loaded = TaskResult.load(out)
    assert np.allclose(loaded.t, res.t)
    assert np.allclose(loaded.q, res.q)
    assert np.allclose(loaded.base, res.base)
    assert list(loaded.phase) == list(res.phase)


def test_keyboard_mirror_symmetry_and_key_resistance(scene: Scene) -> None:
    sc_l = sequence.hand_scene(scene, "left")
    sc_r = sequence.hand_scene(scene, "right")

    # Left hand mirrors the keyboard pitch axis relative to the right hand
    dy_r = sc_r.kb.key_y("E4") - sc_r.kb.key_y("D4")
    dy_l = sc_l.kb.key_y("E4") - sc_l.kb.key_y("D4")
    assert dy_r == pytest.approx(-dy_l, abs=1e-9)

    # Unified physical key resistance law
    kb = scene.kb
    assert kb.key_resistance(0.0, 0.0) == pytest.approx(0.0)
    f_static = kb.key_resistance(kb.press_depth, 0.0)
    f_dynamic = kb.key_resistance(0.5 * kb.press_depth, 0.15)
    f_quasi = kb.key_resistance(0.5 * kb.press_depth, 0.0)
    assert f_static > 0.0
    assert f_dynamic > f_quasi > 0.0


def test_thumb_clearance_free_phalanges_ready_posture(scene: Scene) -> None:
    """Ensure capsule clearance excludes the shared wrist metacarpal (no -16.3 mm artifact)."""
    for hand in ("left", "right"):
        sc = sequence.hand_scene(scene, hand)
        q0 = sc.ready_posture(sequence.READY[hand])
        gap_m = sequence.thumb_clearance(sc.robot, q0)
        assert gap_m > 0.015, f"{hand} ready thumb clearance unexpectedly low: {1e3 * gap_m:.2f} mm"


def test_quintic_crossing_fraction_root() -> None:
    zh, zp = 0.020, -0.008
    ts = sequence._quintic_crossing_fraction(zh, zp)
    assert 0.0 < ts < 1.0
    s_ts = 10.0 * ts ** 3 - 15.0 * ts ** 4 + 6.0 * ts ** 5
    z_ts = zh + (zp - zh) * s_ts
    assert z_ts == pytest.approx(0.0, abs=1e-9)


def test_task7_duet_params_defaults() -> None:
    p = task7_duet.DuetParams()
    assert p.bpm > 0
    assert p.max_wrist_dev_deg <= 10.0
    assert p.octave_fan_z <= 0.006


# --------------------------------------------------------------------------- Regression on saved metrics.json


def test_saved_metrics_all_seven_tasks_if_present() -> None:
    if not METRICS_PATH.exists():
        pytest.skip("data/metrics.json not generated yet; run 'make trajectories NO_PLOTS=1'")
    data = json.loads(METRICS_PATH.read_text())

    for key in ("task5_scale_left", "task5_scale_right"):
        if key in data:
            m = data[key]
            assert m["n_notes"] == 15
            assert m["press_error_mm_max"] < 0.1
            assert m["n_idle_key_contacts"] == 0
            assert m["n_ik_fallbacks"] == 0
            assert m["adjacent_finger_gap_min_mm"] >= 20.0
            assert m["thumb_clearance_min_mm"] > 0.0

    if "task6_fra_martino" in data:
        m = data["task6_fra_martino"]
        assert m["n_notes"] == 32
        assert m["press_error_mm_max"] < 0.1
        assert m["n_idle_key_contacts"] == 0
        assert m["n_ik_fallbacks"] == 0
        assert m["adjacent_finger_gap_min_mm"] >= 20.0
        assert m["thumb_clearance_min_mm"] > 0.0

    if "task7_duet" in data:
        m = data["task7_duet"]
        assert m["n_notes_total"] == 103
        assert m["press_error_mm_max"] < 0.1
        assert m["n_idle_key_contacts_left"] == 0
        assert m["n_idle_key_contacts_right"] == 0
        assert m["n_ik_fallbacks"] == 0
        assert m["wrist_dev_max_left_deg"] <= 10.0
        assert m["wrist_dev_max_right_deg"] <= 10.0
        assert m["adjacent_gap_min_left_mm"] >= 20.0
        assert m["adjacent_gap_min_right_mm"] >= 20.0
        assert m["inter_hand_clearance_min_mm"] >= 20.0


# --------------------------------------------------------------------------- Full slow integration (Tasks 5–7)


@pytest.mark.skipif(not RUN_SLOW, reason="Set ROBOLISZT_SLOW_TESTS=1 to run full Tasks 5–7 integration")
def test_tasks_5_6_7_full_generation(scene: Scene) -> None:
    res5 = task5_scale.run(scene)
    assert len(res5) == 2
    for res in res5:
        _check_result_shapes(res)
        assert res.metrics["press_error_mm_max"] < 0.1
        assert res.metrics["n_idle_key_contacts"] == 0
        assert res.metrics["n_ik_fallbacks"] == 0
        assert res.metrics["thumb_clearance_min_mm"] > 0.0

    res6 = task6_fra_martino.run(scene)[0]
    _check_result_shapes(res6)
    assert res6.metrics["n_notes"] == 32
    assert res6.metrics["press_error_mm_max"] < 0.1
    assert res6.metrics["n_idle_key_contacts"] == 0
    assert res6.metrics["n_ik_fallbacks"] == 0

    res7 = task7_duet.run(scene)[0]
    assert res7.metrics["n_notes_total"] == 103
    assert res7.metrics["press_error_mm_max"] < 0.1
    assert res7.metrics["n_idle_key_contacts_left"] == 0
    assert res7.metrics["n_idle_key_contacts_right"] == 0
    assert res7.metrics["n_ik_fallbacks"] == 0
    assert res7.metrics["wrist_dev_max_left_deg"] <= 10.0
    assert res7.metrics["wrist_dev_max_right_deg"] <= 10.0
    assert res7.metrics["inter_hand_clearance_min_mm"] >= 20.0