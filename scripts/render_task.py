"""Render a task with the procedural hand meshes and keyboard -- video (with sound), frames, or interactive preview.

    python scripts/render_task.py data/trajectories/task2_press_middle_E4.npz
    python scripts/render_task.py data/trajectories/task2_press_middle_E4.npz --frame 0.55 0.9
    python scripts/render_task.py data/trajectories/task5_scale_left.npz --crossing
    python scripts/render_task.py data/trajectories/task6_fra_martino.npz --save --fps 20
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_robot.audio.from_tasks import render_notes_wav
from hand_robot.piano.keybed import KeyBed
from hand_robot.tasks.common import Scene, TaskResult
from hand_robot.tasks.sequence import is_dual_hand, task_scene_and_tips
from hand_robot.visualization.renderer import VIEWS, Scene3D, auto_views, build_figure


def mux_audio(video: Path, wav: Path, out: Path) -> Path | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    subprocess.run(
        [exe, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
         "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--frame", type=float, nargs="*", default=None, help="instants [s]: save one PNG each in docs/images/tasks")
    ap.add_argument("--crossing", action="store_true", help="PNG sequence around every thumb-under / finger-over-thumb event (task 5)")
    ap.add_argument("--save", action="store_true", help="write video (MP4 + audio with ffmpeg, else GIF) in docs/videos")
    ap.add_argument("--views", default="auto", help="auto | comma list of iso,side,top,front")
    ap.add_argument("--fps", type=float, default=30.0, help="video frames per second of trajectory time (sets --step)")
    ap.add_argument("--step", type=int, default=None, help="trajectory samples per video frame (default: from --fps)")
    ap.add_argument("--tmin", type=float, default=None)
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()

    if a.save or a.frame is not None or a.crossing:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    res = TaskResult.load(a.npz)
    if not res.phase:
        res.phase = ["task"] * len(res.t)
    scene, tips = task_scene_and_tips(Scene(), res)
    views = [v for v in (auto_views(res.name) if a.views == "auto" else a.views).split(",") if v in VIEWS]
    if not views:
        raise SystemExit(f"Invalid --views '{a.views}' (choose from {', '.join(VIEWS)})")

    kres = None
    try:
        kres = KeyBed(scene.kb, scene.config).run(res.t, tips)
        print(f"{len(kres.notes)} note(s):",
              ", ".join(f"{kres.names[m]}@{t:.2f}s v{v}" for t, m, v, _ in kres.notes) or "none")
    except Exception as e:
        print(f"keybed not available ({e}): keys will not move")

    sc3 = Scene3D(scene, res, kres, tips=tips)

    # Forward-kinematics self-check
    f0 = int(np.argmin(np.abs(res.t - res.t[len(res.t) // 2])))
    if is_dual_hand(res):
        _, Ml = sc3.pose.world(sc3.q_left[f0], sc3.base_left[f0])
        _, Mr = sc3.pose.world(sc3.q_right[f0], sc3.base_right[f0])
        err_l = max(np.linalg.norm(Ml[sc3.pose.keys.index(f"tip_{b}")][:3, 3] - tips[f0, j]) for j, b in
                    enumerate(scene.robot.branches))
        err_r = max(
            np.linalg.norm(Mr[sc3.pose.keys.index(f"tip_{b}")][:3, 3] * np.array([1.0, -1.0, 1.0]) - tips[f0, 5 + j])
            for j, b in enumerate(scene.robot.branches))
        err = max(err_l, err_r)
    else:
        _, M = sc3.pose.world(res.q[f0], res.base[f0])
        err = max(np.linalg.norm(M[sc3.pose.keys.index(f"tip_{b}")][:3, 3] - tips[f0, j]) for j, b in
                  enumerate(scene.robot.branches))
    status = "OK" if err < 1e-5 else "<-- MISMATCH: link frames or carriage offset differ from mesh convention"
    print(f"FK check: tip frames vs tips, max distance {1e3 * err:.4f} mm {status}")

    out_img, out_vid = ROOT / "docs" / "images" / "tasks", ROOT / "docs" / "videos"
    size = (6.2 * len(views), 5.6)
    fig, draw = build_figure(sc3, views, size, trace=not a.no_trace)

    times = list(a.frame) if a.frame is not None else None
    if a.crossing:
        ek = np.asarray(res.extras.get("event_kind", []))
        eo = np.asarray(res.extras.get("event_t_on", []))
        times = [float(t0 + d) for t0 in eo[(ek == 1) | (ek == 2)] for d in (-0.65, -0.4, -0.2, 0.0, 0.25)]
        print(f"{int(((ek == 1) | (ek == 2)).sum())} crossing event(s): {len(times)} frames")

    if times is not None:
        out_img.mkdir(parents=True, exist_ok=True)
        for tt in times:
            f = int(np.argmin(np.abs(res.t - tt)))
            t0 = time.time()
            draw(f)
            p = out_img / f"{res.name}_t{res.t[f]:.2f}.png"
            fig.savefig(p, dpi=a.dpi, bbox_inches="tight")
            print("saved", p, f"({time.time() - t0:.1f} s)")
        return

    dt = float(res.t[1] - res.t[0])
    step = a.step or max(1, int(round(1.0 / (a.fps * dt))))
    i0 = int(np.searchsorted(res.t, a.tmin)) if a.tmin is not None else 0
    i1 = int(np.searchsorted(res.t, a.tmax)) if a.tmax is not None else len(res.t)
    frames = list(range(i0, max(i1, i0 + 1), step))
    fps = 1.0 / (step * dt)  # real-time playback so audio stays aligned

    anim = FuncAnimation(fig, draw, frames=frames, interval=1e3 / fps, blit=False)
    if not a.save:
        plt.show()
        return

    out_vid.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if shutil.which("ffmpeg"):
        raw = out_vid / f"{res.name}_silent.mp4"
        anim.save(raw, writer=FFMpegWriter(fps=fps), dpi=a.dpi)
        final = raw
        if kres is not None and kres.notes and not a.no_audio and i0 == 0:
            try:
                wav_path = ROOT / "data" / "audio" / f"{res.name}.wav"
                render_notes_wav(kres.notes, scene.config, wav_path=wav_path)
                final = mux_audio(raw, wav_path, out_vid / f"{res.name}.mp4") or raw
            except Exception as e:
                print(f"audio not added ({e})")
        print("video:", final)
    else:
        gif = out_vid / f"{res.name}.gif"
        anim.save(gif, writer=PillowWriter(fps=min(fps, 25)), dpi=a.dpi)
        print("ffmpeg not found: GIF without sound:", gif)
    print(f"rendered {len(frames)} frames in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
