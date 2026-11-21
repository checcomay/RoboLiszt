"""Python piano: from a task trajectory to key motion, note events, WAV and (optionally) sound -- no Gazebo.

    python scripts/play_task.py data/trajectories/task2_press_middle_E4.npz            # table + figure
    python scripts/play_task.py data/trajectories/task2_press_middle_E4.npz --play     # + plays the rendered piano
    python scripts/play_task.py data/trajectories/task3_chord_C4E4G4.npz --save        # figure, WAV and JSON under docs/ and data/
    python scripts/play_task.py data/trajectories/task5_scale_left.npz --save
    python scripts/play_task.py data/trajectories/task6_fra_martino.npz --play
    python scripts/play_task.py --save --no-plot                                       # batch: all data/trajectories/*.npz + events.json

Pipeline: TaskResult (t, q, base) -> scene.tip_traj (fingertips in the keyboard frame) -> hand_robot.piano.keybed.KeyBed
(spring-damper keys with unilateral contact, white keys only) -> hand_robot.audio.detector (same detector as the Gazebo
sound node) -> hand_robot.audio.synth (offline render) -> data/audio/<task>.wav.  Times are SIMULATION times: the WAV starts
at t = 0 of the trajectory, so it can be laid under any animation of the same task.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_robot.audio.from_tasks import analyse_task, render_notes_wav
from hand_robot.tasks.common import Scene, TaskResult


def print_table(rows: list[dict], res: TaskResult) -> None:
    print(f"\n{res.name}: {len(rows)} note(s) in {res.t[-1]:.2f} s")
    if rows:
        print(
            f"  {'note':<5}{'midi':>5}{'t_on [s]':>10}{'hold [s]':>10}"
            f"{'vel':>5}{'speed [m/s]':>13}{'depth [mm]':>12}{'F_max [N]':>11}"
        )
        for r in rows:
            print(
                f"  {r['note']:<5}{r['midi']:>5}{r['t_on']:>10.3f}{r['hold_s']:>10.3f}"
                f"{r['velocity']:>5}{r['speed_m_s']:>13.3f}"
                f"{r['depth_max_mm']:>12.1f}{r['force_max_N']:>11.2f}"
            )
    else:
        print("  no key reached the trigger depth (2 mm)")
    print()


def plot(kres, rows: list[dict], res: TaskResult, cfg: dict):
    import matplotlib.pyplot as plt

    s = cfg["sound"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    for m, d in kres.depth.items():
        ax[0].plot(kres.t, 1e3 * d, label=f"{kres.names[m]} ({m})")
        ax[1].plot(kres.t, kres.force[m], label=kres.names[m])
    ax[0].axhline(1e3 * s["trigger_depth"], color="k", ls="--", lw=0.8)
    ax[0].axhline(1e3 * s["release_depth"], color="gray", ls=":", lw=0.8)
    for r in rows:
        ax[0].plot(r["t_on"], 1e3 * s["trigger_depth"], "v", color="r")
    ax[0].set(ylabel="key depression [mm]", title=f"{res.name}: dashed = trigger, dotted = release")
    ax[1].set(ylabel="fingertip force needed [N]")
    if kres.depth:
        ax[0].legend(fontsize=8, ncol=4)
        ax[1].legend(fontsize=8, ncol=4)

    ms = sorted(kres.names)
    for r in rows:
        y = ms.index(r["midi"])
        ax[2].barh(y, r["hold_s"], left=r["t_on"], height=0.6, color=plt.cm.viridis(r["velocity"] / 127.0))
    if ms:
        ax[2].set_yticks(range(len(ms)), [kres.names[m] for m in ms])
    ax[2].set(xlabel="t [s]", ylabel="piano roll (colour = MIDI velocity)")
    fig.tight_layout()
    return fig


def play_wav(path: Path) -> None:
    try:
        import sounddevice as sd
        from scipy.io import wavfile

        sr, x = wavfile.read(path)
        sd.play(x, sr)
        sd.wait()
    except Exception as e:
        print(f"sounddevice not usable ({e}): trying a system player")
        for cmd in (["afplay", str(path)], ["aplay", str(path)], ["paplay", str(path)]):
            try:
                subprocess.run(cmd, check=True)
                return
            except Exception:
                continue
        print("no audio player found: open the WAV file by hand")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="*", help="trajectory .npz file(s); omit to process all data/trajectories/*.npz")
    ap.add_argument("--save", action="store_true", help="write figure (docs/images/tasks), WAV and JSON (data/audio)")
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    files = [Path(p) for p in a.npz] if a.npz else sorted((ROOT / "data" / "trajectories").glob("*.npz"))
    if not files:
        raise SystemExit("No .npz trajectory files found.")

    if not a.no_plot and a.save:
        import matplotlib
        matplotlib.use("Agg")

    scene = Scene()
    out_audio, out_img = ROOT / "data" / "audio", ROOT / "docs" / "images" / "tasks"
    if a.save:
        out_audio.mkdir(parents=True, exist_ok=True)
        out_img.mkdir(parents=True, exist_ok=True)

    summary: dict[str, list[dict]] = {}
    for npz_path in files:
        res = TaskResult.load(npz_path)
        _, kres, rows = analyse_task(scene, res)
        print_table(rows, res)
        summary[res.name] = rows

        if a.save:
            payload = {"task": res.name, "duration_s": float(res.t[-1]), "notes": rows}
            (out_audio / f"{res.name}.json").write_text(json.dumps(payload, indent=2))

        if not a.no_plot:
            import matplotlib.pyplot as plt
            fig = plot(kres, rows, res, scene.config)
            if a.save:
                fig.savefig(out_img / f"{res.name}_keys.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

        if rows and (a.save or a.play):
            wav = out_audio / f"{res.name}.wav"
            render_notes_wav(kres.notes, scene.config, wav_path=wav)
            print("WAV:", wav)
            if a.play:
                play_wav(wav)

    if a.save and len(files) > 1:
        (out_audio / "events.json").write_text(json.dumps(summary, indent=2))

    if not a.no_plot and not a.save:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()