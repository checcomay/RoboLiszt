"""Python piano: from a task trajectory to key motion, note events, WAV and (optionally) sound -- no Gazebo.

    python scripts/play_task.py data/trajectories/task2_press_middle_E4.npz            # table + figure
    python scripts/play_task.py data/trajectories/task2_press_middle_E4.npz --play     # + plays the rendered piano
    python scripts/play_task.py data/trajectories/task3_chord_C4E4G4.npz --save        # figure, WAV and JSON under docs/ and data/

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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_result(npz_path):
    from hand_robot.tasks.common import TaskResult            # <-- adapt the package path if your tasks live elsewhere
    d = np.load(npz_path, allow_pickle=True)
    t, q, base = np.asarray(d["t"]), np.asarray(d["q"]), np.asarray(d["base"])
    phase = [str(p) for p in d["phase"]] if "phase" in d.files else ["task"] * len(t)
    return TaskResult(Path(npz_path).stem, t, q, base, phase)


def analyse(scene, res, midi_of):
    from hand_robot.piano.keybed import KeyBed
    bed = KeyBed(scene.kb, midi_of, scene.config)
    kres = bed.run(res.t, scene.tip_traj(res))
    return bed, kres, bed.table(kres)


def print_table(rows, res):
    print(f"\n{res.name}: {len(rows)} note(s) in {res.t[-1]:.2f} s")
    if rows:
        print(f"  {'note':<5}{'midi':>5}{'t_on [s]':>10}{'hold [s]':>10}{'vel':>5}{'speed [m/s]':>13}{'depth [mm]':>12}{'F_max [N]':>11}")
        for r in rows:
            print(f"  {r['note']:<5}{r['midi']:>5}{r['t_on']:>10.3f}{r['hold_s']:>10.3f}{r['velocity']:>5}{r['speed_m_s']:>13.3f}"
                  f"{r['depth_max_mm']:>12.1f}{r['force_max_N']:>11.2f}")
    else:
        print("  no key reached the trigger depth (2 mm): check the fingertip heights with the task viewer")
    print()


def plot(kres, rows, res, cfg):
    import matplotlib.pyplot as plt
    s = cfg["sound"]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    for m, d in kres.depth.items():
        ax[0].plot(kres.t, 1e3 * d, label=f"{kres.names[m]} ({m})")
        ax[1].plot(kres.t, kres.force[m], label=kres.names[m])
    ax[0].axhline(1e3 * s["trigger_depth"], color="k", ls="--", lw=0.8); ax[0].axhline(1e3 * s["release_depth"], color="gray", ls=":", lw=0.8)
    for r in rows:
        ax[0].plot(r["t_on"], 1e3 * s["trigger_depth"], "v", color="r")
    ax[0].set(ylabel="key depression [mm]", title=f"{res.name}: dashed = trigger, dotted = release"); ax[0].legend(fontsize=8, ncol=4)
    ax[1].set(ylabel="fingertip force needed [N]"); ax[1].legend(fontsize=8, ncol=4)
    ms = sorted(kres.names)
    for r in rows:
        y = ms.index(r["midi"])
        ax[2].barh(y, r["hold_s"], left=r["t_on"], height=0.6, color=plt.cm.viridis(r["velocity"] / 127))
    ax[2].set_yticks(range(len(ms)), [kres.names[m] for m in ms]); ax[2].set(xlabel="t [s]", ylabel="piano roll (colour = MIDI velocity)")
    fig.tight_layout()
    return fig


def make_wav(cfg, kres, path):
    from hand_robot.audio.synth import PianoSynth, render_events, write_wav
    s = cfg["sound"]
    synth = PianoSynth(int(s["sample_rate"]), float(s["a4"]))
    x = render_events([(a, m, v, b) for a, m, v, b in kres.notes], synth, float(s["release_time"]), 1.5, float(s["master_gain"]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, x, synth.sr)
    return path


def play_wav(path):
    try:
        import sounddevice as sd
        from scipy.io import wavfile
        sr, x = wavfile.read(path)
        sd.play(x, sr); sd.wait()
    except Exception as e:                                          # no PortAudio: try the system players
        print("sounddevice not usable (%s): trying a system player" % e)
        for cmd in (["aplay", str(path)], ["afplay", str(path)], ["paplay", str(path)]):
            try:
                subprocess.run(cmd, check=True); return
            except Exception:
                continue
        print("no audio player found: open the WAV file by hand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--save", action="store_true", help="write figure (docs/images/tasks), WAV (data/audio) and JSON (data/audio)")
    ap.add_argument("--play", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    from hand_robot.tasks.common import Scene                     # <-- idem
    from hand_robot.piano import layout as lay
    scene = Scene()
    res = load_result(a.npz)
    bed, kres, rows = analyse(scene, res, lay.midi)
    print_table(rows, res)

    out_audio, out_img = ROOT / "data" / "audio", ROOT / "docs" / "images" / "tasks"
    if a.save:
        out_audio.mkdir(parents=True, exist_ok=True); out_img.mkdir(parents=True, exist_ok=True)
        (out_audio / f"{res.name}.json").write_text(json.dumps({"task": res.name, "duration_s": float(res.t[-1]), "notes": rows}, indent=2))
    if not a.no_plot:
        import matplotlib
        if a.save:
            matplotlib.use("Agg")
        fig = plot(kres, rows, res, scene.config)
        if a.save:
            fig.savefig(out_img / f"{res.name}_keys.png", dpi=150, bbox_inches="tight")
    if rows and (a.save or a.play):
        wav = make_wav(scene.config, kres, out_audio / f"{res.name}.wav")
        print("WAV:", wav)
        if a.play:
            play_wav(wav)
    if not a.no_plot and not a.save:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()