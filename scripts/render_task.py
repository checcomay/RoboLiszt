"""Render a task with the procedural hand meshes and the keyboard -- video (with sound), single frames, or an interactive preview.

    python scripts/render_task.py data/trajectories/task2_press_middle_E4.npz                  # interactive preview
    python scripts/render_task.py data/trajectories/task2_press_middle_E4.npz --frame 0.55 0.9 # PNG of those instants (docs/images/tasks)
    python scripts/render_task.py data/trajectories/task3_chord_C4E4G4.npz --save              # MP4 with audio if ffmpeg exists, else GIF
    python scripts/render_task.py data/trajectories/task5rb_mf.npz --tmin 0.8 --tmax 1.6        # a time window (task 5: contact force trace)

Views default to "auto": task 1 -> iso,front (the wave is seen from the player), task 4 -> iso,top (the carriage jump), else iso,side.
Under the views a trace panel follows the time cursor: fingertip heights (tasks 1-4) or contact force and tip height (task 5).

Every link mesh (hand_robot.visualization.hand_mesh, URDF link frames L_i) is posed with the forward kinematics of the planned q:
    L_i = T_i F_i^-1   (T_i = DH frame i, F_i = Tz(d) Tx(a) Rx(alpha)),   tip frame = T_last Tx(L_TIP),   + the carriage position.
Keys are drawn as boxes that go down with the depression computed by hand_robot.piano.keybed (the same model that produces the
notes); the sound is the offline render of those notes, aligned with t = 0 of the trajectory.  Rendering is a software painter's
algorithm (matplotlib only): ~0.3-1 s per frame and view, so use --step 8 for a quick look.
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

VIEWS = {                                                        # direction TOWARDS the viewer (keyboard frame: x along the key, y pitch, z up)
    "iso": (-0.55, -0.75, 0.55),
    "side": (0.0, -1.0, 0.05),
    "top": (0.0, 0.0, 1.0),
    "front": (-1.0, 0.0, 0.1),
}


def load_result(npz_path):
    from hand_robot.tasks.common import TaskResult             # <-- adapt the package path if your tasks live elsewhere
    d = np.load(npz_path, allow_pickle=True)
    t, q, base = np.asarray(d["t"]), np.asarray(d["q"]), np.asarray(d["base"])
    phase = [str(x) for x in d["phase"]] if "phase" in d.files else ["task"] * len(t)
    res = TaskResult(Path(npz_path).stem, t, q, base, phase)
    res.extras = {k[2:]: d[k] for k in d.files if k.startswith("x_")}          # arrays saved by TaskResult.save (task 5: Fz, F_des, z ...)
    return res


def auto_views(name):
    return "iso,front" if name.startswith("task1") else "iso,top" if name.startswith("task4") else "iso,side"


PHASE_COLORS = {"lift": "#fde9c9", "descend": "#cfe5f7", "hold": "#d6f0d2", "release": "#cfe5f7", "return": "#fde9c9", "raise": "#fde9c9",
                "wave": "#d6f0d2", "lower": "#fde9c9", "jump": "#e8d6f0", "approach": "#cfe5f7", "force": "#d6f0d2", "retract": "#fde9c9",
                "home_return": "#e8d6f0", "idle": "#f0f0f0"}


def align(t, y):
    """Time axis for an array that may be one sample shorter than t (task 5 logs the force after each step)."""
    y = np.asarray(y)
    if len(y) == len(t):
        return t, y
    if len(y) == len(t) - 1:
        return t[1:], y
    return np.linspace(t[0], t[-1], len(y)), y


# ------------------------------------------------------------------------------------------------ meshes
class HandPose:
    """All link meshes in one vertex array; per frame one rigid transform per link."""

    def __init__(self, robot, meshes, materials):
        self.robot = robot
        self.keys, V, F, col, vp, off = [], [], [], [], [], 0
        order = ["base_link"] + [f"link{i}" for i in range(1, 21)] + [f"tip_{b}" for b in robot.branches]
        for name in order:
            if name not in meshes:
                continue
            k = len(self.keys)
            self.keys.append(name)
            for p in meshes[name]:
                V.append(p.V); F.append(p.F + off); off += len(p.V)
                vp.append(np.full(len(p.V), k)); col.append(np.tile(materials[p.material][:3], (len(p.F), 1)))
        self.V, self.F, self.rgb, self.vpart = np.vstack(V), np.vstack(F), np.vstack(col), np.concatenate(vp)
        self.Finv = {}
        for i in range(1, 21):
            d = robot.dh[i]
            c, s = np.cos(d.alpha), np.sin(d.alpha)
            Fi = np.array([[1, 0, 0, d.a], [0, c, -s, 0], [0, s, c, d.d], [0, 0, 0, 1.0]])
            Fi[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            Fi[:3, 3] = [d.a, 0.0, d.d]                                    # Tz(d) Tx(a) Rx(alpha): translation [a, 0, d] (as in generate.py)
            self.Finv[i] = np.linalg.inv(Fi)
        self.tip_last = {f"tip_{b}": br[-1] for b, br in robot.branches.items()}

    def frames(self, q, base):
        T = self.robot.forward_kinematics(q)
        M = np.zeros((len(self.keys), 4, 4))
        for k, name in enumerate(self.keys):
            if name == "base_link":
                M[k] = np.eye(4)
            elif name.startswith("tip_"):
                M[k] = T[self.tip_last[name]] @ self.robot._T_tip
            else:
                i = int(name[4:])
                M[k] = T[i] @ self.Finv[i]
            M[k][:3, 3] += base
        return M

    def world(self, q, base):
        M = self.frames(q, base)
        return np.einsum("nij,nj->ni", M[self.vpart, :3, :3], self.V) + M[self.vpart, :3, 3], M


def box_mesh(x0, x1, y0, y1, z_top, z_bot):
    V = np.array([[x, y, z] for z in (z_bot, z_top) for y in (y0, y1) for x in (x0, x1)])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]   # bottom, top, y0, y1, x0, x1
    F = []
    for a, b, c, d in quads:
        F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


class KeyBoxes:
    def __init__(self, kb, y_centres, z_bot=-0.03):
        self.kb, self.yc, self.z_bot = kb, np.asarray(y_centres, float), z_bot
        self.F = np.vstack([box_mesh(0, 1, 0, 1, 1, 0)[1] + 8 * i for i in range(len(self.yc))])
        self.top = np.zeros(len(self.F), bool)
        for i in range(len(self.yc)):
            self.top[12 * i + 2:12 * i + 4] = True                         # the two triangles of the top quad

    def verts(self, depth):
        w, x0, x1 = self.kb.width, self.kb.front_x, self.kb.front_x + self.kb.depth
        return np.vstack([box_mesh(x0, x1, y - w / 2 + 4e-4, y + w / 2 - 4e-4, self.kb.z_surface - d, self.z_bot)[0]
                          for y, d in zip(self.yc, depth)])


# ------------------------------------------------------------------------------------------------ painter's renderer
def basis(tw):
    tw = np.asarray(tw, float); tw /= np.linalg.norm(tw)
    up = np.array([0.0, 0.0, 1.0]) if abs(tw[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    sx = np.cross(up, tw); sx /= np.linalg.norm(sx)
    return sx, np.cross(tw, sx), tw


def shade(V, F, rgb, tw, sx, sy):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    light = 0.35 * sx + 0.55 * sy + 0.75 * tw
    light /= np.linalg.norm(light)
    vis = n @ tw > -0.02
    lam = 0.38 + 0.62 * np.clip(n @ light, 0.0, 1.0)
    depth = tri.mean(axis=1) @ tw
    return vis, lam, depth


def layer(V, F, rgb, sx, sy, tw, bias=None):
    vis, lam, depth = shade(V, F, rgb, tw, sx, sy)
    if bias is not None:
        depth = depth + bias                                           # e.g. key tops always after the key sides
    idx = np.where(vis)[0]
    idx = idx[np.argsort(depth[idx])]                                  # far (small projection on the viewer direction) first
    P = np.stack([V @ sx, V @ sy], axis=1)
    return P[F[idx]], np.clip(rgb[idx] * lam[idx, None], 0, 1)


class Scene3D:
    def __init__(self, scene, res, kres, names_y, step_limits=8):
        from hand_robot.visualization import hand_mesh as hm
        self.scene, self.res, self.kres = scene, res, kres
        self.pose = HandPose(scene.robot, hm.build_hand_meshes(scene.robot), hm.MATERIALS)
        kb = scene.kb
        tips = scene.tip_traj(res)
        y_c4 = kb.key_y("C4")
        lo, hi = tips[:, :, 1].min() - 0.045, tips[:, :, 1].max() + 0.045
        ks = np.arange(int(np.floor((lo - y_c4) / kb.width)), int(np.ceil((hi - y_c4) / kb.width)) + 1)
        self.keys = KeyBoxes(kb, y_c4 + ks * kb.width)
        self.k_idx = {int(k): j for j, k in enumerate(ks)}              # white-index offset from C4 -> box
        self.y_c4 = y_c4
        self.pressed = {}                                                # midi -> (box index, depth array)
        if kres is not None:
            for m, d in kres.depth.items():
                k = kb.white_index(kres.names[m]) - kb.white_index("C4")
                if k in self.k_idx:
                    self.pressed[m] = (self.k_idx[k], d)
        self.key_rgb_up, self.key_rgb_dn = np.array([0.96, 0.95, 0.90]), np.array([0.72, 0.40, 0.12])
        self.base_rgb = np.tile(self.key_rgb_up, (len(self.keys.F), 1))

    def key_state(self, t):
        depth = np.zeros(len(self.keys.yc))
        if self.kres is not None:
            i = min(int(np.searchsorted(self.kres.t, t)), len(self.kres.t) - 1)
            for m, (j, d) in self.pressed.items():
                depth[j] = d[i]
        rgb = self.base_rgb.copy()
        for j in np.where(depth > 5e-4)[0]:
            rgb[12 * j:12 * (j + 1)] = self.key_rgb_dn
        return depth, rgb

    def layers(self, f, sx, sy, tw):
        Vh, _ = self.pose.world(self.res.q[f], self.res.base[f])
        depth, krgb = self.key_state(self.res.t[f])
        Pk, ck = layer(self.keys.verts(depth), self.keys.F, krgb, sx, sy, tw, bias=np.where(self.keys.top, 10.0, 0.0))
        Ph, ch = layer(Vh, self.pose.F, self.pose.rgb, sx, sy, tw)
        return np.concatenate([Pk, Ph]), np.concatenate([ck, ch]), depth

    def limits(self, sx, sy, n=10):
        pts = []
        for f in np.linspace(0, len(self.res.t) - 1, n).astype(int):
            Vh, _ = self.pose.world(self.res.q[f], self.res.base[f])
            pts.append(np.stack([Vh @ sx, Vh @ sy], axis=1))
        kv = self.keys.verts(np.zeros(len(self.keys.yc)))
        pts.append(np.stack([kv @ sx, kv @ sy], axis=1))
        P = np.vstack(pts)
        lo, hi = P.min(0), P.max(0)
        m = 0.04 * (hi - lo)
        return lo - m, hi + m


# ------------------------------------------------------------------------------------------------ audio
def make_wav(cfg, kres, path):
    from hand_robot.audio.synth import PianoSynth, render_events, write_wav
    s = cfg["sound"]
    synth = PianoSynth(int(s["sample_rate"]), float(s["a4"]))
    x = render_events([(a, m, v, b) for a, m, v, b in kres.notes], synth, float(s["release_time"]), 1.5, float(s["master_gain"]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, x, synth.sr)
    return path


def mux_audio(video, wav, out):
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)], check=True)
    return out


# ------------------------------------------------------------------------------------------------ main
def build_figure(sc3, views, size, trace=True):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    res, ex = sc3.res, sc3.res.extras
    fig = plt.figure(figsize=(size[0], size[1] + (2.2 if trace else 0.0)))
    gs = fig.add_gridspec(2 if trace else 1, len(views), height_ratios=[3, 1] if trace else [1])
    items = []
    for k, name in enumerate(views):
        ax = fig.add_subplot(gs[0, k])
        sx, sy, tw = basis(VIEWS[name])
        lo, hi = sc3.limits(sx, sy)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.set_facecolor("#dfe6ee"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=9)
        pc = PolyCollection([], edgecolors="face", linewidths=0.6)
        ax.add_collection(pc)
        items.append((pc, sx, sy, tw))
    cursor = None
    if trace:
        ax = fig.add_subplot(gs[1, :])
        ph, start = list(res.phase), 0
        for i in range(1, len(ph) + 1):
            if i == len(ph) or ph[i] != ph[start]:
                if ph[start] in PHASE_COLORS:
                    ax.axvspan(res.t[start], res.t[min(i, len(res.t) - 1)], color=PHASE_COLORS[ph[start]], alpha=0.7, lw=0)
                start = i
        kb = sc3.scene.kb
        if "Fz" in ex:                                                    # task 5: force control
            tF, F = align(res.t, ex["Fz"])
            ax.plot(tF, F, color="tab:red", lw=1.2, label="contact force")
            if "F_des" in ex:
                tD, Fd = align(res.t, ex["F_des"]); ax.plot(tD, Fd, "k--", lw=0.8, label="desired force")
            ax.set_ylabel("force [N]"); ax.legend(loc="upper left", fontsize=7)
            if "z" in ex:
                ax2 = ax.twinx(); tz, z = align(res.t, ex["z"]); ax2.plot(tz, 1e3 * (z - kb.z_surface), color="tab:blue", lw=0.9); ax2.axhline(-1e3 * kb.press_depth, color="gray", ls=":", lw=0.8)
                ax2.set_ylabel("tip height [mm]", color="tab:blue")
        else:                                                             # tasks 1-4: fingertip heights
            tips = sc3.scene.tip_traj(res)
            for j, n in enumerate(sc3.scene.robot.branches):
                ax.plot(res.t, 1e3 * (tips[:, j, 2] - kb.z_surface), lw=1.0, label=n.replace("finger_", "f"))
            ax.axhline(0, color="k", lw=0.8); ax.axhline(-1e3 * kb.press_depth, color="gray", ls=":", lw=0.8)
            ax.set_ylabel("tip height over the keys [mm]"); ax.legend(ncol=5, fontsize=6, loc="upper right")
        ax.set_xlabel("t [s]"); ax.set_xlim(res.t[0], res.t[-1]); ax.grid(alpha=0.3)
        cursor = ax.axvline(res.t[0], color="k", lw=1.2)
    ttl = fig.suptitle("")
    fig.tight_layout()

    def draw(f):
        for pc, sx, sy, tw in items:
            P, c, depth = sc3.layers(f, sx, sy, tw)
            pc.set_verts(P); pc.set_facecolor(c)
        if cursor is not None:
            cursor.set_xdata([res.t[f], res.t[f]])
        ttl.set_text(f"{res.name}   t = {res.t[f]:.2f} s   [{res.phase[f]}]   key depth {1e3 * depth.max():.1f} mm")
    return fig, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--frame", type=float, nargs="*", default=None, help="instants [s]: save one PNG each in docs/images/tasks")
    ap.add_argument("--save", action="store_true", help="write the video (MP4 + audio with ffmpeg, else GIF) in docs/videos")
    ap.add_argument("--views", default="auto", help="auto | comma list of iso,side,top,front")
    ap.add_argument("--fps", type=float, default=30.0, help="video frames per second of trajectory time (sets --step)")
    ap.add_argument("--step", type=int, default=None, help="trajectory samples per video frame (default: from --fps)")
    ap.add_argument("--tmin", type=float, default=None)
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    if a.save or a.frame is not None:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    from hand_robot.tasks.common import Scene                       # <-- adapt the package path if your tasks live elsewhere
    scene = Scene()
    res = load_result(a.npz)
    views = [v for v in (auto_views(res.name) if a.views == "auto" else a.views).split(",") if v in VIEWS]
    tips = scene.tip_traj(res)
    kres = None
    try:
        from hand_robot.piano import layout as lay
        from hand_robot.piano.keybed import KeyBed
        kres = KeyBed(scene.kb, lay.midi, scene.config).run(res.t, tips)
        print(f"{len(kres.notes)} note(s):", ", ".join(f"{kres.names[m]}@{t:.2f}s v{v}" for t, m, v, _ in kres.notes) or "none")
    except Exception as e:                                           # the picture does not depend on the sound model
        print("keybed not available (%s): keys will not move" % e)
    sc3 = Scene3D(scene, res, kres, None)

    # forward-kinematics self-check: the tip frames of the posed meshes must sit on the TCPs used by the tasks
    f0 = int(np.argmin(np.abs(res.t - res.t[len(res.t) // 2])))
    _, M = sc3.pose.world(res.q[f0], res.base[f0])
    err = max(np.linalg.norm(M[sc3.pose.keys.index(f"tip_{b}")][:3, 3] - tips[f0, j]) for j, b in enumerate(scene.robot.branches))
    print(f"FK check: tip frames vs scene.tip_traj, max distance {1e3 * err:.4f} mm", "OK" if err < 1e-5 else "<-- MISMATCH: link frames or carriage offset differ from the mesh convention")

    out_img, out_vid = ROOT / "docs" / "images" / "tasks", ROOT / "docs" / "videos"
    size = (6.2 * len(views), 5.6)
    fig, draw = build_figure(sc3, views, size, trace=not a.no_trace)
    if a.frame is not None:
        out_img.mkdir(parents=True, exist_ok=True)
        for tt in a.frame:
            f = int(np.argmin(np.abs(res.t - tt)))
            t0 = time.time(); draw(f)
            p = out_img / f"{res.name}_t{res.t[f]:.2f}.png"
            fig.savefig(p, dpi=a.dpi, bbox_inches="tight"); print("saved", p, f"({time.time() - t0:.1f} s)")
        return
    dt = float(res.t[1] - res.t[0])
    step = a.step or max(1, int(round(1.0 / (a.fps * dt))))
    i0 = int(np.searchsorted(res.t, a.tmin)) if a.tmin is not None else 0
    i1 = int(np.searchsorted(res.t, a.tmax)) if a.tmax is not None else len(res.t)
    frames = range(i0, max(i1, i0 + 1), step)
    fps = 1.0 / (step * dt)                                            # real-time playback: the audio stays aligned
    anim = FuncAnimation(fig, lambda k: draw(k), frames=frames, interval=1e3 / fps, blit=False)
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
                wav = make_wav(scene.config, kres, ROOT / "data" / "audio" / f"{res.name}.wav")
                final = mux_audio(raw, wav, out_vid / f"{res.name}.mp4") or raw
            except Exception as e:
                print("audio not added (%s)" % e)
        print("video:", final)
    else:
        gif = out_vid / f"{res.name}.gif"
        anim.save(gif, writer=PillowWriter(fps=min(fps, 25)), dpi=a.dpi)
        print("ffmpeg not found: GIF without sound:", gif)
    print(f"rendered {len(list(frames))} frames in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()