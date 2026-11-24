"""3D painter's-algorithm renderer for RoboLiszt hand meshes and moving keyboard."""
from __future__ import annotations

import numpy as np

from hand_robot.visualization import hand_mesh as hm

# Direction TOWARDS the viewer (keyboard frame: x along the key, y pitch, z up)
VIEWS = {
    "iso": (-0.55, -0.75, 0.55),
    "side": (0.0, -1.0, 0.05),
    "top": (0.0, 0.0, 1.0),
}


PHASE_COLORS = {
    "lift": "#fde9c9",
    "descend": "#cfe5f7",
    "hold": "#d6f0d2",
    "release": "#cfe5f7",
    "return": "#fde9c9",
    "raise": "#fde9c9",
    "wave": "#d6f0d2",
    "lower": "#fde9c9",
    "jump": "#e8d6f0",
    "approach": "#cfe5f7",
    "force": "#d6f0d2",
    "retract": "#fde9c9",
    "home_return": "#e8d6f0",
    "idle": "#f0f0f0",
    "play": "#d6f0d2",
    "shift": "#e8d6f0",
}


def auto_views(name):
    return "iso,top" if name.startswith(("task1", "task4", "task7")) else "iso,side"


def align(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align a logged signal with the time grid (handles length N, N-1, or arbitrary)."""
    y = np.asarray(y)
    if len(y) == len(t):
        return t, y
    if len(y) == len(t) - 1:
        return t[1:], y
    return np.linspace(t[0], t[-1], len(y)), y


# -------------------------------------------------------------------------------------- meshes
class HandPose:
    """All link meshes packed in one vertex array; per frame one rigid transform per link."""

    def __init__(self, robot, meshes: dict, materials: dict):
        self.robot = robot
        n_joints = len(robot.dh)
        self.keys: list[str] = []
        V, F, col, vp, off = [], [], [], [], 0
        order = ["base_link"] + [f"link{i}" for i in range(1, n_joints + 1)] + [f"tip_{b}" for b in robot.branches]
        for name in order:
            if name not in meshes:
                continue
            k = len(self.keys)
            self.keys.append(name)
            for p in meshes[name]:
                V.append(p.V)
                F.append(p.F + off)
                off += len(p.V)
                vp.append(np.full(len(p.V), k))
                col.append(np.tile(materials[p.material][:3], (len(p.F), 1)))
        self.V = np.vstack(V)
        self.F = np.vstack(F)
        self.rgb = np.vstack(col)
        self.vpart = np.concatenate(vp)

        # Link frame L_i = T_i F_i^-1, with F_i = Tz(d) Tx(a) Rx(alpha)
        self.Finv: dict[int, np.ndarray] = {}
        for i in range(1, n_joints + 1):
            d = robot.dh[i]
            c, s = np.cos(d.alpha), np.sin(d.alpha)
            Fi = np.array([
                [1.0, 0.0, 0.0, d.a],
                [0.0, c, -s, 0.0],
                [0.0, s, c, d.d],
                [0.0, 0.0, 0.0, 1.0],
            ])
            self.Finv[i] = np.linalg.inv(Fi)
        self.tip_last = {f"tip_{b}": br[-1] for b, br in robot.branches.items()}

    def frames(self, q: np.ndarray, base: np.ndarray) -> np.ndarray:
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

    def world(self, q: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        M = self.frames(q, base)
        V_world = np.einsum("nij,nj->ni", M[self.vpart, :3, :3], self.V) + M[self.vpart, :3, 3]
        return V_world, M


def box_mesh(x0: float, x1: float, y0: float, y1: float, z_top: float, z_bot: float) -> tuple[np.ndarray, np.ndarray]:
    V = np.array([[x, y, z] for z in (z_bot, z_top) for y in (y0, y1) for x in (x0, x1)])
    # bottom, top, y0, y1, x0, x1
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = []
    for a, b, c, d in quads:
        F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


class KeyBoxes:
    def __init__(self, kb, y_centres, z_bot: float = -0.03):
        self.kb = kb
        self.yc = np.asarray(y_centres, float)
        self.z_bot = z_bot
        _, base_f = box_mesh(0.0, 1.0, 0.0, 1.0, 1.0, 0.0)
        self.F = np.vstack([base_f + 8 * i for i in range(len(self.yc))])
        self.top = np.zeros(len(self.F), dtype=bool)
        for i in range(len(self.yc)):
            self.top[12 * i + 2:12 * i + 4] = True  # two triangles of the top quad

    def verts(self, depth: np.ndarray) -> np.ndarray:
        w, x0, x1 = self.kb.width, self.kb.front_x, self.kb.front_x + self.kb.depth
        return np.vstack([
            box_mesh(x0, x1, y - w / 2 + 4e-4, y + w / 2 - 4e-4, self.kb.z_surface - d, self.z_bot)[0]
            for y, d in zip(self.yc, depth)
        ])


# --------------------------------------------------------------------------- painter's renderer
def basis(tw) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tw = np.asarray(tw, float)
    tw = tw / np.linalg.norm(tw)
    up = np.array([0.0, 0.0, 1.0]) if abs(tw[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    sx = np.cross(up, tw)
    sx = sx / np.linalg.norm(sx)
    return sx, np.cross(tw, sx), tw


def shade(V: np.ndarray, F: np.ndarray, rgb: np.ndarray, tw: np.ndarray, sx: np.ndarray, sy: np.ndarray):
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    light = 0.35 * sx + 0.55 * sy + 0.75 * tw
    light /= np.linalg.norm(light)
    vis = n @ tw > -0.02
    lam = 0.38 + 0.62 * np.clip(n @ light, 0.0, 1.0)
    depth = tri.mean(axis=1) @ tw
    return vis, lam, depth


def layer(V: np.ndarray, F: np.ndarray, rgb: np.ndarray, sx: np.ndarray, sy: np.ndarray, tw: np.ndarray, bias=None):
    vis, lam, depth = shade(V, F, rgb, tw, sx, sy)
    if bias is not None:
        depth = depth + bias  # e.g. draw key tops after key sides
    idx = np.where(vis)[0]
    idx = idx[np.argsort(depth[idx])]  # far to near
    P = np.stack([V @ sx, V @ sy], axis=1)
    return P[F[idx]], np.clip(rgb[idx] * lam[idx, None], 0.0, 1.0)


class Scene3D:
    def __init__(self, scene, res, kres=None, tips: np.ndarray | None = None, mirror_view: bool | None = None):
        from hand_robot.tasks.sequence import is_dual_hand, task_scene_and_tips

        self.dual = is_dual_hand(res)
        if self.dual:
            sc_use, tips_use = task_scene_and_tips(scene, res)
            self.scene = sc_use
            self.tips = tips_use if tips is None else tips
            self.q_left = np.asarray(res.extras["q_left"])
            self.base_left = np.asarray(res.extras["base_left"])
            self.q_right = np.asarray(res.extras["q_right"])
            self.base_right = np.asarray(res.extras["base_right"])
        else:
            self.scene = scene
            self.tips = scene.tip_traj(res) if tips is None else tips
        self.res = res
        self.kres = kres
        self.pose = HandPose(self.scene.robot, hm.build_hand_meshes(self.scene.robot), hm.MATERIALS)

        kb = self.scene.kb
        y_c4 = kb.key_y("C4")
        sgn = float(getattr(kb, "pitch_sign", 1.0))
        self.sgn = sgn

        lo, hi = self.tips[:, :, 1].min() - 0.045, self.tips[:, :, 1].max() + 0.045
        ka, kz = sgn * (lo - y_c4) / kb.width, sgn * (hi - y_c4) / kb.width
        ks = np.arange(int(np.floor(min(ka, kz))), int(np.ceil(max(ka, kz))) + 1)
        self.keys = KeyBoxes(kb, y_c4 + sgn * ks * kb.width)
        self.k_idx = {int(k): j for j, k in enumerate(ks)}
        self.y_c4 = y_c4

        # Pianist convention: low notes on LEFT (+y), high notes on RIGHT (-y).
        # Dual-hand uses sc_left (sgn = -1): left hand unflipped, right hand reflected along y.
        self.mir = False if self.dual else ((sgn > 0.0) if mirror_view is None else bool(mirror_view))
        self.flip = np.array([1.0, -1.0, 1.0]) if self.mir else None
        self.F_hand = self.pose.F[:, ::-1] if self.mir else self.pose.F
        self.F_keys = self.keys.F[:, ::-1] if self.mir else self.keys.F
        self.F_right = self.pose.F[:, ::-1]
        self._flip_y = np.array([1.0, -1.0, 1.0])

        self.black = BlackKeys(
            kb, self.scene.config["piano"],
            self.keys.yc.min() - kb.width / 2, self.keys.yc.max() + kb.width / 2,
        )
        self.F_black = self.black.F[:, ::-1] if self.mir else self.black.F

        self.pressed: dict[int, tuple[int, np.ndarray]] = {}
        if kres is not None:
            for m, d in kres.depth.items():
                k = kb.white_index(kres.names[m]) - kb.white_index("C4")
                if k in self.k_idx:
                    self.pressed[m] = (self.k_idx[k], d)

        self.key_rgb_up = np.array([0.96, 0.95, 0.90])
        self.key_rgb_dn = np.array([0.72, 0.40, 0.12])
        self.base_rgb = np.tile(self.key_rgb_up, (len(self.keys.F), 1))

    def key_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        depth = np.zeros(len(self.keys.yc))
        if self.kres is not None:
            i = min(int(np.searchsorted(self.kres.t, t)), len(self.kres.t) - 1)
            for _, (j, d) in self.pressed.items():
                depth[j] = d[i]
        rgb = self.base_rgb.copy()
        for j in np.where(depth > 5e-4)[0]:
            rgb[12 * j:12 * (j + 1)] = self.key_rgb_dn
        return depth, rgb

    def _hands_mesh(self, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.dual:
            Vl, _ = self.pose.world(self.q_left[f], self.base_left[f])
            Vr, _ = self.pose.world(self.q_right[f], self.base_right[f])
            Vr = Vr * self._flip_y
            V = np.vstack([Vl, Vr])
            F = np.vstack([self.pose.F, self.F_right + len(Vl)])
            rgb = np.vstack([self.pose.rgb, self.pose.rgb])
            return V, F, rgb
        Vh, _ = self.pose.world(self.res.q[f], self.res.base[f])
        if self.flip is not None:
            Vh = Vh * self.flip
        return Vh, self.F_hand, self.pose.rgb

    def layers(self, f: int, sx: np.ndarray, sy: np.ndarray, tw: np.ndarray):
        Vh, Fh, rgb_h = self._hands_mesh(f)
        depth, krgb = self.key_state(float(self.res.t[f]))
        Vk = self.keys.verts(depth)
        Vb = self.black.V
        if self.flip is not None:
            Vk = Vk * self.flip
            Vb = Vb * self.flip
        Pk, ck = layer(Vk, self.F_keys, krgb, sx, sy, tw, bias=np.where(self.keys.top, 10.0, 0.0))
        Ph, ch = layer(Vh, Fh, rgb_h, sx, sy, tw)
        if len(self.F_black):
            Pb, cb = layer(Vb, self.F_black, self.black.rgb, sx, sy, tw, bias=np.where(self.black.top, 10.0, 0.0))
            return np.concatenate([Pk, Pb, Ph]), np.concatenate([ck, cb, ch]), depth
        return np.concatenate([Pk, Ph]), np.concatenate([ck, ch]), depth

    def limits(self, sx: np.ndarray, sy: np.ndarray, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
        pts = []
        for f in np.linspace(0, len(self.res.t) - 1, n).astype(int):
            Vh, _, _ = self._hands_mesh(f)
            pts.append(np.stack([Vh @ sx, Vh @ sy], axis=1))
        kv = self.keys.verts(np.zeros(len(self.keys.yc)))
        if self.flip is not None:
            kv = kv * self.flip
        pts.append(np.stack([kv @ sx, kv @ sy], axis=1))
        P = np.vstack(pts)
        lo, hi = P.min(0), P.max(0)
        margin = 0.04 * (hi - lo)
        return lo - margin, hi + margin


def build_figure(sc3: Scene3D, views: list[str], size: tuple[float, float], trace: bool = True):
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
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_facecolor("#dfe6ee")
        ax.set_xticks([])
        ax.set_yticks([])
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
        if "Fz" in ex:
            tF, F = align(res.t, ex["Fz"])
            ax.plot(tF, F, color="tab:red", lw=1.2, label="contact force")
            if "F_des" in ex:
                tD, Fd = align(res.t, ex["F_des"])
                ax.plot(tD, Fd, "k--", lw=0.8, label="desired force")
            ax.set_ylabel("force [N]")
            ax.legend(loc="upper left", fontsize=7)
            if "z" in ex:
                ax2 = ax.twinx()
                tz, z = align(res.t, ex["z"])
                ax2.plot(tz, 1e3 * (z - kb.z_surface), color="tab:blue", lw=0.9)
                ax2.axhline(-1e3 * kb.press_depth, color="gray", ls=":", lw=0.8)
                ax2.set_ylabel("tip height [mm]", color="tab:blue")
        else:
            if sc3.dual:
                ax.plot(res.t, 1e3 * (sc3.tips[:, :5, 2].min(axis=1) - kb.z_surface), lw=1.1, label="LH min z")
                ax.plot(res.t, 1e3 * (sc3.tips[:, 5:, 2].min(axis=1) - kb.z_surface), lw=1.1, label="RH min z")
                ax.legend(ncol=2, fontsize=7, loc="upper right")
            else:
                for j, n in enumerate(sc3.scene.robot.branches):
                    ax.plot(res.t, 1e3 * (sc3.tips[:, j, 2] - kb.z_surface), lw=1.0,
                            label=n.replace("finger_", "f"))
                ax.legend(ncol=5, fontsize=6, loc="upper right")
            ax.axhline(0, color="k", lw=0.8)
            ax.axhline(-1e3 * kb.press_depth, color="gray", ls=":", lw=0.8)
            ax.set_ylabel("tip height over the keys [mm]")
        ax.set_xlabel("t [s]")
        ax.set_xlim(res.t[0], res.t[-1])
        ax.grid(alpha=0.3)
        cursor = ax.axvline(res.t[0], color="k", lw=1.2)

    ttl = fig.suptitle("")
    fig.tight_layout()

    def draw(f: int):
        depth = np.zeros(1)
        for pc, sx, sy, tw in items:
            P, c, depth = sc3.layers(f, sx, sy, tw)
            pc.set_verts(P)
            pc.set_facecolor(c)
        if cursor is not None:
            cursor.set_xdata([res.t[f], res.t[f]])
        phase_lbl = res.phase[f] if f < len(res.phase) else ""
        ttl.set_text(f"{res.name}   t = {res.t[f]:.2f} s   [{phase_lbl}]   key depth {1e3 * depth.max():.1f} mm")

    return fig, draw


class BlackKeys:
    def __init__(self, kb, piano_cfg, y_lo, y_hi, z_bot=-0.03):
        from hand_robot.piano import layout as lay
        w, sgn, y_c4 = kb.width, float(getattr(kb, "pitch_sign", 1.0)), kb.key_y("C4")
        bw, bl, bh = (float(piano_cfg.get(k, d)) for k, d in (("black_key_width", 0.0137), ("black_key_length", 0.060), ("black_key_height", 0.010)))
        x1 = kb.front_x + kb.depth
        V, F = [], []
        for m in range(24, 109):
            if lay.is_black(m):
                y = y_c4 + sgn * lay.key_y(m, w)
                if y_lo <= y <= y_hi:
                    v, f = box_mesh(x1 - bl, x1, y - bw / 2, y + bw / 2, bh, z_bot)
                    F.append(f + 8 * len(V)); V.append(v)
        self.V = np.vstack(V) if V else np.zeros((0, 3))
        self.F = np.vstack(F) if F else np.zeros((0, 3), int)
        self.rgb = np.tile([0.07, 0.07, 0.08], (len(self.F), 1))
        self.top = np.zeros(len(self.F), bool)
        for i in range(len(V)):
            self.top[12 * i + 2:12 * i + 4] = True
