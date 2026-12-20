"""Render PMM's Geno character (benchmarks/pmm_locomotion) in the studio look of tools/render.py, plain or with a HUD.

``plain``: a rollout of run.py; ``hud``: a recording of hud.py with the keys, the modules and the ground forces on screen. Both
draw the NDM Gym mark (``--no_mark``: none).

    python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz
    MUJOCO_GL=egl python -m benchmarks.pmm_locomotion.render plain --rollout pmm/tour.npz --out tour.webp --start 0 --seconds 12
    MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render plain --rollout pmm/tour.npz --out tour.png       # without a GPU

    python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --out pmm/route_hud.npz   # W; --mode physics
    MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out pmm/route_hud.mp4 --jobs 8
    MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --sheet pmm/route_hud_sheet.png \
        --at 3.9,6.0,...
    MUJOCO_GL=osmesa python -m benchmarks.pmm_locomotion.render hud --rollout pmm/route_hud.npz --out docs/media/pmm/teaser_start.webp \
        --size 1384 776 --overlay keys --corner tr --key_size 50 --no_mark --no_plan --window 0.2:6.2 --distance 2.9 \
        --look_height 0.66 --smooth 0.25 --quality 60 --jobs 8
        (the README teaser's three tiles, 692 x 388 px each at twice the size: teaser_start.webp, and with --window 6.2:12.2
        and 13.4:19.4 teaser_cuts.webp and teaser_stop.webp)

``plain`` renders a rollout of benchmarks/pmm_locomotion/run.py in the look of tools/render_quadruped.py's ``render_rollout``:
the character solid and a camera that follows the pelvis from the side; with ``--plan``, G's plan (the motion the tracking
policy follows) as render_rollout's blue ghost over the frame (``--plain_ghost``: a faint ghost in the scene). Without
``--plan`` the ghost render_rollout always adds is moved 50 m below the floor, out of view. An ``--out`` ending in ``.webp`` is
an animation in real time at ``--fps``; any other is a contact sheet of ``--frames`` frames. The scene is PMM's MJCF
(third_party/pmm/assets/geno_scene.xml), whose capsules are Geno's visual and collision geometry alike.
``--source reference_targets`` (render_rollout's option) has no meaning here and is refused.

``hud`` renders a recording of benchmarks/pmm_locomotion/hud.py as a video: Geno's skinned mesh (PMM's web-demo rig, skinned
by MuJoCo) on the left and the ragdoll on the right, 1.4 m apart along the camera's right, both the executed motion (with W,
the body states W predicted; in physics, MuJoCo's), in the studio look of tools/render.py (tools/render_hand.py's
``studio_scene``) with the NDM Gym mark; over it, the keys held (top left), the modules with their rates and measured ms per
call (top centre: G, pi and W or MuJoCo), a tag (top right) and the ground force panel (right): each foot's normal force in
body weights and its friction use, from inverse dynamics of the motion W predicts (hud.py's contact_fit) or from MuJoCo's
contact forces in a physics rollout, as the note under the panel says. G's 1.5 s plan of the root is drawn on the floor
ahead of the ragdoll (``--no_plan``: not).
``--size`` renders another frame size (the full HUD needs the default 1920 x 1080); ``--overlay keys`` draws only the held
keys (at ``--corner``, ``--key_size`` px a key), ``--overlay none`` nothing; ``--window`` renders the seconds T0:T1 of the
recording; ``--overlay keys,flow`` adds the compact module flow (each module's rate and median ms per call) along the top, on
the side away from the keys. An ``--out`` ending in ``.webp`` is a looping lossy WebP (``--quality``, a key frame at least
every 10 frames as tools/hoi_gallery.py's) at 30 fps.
The skin's bodies are a second, visual-only copy of Geno's bodies (no collisions, their capsules not drawn) posed with the
executed qpos moved along the camera's left; nothing is simulated here. Before rendering, MuJoCo's skinned vertices are
checked against the release's own skinning (benchmarks/pmm_locomotion/skin.py) on ``--check`` frames, and every frame is
checked for overlay pixels on a body (the bodies' mask from a segmentation pass) and for its closest pass (``body_check``);
both results are printed, with the closest a body comes to the frame's edge. The camera follows the midpoint of the two
bodies, smoothed (Gaussian, ``--smooth`` s), at a fixed azimuth. Text uses ``--font`` (an OTF/TTF; the HUD's design uses
Linux Biolinum) or DejaVu Sans. Writes H.264 (crf 18, yuv420p) at 30 fps through ffmpeg.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from multiprocessing import get_context

import numpy as np

from benchmarks.pmm_locomotion import pmm

sys.path.insert(0, os.path.join(pmm.REPO, "tools"))  # tools/render.py, render_hand.py, render_quadruped.py: the studio look
EPILOG = __doc__.split("\n", 2)[2]

# ------------------------------------------------------------------------------------------------------------ plain
NQ = 76  # Geno: a free root and 69 hinges
CLIP = "pmm"  # the one clip of the converted rollout
HIDDEN_DEPTH = 50.0  # m below the floor: the ghost without --plan


def convert(rollout: str, path: str, plan: bool):
    """run.py's rollout -> render_rollout's format at ``path``: the clip's qpos, G's plan as its reference (without ``plan``,
    the qpos 50 m below the floor), the first frame PMM's rule marks fallen (-1: none), the control step."""
    with np.load(rollout) as d:
        for key in ("qpos", "plan_qpos", "fell", "fps"):
            if key not in d.files:
                raise KeyError(f"{rollout} has no {key}: not a rollout of benchmarks/pmm_locomotion/run.py")
        qpos, ref, fell, fps = d["qpos"], d["plan_qpos"], d["fell"], float(d["fps"])
    if qpos.shape[1] != NQ:
        raise ValueError(f"{rollout}: qpos has {qpos.shape[1]} coordinates, Geno has {NQ}")
    if not plan:
        ref = qpos - np.eye(NQ, dtype=qpos.dtype)[2] * HIDDEN_DEPTH
    np.savez(path, **{f"{CLIP}/qpos": qpos, f"{CLIP}/reference_qpos": ref, f"{CLIP}/terminated_at": np.int64(pmm.first_fall_frame(fell)),
                      "control_dt": np.float64(1 / fps)})  # fmt: skip


def plain_arguments(parser: argparse.ArgumentParser, add_arguments):
    add_arguments(parser)
    parser.set_defaults(clip=CLIP)
    for action in parser._actions:
        if action.dest == "clip":
            action.required, action.help = False, argparse.SUPPRESS  # one clip per rollout
    parser.add_argument("--plan", action="store_true", help="G's plan as the ghost")
    parser.add_argument("--start", type=float, default=0.0, help="the window's start (s)")
    parser.add_argument("--seconds", type=float, default=None, help="the window's length (s; default: to the end)")


def render_plain(parser: argparse.ArgumentParser, args: argparse.Namespace):
    from render_quadruped import render_rollout

    if args.clip != CLIP:
        parser.error("a rollout of run.py has one clip: leave out --clip")
    if args.source != "qpos":
        parser.error("--source reference_targets: a PMM rollout has no reference-target run")
    if args.plain_ghost and not args.plan:
        parser.error("--plain_ghost draws the plan: add --plan")
    with tempfile.TemporaryDirectory() as tmp:
        converted = os.path.join(tmp, "rollout.npz")
        convert(args.rollout, converted, args.plan)
        args.rollout = converted
        render_rollout(args, pmm.SCENE, NQ, "Hips", distance=3.4, look_height=0.85, start=args.start, seconds=args.seconds,
                       light_follows=True)  # fmt: skip


# ------------------------------------------------------------------------------------------------------------ hud
W, H, FPS = 1920, 1080, 30  # the HUD's frame; --size sets W and H (_init)
KMAX = 10  # a WebP's frames between key frames at most (tools/hoi_gallery.py)
OFFSET = 1.4  # m between the skin (left) and the ragdoll (right), along the camera's right
SKIN_RGBA = (0.795, 0.417, 0.333, 1.0)  # PMM's web demo's physics colour #c2410c softened toward its clay by 0.38 (rig.mjs)
HIDDEN_GROUP = 4  # the skin's bodies' capsules: not drawn
SIGMA_FORCE = 0.025  # s, the force plots' smoothing
# the HUD's design (fonts by size in px, colours): vermilion = G, steel blue = pi, ink / grey = the L / R feet and the text
VERM, BLUE, GREY, INK, LGREY, RULE = "#d9622b", "#2c5d8f", "#8e8e8e", "#1f1f1f", "#b9b9b9", "#d6d6d6"
S_INK, S_GREY, S_LIGHT = "#222222", "#555555", "#8e8e8e"
LEFT, RIGHT, TOP, BASE = 96, 1824, 72, 104  # the text-safe box's left, right and top; the first line's baseline
PANEL = dict(right=1824, bottom=900, w=278)  # the ground force panel; its note below it
# the tag (top right) and the forces' source (under the ground force panel, a line per entry), by the recording's mode
TAG = {"physics": "Real-time control · MuJoCo physics", "wm": "Real-time control · no simulator"}
NOTE = {"physics": ("forces: MuJoCo contact forces",), "wm": ("forces: inverse dynamics", "of the motion W predicts")}
FLOW_SHIFT = {"physics": 0, "wm": -25}  # px: the module flow's centre from the frame's (W's longer name: clear of the tag)


# ------------------------------------------------------------------------------------------------------------ scene
def scene_model(width: int, height: int):
    """Geno (the ragdoll, PMM's MJCF) and a visual-only copy of its bodies (prefix skin_) carrying the skinned mesh, in the
    studio look"""
    import mujoco
    from render_hand import studio_scene

    from benchmarks.pmm_locomotion import skin

    spec = mujoco.MjSpec.from_file(pmm.SCENE)
    copy = mujoco.MjSpec.from_file(pmm.SCENE)
    for light in list(copy.lights):
        copy.delete(light)
    for g in list(copy.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            copy.delete(g)
        else:
            g.contype, g.conaffinity, g.group = 0, 0, HIDDEN_GROUP
    spec.attach(copy, prefix="skin_", frame=spec.worldbody.add_frame())
    mat = spec.add_material(name="geno_skin")
    mat.rgba, mat.specular, mat.shininess, mat.reflectance = SKIN_RGBA, 0.18, 0.35, 0.0
    skin.binding().add_to(spec, prefix="skin_", material="geno_skin", rgba=SKIN_RGBA)  # on the copy's bodies
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "geno_skin_scene.xml")
        with open(path, "w") as f:
            f.write(spec.to_xml())
        model = studio_scene(path, width, height, ghost=False)
    model.vis.map.shadowclip = 6.0  # as render_rollout: the character runs metres from the origin, the lights follow it
    return model


def camera_track(rec: dict, azimuth: float, smooth: float) -> np.ndarray:
    """the look-at point (frames, 2) at FPS: the midpoint of the ragdoll's and the skin's pelvis, smoothed (Gaussian, smooth s)"""
    q = rec["qpos"][::2, :2].astype(np.float64)
    mid = q - 0.5 * OFFSET * right_axis(azimuth)
    s = smooth * FPS
    r = int(3 * s)
    kern = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    kern /= kern.sum()
    pad = np.concatenate([np.repeat(mid[:1], r, 0), mid, np.repeat(mid[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, c], kern, mode="valid") for c in range(2)], -1)


def right_axis(azimuth: float) -> np.ndarray:
    a = math.radians(azimuth)
    return np.array([math.sin(a), -math.cos(a)])


def camera_frame(lookat, azimuth, elevation, distance):
    """MuJoCo's free camera: position, forward, right, up"""
    a, e = math.radians(azimuth), math.radians(elevation)
    fwd = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return np.asarray(lookat) - distance * fwd, fwd, right, np.cross(right, fwd)


def project(P, cam, fovy):
    """world points (N, 3) -> pixels (N, 2) and depth, for camera_frame's cam and the vertical field of view fovy (deg)"""
    pos, fwd, right, up = cam
    d = np.atleast_2d(P) - pos
    z = d @ fwd
    f = 0.5 * H / math.tan(math.radians(fovy) / 2)
    return np.stack([W / 2 + f * (d @ right) / z, H / 2 - f * (d @ up) / z], -1), z


# ------------------------------------------------------------------------------------------------------------ HUD data
def smooth(x: np.ndarray, sigma: float, hz: float = 60.0) -> np.ndarray:
    s = sigma * hz
    r = max(1, int(math.ceil(3 * s)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)])
    return np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(x.shape[1])], -1)


class Hud:
    """the recording's series the widgets read, at 60 Hz (step k = 2 x the video frame)"""

    def __init__(self, rec: dict, azimuth: float):
        self.r = rec
        self.n = len(rec["qpos"])
        self.bw = float(rec["weight"])
        self.keys = {name: rec["keys"][:, i] for i, name in enumerate(rec["key_names"])}
        fn = smooth(rec["fn"].astype(np.float64), SIGMA_FORCE)
        ft = smooth(np.linalg.norm(rec["ft"], axis=-1).astype(np.float64), SIGMA_FORCE)
        self.fn = fn / self.bw  # body weights per foot
        self.contact = fn > 0.03 * self.bw
        self.mu = float(np.max(rec["mu"]))  # the contacts' friction coefficient (Geno's feet and the floor: 1)
        if not np.all(rec["mu"][rec["fn"] > 0] == self.mu):
            raise ValueError("the feet's contacts have different friction coefficients")
        self.use = np.where(self.contact, ft / (self.mu * np.maximum(fn, 1e-9)), np.nan)
        q = rec["qpos"][:, :2].astype(np.float64)
        w = 8
        sp = np.zeros(self.n)
        sp[w:-w] = np.linalg.norm(q[2 * w :] - q[: -2 * w], axis=1) / (2 * w / 60)
        sp[:w], sp[-w:] = sp[w], sp[-w - 1]
        self.speed = sp
        self.cmd = np.concatenate([rec["setpoint"][1:], rec["setpoint"][-1:]])  # index k: step k's command (stored with its result)
        names = list(rec["body_names"])
        lh, rh = rec["body_pos"][:, names.index("LeftUpLeg")], rec["body_pos"][:, names.index("RightUpLeg")]
        fwd = np.cross(lh - rh, [0.0, 0.0, 1.0])[:, :2]
        self.face = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
        a = math.radians(azimuth)
        self.away, self.right = np.array([math.cos(a), math.sin(a)]), right_axis(azimuth)
        self.plan_step = rec["plan_step"]
        self.mode = str(rec["mode"]) if "mode" in rec else "physics"
        if self.mode not in TAG:
            raise ValueError(f"a HUD recording of physics or wm, not {self.mode!r}")
        self.g_ms, self.pi_ms = float(np.median(rec["g_ms"])), float(np.median(rec["pi_ms"]))
        self.sim_ms = float(np.median(rec["wm_ms" if self.mode == "wm" else "mj_ms"]))  # W's call, or one mj_step
        self.rtf = float(rec["seconds"] / rec["wall_s"])
        self.threads = int(rec["threads"]) if "threads" in rec else 0

    def k(self, i):
        return min(2 * i, self.n - 1)

    def state(self, k):
        """gait (or stand), commanded and actual speed (m/s), the turn in progress (deg, screen; None standing), from the keys
        held at step k as they drove it"""
        from benchmarks.pmm_locomotion.hud import keys_command

        (sx, sy), gait = keys_command([n for n, v in self.keys.items() if v[k]])
        moving = sx != 0 or sy != 0
        gait = gait if moving else "stand"
        turn = None
        if moving:
            f = self.face[k]
            d = math.degrees(math.atan2(sy, sx) - math.atan2(float(f @ self.away), float(f @ self.right)))
            turn = (d + 180) % 360 - 180
        return gait, float(self.cmd[k]), float(self.speed[k]), turn

    def g_on(self, k):
        """G sampled within the last 2 control steps"""
        j = np.searchsorted(self.plan_step, k, side="right") - 1
        return j >= 0 and k - self.plan_step[j] <= 2

    def plan_now(self, k):
        """G's latest plan of the root ahead of step k (M, 3) MuJoCo world, 30 fps"""
        j = max(int(np.searchsorted(self.plan_step, k, side="right")) - 1, 0)
        f0 = int(math.ceil((k - self.plan_step[j]) / 2))
        return self.r["plan_xyz"][j][f0:]


# ------------------------------------------------------------------------------------------------------------ drawing
class Fonts:
    def __init__(self, path: str):
        from matplotlib import font_manager

        self.path = path or font_manager.findfont("DejaVu Sans")
        self.prop = font_manager.FontProperties(fname=self.path)
        self._pil = {}

    def pil(self, size):
        from PIL import ImageFont

        if size not in self._pil:
            self._pil[size] = ImageFont.truetype(self.path, size)
        return self._pil[size]

    def width(self, s, size):
        return self.pil(size).getlength(s)


class Canvas:
    """a transparent full-frame matplotlib canvas in pixel coordinates (y down); text sizes in px"""

    def __init__(self, fonts: Fonts):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.fonts = fonts
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        self.fig.patch.set_alpha(0)
        self.ax = self.fig.add_axes([0, 0, 1, 1])

    def clear(self):
        ax = self.ax
        ax.cla()
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        ax.patch.set_alpha(0)
        return ax

    def text(self, x, y, s, size=22, color=S_INK, ha="left", va="baseline", **kw):
        return self.ax.text(x, y, s, fontsize=size * 72 / 100, color=color, ha=ha, va=va, fontproperties=self.fonts.prop, **kw)

    def rgba(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba()).copy()


def caps(cv, x, y, s, size=22, color=S_GREY, track=0.12):
    """letter-spaced capitals, glyph by glyph; returns the width"""
    s = s.upper()
    x0 = x
    for c in s:
        cv.text(x0, y, c, size=size, color=color)
        x0 += cv.fonts.width(c, size) + track * size
    return x0 - x - track * size


def keys_widget(cv, hud, k, x, y, u=46, gap=6, size=22):
    """W A S D, Shift (run), Space (sprint); a key is filled while held"""
    from matplotlib.patches import Rectangle

    held = {n: bool(v[k]) for n, v in hud.keys.items()}
    pos = dict(w=(x + u + gap, y, u), a=(x, y + u + gap, u), s=(x + u + gap, y + u + gap, u), d=(x + 2 * (u + gap), y + u + gap, u))
    wide = (3 * u + 2 * gap - gap) / 2
    pos.update(shift=(x, y + 2 * (u + gap), wide), space=(x + wide + gap, y + 2 * (u + gap), wide))
    label = dict(w="W", a="A", s="S", d="D", shift="Shift", space="Space")
    for name, (px_, py_, w) in pos.items():
        on = held[name]
        cv.ax.add_patch(Rectangle((px_, py_), w, u, facecolor=S_INK if on else "white", edgecolor=S_INK if on else LGREY, lw=1.6,
                                  alpha=1.0 if on else 0.9, zorder=3))  # fmt: skip
        cv.text(px_ + w / 2, py_ + u / 2 + 1, label[name], size=size, color="white" if on else S_LIGHT, ha="center", va="center", zorder=4)
    return 3 * u + 2 * gap


def turn_text(turn):
    if turn is None or abs(turn) < 12:
        return "straight"
    return f"turning {'left' if turn > 0 else 'right'} {abs(turn):.0f}°"


def controls(cv, hud, k):
    """keys at the text-safe box's corner; the gait, commanded -> actual speed and the turn to their right"""
    kw = keys_widget(cv, hud, k, LEFT + 1, TOP + 1)
    gait, cmd, act, turn = hud.state(k)
    x = LEFT + kw + 20
    cv.text(x, BASE, gait.upper(), size=28)
    cv.text(x, BASE + 38, f"{cmd:.1f} → {act:.1f} m/s", size=28)
    cv.text(x, BASE + 74, turn_text(turn), size=24, color=S_GREY)


def flow_items(hud):
    """the module flow, left to right: (text, colour, the line under it); no colour: the data passed on. The last module
    steps the body: MuJoCo (4 substeps per 60 Hz control step) or W (once per control step)"""
    body = ("W  learned world model", INK, f"60 Hz · {hud.sim_ms:.2f} ms") if hud.mode == "wm" else ("MuJoCo", INK, f"240 Hz · {hud.sim_ms:.2f} ms")
    return [("keys", None, None), ("G  motion generator", VERM, f"10 Hz · {hud.g_ms:.1f} ms"), ("plan", None, "1.5 s at 30 fps"),
            ("π  tracking policy", BLUE, f"60 Hz · {hud.pi_ms:.2f} ms"), ("actions", None, None), body]  # fmt: skip


def arrow_text(s, j, n):
    return (s + "  →") if j == 0 else ("→  " + s + "  →")


def flow_layout(fonts, hud, name=24, small=22, gap=8, dot=13):
    items = flow_items(hud)
    widths = []
    for j, (s, col, rate) in enumerate(items):
        if col:
            widths.append(dot + 14 + max(fonts.width(s, name), fonts.width(rate, small)))
        else:
            widths.append(fonts.width(arrow_text(s, j, len(items)), small))
    total = sum(widths) + gap * (len(items) - 1)
    return items, widths, W / 2 + FLOW_SHIFT[hud.mode] - total / 2, total


def flow(cv, hud, k, name=24, small=22, gap=8, dot=13):
    """keys -> G -> plan -> pi -> actions -> MuJoCo or W, centred on the first line, each module's rate and median ms per call under
    its name, the loop's return (the body state) under the line, the measurement's conditions below it"""
    from matplotlib.patches import FancyArrowPatch

    items, widths, x, total = flow_layout(cv.fonts, hud, name, small, gap, dot)
    y = BASE
    x0 = None
    for j, ((s, col, rate), wdt) in enumerate(zip(items, widths)):
        if col:
            on = col != VERM or hud.g_on(k)
            cv.ax.plot(x + dot / 2, y - 8, "o", ms=dot if on else dot - 2, color=col, alpha=1.0 if on else 0.3)
            cv.text(x + dot + 14, y, s, size=name, color=col)
            cv.text(x + dot + 14, y + 28, rate, size=small, color=S_LIGHT)
            if x0 is None:
                x0 = x + dot / 2
        else:
            cv.text(x, y, arrow_text(s, j, len(items)), size=small, color=S_LIGHT)
            if rate:  # centred under the data word
                cv.text(x + cv.fonts.width("→  ", small) + cv.fonts.width(s, small) / 2, y + 28, rate, size=small, color=S_LIGHT, ha="center")
        x += wdt + gap
    x1 = x - gap + 6  # the loop's return: from MuJoCo or W back to G (the body state it reads)
    yy = y + 44
    cv.ax.plot([x1, x1, x0, x0], [y - 2, yy, yy, y + 34], color=GREY, lw=1.6)
    cv.ax.add_patch(FancyArrowPatch((x0, y + 40), (x0, y + 32), arrowstyle="-|>", mutation_scale=11, color=GREY, lw=1.6))
    threads = f"{hud.threads} threads" if hud.threads else "onnxruntime's default threads"
    note = f"median time per call, CPU, {threads} · loop at {hud.rtf:.1f}× real time"
    cv.text(W / 2 + FLOW_SHIFT[hud.mode], yy + 32, note, size=small, color=S_LIGHT, ha="center")


def rolling(cv, hud, k, x, y, w, h, series, ylim, ref=None, window=3.0, xlabels=False, yticks=()):
    """a rolling time plot of the last window s (now at the right edge) in the box (x, y, w, h)"""
    ax = cv.ax
    n = int(window * 60)
    k0 = k - n
    ks = np.arange(max(k0, 0), k + 1)
    xs = x + w * (ks - k0) / n
    lo, hi = ylim

    def Y(v):
        return y + h - h * (np.clip(v, lo, hi) - lo) / (hi - lo)

    ax.plot([x, x], [y, y + h], color=RULE, lw=1.2)
    ax.plot([x, x + w], [y + h, y + h], color=RULE, lw=1.2)
    for tt in (1, 2):
        xx = x + w - w * tt / window
        ax.plot([xx, xx], [y, y + h], color="#ececec", lw=1.0, zorder=1)
    if ref is not None:
        ax.plot([x, x + w], [Y(ref), Y(ref)], color=LGREY, lw=1.3, ls=(0, (4, 3)), zorder=2)
    for v, col in series:
        ax.plot(xs, Y(v[ks]), color=col, lw=2.2, zorder=4, solid_joinstyle="round")
        if np.isfinite(v[k]):
            ax.plot([xs[-1]], [Y(v[k])], "o", color=col, ms=5, zorder=5)
    for v in yticks:
        ax.plot([x - 5, x], [Y(v), Y(v)], color=LGREY, lw=1.2)
        cv.text(x - 9, Y(v) + 7, f"{v:g}", size=22, color=S_LIGHT, ha="right")
    if xlabels:
        for tt, s in ((3, "−3 s"), (2, "−2"), (1, "−1"), (0, "now")):
            cv.text(x + w - w * tt / window, y + h + 27, s, size=22, color=S_LIGHT, ha="center")


def forces_panel(cv, hud, k, ylim=4.0):
    """GROUND FORCE: each foot's normal force (body weights) and friction use (|tangential| / (mu normal)) over the last
    3 s, on a white veil with a rule on top; the note on the forces' source under the panel; returns the panel's box"""
    from matplotlib.patches import Rectangle

    right, bottom, w = PANEL["right"], PANEL["bottom"], PANEL["w"]
    pad, h = 14, 395
    x, y = right - w, bottom - h
    cv.ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor="none", alpha=0.85))
    cv.ax.plot([x, x + w], [y, y], color=INK, lw=1.4, solid_capstyle="butt")
    caps(cv, x + pad, y + 36, "Ground force")
    cv.text(x + w - pad, y + 36, "R", size=22, color=GREY, ha="right")
    cv.text(x + w - pad - 22, y + 36, "L", size=22, color=INK, ha="right")
    px0, px1 = x + 48, x + w - pad - 22
    cv.text(x + pad, y + 74, "normal force, body weights", size=22, color=S_GREY)
    rolling(cv, hud, k, px0, y + 94, px1 - px0, 104, [(hud.fn[:, 0], INK), (hud.fn[:, 1], GREY)], (0, ylim), ref=1.0,
            yticks=[0, ylim / 2, ylim])  # fmt: skip
    cv.text(x + pad, y + 240, f"friction use, μ = {hud.mu:g}", size=22, color=S_GREY)
    rolling(cv, hud, k, px0, y + 260, px1 - px0, 84, [(hud.use[:, 0], INK), (hud.use[:, 1], GREY)], (0, 1.05), ref=1.0, yticks=[0, 1],
            xlabels=True)  # fmt: skip
    for j, line in enumerate(NOTE[hud.mode]):
        cv.text(x + pad, bottom + 36 + 28 * j, line, size=22, color=S_LIGHT)
    return x, y, w, h


def overlay(cv, hud, k, ylim):
    """the screen-space HUD (keys, flow, tag, ground force) as RGBA"""
    cv.clear()
    controls(cv, hud, k)
    flow(cv, hud, k)
    cv.text(RIGHT, BASE, TAG[hud.mode], size=24, color=S_LIGHT, ha="right")
    forces_panel(cv, hud, k, ylim)
    return cv.rgba()


def keys_box(corner, u, gap=6):
    """the keys widget's box (x0, y0, x1, y1) at the frame's corner (tl, tr, bl or br), u px a key, 0.6 u from the edges"""
    side, m = 3 * u + 2 * gap, round(0.6 * u)
    x0 = m if corner[1] == "l" else W - m - side
    y0 = m if corner[0] == "t" else H - m - side
    return x0, y0, x0 + side, y0 + side


TILE_TEXT = 28  # px: the tile overlays' text (14 px at the teaser's half scale)


def tile_flow_items(hud):
    """the compact module flow: (name, colour, rate, median ms per call); no colour: the input"""
    body = ("W", INK, "60 Hz", f"{hud.sim_ms:.2f} ms") if hud.mode == "wm" else ("MuJoCo", INK, "240 Hz", f"{hud.sim_ms:.2f} ms")
    return [("keys", None, "", ""), ("G", VERM, "10 Hz", f"{hud.g_ms:.1f} ms"), ("π", BLUE, "60 Hz", f"{hud.pi_ms:.2f} ms"), body]


TILE_WM = "learned world model"  # with W: a third line under W's ms


def tile_flow_width(fonts, hud, size=TILE_TEXT, dot=13):
    arrow = fonts.width("  →  ", size)
    w = 0.0
    for j, (s, col, rate, ms) in enumerate(tile_flow_items(hud)):
        w += (arrow if j else 0) + fonts.width(s, size)
        if col:
            under = max(fonts.width(ms, size), fonts.width(TILE_WM, size) if s == "W" else 0.0)
            w += dot + 8 + max(fonts.width(" " + rate, size), under - fonts.width(s, size))
    return w


def tile_flow(cv, hud, k, x, y, size=TILE_TEXT, dot=13):
    """keys -> G -> pi -> MuJoCo or W on one line (baseline y), each module's rate after its name and its median ms per call
    under it (with W, TILE_WM under W's ms); G's dot full while G samples"""
    for j, (s, col, rate, ms) in enumerate(tile_flow_items(hud)):
        if j:
            cv.text(x, y, "  →  ", size=size, color=S_LIGHT)
            x += cv.fonts.width("  →  ", size)
        if col is None:
            cv.text(x, y, s, size=size, color=S_GREY)
            x += cv.fonts.width(s, size)
            continue
        on = col != VERM or hud.g_on(k)
        cv.ax.plot(x + dot / 2, y - 9, "o", ms=dot if on else dot - 2, color=col, alpha=1.0 if on else 0.3)
        x += dot + 8
        cv.text(x, y, s, size=size, color=col)
        cv.text(x + cv.fonts.width(s, size), y, " " + rate, size=size, color=S_GREY)
        cv.text(x, y + 34, ms, size=size, color=S_GREY)
        if s == "W":
            cv.text(x, y + 68, TILE_WM, size=size, color=S_GREY)
        x += max(cv.fonts.width(s, size) + cv.fonts.width(" " + rate, size), cv.fonts.width(ms, size),
                 cv.fonts.width(TILE_WM, size) if s == "W" else 0.0)  # fmt: skip


def tile_layout(fonts, hud, cfg):
    """the tile overlays' boxes (x0, y0, x1, y1): the keys at --corner, the flow along the top on the other side (its
    first baseline 0.6 u + 30 px down)"""
    parts, u = cfg["overlay"], cfg["key_size"]
    m = round(0.6 * u)
    out = {}
    if "keys" in parts:
        out["keys"] = keys_box(cfg["corner"], u)
    if "flow" in parts:
        w = tile_flow_width(fonts, hud)
        left = "keys" not in parts or cfg["corner"][1] == "r"
        x = m if left else out["keys"][2] + m
        out["flow"] = (x, m, x + math.ceil(w), m + 30 + 34 * (2 if hud.mode == "wm" else 1) + 8)
        if "keys" in parts and cfg["corner"][0] == "t" and (out["flow"][2] > out["keys"][0] - 16 if left else out["flow"][2] > W - m):
            raise ValueError(f"the flow ({w:.0f} px) runs into the keys or the frame's edge")
    return out


def tile_overlay(cv, hud, k, cfg, boxes):
    """the tile overlays in their boxes: the keys (labels in proportion to the HUD's, 22 px on 46 px keys) and the flow"""
    cv.clear()
    if "keys" in boxes:
        keys_widget(cv, hud, k, boxes["keys"][0] + 1, boxes["keys"][1] + 1, u=cfg["key_size"], size=round(22 * cfg["key_size"] / 46))
    if "flow" in boxes:
        tile_flow(cv, hud, k, boxes["flow"][0], boxes["flow"][1] + 30)
    return cv.rgba()


def zones(cfg):
    """the overlay zones the body check accepts: the HUD's (ZONES) or the tile overlays' boxes, and the mark's"""
    if cfg["overlay"] == "all":
        z = {n: b for n, b in ZONES.items() if n != "mark"}
    else:
        z = {n: (max(x0 - 4, 0), max(y0 - 4, 0), min(x1 + 4, W), min(y1 + 4, H)) for n, (x0, y0, x1, y1) in _W["tile"].items()}
    if cfg["mark"]:
        z["mark"] = (round(ZONES["mark"][0] * W / 1920), round(ZONES["mark"][1] * H / 1080), W, H)
    return z


def floor_plan(cv, hud, k, cam, fovy):
    """G's plan of the root ahead of the ragdoll, as small dots on the floor (every 2nd frame of the 30 fps plan)"""
    cv.clear()
    P = hud.plan_now(k)[1::2].astype(np.float64)
    if len(P):
        P = np.concatenate([P[:, :2], np.zeros((len(P), 1))], 1)
        uv, z = project(P, cam, fovy)
        ok = z > 0.3
        cv.ax.scatter(uv[ok, 0], uv[ok, 1], s=30, color=VERM, edgecolors="none", zorder=3)
    return cv.rgba()


# ------------------------------------------------------------------------------------------------------------ frames
_W = {}


def _init(cfg):
    import mujoco

    from render import _font

    global W, H
    W, H = cfg["size"]
    model = scene_model(W, H)
    rec = dict(np.load(cfg["rollout"], allow_pickle=False))
    _W.update(model=model, data=mujoco.MjData(model), rec=rec, cfg=cfg, hud=Hud(rec, cfg["azimuth"]), fonts=Fonts(cfg["font"]),
              renderer=mujoco.Renderer(model, H, W), mark=_font(0, round(20 * H / 432)), light_pos=model.light_pos.copy())  # fmt: skip
    _W["canvas"] = Canvas(_W["fonts"])
    _W["tile"] = {} if cfg["overlay"] == "all" else tile_layout(_W["fonts"], _W["hud"], cfg)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    _W["opt"] = opt
    _W["floor"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    _W["look"] = camera_track(rec, cfg["azimuth"], cfg["smooth"])


def pose(i):
    """set the ragdoll (executed qpos) and the skin's bodies (moved OFFSET m to the camera's left) for frame i; returns the camera"""
    import mujoco

    m, d, rec, cfg = _W["model"], _W["data"], _W["rec"], _W["cfg"]
    k = min(2 * i, len(rec["qpos"]) - 1)
    q = rec["qpos"][k].astype(np.float64)
    d.qpos[:76], d.qpos[76:] = q, q
    d.qpos[76:78] -= OFFSET * right_axis(cfg["azimuth"])
    look = np.array([*_W["look"][min(i, len(_W["look"]) - 1)], cfg["look_height"]])
    m.light_pos[:] = _W["light_pos"] + look * (1, 1, 0)
    mujoco.mj_forward(m, d)
    return look


def body_mask(look):
    """the bodies' pixels (the skin and the ragdoll; not the floor, its reflection or the shadows)"""
    import mujoco

    r, cam = _W["renderer"], mjcam(look)
    r.update_scene(_W["data"], cam, scene_option=_W["opt"])
    flags = [mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SHADOW]
    kept = [r.scene.flags[f] for f in flags]
    for f in flags:
        r.scene.flags[f] = 0
    r.enable_segmentation_rendering()
    seg = r.render()
    r.disable_segmentation_rendering()
    for f, v in zip(flags, kept):
        r.scene.flags[f] = v
    floor = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] == _W["floor"])
    return (seg[..., 0] >= 0) & ~floor


def mjcam(look):
    import mujoco

    cfg = _W["cfg"]
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, cfg["distance"], cfg["azimuth"], cfg["elevation"]
    return cam


def blend(base, layer):
    a = layer[..., 3:4].astype(np.float32) / 255
    return (base.astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32) * a).round().astype(np.uint8)


# the screen's overlay zones (x0, y0, x1, y1): the keys, the module flow, the tag, the ground force panel with its note, the mark
ZONES = {"keys": (0, 0, 470, 260), "flow": (470, 0, 1460, 260), "tag": (1460, 0, W, 260), "ground force": (1460, 440, W, 990),
         "mark": (1560, 990, W, H)}  # fmt: skip


def body_check(over_px, mask, zones=ZONES):
    """overlay pixels on a body (count), and the closest body pixel to the bounding box of each zone's overlay pixels (px;
    a box holds its pixels, so the distance to the pixels is at least this) with that zone"""
    inside = np.zeros_like(over_px)
    ys, xs = np.nonzero(mask)
    best = (float("inf"), "")
    for name, (x0, y0, x1, y1) in zones.items():
        z = np.zeros_like(over_px)
        z[y0:y1, x0:x1] = over_px[y0:y1, x0:x1]
        inside |= z
        if not z.any() or not len(ys):
            continue
        zy, zx = np.nonzero(z)
        bx0, bx1, by0, by1 = zx.min(), zx.max(), zy.min(), zy.max()
        dx = np.maximum(np.maximum(bx0 - xs, xs - bx1), 0)
        dy = np.maximum(np.maximum(by0 - ys, ys - by1), 0)
        best = min(best, (float(np.sqrt(dx * dx + dy * dy).min()), name))
    if (over_px & ~inside).any():
        raise RuntimeError("an overlay pixel outside the checked zones")
    return int((over_px & mask).sum()), best


def edge_gap(mask):
    """the closest a body pixel comes to the frame's edge (px; 0: a body touches or leaves the frame)"""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0
    return int(min(xs.min(), ys.min(), mask.shape[1] - 1 - xs.max(), mask.shape[0] - 1 - ys.max()))


def render_frame(i):
    """frame i: the picture (H, W, 3) uint8, the body check (body_check's overlap count and closest pass) and edge_gap"""
    from PIL import Image, ImageDraw
    from render import draw_mark

    look = pose(i)
    r = _W["renderer"]
    r.update_scene(_W["data"], mjcam(look), scene_option=_W["opt"])
    img = r.render().copy()
    mask = body_mask(look)
    hud, cv, cfg = _W["hud"], _W["canvas"], _W["cfg"]
    k = hud.k(i)
    if cfg["plan"]:
        cam = camera_frame(look, cfg["azimuth"], cfg["elevation"], cfg["distance"])
        dots = floor_plan(cv, hud, k, cam, _W["model"].vis.global_.fovy)
        dots[..., 3] = (dots[..., 3] * ~mask).astype(np.uint8)  # on the floor: behind the bodies
        img = blend(img, dots)
    layers = []
    if cfg["overlay"] == "all":
        layers.append(overlay(cv, hud, k, cfg["ylim"]))
    elif _W["tile"]:
        layers.append(tile_overlay(cv, hud, k, cfg, _W["tile"]))
    if cfg["mark"]:
        mark = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_mark(ImageDraw.Draw(mark), W, H, _W["mark"])
        layers.append(np.asarray(mark))
    over_px = np.zeros((H, W), bool)
    for layer in layers:
        over_px |= layer[..., 3] > 0
        img = blend(img, layer)
    on_body, closest = body_check(over_px, mask, zones(cfg))
    return img, on_body, closest, edge_gap(mask)


def _chunk(frames):
    return [(i, *render_frame(i)) for i in frames]


def skin_check(cfg, frames):
    """MuJoCo's skinned vertices against the release's skinning (skin.release_vertices) on frames: the max error per frame (m)"""
    from benchmarks.pmm_locomotion import skin

    m, d = _W["model"], _W["data"]
    names = skin.binding().bodies
    ids = [m.body("skin_" + n).id for n in names]
    rig = skin.binding().rig
    out = []
    for i in frames:
        pose(i)
        mine = skin.skin_vertices(m, d, 0)
        ref = skin.release_vertices(rig, d.xpos[None, ids], d.xquat[None, ids])[0]
        out.append(float(np.linalg.norm(mine - ref, axis=1).max()))
    return out


def ffmpeg_writer(out):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             out], stdin=subprocess.PIPE)  # fmt: skip


class WebpWriter:
    """ffmpeg_writer's interface for a looping lossy WebP at FPS: the frames kept, saved on close (Pillow)"""

    def __init__(self, out, quality):
        self.out, self.quality, self.frames = out, quality, []
        self.stdin = self

    def write(self, raw):
        self.frames.append(np.frombuffer(raw, np.uint8).reshape(H, W, 3))

    def close(self):
        from PIL import Image

        ims = [Image.fromarray(f) for f in self.frames]
        ms = np.round(np.arange(len(ims) + 1) * 1000.0 / FPS)  # whole ms that add up to the frames' times
        ims[0].save(self.out, save_all=True, append_images=ims[1:], duration=np.diff(ms).astype(int).tolist(), loop=0, lossless=False,
                    quality=self.quality, method=6, kmin=KMAX - 1, kmax=KMAX)  # fmt: skip

    def wait(self):
        return 0


def sheet(cfg, times, notes, out, cols=4):
    """stills at times (s) on a grid, each captioned with its time and the timeline's note"""
    from PIL import Image, ImageDraw

    fonts = _W["fonts"]
    tiles = []
    for t in times:
        img = render_frame(int(round(t * FPS)))[0]
        tile = Image.fromarray(img).resize((960, 540), Image.LANCZOS)
        cell = Image.new("RGB", (960, 540 + 44), "white")
        cell.paste(tile, (0, 44))
        dr = ImageDraw.Draw(cell)
        dr.text((12, 8), f"{t:.1f} s", fill=(31, 31, 31), font=fonts.pil(28))
        dr.text((12 + fonts.width(f"{t:.1f} s", 28) + 18, 10), notes(t), fill=(142, 142, 142), font=fonts.pil(26))
        tiles.append(cell)
    rows = (len(tiles) + cols - 1) // cols
    w, h = tiles[0].size
    g = 8
    img = Image.new("RGB", (cols * w + (cols + 1) * g, rows * h + (rows + 1) * g), (225, 225, 225))
    for j, c in enumerate(tiles):
        img.paste(c, (g + (j % cols) * (w + g), g + (j // cols) * (h + g)))
    img.save(out)
    print(out, img.size)


def overlay_parts(s):
    """--overlay: "all", or the tile overlays as a tuple (none: empty)"""
    if s in ("all", "none"):
        return "all" if s == "all" else ()
    parts = tuple(s.split(","))
    if not parts or any(p not in ("keys", "flow") for p in parts):
        raise argparse.ArgumentTypeError(f"{s!r}: give all, none or a comma list of keys and flow")
    return parts


def hud_arguments(ap: argparse.ArgumentParser):
    ap.add_argument("--rollout", required=True, help="benchmarks/pmm_locomotion/hud.py's npz")
    ap.add_argument("--out", default="", help="the video (.mp4)")
    ap.add_argument("--sheet", default="", help="a contact sheet of --at's stills (.png)")
    ap.add_argument("--at", default="", help="the sheet's times (s), comma-separated")
    ap.add_argument("--frames", default="", help="first:last video frames (default: all)")
    ap.add_argument("--window", default="", help="T0:T1, the seconds of the recording to render (instead of --frames)")
    ap.add_argument("--size", type=int, nargs=2, default=(W, H), metavar=("W", "H"), help="the frame in px (default 1920 1080)")
    ap.add_argument("--overlay", default="all", type=overlay_parts,
                    help="all (the HUD), none, or a comma list of keys and flow (the compact module flow)")  # fmt: skip
    ap.add_argument("--corner", choices=("tl", "tr", "bl", "br"), default="tl", help="the keys' corner (not with --overlay all)")
    ap.add_argument("--key_size", type=int, default=46, help="a key's side in px (not with --overlay all)")
    ap.add_argument("--no_mark", action="store_true", help="no NDM Gym mark")
    ap.add_argument("--quality", type=int, default=80, help="a .webp --out's quality (lossy), 0-100")
    ap.add_argument("--distance", type=float, default=4.1, help="m from the look-at point")
    ap.add_argument("--elevation", type=float, default=-12.0, help="deg")
    ap.add_argument("--look_height", type=float, default=0.8, help="m above the floor")
    ap.add_argument("--smooth", type=float, default=0.5, help="the camera's smoothing (s)")
    ap.add_argument("--ylim", type=float, default=4.0, help="the normal force plot's top (body weights)")
    ap.add_argument("--no_plan", action="store_true", help="no plan dots on the floor")
    ap.add_argument("--font", default="", help="the HUD's font file (default: DejaVu Sans)")
    ap.add_argument("--check", type=int, default=8, help="frames of the skin check (0: none)")
    ap.add_argument("--jobs", type=int, default=1, help="rendering processes")


def render_hud(ap: argparse.ArgumentParser, a: argparse.Namespace):
    if not a.out and not a.sheet:
        ap.error("give --out or --sheet")
    if a.overlay == "all" and tuple(a.size) != (W, H):
        ap.error(f"--overlay all: the HUD is laid out for {W} x {H}; give --overlay keys or none with --size")
    if a.frames and a.window:
        ap.error("give --frames or --window, not both")
    with np.load(a.rollout, allow_pickle=False) as z:
        if "fn" not in z.files:
            raise KeyError(f"{a.rollout}: not a recording of benchmarks/pmm_locomotion/hud.py")
        cam_yaw, n, timeline = float(z["cam_yaw"]), len(z["qpos"]), json.loads(str(z["timeline"]))
    cfg = dict(rollout=a.rollout, azimuth=math.degrees(cam_yaw) + 180.0, distance=a.distance, elevation=a.elevation,
               look_height=a.look_height, smooth=a.smooth, ylim=a.ylim, plan=not a.no_plan, font=a.font, size=tuple(a.size),
               overlay=a.overlay, corner=a.corner, key_size=a.key_size, mark=not a.no_mark)  # fmt: skip
    _init(cfg)
    if a.overlay == "all":
        _, _, x0, total = flow_layout(_W["fonts"], _W["hud"])
        tag0 = RIGHT - _W["fonts"].width(TAG[_W["hud"].mode], 24)
        print(f"layout: flow x {x0:.0f} .. {x0 + total:.0f}, tag from x {tag0:.0f}")
        if x0 + total + 6 > tag0 - 8:  # the loop's return line 6 px right of the flow
            raise ValueError("the module flow runs into the tag")
    frames = list(range((n - 1) // 2 + 1))
    if a.frames:
        f0, f1 = (int(x) for x in a.frames.split(":"))
        frames = frames[f0:f1]
    if a.window:
        t0, t1 = (float(x) for x in a.window.split(":"))
        frames = frames[round(t0 * FPS) : round(t1 * FPS)]
    if not frames:
        ap.error("no frames in --frames / --window")
    if a.check:
        err = skin_check(cfg, np.linspace(frames[0], frames[-1], a.check).round().astype(int))
        print(f"skin: MuJoCo vs the release's skinning on {a.check} frames, max vertex error {1000 * max(err):.3f} mm "
              f"(per frame {', '.join(f'{1000 * e:.3f}' for e in err)})")  # fmt: skip
    if a.sheet:
        ts = [float(x) for x in a.at.split(",")]

        def note(t):
            past = [e for e in timeline if e["t"] <= t + 1e-9]
            return past[-1].get("note", "") if past else ""

        sheet(cfg, ts, note, a.sheet)
    if not a.out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ff = WebpWriter(a.out, a.quality) if a.out.lower().endswith(".webp") else ffmpeg_writer(a.out)
    on_body, closest, edges = [], [], []
    chunks = [frames[j : j + 10] for j in range(0, len(frames), 10)]
    if a.jobs > 1:
        with get_context("spawn").Pool(a.jobs, initializer=_init, initargs=(cfg,)) as pool:
            results = (r for res in pool.imap(_chunk, chunks) for r in res)
            for i, img, ob, cl, eg in results:
                ff.stdin.write(img.tobytes())
                on_body.append((ob, i))
                closest.append((cl, i))
                edges.append((eg, i))
    else:
        for c in chunks:
            for i, img, ob, cl, eg in _chunk(c):
                ff.stdin.write(img.tobytes())
                on_body.append((ob, i))
                closest.append((cl, i))
                edges.append((eg, i))
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")
    bad = [i for ob, i in on_body if ob]
    (cl, zone), ci = min(closest)
    pas = f"closest pass: a body {cl:.0f} px from the {zone} overlay's box at {ci / FPS:.2f} s" if zone else "no overlay"
    eg, ei = min(edges)
    print(f"{a.out}: {len(frames)} frames; overlay pixels on a body in {len(bad)} frames{(' (first ' + str(bad[:5]) + ')') if bad else ''}; "
          f"{pas}; a body {eg} px from the frame's edge at the closest, at {ei / FPS:.2f} s")  # fmt: skip


def main(argv=None):
    from render_quadruped import add_arguments  # importing it sets up EGL as tools/render.py does (MUJOCO_GL to override)

    kw = dict(formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], **kw)
    looks = ap.add_subparsers(dest="look", required=True)
    plain = looks.add_parser("plain", help="a rollout of run.py", description="a rollout of benchmarks/pmm_locomotion/run.py", **kw)
    plain_arguments(plain, add_arguments)
    hud = looks.add_parser("hud", help="a HUD recording of hud.py", description="a recording of benchmarks/pmm_locomotion/hud.py", **kw)
    hud_arguments(hud)
    a = ap.parse_args(argv)
    if a.look == "plain":
        render_plain(plain, a)
    else:
        render_hud(hud, a)


if __name__ == "__main__":
    main()
