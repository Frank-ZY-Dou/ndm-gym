"""Render a recorded hammer run (held_strike.py, mujoco_policy_check.py or ndm_gym.evaluate_sharpa --record) as a video.

    MUJOCO_GL=egl python benchmarks/sharpa_tool_use/render_strike.py run.npz out.mp4 --title "claw hammer, arm 1.0"

The video plays the run in real time, then the strike in slow motion: every physics step around the moment the head
meets the nail (or, if it never does, comes closest to it), at 30 frames per second. The tool is orange and the nail
red. The labels give the time, the nail's contact force, and the strike's speed and impulse against the strike rule.
The scene shows collision geometry: the scene file keeps no visual meshes. A run recorded per control step (the
evaluator's) plays at that rate and labels the current goal; on a scene without the nail it plays in real time only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import _font, draw_mark  # tools/render.py: the NDM Gym mark

FPS = 30
SLOW_BEFORE, SLOW_AFTER = 0.3, 0.2  # s of the slow-motion window around the strike
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TOOL_RGBA, NAIL_RGBA, TABLE_RGBA, ROBOT_RGBA = (0.95, 0.55, 0.1, 1), (0.85, 0.15, 0.15, 1), (0.72, 0.56, 0.4, 1), (0.7, 0.72, 0.75, 1)


def scene(path: str, width: int, height: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(path)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.95, 0.98], rgb2=[0.62, 0.68, 0.76], width=512, height=512)  # fmt: skip
    spec.worldbody.add_light(pos=[0.6, -0.8, 1.8], dir=[-0.3, 0.45, -1], diffuse=[0.7] * 3, castshadow=True)
    spec.worldbody.add_light(pos=[-0.8, 0.6, 1.5], dir=[0.4, -0.3, -1], diffuse=[0.3] * 3, castshadow=False)
    model = spec.compile()
    tool = model.body("tool").id
    nail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "nail")  # -1 on the plain table
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if b == tool:
            model.geom_rgba[g] = TOOL_RGBA
        elif g == nail:
            model.geom_rgba[g] = NAIL_RGBA
        elif name == "table":
            model.geom_rgba[g] = TABLE_RGBA
        elif name != "floor":
            model.geom_rgba[g] = ROBOT_RGBA
    model.vis.headlight.ambient[:] = 0.35
    model.vis.headlight.diffuse[:] = 0.4
    model.vis.quality.shadowsize = 4096
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--title", default="")
    p.add_argument("--scene", default=None, help="the scene, if not the one the run recorded")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--stills", type=float, nargs="*", default=None, help="instead of a video: PNGs at these times (s)")
    p.add_argument("--preview", default=None, help="also an animated WebP preview, as tools/compare_videos.py makes for a page")
    p.add_argument("--preview_width", type=int, default=800)
    p.add_argument("--preview_seconds", type=float, default=None, help="the preview's length, from the start (default: all)")
    a = p.parse_args()

    run = np.load(a.run, allow_pickle=False)
    qpos, force, dt = run["qpos"], run["nail_force"], float(run["timestep"])
    model = scene(a.scene or str(run["scene"]), a.width, a.height)
    data = mujoco.MjData(model)
    nail = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "nail")  # -1 on the plain table
    tool_geoms = np.flatnonzero(model.geom_bodyid == model.body("tool").id)

    # the moment of the strike: the first physics step with force on the nail, or the tool's closest approach
    contact = np.flatnonzero(force > 0)
    if nail < 0:
        moment = None
    elif len(contact):
        moment = int(contact[0])
    else:
        gaps = []
        for i in range(0, len(qpos), 4):
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(model, data)
            gaps.append(min(mujoco.mj_geomDistance(model, data, int(g), nail, 0.5, None) for g in tool_geoms))
        moment = 4 * int(np.argmin(gaps))
    if "verdict" in run.files:
        verdict = str(run["verdict"])
    elif "strike_impulse" in run.files and float(run["strike_impulse"]) > 0:
        speed, impulse, jmin = float(run["strike_speed"]), float(run["strike_impulse"]), float(run["j_min"])
        counts = speed >= 1.0 and impulse >= jmin
        verdict = (f"strike: {speed:.2f} m/s, {impulse:.3f} N s = {impulse / jmin:.1f} x J_min "
                   f"-> {'counts' if counts else 'does not count (below 1 m/s)'}")  # fmt: skip
    elif len(contact):
        verdict = "touches the nail"
    else:
        verdict = "no contact with the nail"

    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera()
    # from the far side of the table from the robot, a little to the side, aimed above the nail to keep the swing in view
    if nail >= 0:
        cam.lookat[:] = model.geom_pos[nail] + model.body_pos[model.geom_bodyid[nail]] + [0.0, 0.05, 0.12]
    else:  # above the tool's start
        data.qpos[:] = qpos[0]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = data.xpos[model.body("tool").id] + [0.0, 0.0, 0.12]
    cam.distance, cam.azimuth, cam.elevation = 0.9 if nail >= 0 else 1.2, 55.0, -12.0
    font, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 24)
    bold = _font(0, round(20 * a.height / 432))
    # the verdict line, in the largest size up to 24 that leaves room for the mark at its right
    room = a.width - 30 - 2 * round(12 * a.height / 432) - ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength("NDM Gym", font=bold) - 10
    vsize = next((z for z in range(24, 11, -1) if ImageFont.truetype(FONT, z).getlength(verdict) <= room), 12)
    vfont = ImageFont.truetype(FONT, vsize)
    ffmpeg = None if a.stills is not None else subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{a.width}x{a.height}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20",
         a.out],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    def frame(i: int, mode: str) -> Image.Image:
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, a.width, 104], fill=(255, 255, 255, 190))
        d.rectangle([0, a.height - 64, a.width, a.height], fill=(255, 255, 255, 190))
        d.text((30, 24), a.title, font=font, fill=(20, 20, 24))
        goal = f"   goal {int(run['goal'][i])}/{int(run['goals'])}" if "goal" in run.files else ""
        nail_f = f"   nail force {force[i]:7.1f} N" if nail >= 0 else ""
        d.text((30, 64), f"{mode}   t = {i * dt:5.2f} s{goal}{nail_f}", font=small, fill=(60, 60, 70))
        d.text((30, a.height - 36 - vsize // 2), verdict, font=vfont, fill=(150, 30, 30))
        draw_mark(d, a.width, a.height, bold)
        if ffmpeg is not None:
            ffmpeg.stdin.write(img.tobytes())
        return img

    if a.stills is not None:
        for t in a.stills or [moment * dt]:
            path = a.out.replace(".mp4", f"_{t:.2f}s.png")
            frame(min(len(qpos) - 1, round(t / dt)), "still").save(path)
            print(path)
        return

    every = max(1, round(1 / (FPS * dt)))
    for i in range(0, len(qpos), every):
        frame(i, "real time")
    if moment is None:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        preview(a)
        print(f"{a.out}: {len(qpos)} steps; {verdict}")
        return
    slow = max(1, round(1 / FPS / dt / 8))  # 8x slower than real time where the physics step allows
    lo, hi = max(0, moment - round(SLOW_BEFORE / dt)), min(len(qpos), moment + round(SLOW_AFTER / dt))
    for i in range(lo, hi, slow):
        frame(i, f"{(1 / FPS) / (slow * dt):.0f}x slow motion")
    ffmpeg.stdin.close()
    ffmpeg.wait()
    preview(a)
    print(f"{a.out}: {len(qpos)} physics steps, strike moment at {moment * dt:.2f} s; {verdict}")


def preview(a: argparse.Namespace) -> None:
    """The WebP preview of the video, with tools/compare_videos.py's settings (12 fps, quality 60)."""
    if a.preview is None:
        return
    length = [] if a.preview_seconds is None else ["-t", f"{a.preview_seconds:.2f}"]
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", a.out, *length,
         "-vf", f"fps=12,scale={a.preview_width}:-1:flags=lanczos", "-c:v", "libwebp_anim", "-quality", "60", "-loop", "0",
         "-an", a.preview],
        check=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()
