"""Render a recorded Saw or Cut run (scripted_strokes.py --record) as a video.

    MUJOCO_GL=egl python benchmarks/sharpa_tool_use/render_blade.py strokes_saw.npz saw.mp4 --title "saw, scripted strokes"

The video plays the run in real time. The tool is orange and the workpiece keeps its own colour; the current goal is a
translucent copy of the tool. The labels give the time, the goal and the stroke, and the workpiece's normal force on the
tool and its friction along the stroke. The scene shows collision geometry (render_strike.py).
"""

from __future__ import annotations

import argparse
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco
import numpy as np
from blade_tools import BLADE_TOOLS
from PIL import Image, ImageDraw, ImageFont
from render_strike import FONT, FPS, scene
from scipy.spatial.transform import Rotation

GHOST_RGBA = (0.2, 0.5, 0.95, 0.35)
ALONG_X = Rotation.from_euler("y", 90, degrees=True).as_matrix()  # a capsule's axis (z) turned onto x


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--title", default="")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--azimuth", type=float, default=150.0)
    p.add_argument("--stills", type=float, nargs="*", default=None, help="instead of a video: PNGs at these times (s)")
    a = p.parse_args()

    run = np.load(a.run, allow_pickle=False)
    qpos, dt, goals, task = run["qpos"], float(run["timestep"]), run["goals"], str(run["task"])
    tool = next(t for t in BLADE_TOOLS.values() if t.task == task)
    model = scene(str(run["scene"]), a.width, a.height)
    for w in tool.work:
        model.geom_rgba[model.geom(w.name).id] = w.rgba
    data = mujoco.MjData(model)
    contact = run["contact_goals"]
    per = (len(contact) - 1) // (2 * tool.strokes)  # goals per half stroke

    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera()
    cx, cy, ctop = tool.cut
    cam.lookat[:] = [cx + 0.08, cy + 0.02, ctop + 0.02]
    cam.distance, cam.azimuth, cam.elevation = 0.85, a.azimuth, -18.0
    font, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 24)
    ffmpeg = None if a.stills is not None else subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{a.width}x{a.height}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20",
         a.out],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    def ghost(g: np.ndarray) -> None:
        """The tool's parts at goal pose ``g`` (x, y, z, qx, qy, qz, qw), translucent."""
        R = Rotation.from_quat(g[3:]).as_matrix()
        for part in tool.parts:
            scn = renderer.scene
            if scn.ngeom >= scn.maxgeom:
                return
            if part.capsule:  # along the tool's x
                kind, size, Rp = mujoco.mjtGeom.mjGEOM_CAPSULE, np.array([part.half[1], part.half[0], 0.0]), R @ ALONG_X
            else:
                kind, size, Rp = mujoco.mjtGeom.mjGEOM_BOX, np.array(part.half), R
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], kind, size, g[:3] + R @ np.array(part.pos), Rp.flatten(),
                                np.array(GHOST_RGBA, dtype=np.float32))  # fmt: skip
            scn.ngeom += 1

    def frame(i: int) -> Image.Image:
        data.qpos[:] = qpos[i]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, cam)
        g = int(run["goal"][i])
        if g >= 0:
            ghost(goals[g])
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img, "RGBA")
        d.rectangle([0, 0, a.width, 104], fill=(255, 255, 255, 190))
        d.rectangle([0, a.height - 64, a.width, a.height], fill=(255, 255, 255, 190))
        d.text((30, 24), a.title, font=font, fill=(20, 20, 24))
        stroke = ""
        if g > contact[0]:
            stroke = f"   stroke {min(tool.strokes, (g - contact[0] - 1) // (2 * per) + 1)}/{tool.strokes}"
        goal = f"goal {g + 1}/{len(goals)}" if g >= 0 else "settling"
        d.text((30, 64), f"t = {i * dt:5.2f} s   {goal}{stroke}", font=small, fill=(60, 60, 70))
        press = f"pressing {float(run['press']):.0f} N" if bool(run["pressing"][i]) else "not pressing"
        d.text((30, a.height - 48), f"{press}   normal force {run['normal_N'][i]:6.2f} N   friction along the stroke "
               f"{run['friction_N'][i]:6.2f} N", font=small, fill=(150, 30, 30))  # fmt: skip
        if ffmpeg is not None:
            ffmpeg.stdin.write(img.tobytes())
        return img

    if a.stills is not None:
        for t in a.stills:
            path = a.out.replace(".mp4", f"_{t:.2f}s.png")
            frame(min(len(qpos) - 1, round(t / dt))).save(path)
            print(path)
        return
    every = max(1, round(1 / (FPS * dt)))
    for i in range(0, len(qpos), every):
        frame(i)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"{a.out}: {len(qpos)} control steps, {len(qpos) * dt:.1f} s, {len(goals)} goals")


if __name__ == "__main__":
    main()
