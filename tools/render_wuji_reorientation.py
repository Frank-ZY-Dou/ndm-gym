"""Render synchronized side and overhead views of a recorded 50 Hz Wuji evaluation.

Run from the repository root with the hand and render extras. Use MUJOCO_GL=osmesa on CPU.
"""

import argparse
from pathlib import Path
import sys

import numpy as np


def preview_steps(qpos, goal_wxyz, event, error_deg):
    """Yield pose index, duration in ms and completed goals. Keep every goal's final sample."""
    n = len(event)
    if not n or event.shape != (n,) or qpos.shape != (n, 27) or goal_wxyz.shape != (n, 4) or error_deg.shape != (n,):
        raise ValueError("Expected matching Wuji pose, goal, event and angle arrays")
    if event[-1] != 1 or not np.isin(event, [0, 1]).all():
        raise ValueError("The preview requires a complete sequence without a drop or timeout")
    q, goal = qpos[:, 23:].astype(float), goal_wxyz.astype(float)
    if not np.isfinite(qpos).all() or not all(np.allclose(np.linalg.norm(x, axis=1), 1) for x in (q, goal)):
        raise ValueError("Invalid joint positions or quaternions")
    dot = np.abs((q * goal).sum(axis=1)).clip(0, 1)
    if not np.allclose(2 * np.degrees(np.arccos(dot)), error_deg, atol=.1):
        raise ValueError("Recorded angle error disagrees with cube and goal poses")
    start = 0
    for done, end in enumerate(np.flatnonzero(event)):
        if end - start < 4 or not np.all(error_deg[end - 4:end + 1] < np.degrees(.2)):
            raise ValueError("Success requires five control steps in tolerance")
        if not np.allclose(np.abs(goal[start:end + 1] @ goal[start]), 1):
            raise ValueError("Goal switched before success")
        # Subsample each segment separately so the goal change and total time remain exact.
        for i in range(start, end + 1, 2):
            last = min(i + 1, end)
            yield last, (last - i + 1) * 20, done + int(last == end)
        start = end + 1


def side_view(xml, width, height):
    """The hand tracking renderer's dark stage, with the full fixture in frame."""
    from render_hand import studio_scene
    import mujoco as mj

    model = studio_scene(xml, width, height, ghost=False, look="noir", brightness=1.48)
    model.vis.quality.shadowsize, model.vis.quality.offsamples = 3072, 4
    model.vis.map.shadowclip = 1.7
    # Put the display floor just under the pinned jig's foot. MuJoCo compiled
    # the original plane at the world origin, so clear its same-frame shortcut.
    floor = model.geom("floor")
    model.geom_sameframe[floor.id] = mj.mjtSameFrame.mjSAMEFRAME_NONE
    floor.pos[2] = .3874
    model.geom("robot/jig_table_visual").rgba[:] = (.28, .37, .51, 1)
    model.geom_group[model.geom_bodyid == model.body("robot/right_wrist_tag_frame").id] = 5
    model.geom("object/cube_visual").group[0] = 4
    camera = mj.MjvCamera()
    camera.lookat[:] = (-.059, .003, .49)
    camera.azimuth, camera.elevation, camera.distance = 61, -14, .397
    angle = np.radians(camera.azimuth)
    model.light("rim").dir[:] = (-np.cos(angle), -np.sin(angle), -.35)
    key = model.light("key")
    key.pos[:], key.dir[:] = (-.6, -.5, 2), (.35, .26, -1)
    key.diffuse[:] *= .66
    return model, camera


def render(scene, rollout, out):
    from render import _font, check_egl_device, draw_mark
    from render_hand import studio_scene
    import mujoco as mj
    from PIL import Image, ImageDraw
    from ndm_gym.sim.wuji_reorientation import verify_scene

    if out.suffix.lower() != ".webp":
        raise ValueError("Use a .webp preview path")
    if out.exists():
        raise FileExistsError(out)
    verify_scene(scene)
    with np.load(rollout, allow_pickle=False) as trace:
        poses, goals, events, errors = (trace[k] for k in ("qpos", "goal_wxyz", "event", "error_deg"))
    steps = list(preview_steps(poses, goals, events, errors))
    total = steps[-1][2]
    check_egl_device()
    width, height, tile = 560, 480, 144
    xml = str(scene / "scene.xml")
    wide_model, side = side_view(xml, width, height)
    wide_data = mj.MjData(wide_model)
    model = studio_scene(xml, width, height, ghost=False)
    model.vis.quality.shadowsize, model.vis.quality.offsamples = 2048, 4
    # Keep the distant shadow of the wrist clear of the bottom-right mark.
    model.light("key").dir[:] = np.array([.35, .3, -1]) / np.linalg.norm([.35, .3, -1])
    # Wuji uses group 2 for both hand collision meshes and the textured cube.
    model.geom("object/cube_visual").group[0] = 4
    data = mj.MjData(model)
    view, cube = mj.MjvOption(), mj.MjvOption()
    view.geomgroup[:] = [1, 1, 0, 0, 1, 0]
    cube.geomgroup[:] = [0, 0, 0, 0, 1, 0]
    view.sitegroup[:] = cube.sitegroup[:] = 0
    hand, detail = mj.MjvCamera(), mj.MjvCamera()
    hand.lookat[:] = (-.110, .009, .532)
    hand.distance = .262
    hand.azimuth = detail.azimuth = 213
    hand.elevation = detail.elevation = -49
    detail.distance = .142
    detail.lookat[:] = model.key_qpos[0, 20:23]

    ink, muted, green = "#16263b", "#51637b", "#008365"
    label, bold, number = _font(0, 16), _font(0, 21), _font(0, 26)
    frames, durations = [], []
    with (mj.Renderer(wide_model, height, width) as wide, mj.Renderer(model, height, width) as main,
          mj.Renderer(model, tile, tile) as inset):
        def orientation(quat):
            data.qpos[20:23] = detail.lookat
            data.qpos[23:] = quat
            mj.mj_forward(model, data)
            inset.update_scene(data, camera=detail, scene_option=cube)
            return Image.fromarray(inset.render())

        for i, duration, done in steps:
            # Render both hands before orientation() repositions the cube for the insets.
            wide_data.qpos[:] = data.qpos[:] = poses[i]
            mj.mj_forward(wide_model, wide_data)
            mj.mj_forward(model, data)
            wide.update_scene(wide_data, camera=side, scene_option=view)
            main.update_scene(data, camera=hand, scene_option=view)
            frame = Image.new("RGB", (2 * width + 216, height), "#f7f9fc")
            frame.paste(Image.fromarray(wide.render()))
            frame.paste(Image.fromarray(main.render()), (width, 0))
            draw = ImageDraw.Draw(frame, "RGBA")
            draw_mark(draw, width, height, bold, fill=(255, 255, 255, 135))
            draw.rounded_rectangle((width + 16, 16, width + 180, 61), radius=12, fill=(255, 255, 255, 235))
            draw.text((width + 30, 38), "Goals", font=bold, fill=ink, anchor="lm")
            draw.text((width + 165, 38), f"{done} / {total}", font=bold, fill=green, anchor="rm")
            center = 2 * width + 108
            for title, y, quat in (("Target", 0, goals[i]), ("Current", 190, poses[i, 23:])):
                draw.text((center, y + 24), title, font=label, fill=muted, anchor="mm")
                frame.paste(orientation(quat), (center - tile // 2, y + 41))
            draw.line((center - 80, 391, center + 80, 391), fill="#d8e1ea")
            draw.text((center, 416), "Angle error", font=label, fill=muted, anchor="mm")
            color = green if errors[i] < np.degrees(.2) else ink
            draw.text((center, 449), f"{errors[i]:.1f}°", font=number, fill=color, anchor="mm")
            frames.append(frame)
            durations.append(duration)

    durations[-1] += 600
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=68, method=4)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scene", type=Path, default=Path("data/wuji_reorientation/scene"))
    parser.add_argument("--rollout", type=Path, required=True, help="world_0.npz from the ndm evaluator")
    parser.add_argument("--out", type=Path, required=True, help="new animated WebP")
    args = parser.parse_args()
    render(args.scene, args.rollout, args.out)
