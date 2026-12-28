"""Export the pinned Wuji play model and nine reference clips on CPU."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from ndm_gym.sim.wuji_pen_spin import INDEX_SHA256, RECIPE_SHA256, REVISION, verify_assets
from ndm_gym.tasks.wuji_pen_spin import GROUP, JOINTS, digest, motion_tables


def write_motion(root, cfg, recipe):
    from mjlab.utils.lab_api.math import combine_frame_transforms, quat_apply_inverse, quat_unique

    command = cfg.commands["motion"]
    command.recipe_path = str(recipe)
    motion = command.build(SimpleNamespace(num_envs=1, device="cpu", step_dt=cfg.decimation * cfg.sim.mujoco.timestep))
    if motion.joint_names != JOINTS:
        raise ValueError("Unexpected reference joint order")
    table, pose = motion_tables(motion)
    frames = motion._frames
    wrist = frames["wrist_pose_w"]
    position, quat = combine_frame_transforms(wrist[:, :3], wrist[:, 3:], pose[:, :3], pose[:, 3:])
    quat = quat_unique(quat)
    qpos = torch.cat((position, quat, frames["joint_pos"]), -1)
    # The free joint has world linear velocity and body angular velocity.
    angular = quat_apply_inverse(quat, frames["object_angvel_w"])
    qvel = torch.cat((frames["object_linvel_w"], angular, frames["joint_vel"]), -1)
    np.savez(
        root / "motion.npz",
        commands=table.numpy(),
        pose=pose.numpy(),
        wrist=wrist[0].numpy(),
        qpos=qpos.numpy(),
        qvel=qvel.numpy(),
        ends=motion.group.trajectory_end.numpy(),
    )


def write_model(root, cfg):
    import mujoco
    from mjlab.scene import Scene
    from wuji_mjlab.assets.objects.aruco_pen250.pen_cfg import PEN_XML

    scene = Scene(cfg.scene, device="cpu")
    original = scene.compile()
    cfg.sim.mujoco.apply(original)
    scene.write(root)
    xml = ET.parse(root / "scene.xml")
    # Scene.write exports meshes but omits the six faces of each cube texture.
    for texture in xml.findall("asset/texture"):
        for key, name in texture.attrib.items():
            if key.startswith("file"):
                if Path(name).name != name:
                    raise ValueError("Unexpected texture path")
                shutil.copyfile(PEN_XML.parent.parent / "textures" / name, root / name)
    opt = original.opt
    option = xml.find("option")
    if option is None:
        option = ET.SubElement(xml.getroot(), "option")
    for field in ("timestep", "impratio", "iterations", "ls_iterations", "ccd_iterations", "tolerance", "ls_tolerance"):
        option.set(field, str(getattr(opt, field)))
    option.attrib.update(integrator="implicitfast", solver="Newton", cone="pyramidal", jacobian="auto")
    # Wuji play's startup event expresses the physical inertia in shaft axes.
    # The MJCF represents the same tensor in its principal-axis frame.
    body = original.body("object/cube")
    inertia = xml.find(".//body[@name='object/cube']/inertial")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, body.iquat)
    rotation = rotation.reshape(3, 3)
    tensor = rotation @ np.diag(body.inertia) @ rotation.T
    np.testing.assert_allclose(tensor, np.diag(tensor.diagonal()), atol=1e-10)
    inertia.set("quat", "1 0 0 0")
    inertia.set("diaginertia", " ".join(map(str, tensor.diagonal())))
    xml.write(root / "scene.xml", encoding="utf-8")
    model = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
    for field in ("body_mass", "geom_size", "geom_pos", "geom_friction", "actuator_gainprm", "actuator_biasprm", "jnt_range"):
        np.testing.assert_allclose(getattr(model, field), getattr(original, field), rtol=1e-5, atol=1e-7, err_msg=field)
    for field in ("integrator", "solver", "cone", "jacobian", "gravity", "timestep"):
        np.testing.assert_equal(getattr(model.opt, field), getattr(opt, field))


def export_scene(assets, out):
    if out.exists():
        raise FileExistsError(out)
    recipe = verify_assets(assets)
    from wuji_mjlab.tasks.pen_spin.config.wuji_hand2.env_cfgs import wuji_hand2_pen_spin_env_cfg

    cfg = wuji_hand2_pen_spin_env_cfg(play=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "bundle"
        write_model(root, cfg)
        write_motion(root, cfg, recipe)
        files = {f.relative_to(root).as_posix(): digest(f) for f in sorted(root.rglob("*")) if f.is_file()}
        meta = dict(
            format="wuji-pen-spin-v1",
            revision=REVISION,
            group=GROUP,
            recipe_sha256=RECIPE_SHA256,
            index_sha256=INDEX_SHA256,
            substeps=cfg.decimation,
            control_hz=50,
            files=files,
        )
        (root / "scene.json").write_text(json.dumps(meta, indent=2) + "\n")
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("data/wuji_pen_spin"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export_scene(args.assets, args.out)
