"""Export the fixed-base physical scene for NDM Gym from the pinned Wuji environment."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from ndm_gym.tasks.wuji_reorientation_reference import REVISION, digest, verify_reference


def reference_scene():
    verify_reference()
    from wuji_mjlab.tasks.reorient.tooling import scene_builder as sb

    return sb.build_reorient_scene(hand="hand2", hand_side="right", ctrl_dt=0.02, sim_dt=0.01)


def export_scene(out):
    import mujoco
    from wuji_mjlab.assets.objects.inhand_object.object_cfg import INHAND_OBJECT_XML, get_inhand_object_cfg
    from wuji_mjlab.assets.robots.wuji_hand2.wuji_hand2_cfg import wuji_hand2_mesh_dir
    from wuji_mjlab.tasks.reorient.config.wuji_hand2.env_cfgs import get_wuji_hand2_rig_cfg
    from wuji_mjlab.tasks.reorient.config.wuji_hand2.hand2_constants import REORIENT_HAND2_ROBOT_INIT_STATE

    if out.exists():
        raise FileExistsError(out)
    official = reference_scene()
    spec = mujoco.MjSpec()
    spec.option.timestep = official.sim_dt
    # Compose the calibrated physical entities used by the evaluator.
    for prefix, entity in (("robot/", get_wuji_hand2_rig_cfg()), ("object/", get_inhand_object_cfg())):
        child = entity.spec_fn()
        while child.keys:
            child.delete(child.keys[0])
        frame = spec.worldbody.add_frame()
        if prefix == "robot/":
            frame.pos = REORIENT_HAND2_ROBOT_INIT_STATE.pos
            frame.quat = REORIENT_HAND2_ROBOT_INIT_STATE.rot
        spec.attach(child, prefix=prefix, frame=frame)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.05])
    spec.add_key(name="init_state")
    xml = ET.fromstring(spec.to_xml())
    key = xml.find("keyframe/key")
    for field in ("qpos", "ctrl"):
        values = getattr(official.model, f"key_{field}")[0]
        key.set(field, " ".join(format(x, ".17g") for x in values))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "scene"
        root.mkdir()
        for asset in xml.find("asset"):
            for attr, filename in asset.attrib.items():
                if not attr.startswith("file"):
                    continue
                path = Path(filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unexpected asset path {filename}")
                if asset.get("name").startswith("robot/"):
                    source = wuji_hand2_mesh_dir() / path.name
                else:
                    source = INHAND_OBJECT_XML.parent.parent / path
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
        ET.ElementTree(xml).write(root / "scene.xml", encoding="utf-8")
        mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
        files = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
        manifest = dict(revision=REVISION, mjcf="scene.xml", files=files, ctrl_dt=official.ctrl_dt, substeps=official.n_substeps)
        (root / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export_scene(parser.parse_args().out)
