"""In how many recorded episodes the policy lifts the object, beside its reference: a task's own success may not check it.

    python tools/hoi_lift_check.py <evaluate_hoi --record's npz> [...] --object data/g1_hands/wholebody/object.xml [--out lift.json]

An episode's rise is how far the object's lowest point (of its meshes and boxes' corners) gets above where it was in the episode's
first frame. An episode lifts the object if it reaches the clip's end and its rise is at least ``--share`` of the reference's.
"""

from __future__ import annotations

import argparse
import json
import os

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def object_points(path: str) -> np.ndarray:
    """The vertices of the meshes and the corners of the boxes of the model's one free body, in its frame."""
    m = mujoco.MjModel.from_xml_path(path)
    free = m.jnt_bodyid[m.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f"{path}: {len(free)} free bodies, not one")
    points = []
    for g in np.flatnonzero(m.geom_bodyid == free[0]):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = m.geom_size[g] * np.stack(np.meshgrid(*[[-1.0, 1.0]] * 3), -1).reshape(-1, 3)
        else:
            raise ValueError(f"{path}: a geom of the object is neither a mesh nor a box")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        points.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
    return np.unique(np.concatenate(points).round(6), axis=0)


def rise(pos: np.ndarray, quat: np.ndarray, points: np.ndarray) -> float:
    """How far the lowest of ``points`` gets above its height in the first frame (m); ``pos`` (T, 3), ``quat`` (T, 4) wxyz."""
    w, x, y, z = np.asarray(quat, np.float64).T
    up = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)  # the rotation's third row
    low = (up @ points.T).min(1) + pos[:, 2]
    return float(low.max() - low[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("records", nargs="+", help="evaluate_hoi --record's npz files")
    p.add_argument("--object", required=True, help="the object's MuJoCo model, on a free joint")
    p.add_argument("--clips", default=os.path.join(ROOT, "data", "hdmi", "clips"), help="the clips' directory")
    p.add_argument("--share", type=float, default=0.5, help="of the reference's rise")
    p.add_argument("--out", default=None, help="the numbers as JSON")
    a = p.parse_args()
    if not 0 < a.share <= 1:
        p.error(f"--share must be in (0, 1], got {a.share}")
    points, results = object_points(a.object), {}
    for path in a.records:
        rec = np.load(path)
        clip = np.load(os.path.join(a.clips, f"{rec['task']}.npz"))
        pos, quat, length = rec["object_pos"], rec["object_quat_wxyz"], rec["length"]
        reference = rise(clip["object_pos"], clip["object_quat_wxyz"], points)
        if reference <= 0:
            raise ValueError(f"{rec['task']}: the reference does not lift the object")
        rises = np.array([rise(pos[:n, e], quat[:n, e], points) for e, n in enumerate(length)])
        whole = length >= len(clip["object_pos"])  # the record is only as long as its longest episode
        lifted = whole & (rises >= a.share * reference)
        results[path] = {"episodes": len(length), "whole": int(whole.sum()), "lifted": int(lifted.sum()), "reference_mm": 1000 * reference,
                         "median_mm": 1000 * float(np.median(rises[whole])) if whole.any() else None, "rise_mm": (1000 * rises).round(1).tolist()}  # fmt: skip
        print(f"{path}: {lifted.sum()} of {len(length)} episodes lift the object ({whole.sum()} reach the clip's end); reference {1000 * reference:.0f} mm")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
