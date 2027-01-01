"""The motion check of whole-body human-object rollouts beside their reference, the same for every algorithm.

    python tools/hoi_motion_check.py <evaluate_hoi --record's npz> [...] --robot data/hdmi/g1_inspire/robot.xml [--out motion.json]

Each recorded environment's first episode, over its steps, and the clip's frames at the same steps:

- per group of joints (legs, waist, arms, fingers; a group the robot lacks is left out) and for the object's position: the jerk,
  the RMS over the steps of the third difference over dt^3, its mean over the joints (rad/s^3; m/s^3 over the three axes), and the
  share of velocity power above ``--cutoff_hz``, summed over the group's joints (tools/hand_motion_check.py's measures);
- foot slip: over the (step, foot) pairs at which the foot's lowest point is within ``--contact_mm`` of the ground at that step and
  at the next, the horizontal displacement of that point of the foot between the two (mm per step, over the pairs of all episodes), and those pairs' share. The
  feet are the collision spheres of the ankle roll links in ``--robot`` (MuJoCo, on the CPU); the ground is z = 0.

Written as a ratio to the reference where its value is above 0. An episode shorter than ``MIN_STEPS`` is left out and counted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from hand_motion_check import joint_measures  # noqa: E402

GROUPS = {"legs": r"hip|knee|ankle", "waist": r"waist", "arms": r"shoulder|elbow|wrist", "fingers": r"thumb|index|middle|ring|pinky"}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
MIN_STEPS = 100  # 2 s: a shorter episode has too few steps for the spectrum


def smoothness(x: np.ndarray, dt: float, cutoff_hz: float) -> dict:
    """The jerk and the share of velocity power above the cutoff of the columns of ``x`` (T, J)."""
    bound = np.full(x.shape[1], 1e9)  # no limits: the group's limit hits are not read
    m = joint_measures(x, dt, cutoff_hz, -bound, bound, 0.0)
    return {"jerk": m["jerk"], "high_share": m["hf_share_power"]}


class Feet:
    """The feet's collision spheres of a robot's MuJoCo model, placed by its joints ``names`` and its root's pose."""

    def __init__(self, path: str, names: list[str]):
        self.model = m = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(m)
        self.adr = [int(m.joint(n).qposadr[0]) for n in names]
        self.root = int(m.jnt_qposadr[np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]])
        self.bodies = [m.body(n).id for n in FEET]
        self.geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g] | m.geom_conaffinity[g]] for b in self.bodies]
        for name, geoms in zip(FEET, self.geoms):
            if not geoms or any(m.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE for g in geoms):
                raise ValueError(f"{path}: {name}'s collision geoms are not spheres")

    def slip(self, root_pos: np.ndarray, root_quat: np.ndarray, joint_pos: np.ndarray, contact: float) -> tuple[float, float]:
        """The mean slip (m per step; 0 without a pair) and the share of (step, foot) pairs in contact at both steps."""
        m, d, T = self.model, self.data, len(joint_pos)
        low, height, P, R = np.zeros((T, 2, 3)), np.zeros((T, 2)), np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3))
        for t in range(T):
            d.qpos[self.root : self.root + 7] = np.concatenate([root_pos[t], root_quat[t]])
            d.qpos[self.adr] = joint_pos[t]
            mujoco.mj_kinematics(m, d)
            for f, (b, geoms) in enumerate(zip(self.bodies, self.geoms)):
                bottom = d.geom_xpos[geoms] - np.outer(m.geom_size[geoms, 0], [0, 0, 1])
                low[t, f] = bottom[bottom[:, 2].argmin()]
                height[t, f], P[t, f], R[t, f] = low[t, f, 2], d.xpos[b], d.xmat[b].reshape(3, 3)
        local = np.einsum("tfji,tfj->tfi", R, low - P)  # the lowest point in the foot's frame
        moved = P[1:] + np.einsum("tfij,tfj->tfi", R[1:], local[:-1])  # the same point one step later
        both = (height[:-1] <= contact) & (height[1:] <= contact)
        slips = np.linalg.norm((moved - low[:-1])[..., :2], axis=-1)[both]
        return (float(slips.mean()) if len(slips) else 0.0), float(both.mean())


def measure(x: dict, names: list[str], feet: Feet, dt: float, cutoff_hz: float, contact: float) -> dict:
    """The measures of one sequence: ``root_pos``, ``root_quat_wxyz``, ``joint_pos`` (columns ``names``) and ``object_pos``, (T, ...)."""
    out = {}
    for group, pattern in GROUPS.items():
        columns = [i for i, n in enumerate(names) if re.search(pattern, n)]
        if columns:
            out[group] = smoothness(x["joint_pos"][:, columns], dt, cutoff_hz)
    out["object"] = smoothness(x["object_pos"], dt, cutoff_hz)
    slip, share = feet.slip(x["root_pos"], x["root_quat_wxyz"], x["joint_pos"], contact)
    out["feet"] = {"slip_mm": 1000 * slip, "contact": share, "pairs": round(share * 2 * (len(x["joint_pos"]) - 1))}
    return out


def mean(rows: list[dict]) -> dict:
    """The mean over the episodes; the slip's weighs each by its (step, foot) pairs in contact."""
    out = {g: {k: float(np.mean([r[g][k] for r in rows])) for k in rows[0][g] if k != "pairs"} for g in rows[0]}
    pairs = [r["feet"]["pairs"] for r in rows]
    out["feet"]["slip_mm"] = float(np.average([r["feet"]["slip_mm"] for r in rows], weights=pairs)) if sum(pairs) else 0.0
    return out


def main() -> None:
    from ndm_gym.tasks.hdmi_tasks import TASKS

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("records", nargs="+", help="evaluate_hoi --record's npz files")
    p.add_argument("--robot", required=True, help="the robot's MuJoCo model")
    p.add_argument("--clips", default=os.path.join(ROOT, "data", "hdmi", "clips"), help="the clips' directory")
    p.add_argument("--cutoff_hz", type=float, default=5.0)
    p.add_argument("--contact_mm", type=float, default=5.0)
    p.add_argument("--out", default=None, help="the numbers as JSON")
    a = p.parse_args()
    results, keys = {}, ("root_pos", "root_quat_wxyz", "joint_pos", "object_pos")
    for path in a.records:
        rec = np.load(path)
        task = str(rec["task"])
        names = list(TASKS[task].body.state_joint_names)
        clip = np.load(os.path.join(a.clips, f"{task}.npz"))
        with open(os.path.join(a.clips, f"{task}.json")) as f:
            stored = json.load(f).get("joint_names", names)  # HDMI's clips do not name them
        if stored != names:
            raise ValueError(f"{task}: the clip's joints are not in the task body's state order")
        feet, dt, policy, reference, short = Feet(a.robot, names), 1.0 / float(rec["fps"]), [], [], 0
        for e, n in enumerate(rec["length"]):
            if n < MIN_STEPS:
                short += 1
                continue
            frame = rec["frame"][:n, e]
            for rows, x in ((policy, {k: rec[k][:n, e] for k in keys}), (reference, {k: np.asarray(clip[k], np.float64)[frame] for k in keys})):
                rows.append(measure(x, names, feet, dt, a.cutoff_hz, a.contact_mm / 1000))
        if not policy:
            raise SystemExit(f"{path}: no episode of {MIN_STEPS} steps")
        q, r = mean(policy), mean(reference)
        ratio = {g: {k: q[g][k] / r[g][k] for k in q[g] if r[g][k] > 0} for g in q}
        results[path] = {"episodes": len(policy), "short": short, "policy": q, "reference": r, "ratio": ratio}
        print(f"{path}: {len(policy)} episodes, {short} shorter than {MIN_STEPS} steps")
        for g in q:
            print(f"  {g:8s}" + "".join(f"  {k} {q[g][k]:.4g} (reference {r[g][k]:.4g}{f', {ratio[g][k]:.2f} x' if k in ratio[g] else ''})" for k in q[g]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
