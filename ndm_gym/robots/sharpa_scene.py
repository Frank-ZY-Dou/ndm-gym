"""The KUKA iiwa14 arm with a left Sharpa HA4 hand and a free tool, as SimToolReal builds it, in the MuJoCo scene of
``benchmarks/sharpa_tool_use/build_scene.py``: what the tool-use task (tasks.sharpa_tool) reads of the scene, and a
DexToolBench goal sequence.

The scene's names are build_scene.py's: the arm's joints ``iiwa14_joint_1..7`` and the hand's 22, each with a position
actuator ``act_<joint>`` in SimToolReal's joint order (the arm's first); the tool, a body ``tool`` on the free joint
``tool_free``; the table's geom ``table``; on a strike scene (``--table strike``) the nail's geom ``nail`` and the strike
goals' indices in the custom numeric ``strike_goals``. SimToolReal's palm is the arm's last link (``iiwa14_link_7``) with
an offset to the palm's centre, and its fingertips are the hand's distal phalanges ``left_<finger>_DP``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = 7
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PALM_BODY = "iiwa14_link_7"
PALM_CENTER_OFFSET = (0.0, -0.02, 0.16)  # SimToolReal's palm centre, in the palm body's frame (obs_utils)
FINGERTIP_OFFSET = (0.02, 0.002, 0.0)  # its fingertip pads, in each distal phalanx's frame (obs_utils)
# SimToolReal's keypoints: four corners of a fixed box, scaled (RewardCfg: fixed_size, keypoint_scale; fixed_size_keypoint_reward)
FIXED_SIZE = (0.141, 0.03025, 0.0271)
KEYPOINT_SCALE = 1.5
KEYPOINT_CORNERS = ((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1))
# the strike rule (benchmarks/sharpa_tool_use/strike.py): J_min is the tool's mass times J_MIN_SPEED
J_MIN_SPEED = 1.0  # m/s


def keypoint_offsets() -> np.ndarray:
    """The keypoints in the tool's frame (4, 3)."""
    return np.array(KEYPOINT_CORNERS, dtype=float) * (0.5 * KEYPOINT_SCALE * np.array(FIXED_SIZE))


@dataclass(frozen=True)
class SharpaScene:
    """What the task reads of a compiled scene: the sizes; the actuators' joints (qpos and qvel addresses) and control
    ranges, in SimToolReal's order; the palm's and the fingertips' bodies; the tool's free joint and body; the nail's geom
    and the tool's geoms (-1 and () on a scene without the nail), the strike goals, the tool's mass."""

    nq: int
    nv: int
    nu: int
    nbody: int
    act_q: tuple[int, ...]
    act_d: tuple[int, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    palm_body: int
    tip_bodies: tuple[int, ...]
    tool_body: int
    tool_q: int
    tool_d: int
    nail_geom: int
    tool_geoms: tuple[int, ...]
    strike_goals: tuple[int, ...]
    tool_mass: float
    home: tuple[float, ...]

    @staticmethod
    def from_model(m: mujoco.MjModel) -> SharpaScene:
        if m.nu != ARM_JOINTS + 22:
            raise ValueError(f"the Sharpa scene has 29 actuators, this one {m.nu}")
        jnt = m.actuator_trnid[:, 0]
        if (m.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT).any() or len(set(jnt.tolist())) != m.nu:
            raise ValueError("every actuator drives a joint of its own")
        tool = m.body("tool").id
        free = m.joint("tool_free")
        try:
            nail = m.geom("nail").id
            goals = tuple(int(g) for g in m.numeric("strike_goals").data)
        except KeyError:
            nail, goals = -1, ()
        tool_geoms = tuple(i for i in range(m.ngeom) if m.geom_bodyid[i] == tool and m.geom_contype[i] | m.geom_conaffinity[i])
        home = m.key("home").qpos if m.nkey else m.qpos0
        return SharpaScene(
            nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody,
            act_q=tuple(int(m.jnt_qposadr[j]) for j in jnt), act_d=tuple(int(m.jnt_dofadr[j]) for j in jnt),
            lo=tuple(float(x) for x in m.actuator_ctrlrange[:, 0]), hi=tuple(float(x) for x in m.actuator_ctrlrange[:, 1]),
            palm_body=m.body(PALM_BODY).id, tip_bodies=tuple(m.body(f"left_{f}_DP").id for f in FINGERS),
            tool_body=tool, tool_q=int(free.qposadr[0]), tool_d=int(free.dofadr[0]), nail_geom=nail, tool_geoms=tool_geoms,
            strike_goals=goals, tool_mass=float(m.body_subtreemass[tool]), home=tuple(float(x) for x in home),
        )  # fmt: skip


def load_goals(path: str) -> tuple[np.ndarray, np.ndarray]:
    """A DexToolBench task (``dextoolbench/trajectories/<type>/<tool>/<task>.json``): the tool's start pose (7,) and its
    goal poses (G, 7), each as a position and a w-first quaternion (the file's are x, y, z, qx, qy, qz, qw)."""
    with open(path) as f:
        d = json.load(f)

    def pose(p):
        x, y, z, qx, qy, qz, qw = p
        q = np.array([qw, qx, qy, qz], dtype=float)
        return np.array([x, y, z, *(q / np.linalg.norm(q))])

    return pose(d["start_pose"]), np.stack([pose(g) for g in d["goals"]])


def start_arm_higher(home: np.ndarray) -> np.ndarray:
    """SimToolReal's start of the arm for DexToolBench (``start_arm_higher``): joint 2 raised by 10 degrees and joint 4
    lowered by 10 degrees from the home pose; the hand open."""
    q = np.array(home[: ARM_JOINTS + 22], dtype=float)
    q[1] -= np.radians(10.0)
    q[3] += np.radians(10.0)
    q[ARM_JOINTS:] = 0.0
    return q


def striking_point(m: mujoco.MjModel, scene: SharpaScene, goals: np.ndarray) -> np.ndarray:
    """The tool's point nearest the nail over the strike goals' poses, in the tool's frame (3,): where the head meets the
    nail (benchmarks/sharpa_tool_use/strike.py's ``striking_point``). ``goals``: the task's goal poses (G, 7)."""
    if scene.nail_geom < 0 or not scene.strike_goals:
        raise ValueError("the scene has no nail or no strike goals (build_scene.py --table strike)")
    d = mujoco.MjData(m)
    best, point = np.inf, None
    for g in scene.strike_goals:
        d.qpos[scene.tool_q : scene.tool_q + 7] = goals[g]
        mujoco.mj_forward(m, d)
        for geom in scene.tool_geoms:
            fromto = np.zeros(6)
            dist = mujoco.mj_geomDistance(m, d, int(geom), scene.nail_geom, 1.0, fromto)
            if dist < best:
                best, point = dist, d.xmat[scene.tool_body].reshape(3, 3).T @ (fromto[:3] - d.xpos[scene.tool_body])
    return point


def nail_top(m: mujoco.MjModel, scene: SharpaScene) -> np.ndarray:
    """The centre of the nail's top face in the world (3,): the nail is a box fixed to the table."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    R = d.geom_xmat[scene.nail_geom].reshape(3, 3)
    return d.geom_xpos[scene.nail_geom] + R @ np.array([0.0, 0.0, m.geom_size[scene.nail_geom, 2]])
