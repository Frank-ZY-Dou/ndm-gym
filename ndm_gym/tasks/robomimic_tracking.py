"""Manipulation demonstration tracking: robot arms with their grippers follow a demonstration, the arms, the grippers and the
objects they handle: robomimic's Panda arms (robots.robomimic_scenes) and ALOHA's two arms (robots.aloha_scenes).

State tuple ``S = (qpos, qvel)``: the scene's whole generalized state, MuJoCo's own, the arms', the grippers' and every free
object's (a free joint's angular velocity in its body's frame, as MuJoCo keeps it); flat, their concatenation. Observation,
goal, reward and termination are analytic functions of the state, its forward kinematics ``fk`` (the grippers' keypoints,
``SceneKinematics``, computed once per state) and the reference frame, shared by the simulator's transitions and the world
model's imagined rollouts. The arms stand on fixed bases, so world-frame positions are what the policy reads.

The reference is one or more demonstrations of one scene at their control rate (robomimic's 20 Hz, ALOHA's 50 Hz), one after
the other, each with its last state held for ``HOLD`` frames (at rest): a step taken at frame ``f`` tracks frame ``f + 1`` of
the same demonstration, and imagined rollouts stay on a demonstration's last frame once they reach it (``RobomimicReference.end``). The action is an
offset of each actuator's position target about the reference's joint position at the next frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn

from ..core.rotations import mat_to_6d, quat_to_mat, rot_angle_sq
from ..robots.aloha_scenes import GRASP_RATIO, INSERTION_LATERAL, INSERTION_X, TRANSFER_OPENING, TRANSFER_REACH, TRANSFER_Z
from ..robots.robomimic_scenes import (KEYPOINT_BODIES, LIFT_HEIGHT, LIFT_TABLE_TOP, SQUARE_REACH, SQUARE_TABLE_TOP, SQUARE_XY, SQUARE_Z,
                                       RobomimicScene)  # fmt: skip
from ..worldmodels.mjcf import MjcfLayout, MjcfWorldModel

CONTROL_DT = 0.05  # robosuite's control_freq 20 (a scene's own control step: RobomimicScene.control_dt)
HOLD = 10  # frames of the last state appended to a demonstration (0.5 s at CONTROL_DT)


def flatten_state(S) -> torch.Tensor:
    return torch.cat(S, -1)


def unflatten_state(x: torch.Tensor, nq: int):
    return x[..., :nq], x[..., nq:]


class SceneKinematics(nn.Module):
    """The keypoint bodies' world positions (..., K, 3) from qpos: MjcfWorldModel's forward kinematics (MuJoCo's convention,
    body by body, which torch.compile fuses) on the scene's layout, without its network."""

    fused = True
    _init_kinematics = MjcfWorldModel._init_kinematics
    _fk_lists = MjcfWorldModel._fk_lists
    body_poses = MjcfWorldModel.body_poses

    def __init__(self, lay: MjcfLayout, bodies: tuple[int, ...]):
        super().__init__()
        self._init_kinematics(lay)
        self.register_buffer("bodies", torch.tensor(bodies, dtype=torch.long), persistent=False)

    def forward(self, qpos: torch.Tensor) -> torch.Tensor:
        P, _ = self.body_poses(qpos)
        return P[..., self.bodies, :]


class Contacts(NamedTuple):
    """A simulator's contact list as robosuite's tests read it: each entry's two geoms (C, 2), its world (C,) and whether it
    is a contact of the list (C,), the entries past the list's count not."""

    geom: torch.Tensor
    world: torch.Tensor
    valid: torch.Tensor


class RobomimicReference(NamedTuple):
    """Demonstrations at the control rate, (T, ...) per field: the state, the actuators' joint positions, the keypoints, the
    tracked objects' positions and rotations, the first and the last frame of each frame's demonstration, and the position
    targets that the demonstration itself recorded (``target``: those that led to a frame; None if it recorded none)."""

    qpos: torch.Tensor
    qvel: torch.Tensor
    ctrl: torch.Tensor
    keypoints: torch.Tensor
    obj_p: torch.Tensor
    obj_R: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    target: torch.Tensor | None

    @property
    def frames(self) -> int:
        return self.qpos.shape[0]

    def next_frame(self, f: torch.Tensor) -> torch.Tensor:
        return torch.minimum(f + 1, self.end[f])

    def ahead(self, f: torch.Tensor, k: int) -> torch.Tensor:
        """The frame ``k`` steps after ``f``, at most its demonstration's last."""
        return torch.minimum(f + k, self.end[f])


def object_poses(scene: RobomimicScene, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The tracked objects' positions (..., O, 3) and rotation matrices (..., O, 3, 3)."""
    p = torch.stack([qpos[..., q : q + 3] for q, _ in scene.objects], -2)
    R = quat_to_mat(torch.stack([qpos[..., q + 3 : q + 7] for q, _ in scene.objects], -2))
    return p, R


def build_reference(qpos, qvel, scene: RobomimicScene, kin: SceneKinematics, device: str, target=None, hold: int = HOLD) -> RobomimicReference:
    """The reference of demonstrations' states, (T, nq) and (T, nv) arrays or lists of them (one per demonstration, one after
    the other), each demonstration's last state held for ``hold`` frames at rest. ``target``: the position targets the
    demonstrations recorded, (T, nu) each, a frame's being those that led to it."""
    if not isinstance(qpos, (list, tuple)):
        qpos, qvel, target = [qpos], [qvel], None if target is None else [target]
    qs, vs, us, starts, ends, offset = [], [], [], [], [], 0
    for k, (q, v) in enumerate(zip(qpos, qvel, strict=True)):
        q, v = torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(v, dtype=torch.float32)
        qs.append(torch.cat((q, q[-1:].expand(hold, -1)), 0))
        vs.append(torch.cat((v, torch.zeros(hold, v.shape[-1])), 0))
        if target is not None:
            u = torch.as_tensor(target[k], dtype=torch.float32)
            if u.shape != (q.shape[0], scene.nu):
                raise ValueError(f"a demonstration's targets are {tuple(u.shape)}, its states {q.shape[0]} frames of {scene.nu} actuators")
            us.append(torch.cat((u, u[-1:].expand(hold, -1)), 0))
        n = len(qs[-1])
        starts.append(torch.full((n,), offset)), ends.append(torch.full((n,), offset + n - 1))
        offset += n
    qpos, qvel = torch.cat(qs).to(device), torch.cat(vs).to(device)
    ctrl = qpos[:, list(scene.act_q)]
    obj_p, obj_R = object_poses(scene, qpos)
    with torch.no_grad():
        keypoints = kin(qpos)
    return RobomimicReference(qpos, qvel, ctrl, keypoints, obj_p, obj_R, torch.cat(starts).to(device), torch.cat(ends).to(device),
                              torch.cat(us).to(device) if us else None)  # fmt: skip


@dataclass
class RewardCfg:
    keypoint_std: float = 0.04  # m
    joint_std: float = 0.4  # rad (the arms' joints, RMS)
    object_pos_std: float = 0.04  # m
    object_ori_std: float = 0.5  # rad
    w_keypoint: float = 1.0
    w_joint: float = 0.5
    w_object_pos: float = 2.0
    w_object_ori: float = 1.0
    w_action_rate: float = -0.05
    # train_robomimic --target_rate_w (0: off): a cost per step on the policy's part of the targets' change, each actuator's over its
    # tracking kernel's width, squared, mean over the actuators (RobomimicTask.smooth_cost): in the reward with a minus sign, in
    # the place of w_action_rate's term, and in SuperTrack's loss as it is, so that both objectives carry the one same term
    w_target_rate: float = 0.0
    term_object: float = 0.15  # m, a tracked object's distance from its reference
    term_keypoint: float = 0.2  # m, a keypoint's

    def scaled(self, k: float) -> RewardCfg:
        """The tracking kernels' widths scaled by ``k`` (training's --reward_std_scale)."""
        widths = ("keypoint_std", "joint_std", "object_pos_std", "object_ori_std")
        return RewardCfg(**{**self.__dict__, **{n: getattr(self, n) * k for n in widths}})


class RobomimicTask:
    def __init__(self, scene: RobomimicScene, kin: SceneKinematics, ref: RobomimicReference, cfg: RewardCfg = RewardCfg()):
        self.scene, self.kin, self.ref, self.cfg = scene, kin, ref, cfg
        dev = ref.qpos.device
        long = lambda x: torch.tensor(x, dtype=torch.long, device=dev)  # noqa: E731
        f32 = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
        self.nq, self.nv, self.nu, self.control_dt = scene.nq, scene.nv, scene.nu, scene.control_dt
        # the policy's action: one value per actuator, a mirrored pair's second actuator following its first's with the sign
        # changed (na < nu; ``spread`` (nu, na) takes an action to the actuators' offsets)
        followers = {j: i for i, j in scene.mirror}
        own = [i for i in range(scene.nu) if i not in followers]
        self.na, self.spread = len(own), None
        if followers:
            spread = torch.zeros(scene.nu, len(own), device=dev)
            for col, i in enumerate(own):
                spread[i, col] = 1.0
            for j, i in followers.items():
                spread[j, own.index(i)] = -1.0
            self.spread = spread
        self.act_q, self.act_d = long(scene.act_q), long(scene.act_d)
        self.u_lo, self.u_hi, self.scale = f32(scene.act_lo), f32(scene.act_hi), f32(scene.act_scale)
        self.arm = long([i for i, a in enumerate(scene.arm) if a])  # the actuators of arm joints, and of gripper fingers
        self.fingers = long([i for i, a in enumerate(scene.arm) if not a])
        self.obj_d = [d for _, d in scene.objects]
        # what success() reads, on the device (it runs inside the collection's CUDA graph)
        self.grip_sites, self.success_bodies, self.pegs = long(scene.grip_sites), long(scene.success_bodies), long(scene.pegs)
        self.contact_pairs = []  # per test: the object's contact geoms as a mask over the geom ids (a last False entry for -1), the base's id
        for geoms, base in scene.contact_pairs:
            mask = torch.zeros(scene.ngeom + 1, dtype=torch.bool, device=dev)
            mask[list(geoms)] = True
            self.contact_pairs.append((mask, base))
        self.num_keypoints, self.num_objects, self.num_arms = len(scene.keypoint_bodies), len(scene.objects), scene.num_arms
        self.state_dim = scene.nq + scene.nv
        kps, objs, arms, acts = self.num_keypoints, self.num_objects, self.num_arms, self.nu
        self.obs_dim = acts + acts + 3 * kps + objs * (3 * arms + 6 + 3 + 3) + self.na
        self.goal_frame_dim = acts + objs * (3 + 6) + 3 * kps
        self.max_step_reward = (cfg.w_keypoint + cfg.w_joint + cfg.w_object_pos + cfg.w_object_ori) * self.control_dt
        # smooth_cost's constant: each actuator's target change per unit of action over its tracking kernel's width (an arm joint's
        # over joint_std; a finger's, which the keypoints track, over keypoint_std)
        width = f32([cfg.joint_std if a else cfg.keypoint_std for a in scene.arm])
        self.rate_k = self.scale / width
        if scene.success_kind == "aloha_transfer":  # the left gripper's (the first's) finger joints, whose distance is its opening
            self.left_fingers = [q for q, a in zip(scene.act_q, scene.arm, strict=True) if not a][:2]

    def fk(self, qpos: torch.Tensor) -> torch.Tensor:
        return self.kin(qpos)

    def setpoint(self, a: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """The actuators' position targets for policy output ``a`` in [-1, 1] at frame ``f``: offsets about the reference's
        joint positions at the next frame."""
        if self.spread is not None:
            a = a @ self.spread.T
        return torch.clamp(self.ref.ctrl[self.ref.next_frame(f)] + self.scale * a, self.u_lo, self.u_hi)

    def recorded_setpoint(self, f: torch.Tensor) -> torch.Tensor:
        """The position targets the demonstration recorded for the step at frame ``f`` (those that led to its next frame)."""
        if self.ref.target is None:
            raise ValueError("the demonstrations recorded no position targets")
        return torch.clamp(self.ref.target[self.ref.next_frame(f)], self.u_lo, self.u_hi)

    def _objects(self, S):
        qpos, qvel = S
        p, R = object_poses(self.scene, qpos)
        v = torch.stack([qvel[..., d : d + 3] for d in self.obj_d], -2)
        w = torch.stack([qvel[..., d + 3 : d + 6] for d in self.obj_d], -2)  # in the object's frame
        return p, R, v, w

    def obs(self, S, fk: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        """The actuated joints and their velocities, the keypoints, each tracked object about each arm's end effector, its
        rotation and velocities, the previous action."""
        qpos, qvel = S
        p, R, v, w = self._objects(S)
        eef = fk[..., 0 :: len(KEYPOINT_BODIES), :]  # each gripper's end effector, its first keypoint
        rel = (p.unsqueeze(-2) - eef.unsqueeze(-3)).flatten(-3)  # (..., O * A * 3)
        return torch.cat((qpos[..., self.act_q], 0.1 * qvel[..., self.act_d], fk.flatten(-2), rel, mat_to_6d(R).flatten(-2), v.flatten(-2),
                          0.1 * w.flatten(-2), a_prev), -1)  # fmt: skip

    def goal(self, S, fk: torch.Tensor, f: torch.Tensor, goal_frames: int) -> torch.Tensor:
        """The next ``goal_frames`` reference frames about the state: the actuated joints' offsets, the tracked objects'
        offsets and relative rotations, the keypoints' offsets."""
        qpos, _ = S
        p, R = object_poses(self.scene, qpos)
        Rt, q, ref = R.transpose(-1, -2), qpos[..., self.act_q], self.ref
        parts = []
        for k in range(1, goal_frames + 1):
            g = ref.ahead(f, k)
            parts += [ref.ctrl[g] - q, (ref.obj_p[g] - p).flatten(-2), mat_to_6d(Rt @ ref.obj_R[g]).flatten(-2), (ref.keypoints[g] - fk).flatten(-2)]
        return torch.cat(parts, -1)

    def errors(self, S, fk: torch.Tensor, f: torch.Tensor) -> dict[str, torch.Tensor]:
        """Tracking errors against frame ``f``: keypoints (..., K) and tracked objects' positions (..., O) in m, the arms'
        joints (rad, RMS), the grippers' fingers (m, RMS) and the objects' squared rotation angles (..., O)."""
        qpos, _ = S
        p, R = object_poses(self.scene, qpos)
        dq = qpos[..., self.act_q] - self.ref.ctrl[f]
        return {
            "keypoint": torch.linalg.vector_norm(fk - self.ref.keypoints[f], dim=-1),
            "joint": dq[..., self.arm].pow(2).mean(-1).sqrt(),
            "finger": dq[..., self.fingers].pow(2).mean(-1).sqrt(),
            "object_pos": torch.linalg.vector_norm(p - self.ref.obj_p[f], dim=-1),
            "object_ori_sq": rot_angle_sq(R, self.ref.obj_R[f]),
        }

    def reward(self, S, fk: torch.Tensor, f: torch.Tensor, a: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        """The tracking reward of reaching ``S`` at frame ``f`` with action ``a`` after ``a_prev``."""
        c, e = self.cfg, self.errors(S, fk, f)
        r = (
            c.w_keypoint * torch.exp(-e["keypoint"].pow(2).mean(-1) / c.keypoint_std**2)
            + c.w_joint * torch.exp(-e["joint"].pow(2) / c.joint_std**2)
            + c.w_object_pos * torch.exp(-e["object_pos"].pow(2) / c.object_pos_std**2).mean(-1)
            + c.w_object_ori * torch.exp(-e["object_ori_sq"] / c.object_ori_std**2).mean(-1)
        )
        cost = self.smooth_cost(a, a_prev)
        if cost is None:  # the task's own small term on the action's change
            r = r + c.w_action_rate * (a - a_prev).pow(2).mean(-1)
        else:  # --target_rate_w: the target-rate cost in its place, the one smoothness term of both algorithms
            r = r - cost
        return r * self.control_dt

    def smooth_cost(self, a: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor | None:
        """The smoothness cost of action ``a`` after ``a_prev`` (per step, before the control step's length), or None when it is off
        (``w_target_rate`` 0): the weight times the mean over the actuators of the policy's part of the target's change,
        scale (a - a_prev), over the actuator's kernel width, squared. A change of the width on every actuator costs the weight,
        and following the reference costs nothing. With it on, the reward carries it in the place of ``w_action_rate``'s term."""
        if not self.cfg.w_target_rate:
            return None
        d = a - a_prev if self.spread is None else (a - a_prev) @ self.spread.T  # (a mirrored pair: each actuator's own change)
        return self.cfg.w_target_rate * (self.rate_k * d).pow(2).mean(-1)

    def termination(self, S, fk: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        e = self.errors(S, fk, f)
        return (e["object_pos"].amax(-1) > self.cfg.term_object) | (e["keypoint"].amax(-1) > self.cfg.term_keypoint)

    def soft_termination(self, S, fk: torch.Tensor, f: torch.Tensor, width: float = 0.015) -> torch.Tensor:
        """The termination's probability with the thresholds as sigmoids, differentiable in the state."""
        e = self.errors(S, fk, f)
        alive = (1 - torch.sigmoid((e["object_pos"] - self.cfg.term_object) / width)).prod(-1) * (
            1 - torch.sigmoid((e["keypoint"] - self.cfg.term_keypoint) / width)).prod(-1)  # fmt: skip
        return 1 - alive

    def success(self, xpos: torch.Tensor, site_xpos: torch.Tensor, contacts: Contacts | None = None) -> torch.Tensor:
        """robosuite's success test of the task (``_check_success``, robots.robomimic_scenes) for each of N worlds (bool, N),
        from what it reads of the simulator after a control step: the bodies' and the sites' world positions (N, nbody, 3)
        and (N, nsite, 3), and for Transport the contact list (all of them as the physics' last step left them)."""
        kind = self.scene.success_kind
        if kind == "lift":  # (the body's id as a Python int: a tensor's would be read on the host, which the CUDA graph refuses)
            return xpos[:, self.scene.success_bodies[0], 2] > LIFT_TABLE_TOP + LIFT_HEIGHT
        if kind == "square":  # a nut on its own peg, released
            nut, peg = xpos[:, self.success_bodies], xpos[:, self.pegs]  # (N, 2, 3)
            on_peg = ((nut[..., :2] - peg[..., :2]).abs() < SQUARE_XY).all(-1) & (nut[..., 2] < SQUARE_TABLE_TOP + SQUARE_Z)
            dist = torch.linalg.vector_norm(site_xpos[:, self.grip_sites].unsqueeze(-3) - nut.unsqueeze(-2), dim=-1).amin(-1)  # the nearer grip site
            return (on_peg & (1 - torch.tanh(10.0 * dist) < SQUARE_REACH)).any(-1)
        if kind == "transport":  # each object's contact geoms touching its bin's base
            if contacts is None:
                raise ValueError("Transport's success test reads the simulator's contacts")
            g = torch.where(contacts.valid.unsqueeze(-1), contacts.geom.long(), -1)  # (the entries past the list's count: -1, no geom)
            g0, g1, world = g[:, 0], g[:, 1], contacts.world.long().clamp(0, xpos.shape[0] - 1)
            ok = torch.ones(xpos.shape[0], dtype=torch.bool, device=xpos.device)
            for mask, base in self.contact_pairs:
                hit = (mask[g0] & (g1 == base)) | (mask[g1] & (g0 == base))
                ok = ok & (torch.zeros(xpos.shape[0], device=xpos.device).index_add_(0, world, hit.float()) > 0)
            return ok
        raise NotImplementedError(f"success of {kind!r}")

    def final_state(self, S, fk: torch.Tensor | None = None) -> torch.Tensor:
        """ACT's tasks: the state test of the last stage as a function of the state (bool, ...; robots.aloha_scenes), which
        the evaluation reports beside ACT's reward and training's log as its success. ``fk``: the state's keypoints, if
        computed already."""
        p, R = object_poses(self.scene, S[0])
        kind = self.scene.success_kind
        if kind == "aloha_transfer":  # the cube off the table, at the left gripper's grasp point, the gripper closed on it
            fk = self.fk(S[0]) if fk is None else fk
            link, between = fk[..., 0, :], 0.5 * (fk[..., 1, :] + fk[..., 2, :])  # the left gripper's link, between its fingers' links
            grasp = link + GRASP_RATIO * (between - link)
            opening = S[0][..., self.left_fingers[0]] - S[0][..., self.left_fingers[1]]
            near = torch.linalg.vector_norm(p[..., 0, :] - grasp, dim=-1) < TRANSFER_REACH
            return (p[..., 0, 2] > TRANSFER_Z) & near & (opening < TRANSFER_OPENING)
        if kind == "aloha_insertion":  # the peg's centre in the socket's frame: its end at the pin's, within the opening
            rel = ((p[..., 0, :] - p[..., 1, :]).unsqueeze(-2) @ R[..., 1, :, :]).squeeze(-2)
            return (rel[..., 0].abs() < INSERTION_X) & (rel[..., 1:].abs().amax(-1) < INSERTION_LATERAL)
        raise NotImplementedError(f"a state test of {kind!r}")

    def staged_reward(self, touch: torch.Tensor) -> torch.Tensor:
        """ACT's reward of a state, 0 to 4 (..., long), from whether a pair of each of the scene's contact groups touches
        (..., G, bool; the groups of robots.aloha_scenes.CONTACTS, read off the simulator's contacts)."""
        kind, r = self.scene.success_kind, torch.zeros(touch.shape[:-1], dtype=torch.long, device=touch.device)
        if kind == "aloha_transfer":  # TransferCubeTask.get_reward
            left, right, table = touch.unbind(-1)
            for stage, met in enumerate((right, right & ~table, left, left & ~table), 1):
                r = torch.where(met, stage, r)
            return r
        if kind == "aloha_insertion":  # InsertionTask.get_reward
            left, right, peg_table, socket_table, peg_socket, pin = touch.unbind(-1)
            lifted = ~peg_table & ~socket_table
            for stage, met in enumerate((left & right, left & right & lifted, peg_socket & lifted, pin), 1):
                r = torch.where(met, stage, r)
            return r
        raise NotImplementedError(f"a staged reward of {kind!r}")

    def critic_features(self, S, fk: torch.Tensor, f: torch.Tensor, a_prev: torch.Tensor, goal_frames: int) -> torch.Tensor:
        return torch.cat((self.obs(S, fk, a_prev), self.goal(S, fk, f, goal_frames)), -1)
