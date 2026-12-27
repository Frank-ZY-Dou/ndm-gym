"""Batched policy observations and position targets for the fixed-base Wuji Hand 2 task."""

from dataclasses import dataclass
import re

import numpy as np
import torch

from ndm_gym.core.rotations import quat_to_mat

TASK = "wuji-hand2-reorientation"


def position_target(raw, previous, episode_step, home, lower, upper):
    """Map policy outputs to targets in checkpoint joint order at 50 Hz."""
    target = (home + 0.5 * raw.clamp(-1, 1)).clamp(lower, upper)
    return torch.where(episode_step[..., None] < 20, home, 0.3 * target + 0.7 * previous)


def observation_frame(joints, cube_pose, goal, previous_target, last_raw, lower, upper, tag_pos, tag_matrix):
    """The 69 observable values in a frame. Poses use world xyz and wxyz."""
    rotation = quat_to_mat(cube_pose[..., 3:]) @ quat_to_mat(goal).transpose(-1, -2)
    return _frame(joints, cube_pose[..., :3], rotation, previous_target, last_raw, lower, upper, tag_pos, tag_matrix)


def _frame(joints, xyz, rotation, previous_target, last_raw, lower, upper, tag_pos, tag_matrix):
    center = (upper + lower) * 0.5
    scale = (upper - lower) * 0.5 + 1e-6
    angles = ((joints - center) / scale).clamp(-1, 1)
    target = ((previous_target - center) / scale).clamp(-1, 1)
    position = (tag_matrix.transpose(-1, -2) @ (xyz - tag_pos).unsqueeze(-1)).squeeze(-1)
    return torch.cat((angles, angles - target, position, rotation[..., 1:, :].flatten(-2), last_raw), dim=-1)


def policy_observation(frame, history, reset):
    """Append a frame, backfill reset worlds, and flatten three frames within each observation term.

    history is (..., 3, 69). Pass None for the first step. A goal switch carries the history forward.
    """
    filled = frame.unsqueeze(-2).expand(*frame.shape[:-1], 3, 69)
    if history is None:
        history = filled
    else:
        shifted = torch.cat((history[..., 1:, :], frame.unsqueeze(-2)), dim=-2)
        history = torch.where(reset[..., None, None], filled, shifted)
    return flatten_history(history), history


def flatten_history(history):
    """The 207 values in the released policy input order."""
    terms = history.split((20, 20, 3, 6, 20), dim=-1)
    return torch.cat([term.flatten(-2) for term in terms], dim=-1)


def physical_state(qpos, qvel, origin, palm):
    """Convert the fixed-base MuJoCo free joint to palm-frame position, rotation and velocities."""
    rotation = palm.T @ quat_to_mat(qpos[..., 23:27])
    # MuJoCo free-joint translation is in world axes and angular velocity in body axes.
    omega = (rotation @ qvel[..., 23:26, None]).squeeze(-1)
    return torch.cat((qpos[..., :20], qvel[..., :20], (qpos[..., 20:23] - origin) @ palm,
                      rotation.flatten(-2), qvel[..., 20:23] @ palm, omega), -1)


def contact_table(names):
    """Map unordered geom pairs to tip, proximal, distal and self-contact flags."""
    cube = names.index("object/cube")
    palm = names.index("robot/right_palm_collision")
    finger = {}
    for i, name in enumerate(names):
        match = re.fullmatch(r"robot/right_finger([1-5])_(link[1-4]|tip_sensor)_col", name)
        if match:
            finger[i] = int(match[1]) - 1, match[2]
    if len(set(finger.values())) != 25 or len(finger) != 25:
        raise ValueError("Expected five finger geoms including the inactive link1 slot per finger")
    table = np.zeros((len(names), len(names), 32), dtype=np.bool_)
    table[palm, cube, 5] = True
    for slot, (geom, (digit, part)) in enumerate(finger.items()):
        if part in ("tip_sensor", "link4"):
            table[geom, cube, digit] = True
        table[geom, cube, 5 if part in ("link1", "link2") else 6] = True
        table[geom, [palm, *finger], 7 + slot] = True
    return table | table.transpose(1, 0, 2), [names[i].removeprefix("robot/") for i in finger]


@dataclass
class HandGeometry:
    """Fixed transforms and position servos shared by simulation and differentiable rollouts."""
    home: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    origin: torch.Tensor
    palm: torch.Tensor
    tag_pos: torch.Tensor
    tag_matrix: torch.Tensor
    rest: torch.Tensor
    kp: torch.Tensor
    kd: torch.Tensor
    effort: torch.Tensor

    def orientation(self, x):
        return self.palm @ x[..., 43:52].unflatten(-1, (3, 3))

    def frame(self, x, goal, u, raw):
        xyz = x[..., 40:43] @ self.palm.T + self.origin
        error = self.orientation(x) @ goal.transpose(-1, -2)
        return _frame(x[..., :20], xyz, error, u, raw, self.lower, self.upper, self.tag_pos, self.tag_matrix)

    def reward(self, x, goal, contact, raw, u, history, hold):
        """Smooth training objective in physical units. The official evaluator never uses it."""
        # The Frobenius inner product gives 1 + 2 cos(angle) for two rotations.
        cosine = ((self.orientation(x) * goal).sum((-2, -1)) - 1) * .5
        angle = torch.acos(cosine.clamp(-.99999, .99999))
        aligned = torch.sigmoid((.2 - angle) * 25)
        hold = (hold + 1).clamp(max=5) * aligned
        # Keep the cube in reach and penalize abrupt changes of the *raw* policy output.
        distance = (x[..., 40:43] - self.rest).norm(dim=-1)
        rate = raw - history[..., -1, -20:]
        accel = rate - history[..., -1, -20:] + history[..., -2, -20:]
        effort = (self.kp * (u - x[..., :20]) - self.kd * x[..., 20:40]) / self.effort
        grip = contact[..., :5].mean(-1) + contact[..., 6] * (1 - contact[..., 5])
        reward = (15 * (1 - (angle - .2).relu() / torch.pi) + 2 * hold + .5 * grip
                  - 500 * (distance - .035).relu() - contact[..., 7:].sum(-1)
                  - .2 * (x[..., :20] - self.home).square().sum(-1)
                  - (rate.square() + accel.square()).sum(-1) - 24 * effort.clamp(-1, 1).square().sum(-1))
        return reward * .02, hold
