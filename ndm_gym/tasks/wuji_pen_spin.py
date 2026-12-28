"""Fixed-wrist Wuji Hand 2 tracking of a freely moving pen at 50 Hz."""

import torch

TASK = "wuji-hand2-pen-spin"
GROUP = "03_continuous_multi_axis"
JOINTS = tuple(f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5))


def axis(q):
    """Directed shaft in the wrist frame. The pen free joint precedes the 20 hinges."""
    w, x, y, z = q[..., 3:7].unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1)


def motion_tables(motion):
    frames = motion._frames
    commands = torch.cat((frames["joint_pos"], motion._bounded_object_axis_points, frames["link_pos"].flatten(1)), -1)
    return commands, frames["object_pose"]


def reference_commands(table, start, end, step, lookahead):
    """Append reference changes only. Clamp after offsetting the signed hold phase."""
    current = table[start + step.clamp_min(0).minimum(end - start - 1)]
    if not lookahead:
        return current
    offsets = torch.arange(1, lookahead + 1, device=table.device)
    frame = start[..., None] + (step[..., None] + offsets).clamp_min(0)
    future = table[frame.minimum(end[..., None] - 1), :26]
    delta = future - current[..., None, :26]
    return torch.cat((current, delta.flatten(-2)), -1)


def features(q, v, command, previous):
    offset = 0.10 * axis(q)
    ends = torch.cat((q[..., :3] + offset, q[..., :3] - offset), -1)
    return torch.cat((command[..., :89], q[..., 7:], 0.25 * v[..., 6:], 0.15 * torch.tanh(ends / 0.15), previous, command[..., 89:]), -1)


def residual(last, raw):
    return 0.5 * last + 0.5 * (0.5 * raw).clamp(-0.6, 0.6)


def terms(q, pose, goal):
    # One unit of either pen cost at the evaluation boundary. Ignore axial roll.
    center = (q[..., :3] - pose[..., :3]).norm(dim=-1) / 0.05
    shaft = (axis(q) - axis(pose)).norm(dim=-1)
    joint = (q[..., 7:] - goal).abs().mean(-1)
    cost = torch.stack((center, shaft, joint), -1)
    death = torch.sigmoid(15 * (torch.maximum(center, shaft) - 1))
    reward = torch.exp(-3 * (center.square() + shaft.square()) - joint)
    return cost, death, reward


def digest(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
