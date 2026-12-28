"""Standalone MuJoCo Warp simulation of the exported Wuji Hand 2 pen task."""

import json
from contextlib import contextmanager

import numpy as np
import torch

from ..tasks.wuji_pen_spin import GROUP, JOINTS, axis, digest, features, residual
from ..worldmodels.mjcf import quat_conj, quat_mul
from .wuji_pen_spin import INDEX_SHA256, RECIPE_SHA256, REVISION


def load_scene(root, device):
    """Verify the self-contained bundle before compiling any referenced assets."""
    import mujoco

    meta = json.loads((root / "scene.json").read_text())
    expected = dict(
        format="wuji-pen-spin-v1", revision=REVISION, group=GROUP, control_hz=50, substeps=4, recipe_sha256=RECIPE_SHA256, index_sha256=INDEX_SHA256
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the pinned Wuji 50 Hz pen scene")
    files = meta["files"]
    for name in dict.fromkeys(("motion.npz", "scene.xml", *files)):
        path = root / name
        if name not in files or not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or digest(path) != files[name]:
            raise ValueError(f"Invalid scene checksum for {name}")
    if {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} != set(files) | {"scene.json"}:
        raise ValueError("Unexpected scene files")
    model = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
    if (
        (model.nq, model.nv, model.nu, model.nmocap) != (27, 26, 20, 1)
        or model.opt.timestep != 0.005
        or model.opt.iterations != 10
        or [model.joint(i).name for i in range(21)] != ["object/cube_freejoint", *("robot/" + j for j in JOINTS)]
        or list(model.actuator_trnid[:, 0]) != list(range(1, 21))
    ):
        raise ValueError("Unexpected pen model, servo order or timestep")
    with np.load(root / "motion.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    ends = data["ends"]
    if ends.dtype != np.int64 or ends.tolist() != [970, 1737, 2791, 3983, 4943, 5916, 6932, 7928, 8918]:
        raise ValueError("Unexpected multi-axis motion boundaries")
    n = int(ends[-1])
    for key, shape in dict(wrist=(7,), commands=(n, 89), pose=(n, 7), qpos=(n, 27), qvel=(n, 26)).items():
        values = data[key]
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} table")
    return model, {k: torch.as_tensor(v, device=device) for k, v in data.items()}


def wrist_state(q, v, wrist):
    """Express the pen in wrist coordinates. MuJoCo already uses body angular velocity."""
    inv = quat_conj(wrist[3:]).expand(len(q), 4)

    def rotate(x):
        t = 2 * torch.linalg.cross(inv[:, 1:], x)
        return x + inv[:, :1] * t + torch.linalg.cross(inv[:, 1:], t)

    pos = rotate(q[:, :3] - wrist[:3])
    return torch.cat((pos, quat_mul(inv, q[:, 3:7]), q[:, 7:]), -1), torch.cat((rotate(v[:, :3]), v[:, 3:]), -1)


def termination(pose, v, reference, training, world_pos):
    unstable = (world_pos.abs() > 3).any(1) | (v[:, :3].abs() > 80).any(1) | (v[:, 6:].abs() > 80).any(1)
    unstable |= ~torch.isfinite(pose).all(1) | ~torch.isfinite(v).all(1)
    if not training:
        return unstable, unstable
    center = (pose[:, :3] - reference[:, :3]).norm(dim=-1)
    cosine = (axis(pose) * axis(reference)).sum(-1)
    return unstable | (center > 0.05) | (cosine <= 0.5), unstable


class PenMotion:
    """Wuji's adaptive 0.5 s bins. Record survival in every traversed bin and failure in the last."""

    def __init__(self, data, worlds):
        self.commands, self.poses = data["commands"], data["pose"]
        self.ends = data["ends"]
        self.starts = torch.nn.functional.pad(self.ends[:-1], (1, 0))
        device = self.ends.device
        self.trajectory_ids = torch.zeros(worlds, device=device, dtype=torch.long)
        self.time_steps = torch.zeros_like(self.trajectory_ids)
        self.first = torch.zeros_like(self.time_steps)
        slots = self.ends - self.starts - 1
        bins = (slots + 24) // 25
        self.offset = bins.cumsum(0) - bins
        self.clips = torch.arange(len(bins), device=device).repeat_interleave(bins)
        self.lo = (torch.arange(len(self.clips), device=device) - self.offset[self.clips]) * 25
        self.width = (slots[self.clips] - self.lo).clamp_max(25)
        self.scores = torch.zeros_like(self.lo, dtype=torch.float32)
        self.counts = torch.zeros_like(self.scores)
        self.failures = torch.zeros_like(self.scores)
        self.ticks = 0

    @property
    def trajectory_starts(self):
        return self.starts[self.trajectory_ids]

    @property
    def trajectory_ends(self):
        return self.ends[self.trajectory_ids]

    @property
    def trajectory_lengths(self):
        return self.trajectory_ends - self.trajectory_starts

    @property
    def frames(self):
        return (self.trajectory_starts + self.time_steps.clamp_min(0)).minimum(self.trajectory_ends - 1)

    @property
    def joint_pos(self):
        return self.commands[self.frames, :20]

    @property
    def object_pose(self):
        return self.poses[self.frames]

    def probabilities(self):
        uniform = torch.full_like(self.scores, 1 / len(self.scores))
        total = self.scores.sum()
        return 0.2 * uniform + 0.8 * torch.where(total > 0, self.scores / total.clamp_min(1.0e-7), uniform)

    def sample(self, ids, training, rng):
        device = ids.device
        if training:
            b = torch.multinomial(self.probabilities(), len(ids), replacement=True, generator=rng)
            clip = self.clips[b]
            step = self.lo[b] + (torch.rand(len(ids), device=device, generator=rng) * self.width[b]).long()
            hold = torch.rand(len(ids), device=device, generator=rng) < 0.15
            held = hold.nonzero().flatten()
            step[held] = -torch.randint(25, 151, held.shape, device=device, generator=rng)
        else:
            clip = torch.randint(len(self.ends), (len(ids),), device=device, generator=rng)
            step = torch.full_like(ids, -50)
        self.set_start(ids, clip, step)
        return self.starts[clip] + step.clamp_min(0), step < 0

    def set_start(self, ids, clip, step):
        self.trajectory_ids[ids] = clip
        self.first[ids] = self.offset[clip] + step.clamp_min(0) // 25
        # Reset injects frame t, then the first observation commands t+1.
        self.time_steps[ids] = step + 1

    def finish(self, term, timeout, unstable):
        valid = ((term | timeout) & ~unstable).float()
        last = self.offset[self.trajectory_ids] + self.time_steps.clamp_min(0).minimum(self.trajectory_lengths - 2) // 25
        delta = self.counts.new_zeros(len(self.counts) + 1)
        delta.scatter_add_(0, self.first, valid)
        delta.scatter_add_(0, last + 1, -valid)
        self.counts.add_(delta[:-1].cumsum(0))
        self.failures.scatter_add_(0, last, term.float() * valid)

    def advance(self, term, timeout, unstable, training):
        # With manual resets, Wuji advances its clock and folds pending outcomes
        # into the sampler before the learner resets this step's finished worlds.
        self.time_steps += 1
        if training:
            self.ticks += 1
            if self.ticks == 40:
                self.update_scores()
            self.finish(term, timeout, unstable)

    def update_scores(self):
        decay = 0.99**self.counts
        self.scores.mul_(decay).add_((1 - decay) * self.failures / self.counts.clamp_min(1))
        self.counts.zero_()
        self.failures.zero_()
        self.ticks = 0


@contextmanager
def pen_contact_workspace(convex):
    """Reserve more EPA edges only while Warp allocates this task's CUDA graphs."""
    # The 3.11 and 3.15 allocators read this module constant at graph capture.
    # Hand/pen contacts can exceed 24 edges. The kernel uses the array's actual
    # width, independent of the per-world contact count and solver iterations.
    original = convex.MJ_MAX_EPAHORIZON
    try:
        convex.MJ_MAX_EPAHORIZON = max(original, 128)
        yield
    finally:
        convex.MJ_MAX_EPAHORIZON = original


class PenCollector:
    """Manual resets preserve each physical successor for the learner and evaluator."""

    def __init__(self, root, worlds, device, training):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        from mujoco_warp._src import collision_convex

        self.model, self.data = load_scene(root, device)
        self.scene_sha256 = digest(root / "scene.json")
        self.training = training
        self.device = device
        self.rng = torch.Generator(device=device)
        self.ids = torch.arange(worlds, device=device)
        self.motion = PenMotion(self.data, worlds)
        self.wrist = self.data["wrist"]
        self.pen = self.model.body("object/cube").id
        self.ema = torch.zeros((worlds, 20), device=device)
        self.previous = torch.zeros_like(self.ema)
        self.wp = wp
        cpu = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, cpu)
        with wp.ScopedDevice(device), pen_contact_workspace(collision_convex):
            self.stream = wp.stream_to_torch(wp.get_stream())
            self.m = m = mjw.put_model(self.model)
            # The pinned solver caps iterations at ten. Keep capacity warnings enabled.
            from mujoco_warp._src.types import OverflowType

            self.solver_flags = int(getattr(OverflowType, "ITERATIONS", 0) | getattr(OverflowType, "LS_ITERATIONS", 0))
            if type(m.opt.warn_overflow) is int:
                m.opt.warn_overflow &= ~self.solver_flags
            self.d = d = mjw.put_data(self.model, cpu, nworld=worlds, nconmax=192, njmax=4096)
            self.qpos, self.qvel, self.ctrl, self.mpos, self.mquat, self.pos, self.quat, self.overflow = (
                wp.to_torch(a) for a in (d.qpos, d.qvel, d.ctrl, d.mocap_pos, d.mocap_quat, d.xpos, d.xquat, d.overflow)
            )
            mask = wp.zeros(worlds, dtype=wp.bool)
            self.reset_mask = wp.to_torch(mask)
            self.mask = mask
            self.physics_state = [self.qpos, self.qvel, wp.to_torch(d.qacc), wp.to_torch(d.qacc_warmstart)]
            if self.model.nsensordata:
                self.physics_state.append(wp.to_torch(d.sensordata))
            mjw.forward(m, d)
            mjw.step(m, d)
            mjw.reset_data(m, d)
            wp.synchronize_device()
            with wp.ScopedCapture() as step:
                for _ in range(4):
                    mjw.step(m, d)
            with wp.ScopedCapture() as reset:
                mjw.reset_data(m, d, reset=mask)
            with wp.ScopedCapture() as forward:
                mjw.forward(m, d)
            self.advance, self.clear, self.forward = step.graph, reset.graph, forward.graph
        self.bad_bits = torch.zeros_like(self.overflow)

    def launch(self, graph):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with self.wp.ScopedDevice(self.device):
            self.wp.capture_launch(graph)
        current.wait_stream(self.stream)

    def state(self):
        return wrist_state(self.qpos, self.qvel, self.wrist)

    def observation(self):
        q, v = self.state()
        return {"policy": features(q, v, self.motion.commands[self.motion.frames], self.previous)}

    def reset(self, *, seed=None, env_ids=None):
        ids = self.ids if env_ids is None else env_ids
        if seed is not None:
            self.rng.manual_seed(seed)
        self.reset_mask.zero_()
        self.reset_mask[ids] = True
        self.launch(self.clear)
        frame, holding = self.motion.sample(ids, self.training, self.rng)
        self.qpos[ids] = self.data["qpos"][frame]
        self.qvel[ids] = self.data["qvel"][frame].masked_fill(holding[:, None], 0)
        self.mpos[ids, 0] = self.wrist[:3]
        self.mquat[ids, 0] = self.wrist[3:]
        self.previous[ids] = 0
        self.ema[ids] = 0
        self.launch(self.forward)
        self.bad_bits.bitwise_or_(self.overflow)
        return self.observation(), {}

    def step(self, raw):
        self.previous.copy_(raw)
        self.ema.copy_(residual(self.ema, raw))
        self.ctrl.copy_(self.motion.joint_pos + self.ema)
        self.launch(self.advance)
        self.bad_bits.bitwise_or_(self.overflow)
        # Like mjlab, termination sees the derived pose just before the last
        # integration. The returned observation and replay use the final state.
        delayed = torch.cat((self.pos[:, self.pen], self.quat[:, self.pen]), 1)
        pose, _ = wrist_state(delayed, self.qvel, self.wrist)
        term, bad = termination(pose, self.qvel, self.motion.object_pose, self.training, delayed[:, :3])
        bad |= ~torch.isfinite(torch.cat(self.physics_state, dim=1)).all(1)
        term |= bad
        timeout = self.motion.time_steps + 1 >= self.motion.trajectory_lengths
        self.motion.advance(term, timeout, bad, self.training)
        self.launch(self.forward)
        self.bad_bits.bitwise_or_(self.overflow)
        return self.observation(), None, term, timeout, {}

    def close(self):
        self.check_capacity()

    def check_capacity(self):
        from mujoco_warp._src.types import OverflowType

        bits = 0
        for value in self.bad_bits.unique().tolist():
            bits |= int(value)
        bits &= ~self.solver_flags
        if bits:
            raise RuntimeError(f"MuJoCo Warp capacity overflow {OverflowType(bits)!r}")
