"""50 Hz on-policy collection from the exported Wuji Hand 2 scene. GPU imports stay local."""

import json
import math

import numpy as np
import torch

from ..core.rotations import so3_exp
from ..tasks.wuji_reorientation import HandGeometry, contact_table, physical_state, policy_observation, position_target
from ..tasks.wuji_reorientation_reference import REVISION, check_file


def verify_scene(root):
    manifest = json.loads((root / "scene.json").read_text())
    if manifest["revision"] != REVISION or manifest["ctrl_dt"] != .02 or manifest["substeps"] != 2:
        raise ValueError("Expected the pinned 50 Hz Wuji scene")
    if manifest["mjcf"] != "scene.xml" or "scene.xml" not in manifest["files"]:
        raise ValueError("Missing scene.xml checksum")
    for name, sha in manifest["files"].items():
        check_file(root / name, sha)


def contact_flags(table, pairs, world, count, worlds):
    """Reduce the packed Warp contacts by world. Unused slots can contain stale or invalid IDs."""
    valid = torch.arange(len(pairs), device=pairs.device) < count
    i, j = pairs.long().masked_fill(~valid[:, None], 0).unbind(-1)
    labels = table[i, j] & valid[:, None]
    indices = world.long().masked_fill(~valid, 0)[:, None].expand_as(labels)
    flags = table.new_zeros((worlds, 32), dtype=torch.int32)
    return flags.scatter_reduce_(0, indices, labels.int(), reduce="amax").bool()


def transition_events(angle, height_delta, hold, step, limit):
    hold = torch.where(angle < .2, hold + 1, 0)
    drop = height_delta < -.15
    success = (hold >= 5) & ~drop
    return hold, success, drop, drop | ((step >= limit) & ~success)


def new_goals(rotation):
    """Sample a random axis and an angle from 90 to 180 degrees relative to the current grasp."""
    axis = torch.nn.functional.normalize(torch.randn_like(rotation[..., 0]), dim=-1)
    angle = (1 + torch.rand_like(axis[..., :1])) * (math.pi / 2)
    return so3_exp(axis * angle) @ rotation


def timeout_step(timestep, substeps):
    """Count control steps using the reference simulator's double-precision substep clock."""
    if not math.isfinite(timestep) or timestep <= 0 or substeps < 1:
        raise ValueError("Expected positive time increments")
    elapsed, steps = 0.0, 0
    while elapsed < 14.0:
        for _ in range(substeps):
            elapsed += timestep
        steps += 1
    return steps


class CubeCollector:
    """A successful goal changes the command only. Terminal transitions include the pre-reset state."""

    def __init__(self, scene, worlds):
        import mujoco

        self.device = torch.device("cuda:0")
        self.worlds, self.substeps = worlds, 2
        self.model = m = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
        self.data = d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        self.limit = timeout_step(m.opt.timestep, self.substeps)
        names = [f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]
        if ((m.nq, m.nv, m.nu) != (27, 26, 20) or m.opt.timestep != .01
                or [m.joint(i).name for i in range(20)] != ["robot/" + n for n in names]
                or not np.array_equal(m.actuator_trnid[:, 0], np.arange(20))
                or m.joint("object/cube_freejoint").qposadr[0] != 20):
            raise ValueError("Unexpected Hand 2 state layout or control frequency")

        def tensor(a):
            return torch.tensor(a, dtype=torch.float32, device=self.device)

        palm = d.body("robot/right_palm_link")
        origin, rotation = tensor(palm.xpos), tensor(palm.xmat.reshape(3, 3))
        tag = d.site("robot/right_wrist_tag")
        limits = tensor(m.jnt_range[:20])
        mid, span = limits.mean(-1), .45 * (limits[:, 1] - limits[:, 0])
        self.task = HandGeometry(tensor(m.key_ctrl[0]), mid - span, mid + span, origin, rotation,
                                 tensor(tag.xpos), tensor(tag.xmat.reshape(3, 3)), (tensor(d.qpos[20:23]) - origin) @ rotation,
                                 tensor(m.actuator_gainprm[:, 0]), -tensor(m.actuator_biasprm[:, 2]),
                                 tensor(m.actuator_forcerange[:, 1]))
        self.height = d.qpos[22].item()
        table, _ = contact_table([m.geom(i).name for i in range(m.ngeom)])
        self.lookup = torch.as_tensor(table, device=self.device)
        ids = [i for i in range(m.ngeom) if m.geom(i).name.startswith(("robot/", "object/"))
               and (m.geom_contype[i] or m.geom_conaffinity[i])]
        if len(ids) != 22 or m.geom(ids[-1]).name != "object/cube":
            raise ValueError("Unexpected Hand 2 friction layout")
        self.context = tensor(np.r_[m.geom_friction[ids].flatten(), np.ones(40), np.zeros(9)]).expand(worlds, -1)
        self.setup_warp(worlds)
        self.contacts = tuple(self.wp.to_torch(arr) for arr in (self.d.contact.geom, self.d.contact.worldid, self.d.nacon))
        self.launch(self.reset_masked)
        self.x = self.read_state()
        self.target = self.task.home.expand(worlds, -1)
        self.goal = new_goals(self.task.orientation(self.x))
        self.age = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.hold = torch.zeros_like(self.age)
        self.timer = torch.zeros_like(self.age)
        self.counts = torch.zeros(3, dtype=torch.long, device=self.device)
        frame = self.task.frame(self.x, self.goal, self.target, torch.zeros_like(self.target))
        self.obs, self.history = policy_observation(frame, None, self.age == 0)

    def setup_warp(self, worlds):
        import mujoco_warp as mjw
        import warp as wp

        self.wp = wp
        with wp.ScopedDevice("cuda:0"):
            self.stream = wp.stream_to_torch(wp.get_stream())
            m = mjw.put_model(self.model)
            d = mjw.put_data(self.model, self.data, nworld=worlds, nconmax=128, njmax=512)
            self.m, self.d = m, d
            self.q, self.v, self.ctrl = (wp.to_torch(x) for x in (d.qpos, d.qvel, d.ctrl))
            self.keys = wp.zeros(worlds, dtype=wp.int32)
            self.key_view = wp.to_torch(self.keys)
            mjw.forward(m, d)
            mjw.step(m, d)
            mjw.reset_data_keyframe(m, d, self.keys)
            wp.synchronize_device()
            with wp.ScopedCapture() as step:
                for _ in range(self.substeps):
                    mjw.step(m, d)
            with wp.ScopedCapture() as reset:
                mjw.reset_data_keyframe(m, d, self.keys)
            self.advance, self.reset_masked = step.graph, reset.graph
            self.overflow = wp.to_torch(d.overflow)
        self.bad_bits = torch.zeros_like(self.overflow)

    def launch(self, graph):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with self.wp.ScopedDevice("cuda:0"):
            self.wp.capture_launch(graph)
        current.wait_stream(self.stream)

    def check(self):
        from mujoco_warp._src.types import OverflowType

        bits = 0
        for flag in self.bad_bits.unique().tolist():
            bits |= int(flag)
        bits &= ~int(OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS)
        if bits:
            raise RuntimeError(f"MuJoCo Warp capacity overflow {OverflowType(bits)!r}")

    def read_state(self):
        return physical_state(self.q, self.v, self.task.origin, self.task.palm)

    @torch.no_grad()
    def step(self, raw):
        task = self.task
        u = position_target(raw, self.target, self.age, task.home, task.lower, task.upper)
        self.ctrl.copy_(u)
        self.launch(self.advance)
        self.bad_bits.bitwise_or_(self.overflow)
        successor = self.read_state()
        contact = contact_flags(self.lookup, *self.contacts, self.worlds)
        cosine = ((task.orientation(successor) * self.goal).sum((-2, -1)) - 1) * .5
        hold, success, drop, done = transition_events(cosine.clamp(-1, 1).acos(), self.q[:, 22] - self.height,
                                                      self.hold, self.timer + 1, self.limit)
        tr = dict(s=self.x, s1=successor, xi=self.context, u=u, contact=contact, previous=self.target, goal=self.goal,
                  history=self.history, ep_step=self.age, hold=self.hold, f=drop, done=done)
        self.counts.add_(torch.stack((success.sum(), drop.sum(), (done & ~drop).sum())))
        self.key_view.copy_(done.int() - 1)
        self.launch(self.reset_masked)
        self.x = self.read_state()
        self.target = torch.where(done[:, None], task.home, u)
        self.goal = torch.where((success | done)[:, None, None], new_goals(task.orientation(self.x)), self.goal)
        self.age = (self.age + 1).masked_fill(done, 0)
        self.hold = hold.masked_fill(success | done, 0)
        self.timer = (self.timer + 1).masked_fill(success | done, 0)
        frame = task.frame(self.x, self.goal, self.target, raw.masked_fill(done[:, None], 0))
        self.obs, self.history = policy_observation(frame, self.history, done)
        return tr
