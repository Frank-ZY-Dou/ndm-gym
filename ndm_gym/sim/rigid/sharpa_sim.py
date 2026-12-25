"""The KUKA arm, the Sharpa hand and a tool (robots.sharpa_scene) in N worlds on MuJoCo-Warp, for tool use
(tasks.sharpa_tool).

A control step (60 Hz) holds the 29 position targets for the physics steps of CONTROL_DT (4 at the scene's 1/240 s),
replayed as one CUDA graph. On a scene with the nail, the graph also sums, after each physics step, the normal force of
every contact between the tool's geoms and the nail's times the step: the control step's impulse on the nail (N s,
``impulse``), as ``benchmarks/sharpa_tool_use/strike.py`` measures it on the CPU.

Every world carries the task's state (``ts``, a tasks.sharpa_tool.ToolState), advanced with the step's transition. An
episode starts as SimToolReal's training does for a fixed start pose: the arm at its DexToolBench start
(``start_arm_higher``) and the hand open, each joint shifted uniformly by up to ``arm_noise`` and ``hand_noise`` rad; the tool at the task's start pose
raised by ``z_offset``, shifted uniformly by up to ``xy_noise`` in x and y and ``z_noise`` up; the targets at the joints.
It ends at a termination (tasks.sharpa_tool.ToolTask.termination), when every goal is reached, or after ``goal_timeout``
control steps without reaching a goal (SimToolReal's episode length, which a reached goal restarts). Ended worlds are
reset in the same step, by masked writes, without a host read. With ``stagger``, the first episodes time out after random
numbers of steps, so that the worlds do not reset together. ``reset(mask, noise=False, xy)`` starts worlds at the task's start
pose with no noise but the tool's given shifts in x and y (evaluation).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from .. import require_simulator

require_simulator(__name__, modules=("warp", "mujoco_warp"))

import mujoco_warp as mjw
import warp as wp

from ...robots.sharpa_scene import start_arm_higher
from ...tasks.sharpa_tool import CONTROL_DT, ToolState, ToolTask, unflatten_state


@wp.kernel
def _nail_impulse(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
                  efc_address: wp.array2d(dtype=int), efc_force: wp.array2d(dtype=float), is_tool: wp.array(dtype=int), nail: int,
                  dt: float, out: wp.array(dtype=float)):  # fmt: skip
    """Adds each tool-nail contact's normal force (its first constraint row: the scene's cone is elliptic) times dt to its
    world's impulse."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    g = geom[c]
    if g[0] < 0 or g[1] < 0:
        return
    hit = (g[0] == nail and is_tool[g[1]] == 1) or (g[1] == nail and is_tool[g[0]] == 1)
    if not hit:
        return
    adr = efc_address[c, 0]
    if adr < 0:
        return
    w = worldid[c]
    wp.atomic_add(out, w, efc_force[w, adr] * dt)


class SharpaSim:
    def __init__(self, model: mujoco.MjModel, task: ToolTask, start_pose, num_envs: int, device: str, nconmax: int = 96,
                 njmax: int = 768, goal_timeout: int = 600, z_offset: float = 0.03, xy_noise: float = 0.1, z_noise: float = 0.02,
                 arm_noise: float = 0.1, hand_noise: float = 0.1, stagger: bool = False):  # fmt: skip
        self.task, self.N, self.device, self.goal_timeout = task, num_envs, device, goal_timeout
        self.z_offset, self.xy_noise, self.z_noise, self.arm_noise, self.hand_noise = z_offset, xy_noise, z_noise, arm_noise, hand_noise
        self.substeps = round(CONTROL_DT / model.opt.timestep)
        if abs(self.substeps * model.opt.timestep - CONTROL_DT) > 1e-9:
            raise ValueError(f"the physics step {model.opt.timestep} does not divide the control step {CONTROL_DT}")
        if (model.nq, model.nv, model.nu) != (task.nq, task.nv, task.nu):
            raise ValueError("the model is not the task's scene")
        sc = task.scene
        self.q_start = torch.tensor(start_arm_higher(np.array(sc.home)[list(sc.act_q)]), dtype=torch.float32, device=device)
        self.tool_start = torch.as_tensor(start_pose, dtype=torch.float32, device=device)
        self.has_nail, self.dt = sc.nail_geom >= 0, float(model.opt.timestep)
        wp.config.quiet = True
        wp.init()
        with wp.ScopedDevice(device):
            self.model = mjw.put_model(model)
            if hasattr(mjw, "OverflowType") and hasattr(self.model.opt, "warn_overflow"):  # a capped line search ends early by design
                self.model.opt.warn_overflow &= ~int(mjw.OverflowType.LS_ITERATIONS)
            self.data = mjw.put_data(model, mujoco.MjData(model), nworld=num_envs, nconmax=nconmax, njmax=njmax)
            self.impulse_wp = wp.zeros(num_envs, dtype=float)
            is_tool = np.zeros(model.ngeom, dtype=np.int32)
            is_tool[list(sc.tool_geoms)] = 1
            self.is_tool = wp.array(is_tool, dtype=int)
            with wp.ScopedCapture() as capture:  # a control step's physics as one CUDA graph
                self.physics()
        self.graph = capture.graph
        self.qpos, self.qvel, self.ctrl = wp.to_torch(self.data.qpos), wp.to_torch(self.data.qvel), wp.to_torch(self.data.ctrl)
        self.warmstart = wp.to_torch(self.data.qacc_warmstart)
        self.impulse = wp.to_torch(self.impulse_wp)
        self.nacon = wp.to_torch(self.data.nacon)
        self.naconmax = self.data.contact.geom.shape[0]
        z = lambda dt=torch.long: torch.zeros(num_envs, dtype=dt, device=device)  # noqa: E731
        self.since, self.t = z(), z()  # steps since the last goal (or the start), and since the start
        self.ts = None
        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))
        if stagger:  # the first episodes time out after random numbers of steps
            self.since = torch.randint(0, goal_timeout, (num_envs,), device=device)

    def physics(self):
        """A control step's physics, with the nail's impulse summed over its physics steps."""
        with wp.ScopedDevice(self.device):
            self.impulse_wp.zero_()
            for _ in range(self.substeps):
                mjw.step(self.model, self.data)
                if self.has_nail:
                    c = self.data.contact
                    wp.launch(_nail_impulse, dim=c.geom.shape[0],
                              inputs=[self.data.nacon, c.geom, c.worldid, c.efc_address, self.data.efc.force, self.is_tool,
                                      self.task.scene.nail_geom, self.dt],
                              outputs=[self.impulse_wp])  # fmt: skip

    def _starts(self, n: int, noise: bool = True, xy: torch.Tensor | None = None):
        """``n`` episode starts: qpos, qvel, the targets (``xy``: (n, 2) shifts of the tool's start)."""
        dev, sc = self.device, self.task.scene
        q = self.q_start.expand(n, -1).clone()
        tool = self.tool_start.expand(n, -1).clone()
        tool[:, 2] += self.z_offset
        if xy is not None:
            tool[:, :2] += xy
        if noise:
            u = lambda k, s: s * (2 * torch.rand(n, k, device=dev) - 1)  # noqa: E731
            q[:, :7] += u(7, self.arm_noise)
            q[:, 7:] += u(q.shape[1] - 7, self.hand_noise)
            q = torch.maximum(torch.minimum(q, self.task.hi), self.task.lo)
            tool[:, :2] += u(2, self.xy_noise)
            tool[:, 2] += self.z_noise * torch.rand(n, device=dev)
        qpos = torch.zeros(n, sc.nq, device=dev)
        qpos[:, self.task.act_q] = q
        qpos[:, sc.tool_q : sc.tool_q + 7] = tool
        return qpos, torch.zeros(n, sc.nv, device=dev), q

    @torch.no_grad()
    def reset(self, mask: torch.Tensor, noise: bool = True, xy: torch.Tensor | None = None):
        """Start the worlds of ``mask`` (by masked writes: every world's start is drawn); ``noise=False``: at the task's start
        pose exactly, the tool shifted by ``xy`` (N, 2) if given."""
        qpos, qvel, u = self._starts(self.N, noise, xy)
        S = (qpos, qvel)
        ts0 = self.task.start_state(S, self.task.fk(qpos), u)
        m = mask.unsqueeze(-1)
        self.qpos.copy_(torch.where(m, qpos, self.qpos))
        self.qvel.copy_(torch.where(m, qvel, self.qvel))
        self.ctrl.copy_(torch.where(m, u, self.ctrl))
        self.warmstart.masked_fill_(m, 0.0)
        if self.ts is None:
            self.ts = ts0
        else:
            self.ts = ToolState(*(torch.where(mask.view(-1, *([1] * (a.dim() - 1))), a, b) for a, b in zip(ts0, self.ts, strict=True)))
        self.since, self.t = torch.where(mask, 0, self.since), torch.where(mask, 0, self.t)  # new tensors (step returns the old)

    @torch.no_grad()
    def state(self) -> torch.Tensor:
        """The flat state (N, nq + nv): MuJoCo's qpos and qvel."""
        return torch.cat((self.qpos, self.qvel), -1)

    def contact_overflow(self) -> bool:
        """Whether the last physics step found as many contacts as the list holds (a host read)."""
        return int(self.nacon[0]) >= self.naconmax

    @torch.no_grad()
    def step(self, u: torch.Tensor, reset: bool = True, fk=None):
        """Hold the targets ``u`` (N, nu) for one control step. Returns the next state, the reward, whether the episode
        terminated (also for a non-finite state), whether it ended, the goal reached at the step, the nail's impulse (N s)
        and the transition's measures with the goals reached, the lift and the steps since the start (``g``, ``lifted``, ``t``, before any
        reset); the
        task's state advances, and ended worlds are reset unless ``reset`` is False.
        The device is synchronized around the physics' graph, which runs on Warp's stream. ``fk``: the forward kinematics (None: the task's)."""
        task, fk = self.task, self.task.fk if fk is None else fk
        s = self.state()
        self.ctrl.copy_(u)
        torch.cuda.synchronize(self.device)
        wp.capture_launch(self.graph)
        wp.synchronize_device(self.device)
        s1 = self.state()
        bad = ~torch.isfinite(s1).all(-1)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        S1 = unflatten_state(s1, task.nq)
        fk1 = fk(S1[0])
        r, self.ts, reached, m = task.transition(S1, fk1, self.ts, u, self.impulse if self.has_nail else None)
        term = bad | task.termination(S1, fk1, self.ts)
        self.since = torch.where(reached, 0, self.since + 1)
        self.t = self.t + 1
        done = term | (self.ts.g >= task.num_goals) | (self.since >= self.goal_timeout)
        impulse = self.impulse.clone()
        m["g"], m["lifted"], m["t"] = self.ts.g, self.ts.lifted, self.t  # before the ended worlds' resets
        if reset:
            self.reset(done)
        return s1, r, term, done, reached, impulse, m
