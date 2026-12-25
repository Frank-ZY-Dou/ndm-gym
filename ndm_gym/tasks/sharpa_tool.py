"""Tool use with the KUKA arm and the left Sharpa hand (robots.sharpa_scene): move a free tool through a DexToolBench
sequence of goal poses, with SimToolReal's reward, goal advance and action (K. Kedia, T. G. W. Lum et al., SimToolReal,
arXiv:2602.16863; code tylerlum/simtoolreal, ``isaacsimenvs/tasks/simtoolreal``).

State tuple ``S = (qpos, qvel)``: the scene's whole generalized state, the arm's and the hand's 29 joints and the tool's
free joint (its angular velocity in its body's frame, as MuJoCo keeps it). The task's own state, ``ToolState``, is carried
beside it through the simulator's transitions and the world model's imagined rollouts alike, as the reference frame is in
the library's tracking tasks:

- ``u``: the previous position targets, which SimToolReal's action changes (``targets``);
- ``g``: the goal index, the number of goals reached (all of them: the goal count, ``num_goals``);
- ``near``: the steps near the current goal so far (a goal is reached after ``success_steps`` of them, not consecutive);
- ``best_kp`` and ``best_ft``: the closest the tool's keypoints have come to the current goal (their largest distance)
  and the fingertips to the tool, the best-so-far values of SimToolReal's progress terms;
- ``lifted``: whether the tool has been lifted, which switches the reward from approaching and lifting to keypoint
  progress;
- ``z0``: the tool's height at the episode's start;
- the strike's state (with a ``StrikeSpec``, below): ``v_down``, the striking point's downward speed at the state; ``hit``,
  the control steps in contact with the nail so far; ``strike_j`` and ``strike_v``, the current strike's impulse over its
  first ``strike_window`` steps and its speed at the start of its first; ``struck``, whether the current strike goal is
  struck.

The reward is SimToolReal's ``compute_rewards`` (``utils/reward_utils.py``), times ``reward_scale``: the fingertips'
progress toward the tool (before the lift), the tool's height and a one-time bonus at the lift threshold, the keypoints'
progress toward the goal (after the lift), a bonus per step near the goal, and L1 penalties on the arm's and the hand's
joint speeds. One difference: when a goal is reached, SimToolReal clears its best-so-far values to a sentinel that its
next step overwrites, so that step's progress is zero; here they are set at once to the values at the step that reached
the goal, against the new goal, so that the next step's progress is measured from there.

The action is SimToolReal's (``utils/action_utils.py``): for the arm, a change of the targets of at most
``dof_speed_scale`` dt per step, then a moving average with the previous targets; for the hand, absolute targets over
the joints' ranges, then a moving average. The arm's moving average is 1.0 in this study (SimToolReal: 0.1), so that a
strike can reach 1 m/s (``benchmarks/sharpa_tool_use``).

The strike (``StrikeSpec``; ``benchmarks/sharpa_tool_use/README.md``, "What the tool must deliver"; ``strike.py``'s rule).
The transition takes the step's impulse on the nail: the simulator's, or in imagination a model's. A strike starts at a step
with impulse after a step without; its impulse is the sum over its first ``strike_window`` steps, and its speed is the
striking point's downward speed at the start of its first step. It counts when it is at least ``v_min`` fast and ``j_min``
strong. A strike goal is struck when a strike counts while the goal index is the strike goal or the goal after it (the
rule's "starts between the goals before and after it", checked at the step that makes it count, at most ``strike_window - 1``
steps after its start); the goal after a strike goal is not near until then. The reward adds, while the strike goal is not
struck: the striking point's downward speed up to ``v_min`` within ``strike_zone`` of the nail's top, the impulse of a
strike at least ``v_min`` fast up to ``j_min``, and a bonus when it is struck.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn

from ..core.rotations import mat_to_6d, quat_to_mat
from ..robots.sharpa_scene import ARM_JOINTS, FINGERTIP_OFFSET, PALM_CENTER_OFFSET, SharpaScene, keypoint_offsets
from ..worldmodels.mjcf import MjcfLayout, MjcfWorldModel

CONTROL_DT = 1.0 / 60.0  # SimToolReal's control rate


def norm(x: torch.Tensor) -> torch.Tensor:
    """The Euclidean norm over the last axis, with a gradient that stays finite at zero (sqrt of the squares plus 1e-12)."""
    return (x.square().sum(-1) + 1e-12).sqrt()


def rotate(R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """R x for rotations (..., 3, 3) and vectors (..., 3), as elementwise products and a sum: compiled as 3 x 3 matrix
    products, the imagined step's gradient was not finite (torch 2.11's Inductor)."""
    return (R * x.unsqueeze(-2)).sum(-1)


def flatten_state(S) -> torch.Tensor:
    return torch.cat(S, -1)


def unflatten_state(x: torch.Tensor, nq: int):
    return x[..., :nq], x[..., nq:]


class ToolState(NamedTuple):
    """The task's state beside the scene's (the module's docstring), one entry per world: u (..., nu), g, near (...) long,
    best_kp (...), best_ft (..., 5), lifted (...) bool, z0 (...), v_down (...), hit (...) long, strike_j, strike_v (...),
    struck (...) bool."""

    u: torch.Tensor
    g: torch.Tensor
    near: torch.Tensor
    best_kp: torch.Tensor
    best_ft: torch.Tensor
    lifted: torch.Tensor
    z0: torch.Tensor
    v_down: torch.Tensor
    hit: torch.Tensor
    strike_j: torch.Tensor
    strike_v: torch.Tensor
    struck: torch.Tensor


@dataclass(frozen=True)
class StrikeSpec:
    """The strike's geometry and threshold in a scene with the nail (robots.sharpa_scene.striking_point, nail_top):
    the striking point in the tool's frame, the nail's top in the world, the strike goals' indices, J_min (N s)."""

    point: tuple[float, float, float]
    nail_top: tuple[float, float, float]
    goals: tuple[int, ...]
    j_min: float


class ToolKinematics(nn.Module):
    """The palm's and the fingertips' world positions (..., 6, 3) and rotations (..., 6, 3, 3) from qpos: MjcfWorldModel's
    forward kinematics on the scene's layout, without its network (as tasks.robomimic_tracking.SceneKinematics)."""

    fused = True
    _init_kinematics = MjcfWorldModel._init_kinematics
    _fk_lists = MjcfWorldModel._fk_lists
    body_poses = MjcfWorldModel.body_poses

    def __init__(self, lay: MjcfLayout, bodies: tuple[int, ...]):
        super().__init__()
        self._init_kinematics(lay)
        self.register_buffer("bodies", torch.tensor(bodies, dtype=torch.long), persistent=False)

    def forward(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        P, R = self.body_poses(qpos)
        return P[..., self.bodies, :], R[..., self.bodies, :, :]


@dataclass
class ToolCfg:
    """SimToolReal's reward scales (``RewardCfg``), its goal and termination settings (``TerminationCfg``), its action
    (``ActionCfg``, with this study's arm moving average), and the scale of the reward here."""

    keypoint_rew_scale: float = 200.0
    lifting_rew_scale: float = 20.0
    lifting_bonus: float = 300.0
    lifting_bonus_threshold: float = 0.15
    distance_delta_rew_scale: float = 50.0
    reach_goal_bonus: float = 1000.0
    kuka_actions_penalty_scale: float = 0.03
    hand_actions_penalty_scale: float = 0.003
    success_steps: int = 10  # DexToolBench's evaluation: 1
    fall_z: float = 0.1  # m, the tool's height below which the episode ends
    hand_far: float = 1.5  # m, a fingertip's distance from the tool beyond which it ends
    # this study's, for training only (not SimToolReal's): a lifted tool back within drop_margin of its start pose's height
    # (on the table) ends the episode, which otherwise runs out goal_timeout with the tool on the table (None: off)
    drop_margin: float | None = None  # m
    arm_moving_average: float = 1.0  # SimToolReal: 0.1 (benchmarks/sharpa_tool_use/README.md, "The arm's speed")
    hand_moving_average: float = 0.1
    dof_speed_scale: float = 1.5  # rad/s, the arm targets' largest speed
    reward_scale: float = 0.01  # a step near the goal earns reach_goal_bonus / success_steps * reward_scale = 1
    # the strike (with a StrikeSpec): strike.py's rule, and the reward's terms, on SimToolReal's scale before reward_scale
    # (not tuned: a strike's impulse and bonus together are worth four steps near a goal)
    v_min: float = 1.0  # m/s
    strike_window: int = 2  # control steps
    strike_zone: float = 0.1  # m, the striking point's distance from the nail's top within which its speed is rewarded
    strike_speed_w: float = 20.0  # per step, at v_min
    strike_impulse_w: float = 200.0  # for J_min
    strike_bonus: float = 200.0
    strike_gate: bool = True  # the goal after a strike goal waits for the strike (off: the strike in the reward alone)


class ToolTask:
    """The task of one tool and one goal sequence in one scene. ``goals``: (G, 7) poses, position and w-first quaternion.
    ``tolerance``: a goal is near when the keypoints' largest distance to it is at most tolerance x KEYPOINT_SCALE (1.5);
    a tensor of the task (``tol``), which a curriculum may lower in place."""

    NUM_TIPS = 5

    def __init__(self, scene: SharpaScene, kin: ToolKinematics, goals, cfg: ToolCfg | None = None, tolerance: float = 0.075,
                 device: str = "cpu", strike: StrikeSpec | None = None, start_z: float | None = None):  # fmt: skip
        from ..robots.sharpa_scene import KEYPOINT_SCALE

        cfg = ToolCfg() if cfg is None else cfg
        if cfg.drop_margin is not None and start_z is None:
            raise ValueError("ToolCfg.drop_margin needs the start pose's height (start_z)")
        self.start_z = start_z  # the task's start pose's height (m), which ToolCfg.drop_margin reads
        self.scene, self.kin, self.cfg, self.device, self.strike = scene, kin, cfg, device, strike
        long = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
        f32 = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.nq, self.nv, self.nu = scene.nq, scene.nv, scene.nu
        self.state_dim = scene.nq + scene.nv
        self.act_q, self.act_d = long(scene.act_q), long(scene.act_d)
        self.arm_d, self.hand_d = self.act_d[:ARM_JOINTS], self.act_d[ARM_JOINTS:]
        self.lo, self.hi = f32(scene.lo), f32(scene.hi)
        self.tq, self.td = scene.tool_q, scene.tool_d
        self.kp_local = f32(keypoint_offsets())  # (4, 3)
        self.palm_offset, self.tip_offset = f32(PALM_CENTER_OFFSET), f32(FINGERTIP_OFFSET)
        self.keypoint_scale = KEYPOINT_SCALE
        self.tol = torch.tensor(float(tolerance), device=device)
        goals = torch.as_tensor(goals, dtype=torch.float32, device=device)
        self.num_goals = goals.shape[0]
        self.goal_pose = torch.cat((goals, goals[-1:]), 0)  # (G + 1, 7): past the last goal, the last
        self.goal_kp = self.keypoints(self.goal_pose[:, :3], quat_to_mat(self.goal_pose[:, 3:]))  # (G + 1, 4, 3)
        # the strike: is_strike[g], goal g is a strike goal; gated[g], the goal before g is (g is not near until struck);
        # in_seg[g], either (a strike then counts for the strike goal); without a StrikeSpec, none
        pad = torch.zeros(self.num_goals + 2, dtype=torch.bool, device=device)  # pad[g + 1]: goal g is a strike goal
        if strike is not None:
            if not strike.goals or max(strike.goals) >= self.num_goals or min(strike.goals) < 0 or strike.j_min <= 0:
                raise ValueError(f"strike goals within the task's {self.num_goals} goals and J_min > 0, got {strike}")
            pad[[g + 1 for g in strike.goals]] = True
        self.is_strike, self.gated = pad[1:], pad[:-1]  # (G + 1,), indexed by g
        self.in_seg = self.is_strike | self.gated
        self.strike_point = f32(strike.point if strike is not None else (0.0, 0.0, 0.0))
        self.nail_top = f32(strike.nail_top if strike is not None else (0.0, 0.0, 0.0))
        self.j_min = float(strike.j_min) if strike is not None else 1.0
        self.obs_dim = 3 * self.nu + 3 + 6 + 3 + 6 + 3 + 3 + 3 * self.NUM_TIPS + 12 + 1 + 1 + self.NUM_TIPS + 1 + 1 + 1 + (7 if strike else 0)
        self.goal_frame_dim = 12
        self.max_step_reward = cfg.reach_goal_bonus / cfg.success_steps * cfg.reward_scale  # a step near the goal

    # ------------------------------------------------------------------ geometry
    def fk(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kin(qpos)

    def keypoints(self, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """The keypoints (..., 4, 3) of a tool at ``p`` (..., 3) with rotation ``R`` (..., 3, 3)."""
        return p.unsqueeze(-2) + rotate(R.unsqueeze(-3), self.kp_local)

    def tool(self, S) -> tuple[torch.Tensor, ...]:
        """The tool's position, rotation, and linear and angular velocity, both in the world frame."""
        qpos, qvel = S
        p, R = qpos[..., self.tq : self.tq + 3], quat_to_mat(qpos[..., self.tq + 3 : self.tq + 7])
        v, w = qvel[..., self.td : self.td + 3], rotate(R, qvel[..., self.td + 3 : self.td + 6])
        return p, R, v, w

    def striking(self, S) -> tuple[torch.Tensor, torch.Tensor]:
        """The striking point's position about the nail's top (..., 3) and its downward speed (...)."""
        p, R, v, w = self.tool(S)
        arm = rotate(R, self.strike_point)
        return p + arm - self.nail_top, -(v[..., 2] + w[..., 0] * arm[..., 1] - w[..., 1] * arm[..., 0])

    def measures(self, S, fk, g: torch.Tensor) -> dict[str, torch.Tensor]:
        """What the reward and the terminations read: the tool's position, its keypoints, their largest distance to goal
        ``g``'s (kp_dist), the fingertips' distances to the tool (ft_dist, from the phalanges' origins as SimToolReal's), the
        striking point about the nail's top (sp) and its downward speed (v_down)."""
        P, _ = fk
        p, R, _, _ = self.tool(S)
        kp = self.keypoints(p, R)
        sp, v_down = self.striking(S)
        return {"p": p, "kp": kp, "kp_dist": norm(kp - self.goal_kp[g]).amax(-1),
                "ft_dist": norm(P[..., 1:, :] - p.unsqueeze(-2)), "sp": sp, "v_down": v_down}  # fmt: skip

    # ------------------------------------------------------------------ action
    def targets(self, a: torch.Tensor, u_prev: torch.Tensor) -> torch.Tensor:
        """The position targets of action ``a`` in [-1, 1] after the targets ``u_prev`` (SimToolReal's apply_action_pipeline)."""
        c, n = self.cfg, ARM_JOINTS
        lo, hi = self.lo, self.hi
        arm = torch.clamp(u_prev[..., :n] + c.dof_speed_scale * CONTROL_DT * a[..., :n], lo[:n], hi[:n])
        arm = torch.clamp(c.arm_moving_average * arm + (1 - c.arm_moving_average) * u_prev[..., :n], lo[:n], hi[:n])
        hand = lo[n:] + 0.5 * (a[..., n:] + 1) * (hi[n:] - lo[n:])
        hand = torch.clamp(c.hand_moving_average * hand + (1 - c.hand_moving_average) * u_prev[..., n:], lo[n:], hi[n:])
        return torch.cat((arm, hand), -1)

    # ------------------------------------------------------------------ the task's state
    def start_state(self, S, fk, u: torch.Tensor) -> ToolState:
        """The task's state at an episode's start ``S`` with the targets ``u``: the first goal, nothing lifted, the
        best-so-far values at the start's."""
        g = torch.zeros(u.shape[:-1], dtype=torch.long, device=u.device)
        m = self.measures(S, fk, g)
        zero, no = torch.zeros_like(m["v_down"]), torch.zeros_like(g, dtype=torch.bool)
        return ToolState(u, g, torch.zeros_like(g), m["kp_dist"], m["ft_dist"], no, m["p"][..., 2], m["v_down"], torch.zeros_like(g), zero, zero, no)

    def transition(self, S1, fk1, ts: ToolState, u: torch.Tensor, impulse: torch.Tensor | None = None):
        """The reward of reaching ``S1`` with the targets ``u`` from a state whose task state was ``ts``, and the task state
        at ``S1``. ``impulse`` (...): the step's impulse on the nail (N s; None: none). Returns (reward (...), the next
        ToolState, the goal reached at this step (...) bool, the measures)."""
        c = self.cfg
        m = self.measures(S1, fk1, ts.g)
        # the strike (the module's docstring): a strike starts at a step with impulse after one without
        j = torch.zeros_like(m["v_down"]) if impulse is None else impulse
        contact = j > 0
        start = contact & (ts.hit == 0)
        window = contact & (ts.hit < c.strike_window)
        j_before = torch.where(start, 0.0, ts.strike_j)
        strike_v = torch.where(start, ts.v_down, ts.strike_v)
        strike_j = j_before + torch.where(window, j, 0.0)
        seg = self.in_seg[ts.g] & ~ts.struck  # a strike goal, or the goal after it, not yet struck
        fast = strike_v >= c.v_min
        struck_now = seg & window & fast & (strike_j >= self.j_min)
        struck = ts.struck | struck_now
        z_lift = 0.05 + m["p"][..., 2] - ts.z0
        lifted = (z_lift > c.lifting_bonus_threshold) | ts.lifted
        lift_rew = torch.clamp(z_lift, 0.0, 0.5) * (~lifted).float() * c.lifting_rew_scale
        lift_bonus = c.lifting_bonus * (lifted & ~ts.lifted).float()
        ft_rew = torch.clamp(ts.best_ft - m["ft_dist"], 0.0, 10.0).sum(-1) * (~lifted).float() * c.distance_delta_rew_scale
        best_ft = torch.minimum(ts.best_ft, m["ft_dist"])
        kp_rew = torch.clamp(ts.best_kp - m["kp_dist"], 0.0, 100.0) * lifted.float() * c.keypoint_rew_scale
        best_kp = torch.minimum(ts.best_kp, m["kp_dist"])
        qvel = S1[1]
        pen = c.kuka_actions_penalty_scale * qvel[..., self.arm_d].abs().sum(-1) + c.hand_actions_penalty_scale * qvel[..., self.hand_d].abs().sum(-1)
        near_goal = (m["kp_dist"] <= self.tol * self.keypoint_scale) & (ts.g < self.num_goals) & ~(self.gated[ts.g] & ~struck & c.strike_gate)
        near = ts.near + near_goal.long()
        bonus = near_goal.float() * (c.reach_goal_bonus / c.success_steps)
        reached = near >= c.success_steps
        zone = seg & (norm(m["sp"]) <= c.strike_zone)
        strike_rew = (c.strike_speed_w * zone.float() * torch.clamp(m["v_down"], 0.0, c.v_min) / c.v_min
                      + c.strike_impulse_w * (seg & window & fast).float() * torch.clamp(torch.minimum(j, self.j_min - j_before), min=0.0) / self.j_min
                      + c.strike_bonus * struck_now.float()) if self.strike is not None else 0.0  # fmt: skip
        r = (lift_rew + lift_bonus + ft_rew + kp_rew - pen + bonus + strike_rew) * c.reward_scale
        g = ts.g + reached.long()
        # a reached goal: the next one's trackers from this step's values; the strike goal's flag kept into the goal after it
        kp_new = norm(m["kp"] - self.goal_kp[g]).amax(-1)
        struck = struck & self.in_seg[g] & (~reached | self.gated[g])
        ts1 = ToolState(u, g, torch.where(reached, 0, near), torch.where(reached, kp_new, best_kp),
                        torch.where(reached.unsqueeze(-1), m["ft_dist"], best_ft), lifted, ts.z0, m["v_down"],
                        torch.where(contact, ts.hit + 1, 0), strike_j, strike_v, struck)  # fmt: skip
        m["z_lift"], m["near_goal"], m["struck_now"], m["zone"], m["seg"] = z_lift, near_goal, struck_now, zone, seg
        return r, ts1, reached, m

    def termination(self, S, fk, ts: ToolState | None = None) -> torch.Tensor:
        """SimToolReal's: the tool below ``fall_z``, or a fingertip farther than ``hand_far`` from it; with
        ``ToolCfg.drop_margin`` and the task's state ``ts`` at ``S``, also a lifted tool back on the table (``dropped``)."""
        P, _ = fk
        p = S[0][..., self.tq : self.tq + 3]
        far = norm(P[..., 1:, :] - p.unsqueeze(-2)).amax(-1)
        term = (p[..., 2] < self.cfg.fall_z) | (far > self.cfg.hand_far)
        if self.cfg.drop_margin is not None and ts is not None:
            term = term | (ts.lifted & (p[..., 2] < self.start_z + self.cfg.drop_margin))
        return term

    def soft_termination(self, S, fk, ts: ToolState | None = None, width: float = 0.02) -> torch.Tensor:
        """The termination's probability with its thresholds as sigmoids, differentiable in the state."""
        P, _ = fk
        p = S[0][..., self.tq : self.tq + 3]
        far = norm(P[..., 1:, :] - p.unsqueeze(-2)).amax(-1)
        alive = (1 - torch.sigmoid((self.cfg.fall_z - p[..., 2]) / width)) * (1 - torch.sigmoid((far - self.cfg.hand_far) / width))
        if self.cfg.drop_margin is not None and ts is not None:
            alive = alive * (1 - ts.lifted.float() * torch.sigmoid((self.start_z + self.cfg.drop_margin - p[..., 2]) / width))
        return 1 - alive

    # ------------------------------------------------------------------ the policy's inputs
    def obs(self, S, fk, ts: ToolState) -> torch.Tensor:
        """After SimToolReal's obsList: the joints (scaled to their ranges), their speeds, the previous targets, the palm's
        centre and rotation, the tool's position, rotation and velocities, the fingertips' pads and the keypoints about the
        palm, and the task's state (lifted, the best-so-far values, the steps near the goal, the goals reached, the lift)."""
        qpos, qvel = S
        P, R = fk
        span = self.hi - self.lo
        palm = P[..., 0, :] + rotate(R[..., 0, :, :], self.palm_offset)
        tips = P[..., 1:, :] + rotate(R[..., 1:, :, :], self.tip_offset)
        p, Rt, v, w = self.tool(S)
        kp = self.keypoints(p, Rt)
        c = self.cfg
        return torch.cat((2 * (qpos[..., self.act_q] - self.lo) / span - 1, 0.1 * qvel[..., self.act_d], 2 * (ts.u - self.lo) / span - 1,
                          palm, mat_to_6d(R[..., 0, :, :]), p, mat_to_6d(Rt), v, 0.1 * w, (tips - palm.unsqueeze(-2)).flatten(-2),
                          (kp - palm.unsqueeze(-2)).flatten(-2), ts.lifted.float().unsqueeze(-1), ts.best_kp.unsqueeze(-1), ts.best_ft,
                          (ts.near.float() / c.success_steps).unsqueeze(-1), (ts.g.float() / self.num_goals).unsqueeze(-1),
                          (0.05 + p[..., 2] - ts.z0).unsqueeze(-1), *self._strike_obs(S, ts)), -1)  # fmt: skip

    def _strike_obs(self, S, ts: ToolState) -> tuple[torch.Tensor, ...]:
        """With a StrikeSpec: the striking point about the nail's top, its downward speed, whether the goal is a strike
        goal's segment and whether it is struck."""
        if self.strike is None:
            return ()
        sp, v_down = self.striking(S)
        f = lambda x: x.float().unsqueeze(-1)  # noqa: E731
        return sp, f(v_down), f(self.is_strike[ts.g]), f(self.gated[ts.g]), f(ts.struck)

    def goal(self, S, fk, ts: ToolState, goal_frames: int) -> torch.Tensor:
        """The current goal's keypoints and the next ``goal_frames - 1`` goals' about the tool's keypoints (SimToolReal's
        keypoints_rel_goal, with the goals after it)."""
        p, R, _, _ = self.tool(S)
        kp = self.keypoints(p, R)
        return torch.cat([(self.goal_kp[torch.clamp(ts.g + k, max=self.num_goals)] - kp).flatten(-2) for k in range(goal_frames)], -1)

    def critic_features(self, S, fk, ts: ToolState, goal_frames: int) -> torch.Tensor:
        return torch.cat((self.obs(S, fk, ts), self.goal(S, fk, ts, goal_frames)), -1)

    # ------------------------------------------------------------------ SuperTrack's errors
    ST_TERMS = ("fingertips", "lift", "keypoints", "arm_speed", "hand_speed", "strike_speed", "strike_impulse")

    def st_weights(self) -> torch.Tensor:
        """SuperTrack's weight of each error (ST_TERMS), SimToolReal's reward scale of the matching term (the strike's:
        its reward's, zero without a StrikeSpec)."""
        c, on = self.cfg, float(self.strike is not None)
        return torch.tensor([c.distance_delta_rew_scale, c.lifting_rew_scale, c.keypoint_rew_scale, c.kuka_actions_penalty_scale,
                             c.hand_actions_penalty_scale, on * c.strike_speed_w, on * c.strike_impulse_w], device=self.device)  # fmt: skip

    def st_errors(self, S1, ts1: ToolState, m: dict, impulse: torch.Tensor | None = None) -> torch.Tensor:
        """SuperTrack's errors at ``S1`` (..., ST_TERMS), the differentiable versions of SimToolReal's terms (README: "The
        world-model methods' objective"): before the lift, the fingertips' summed distances to the tool and the tool's
        height below the lift threshold; after it, the keypoints' largest distance to the goal; always, the arm's and the
        hand's summed joint speeds; while a strike goal is not struck and the striking point is within ``strike_zone`` of
        the nail, its speed's shortfall below v_min and the step's impulse's (``impulse``, a model's) below J_min, each as
        a fraction. ``m``: ``transition``'s measures at ``S1``; ``ts1``: the task state there."""
        c = self.cfg
        before = (~ts1.lifted).float()
        qvel = S1[1]
        short = torch.relu(c.lifting_bonus_threshold - m["z_lift"])
        zone = m["zone"].float()
        j = torch.zeros_like(short) if impulse is None else impulse
        return torch.stack((before * m["ft_dist"].sum(-1), before * short, (1 - before) * m["kp_dist"],
                            qvel[..., self.arm_d].abs().sum(-1), qvel[..., self.hand_d].abs().sum(-1),
                            zone * torch.relu(c.v_min - m["v_down"]) / c.v_min, zone * torch.relu(self.j_min - j) / self.j_min), -1)  # fmt: skip
