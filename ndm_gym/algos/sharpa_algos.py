"""SuperTrack and SuperMimic for tool use with the KUKA arm and the Sharpa hand (tasks.sharpa_tool), as manipulation
demonstration tracking has them (algos.robomimic_algos): both fit the scene's generalized-coordinate world model
(worldmodels.mjcf.MjcfWorldModel, over one 60 Hz control step) on k-step windows of simulator transitions, and train the
policy through imagined rollouts of the frozen world model from replayed states. The task's state (tasks.sharpa_tool.ToolState:
the previous targets, the goal index, the best-so-far values, the lift) is replayed with the state and carried through the
rollouts by the task's own transition, so that the goal advances in imagination as it does in the simulator.

SuperTrack (``SharpaSuperTrack``): the acceleration world model; the policy minimizes, over the imagined window, the task's
differentiable errors (ToolTask.st_errors: before the lift, the fingertips' distances to the tool and the height still to
lift; after it, the keypoints' largest distance to the goal; the joint speeds), each weighted by SimToolReal's reward scale
of the matching term; plus the failure penalty on the task's soft termination (``--st_fail_w``) and the regularizer on the
actions (``--st_reg``). ``--st_imag_noise`` adds Gaussian noise to the imagined actions. No reward, no critic.

SuperMimic (``SharpaSuperMimic``): the increment world model; the policy maximizes the imagined return of SimToolReal's
reward with a soft survival weight and a critic beyond the horizon. SimToolReal's reward is not bounded (its joint-speed
penalty, and its progress terms on a jump of the tool), and an imagined state far from any the world model has seen can
earn any reward; the critic then bootstraps on it without bound. Each imagined step's reward is clipped to
``REWARD_CLIP`` steps near the goal either way (which holds the lift bonus, 3 of them), and the critic's values and targets
to the discounted sum of that. ``--bptt_decay lam`` scales the gradient through the imagined state by lam at every step.

The strike (``--strike``; tasks.sharpa_tool.StrikeSpec): the task's transition takes each step's impulse on the nail. In
imagination it is ``ImpulseModel``'s, fit beside the world model on the replay's transitions with the simulator's impulse;
SuperMimic's reward and SuperTrack's errors then carry the strike's terms through it."""

from __future__ import annotations

import dataclasses

import torch
import torch.nn as nn

from ..buffer import ReplayBuffer
from ..policies.critic import Critic
from ..policies.robomimic_policy import RobomimicPolicy
from ..core.rotations import mat_to_6d
from ..tasks.sharpa_tool import CONTROL_DT, ToolState, ToolTask, rotate, unflatten_state
from ..worldmodels.mjcf import MjcfLayout, MjcfWorldModel, mean_velocity_lead
from .common import set_requires_grad
from .hand_fast import finite_step, optimizer, survive

WINDOW_KEYS = ("s", "s1", "u", "done")
REWARD_CLIP = 5.0  # SuperMimic: an imagined step's reward within this many steps near the goal (ToolTask.max_step_reward) either way
START_KEYS = ("u_prev", *ToolState._fields[1:])  # the task's state before a step, ToolState's order
# the log's sums over a row's collection steps: the reward, the steps, the ended and terminated episodes, the goals reached
# at the steps, the ended episodes' goals, lifts and steps, the nail's impulse and the steps with impulse on it
# and the strike goals struck
ACC_KEYS = ("r", "steps", "done", "term", "reached", "ep_goals", "ep_lifted", "ep_len", "impulse", "hit_steps", "struck")
IMPULSE_BATCH = 8192  # ImpulseModel's transitions per update


def replay_fields(task: ToolTask) -> dict:
    """A transition: the state, the position targets ``u``, the next state, the task's state before the step, the episode's
    end after it, the nail's impulse over the step."""
    f32, long = torch.float32, torch.long
    return {"s": (task.state_dim, f32), "s1": (task.state_dim, f32), "u": (task.nu, f32), "u_prev": (task.nu, f32), "g": ((), long),
            "near": ((), long), "best_kp": ((), f32), "best_ft": ((task.NUM_TIPS,), f32), "lifted": ((), torch.bool), "z0": ((), f32),
            "v_down": ((), f32), "hit": ((), long), "strike_j": ((), f32), "strike_v": ((), f32), "struck": ((), torch.bool),
            "done": ((), torch.bool), "impulse": ((), f32)}  # fmt: skip


class ImpulseModel(nn.Module):
    """The impulse on the nail over a control step from the states before and after it (N s): whether the tool touches
    the nail (a logit) and, where it does, how hard (J_min times a softplus). Its inputs, per state: the striking point
    about the nail's top, its velocity, the tool's angular velocity and rotation (the world frame). The impulse is zero
    where the logit is negative, so that a strike's start is a step with impulse after one without, as in the simulator;
    its gradient flows through the magnitude where it is not. Fit on the replay's transitions with the simulator's
    impulse: the contact as a classification with the two classes weighted alike, the magnitude on the steps in contact."""

    IN = 15

    def __init__(self, task: ToolTask, hidden: int = 256):
        super().__init__()
        self.task = (task,)  # not a submodule
        self.j_min = task.j_min
        self.net = nn.Sequential(nn.Linear(2 * self.IN, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def features(self, S) -> torch.Tensor:
        task = self.task[0]
        _, R, v, w = task.tool(S)
        sp, _ = task.striking(S)
        vel = v + torch.linalg.cross(w, rotate(R, task.strike_point))
        return torch.cat((10 * sp, vel, 0.1 * w, mat_to_6d(R)), -1)

    def raw(self, S0, S1) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.net(torch.cat((self.features(S0), self.features(S1)), -1))
        return y[..., 0], y[..., 1]

    def forward(self, S0, S1) -> torch.Tensor:
        logit, mag = self.raw(S0, S1)
        return torch.where(logit > 0, self.j_min * nn.functional.softplus(mag), 0.0)

    def loss(self, S0, S1, j: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The fit's loss on transitions with impulses ``j``, and (recall, false-positive rate, mean absolute error on the
        steps in contact in units of J_min) for the log."""
        logit, mag = self.raw(S0, S1)
        hit = j > 0
        n_hit = hit.sum().clamp(min=1)
        n_miss = (~hit).sum().clamp(min=1)
        bce = nn.functional.binary_cross_entropy_with_logits(logit, hit.float(), reduction="none")
        cls = (bce * hit).sum() / n_hit + (bce * ~hit).sum() / n_miss
        pred = self.j_min * nn.functional.softplus(mag)
        reg = (((pred - j) / self.j_min).square() * hit).sum() / n_hit
        with torch.no_grad():
            on = logit > 0
            stats = torch.stack(((on & hit).sum() / n_hit, (on & ~hit).sum() / n_miss, ((pred - j).abs() / self.j_min * hit).sum() / n_hit))
        return cls + reg, stats


def world_model(model, args, kind: str, substeps: int) -> MjcfWorldModel:
    """The scene's world model over one control step (``model``: the compiled scene)."""
    lay = dataclasses.replace(MjcfLayout.from_model(model), dt=CONTROL_DT)
    lead = {"pos_lead": mean_velocity_lead(model, substeps)} if kind == "accel" else {}
    return MjcfWorldModel(lay, hidden=tuple(args.wm_hidden), act=args.wm_act, layer_norm=not args.wm_no_ln, kind=kind, **lead)


class SharpaSuperMimic:
    kind = "increment"  # the world model's parameterization

    def __init__(self, args, model, task: ToolTask, dev: str, substeps: int):
        self.args, self.task, self.dev, self.nq = args, task, dev, task.nq
        self.goal_frames, self.horizon = args.goal_frames, args.horizon
        self.bptt_decay = float(getattr(args, "bptt_decay", 1.0))
        if not 0 < self.bptt_decay <= 1:
            raise ValueError(f"--bptt_decay must be in (0, 1], got {self.bptt_decay}")
        goal_dim = task.goal_frame_dim * self.goal_frames
        self.wm = world_model(model, args, self.kind, substeps).to(dev)
        self.pi = RobomimicPolicy(task.obs_dim, goal_dim, task.nu).to(dev)
        self.critic = Critic(task.obs_dim + goal_dim).to(dev)
        self.opt_wm = optimizer(args, dev, self.wm, "wm")
        self.opt_pi = optimizer(args, dev, self.pi, "pi")
        self.opt_v = optimizer(args, dev, self.critic, "critic")
        self.imp = ImpulseModel(task).to(dev) if task.strike is not None else None
        self.opt_imp = torch.optim.Adam(self.imp.parameters(), lr=1e-3) if self.imp is not None else None
        self.imp_stats = torch.zeros(3, device=dev)  # ImpulseModel's last (recall, false-positive rate, error / J_min)
        self.no_sync = bool(getattr(args, "no_sync", False))
        self.r_clip = REWARD_CLIP * task.max_step_reward
        self.v_clip = self.r_clip / (1 - args.gamma)  # the clipped rewards' discounted sum, the critic's bound
        self.wm_rollout = torch.compile(self._wm_rollout)
        # the imagined step as the model's compiled graph and the task's step run eagerly: with the task's step compiled
        # (alone, in parts or with the model's), the policy's gradient through the reward is not finite on the world model's
        # states under torch 2.11's Inductor, and eagerly it is (SuperTrack's task step, without the reward in its loss,
        # compiles: SharpaSuperTrack.st_task)
        self.model_step = torch.compile(self._model_step)
        self.task_step = self._task_step
        self.start_features = torch.compile(self._start_features)

    @property
    def optimizers(self):
        return self.opt_wm, self.opt_pi, self.opt_v

    def state_dict(self) -> dict:
        return {"wm": self.wm.state_dict(), "pi": self.pi.state_dict(), "critic": self.critic.state_dict(),
                "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(), "opt_v": self.opt_v.state_dict(), **self._imp_state()}  # fmt: skip

    def load_state_dict(self, ck: dict):
        self.wm.load_state_dict(ck["wm"]), self.pi.load_state_dict(ck["pi"]), self.critic.load_state_dict(ck["critic"])
        self.opt_wm.load_state_dict(ck["opt_wm"]), self.opt_pi.load_state_dict(ck["opt_pi"]), self.opt_v.load_state_dict(ck["opt_v"])
        self._load_imp(ck)

    def _imp_state(self) -> dict:
        return {} if self.imp is None else {"imp": self.imp.state_dict(), "opt_imp": self.opt_imp.state_dict()}

    def _load_imp(self, ck: dict):
        if self.imp is not None:
            self.imp.load_state_dict(ck["imp"]), self.opt_imp.load_state_dict(ck["opt_imp"])

    def unflatten(self, x: torch.Tensor):
        return unflatten_state(x, self.nq)

    # ------------------------------------------------------------------ collection
    @torch.no_grad()
    def act(self, S, ts: ToolState, noise: float = 0.0) -> torch.Tensor:
        """The policy's action in the simulator, with Gaussian exploration noise; fits the policy's input normalizer."""
        fk = self.task.fk(S[0])
        x = self.task.obs(S, fk, ts), self.task.goal(S, fk, ts, self.goal_frames)
        if noise > 0:
            self.pi.norm.update(torch.cat(x, -1))
        a = self.pi(*x)
        return (a + noise * torch.randn_like(a)).clamp(-1, 1) if noise > 0 else a

    @torch.no_grad()
    def update_wm_norms(self, S, S1, u: torch.Tensor):
        self.wm.update_norms(S[0], S[1], u, S1[0], S1[1])

    # ------------------------------------------------------------------ world model
    def _wm_rollout(self, s0: torch.Tensor, u: torch.Tensor, s1: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The k-step rollout from ``s0`` (B, D) under ``u`` (B, k, nu) against ``s1`` (B, k, D): the normalized squared
        error summed over the valid steps, mean over windows."""
        S, loss = self.unflatten(s0), 0.0
        for j in range(u.shape[1]):
            S = self.wm.step(*S, u[:, j])
            e = self.wm.error(*S, *self.unflatten(s1[:, j])).pow(2).mean(-1)
            loss = loss + (e * mask[:, j]).sum() / s0.shape[0]
        return loss

    def wm_update(self, buffer: ReplayBuffer) -> torch.Tensor:
        """``--wm_batches`` steps on k-step windows; returns the last step's loss."""
        args = self.args
        for _ in range(args.wm_batches):
            w = buffer.sample_windows(args.wm_batch, args.wm_window)
            loss = self.wm_rollout(w["s"][:, 0], w["u"], w["s1"], w["mask"])
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.opt_wm.step()
        if self.imp is not None:
            self.imp_update(buffer)
        return loss.detach()

    def imp_update(self, buffer: ReplayBuffer):
        """One step of ImpulseModel on transitions drawn from the replay."""
        age, env = buffer.sample_start_points(IMPULSE_BATCH)
        S0, S1 = self.unflatten(buffer.at("s", age, env)), self.unflatten(buffer.at("s1", age, env))
        loss, stats = self.imp.loss(S0, S1, buffer.at("impulse", age, env))
        self.opt_imp.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.imp.parameters(), 1.0)
        self.opt_imp.step()
        self.imp_stats.copy_(stats)

    def impulse(self, S0, S1):
        """The imagined step's impulse on the nail (ImpulseModel's; None without the strike)."""
        return None if self.imp is None else self.imp(S0, S1)

    # ------------------------------------------------------------------ policy and critic
    def _start_features(self, S, ts: ToolState):
        fk = self.task.fk(S[0])
        return fk, self.task.critic_features(S, fk, ts, self.goal_frames)

    def _model_step(self, S, u_prev: torch.Tensor, x: torch.Tensor):
        """The policy's action from the features ``x``, its targets after ``u_prev`` and the world model's next state."""
        u = self.task.targets(self.pi.from_features(x), u_prev)
        S = self.wm.step(*S, u)
        if self.bptt_decay != 1.0:  # --bptt_decay: the gradient through the imagined state, scaled at every step
            S = tuple(self.bptt_decay * x + (1 - self.bptt_decay) * x.detach() for x in S)
        return S, u

    def _task_step(self, S0, S, ts: ToolState, u: torch.Tensor):
        """The task at the next state ``S`` reached from ``S0`` with the targets ``u``: its forward kinematics, the task's
        next state, the reward, the termination probability and the features there."""
        task = self.task
        fk = task.fk(S[0])
        r, ts, _, _ = task.transition(S, fk, ts, u, self.impulse(S0, S))
        return fk, ts, r, task.soft_termination(S, fk, ts), task.critic_features(S, fk, ts, self.goal_frames)

    def imag_step(self, S, fk, ts: ToolState, x: torch.Tensor):
        """One imagined step from the state ``S`` with the features ``x`` (the observation and the goal there, the policy's
        input and the critic's): the world model's next state and its forward kinematics, the task's next state, the reward,
        the termination probability and the features there."""
        S0 = S
        S, u = self.model_step(S, ts.u, x)
        fk, ts, r, d, x = self.task_step(S0, S, ts, u)
        return S, fk, ts, r, d, x

    def _starts(self, buffer: ReplayBuffer):
        age, env = buffer.sample_start_points(self.args.pi_batch)
        return self.unflatten(buffer.at("s", age, env)), ToolState(*(buffer.at(k, age, env) for k in START_KEYS))

    def policy_update(self, buffer: ReplayBuffer) -> tuple:
        """One policy step on imagined rollouts from replayed states, then the critic's on their lambda-returns. Returns
        (policy loss, value loss, imagined reward as a share of the maximum, gradient norm, imagined survival)."""
        args, horizon, B = self.args, self.horizon, self.args.pi_batch
        S, ts = self._starts(buffer)
        set_requires_grad(self.wm, False)
        set_requires_grad(self.critic, False)
        if self.imp is not None:
            set_requires_grad(self.imp, False)
        fk, x = self.start_features(S, ts)
        X, rews, dones = [x], [], []
        for _ in range(horizon):
            S, fk, ts, r, d, x = self.imag_step(S, fk, ts, x)
            rews.append(r), dones.append(d), X.append(x)
        r, d = torch.stack(rews).clamp(-self.r_clip, self.r_clip), torch.stack(dones)
        alive = survive(d, self.no_sync)  # c_{t+1}: cumprod(1 - d, 0)
        c_t = torch.cat((torch.ones(1, B, device=self.dev), alive[:-1]), 0)
        disc = args.gamma ** torch.arange(horizon, device=self.dev, dtype=torch.float32).unsqueeze(-1)
        J = (disc * c_t * r).sum(0) + args.gamma**horizon * alive[-1] * self.critic(X[-1]).clamp(-self.v_clip, self.v_clip)
        loss = -J.mean()
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
        finite_step(self.opt_pi, self.pi.parameters(), grad_norm, self.no_sync)  # the step, unless the gradient is non-finite
        set_requires_grad(self.wm, True)
        set_requires_grad(self.critic, True)
        if self.imp is not None:
            set_requires_grad(self.imp, True)

        X = torch.stack(X).detach()  # (horizon + 1, B, D)
        r, d, c_t = r.detach(), d.detach(), c_t.detach()
        self.critic.norm.update(X)
        with torch.no_grad():
            V = self.critic(X).clamp(-self.v_clip, self.v_clip)
            R, targets = V[-1], []
            for t in range(horizon - 1, -1, -1):
                R = r[t] + args.gamma * (1 - d[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
                targets.append(R)
            targets = torch.stack(targets[::-1]).reshape(-1)
        inputs = X[:-1].reshape(-1, X.shape[-1])
        minibatch = inputs.shape[0] // args.critic_minibatches
        for _ in range(args.critic_epochs):
            perm = torch.randperm(inputs.shape[0], device=self.dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * minibatch : (i + 1) * minibatch]
                v_loss = (self.critic(inputs[idx]) - targets[idx]).pow(2).mean()
                self.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        imag_r = (c_t * r).sum(0).mean() / (horizon * self.task.max_step_reward)
        return loss.detach(), v_loss.detach(), imag_r, grad_norm.detach(), alive[-1].mean().detach()


class SharpaSuperTrack(SharpaSuperMimic):
    kind = "accel"

    def __init__(self, args, model, task: ToolTask, dev: str, substeps: int):
        super().__init__(args, model, task, dev, substeps)
        if self.bptt_decay != 1.0:
            raise ValueError("--bptt_decay is SuperMimic's option here")
        self.critic = self.opt_v = None
        self.fail_w, self.reg, self.imag_noise = float(args.st_fail_w), float(args.st_reg), float(args.st_imag_noise)
        if self.fail_w < 0 or self.reg < 0 or self.imag_noise < 0:
            raise ValueError(f"--st_fail_w >= 0, --st_reg >= 0, --st_imag_noise >= 0, got {self.fail_w}, {self.reg}, {self.imag_noise}")
        self.w = task.st_weights()  # SimToolReal's reward scales, one per error
        self.st_act = torch.compile(self._st_act)
        self.st_task = torch.compile(self._st_task)

    @property
    def optimizers(self):
        return self.opt_wm, self.opt_pi

    def state_dict(self) -> dict:
        return {"wm": self.wm.state_dict(), "pi": self.pi.state_dict(), "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(),
                **self._imp_state()}  # fmt: skip

    def load_state_dict(self, ck: dict):
        self.wm.load_state_dict(ck["wm"]), self.pi.load_state_dict(ck["pi"])
        self.opt_wm.load_state_dict(ck["opt_wm"]), self.opt_pi.load_state_dict(ck["opt_pi"])
        self._load_imp(ck)

    def _st_act(self, S, ts: ToolState, x: torch.Tensor, noise: torch.Tensor):
        """The policy's action from the features ``x`` (with ``noise`` on it in the rollout), its targets and the world
        model's next state."""
        a = self.pi.from_features(x)
        u = self.task.targets((a + noise).clamp(-1, 1), ts.u)
        return self.wm.step(*S, u), u, a

    def _st_task(self, S0, S, ts: ToolState, u: torch.Tensor):
        """The task at the next state ``S`` reached from ``S0`` with the targets ``u``: its forward kinematics, the task's
        next state, the weighted errors there (..., ST_TERMS), the termination probability, the reward and the policy's
        features there."""
        task = self.task
        fk = task.fk(S[0])
        j = self.impulse(S0, S)
        r, ts, _, m = task.transition(S, fk, ts, u, j)
        return fk, ts, self.w * task.st_errors(S, ts, m, j), task.soft_termination(S, fk, ts), r, task.critic_features(S, fk, ts, self.goal_frames)

    def st_step(self, S, ts: ToolState, x: torch.Tensor, noise: torch.Tensor):
        """One imagined step (``_st_act`` then ``_st_task``, two compiled graphs as SuperMimic's step)."""
        S0 = S
        S, u, a = self.st_act(S, ts, x, noise)
        _, ts, e, d, r, x = self.st_task(S0, S, ts, u)
        return S, ts, x, a, e, d, r

    def policy_update(self, buffer: ReplayBuffer) -> tuple:
        """One policy step on imagined rollouts from replayed states. Returns (policy loss, NaN, imagined reward as a share
        of the maximum, gradient norm, imagined survival), the layout of SuperMimic's."""
        horizon, B = self.horizon, self.args.pi_batch
        S, ts = self._starts(buffer)
        set_requires_grad(self.wm, False)
        if self.imp is not None:
            set_requires_grad(self.imp, False)
        _, x = self.start_features(S, ts)
        errs, dones, acts, rews = [], [], [], []
        for _ in range(horizon):
            shape = ts.u.shape
            noise = self.imag_noise * torch.randn(shape, device=self.dev) if self.imag_noise else torch.zeros(shape, device=self.dev)
            S, ts, x, a, e, d, r = self.st_step(S, ts, x, noise)
            errs.append(e), dones.append(d), acts.append(a), rews.append(r)
        E, d = torch.stack(errs), torch.stack(dones)  # (H, B, terms), (H, B)
        loss = E.sum(-1).mean()  # the weighted errors' sum per step, mean over the steps and the batch
        alive = survive(d, self.no_sync)  # cumprod(1 - d, 0)
        if self.fail_w:  # every imagined step after a failure costs st_fail_w times the mean step's loss
            loss = loss + self.fail_w * E.sum(-1).mean().detach() * (1 - alive).mean()
        A = torch.stack(acts)
        loss = loss + self.reg * ((A**2).mean() + A.abs().mean())
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
        finite_step(self.opt_pi, self.pi.parameters(), grad_norm, self.no_sync)  # the step, unless the gradient is non-finite
        set_requires_grad(self.wm, True)
        if self.imp is not None:
            set_requires_grad(self.imp, True)
        with torch.no_grad():
            c_t = torch.cat((torch.ones(1, B, device=self.dev), alive[:-1]), 0)
            imag_r = (c_t * torch.stack(rews)).sum(0).mean() / (horizon * self.task.max_step_reward)
        return loss.detach(), torch.full((), float("nan"), device=self.dev), imag_r, grad_norm.detach(), alive[-1].mean().detach()


SHARPA_ALGOS = {"supertrack": SharpaSuperTrack, "supermimic": SharpaSuperMimic}


@torch.no_grad()
def collect_step(sim, task: ToolTask, algo, buffer: ReplayBuffer, args, acc: dict, last_goals: torch.Tensor):
    """One collection step: the policy's action with exploration noise, its targets, the simulator's step with its resets,
    the world model's normalizers, the replay's write and the log's sums ``acc``; ``last_goals`` (N,): each world's goals
    reached in its last ended episode (the tolerance curriculum's statistic), updated in place."""
    s, ts = sim.state(), sim.ts
    S = unflatten_state(s, task.nq)
    a = algo.act(S, ts, noise=args.action_noise)
    u = task.targets(a, ts.u)
    s1, r, term, done, reached, impulse, m = sim.step(u)
    algo.update_wm_norms(S, unflatten_state(s1, task.nq), u)
    buffer.add({"s": s, "s1": s1, "u": u, "u_prev": ts.u, **{k: getattr(ts, k) for k in START_KEYS[1:]}, "done": done, "impulse": impulse})
    acc["r"] += r.sum() / task.max_step_reward
    acc["steps"] += sim.N
    acc["done"] += done.sum()
    acc["term"] += term.sum()
    acc["reached"] += reached.sum()
    acc["ep_goals"] += torch.where(done, m["g"].float() / task.num_goals, 0.0).sum()
    acc["ep_lifted"] += (done & m["lifted"]).sum()
    acc["ep_len"] += torch.where(done, m["t"], 0).sum()
    acc["impulse"] += impulse.sum()
    acc["hit_steps"] += (impulse > 0).sum()
    acc["struck"] += m["struck_now"].sum()
    last_goals.copy_(torch.where(done, m["g"], last_goals))
