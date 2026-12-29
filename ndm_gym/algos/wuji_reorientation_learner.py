"""NDM Gym implementation of model-based actor-critic training for Wuji cube reorientation.

Only real transitions update dynamics. The policy optimizes a differentiable return under
frozen dynamics. The value network fits detached lambda returns from the same predictions.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..buffer import ReplayBuffer
from ..core.nets import mlp
from ..policies.critic import Critic
from ..tasks.wuji_reorientation import TASK, flatten_history, position_target
from .common import lr_at
from .wuji_reorientation_algos import ALGO, CONTEXT, NATIVE_FORMAT, GoalPolicy, WujiHandSuperMimic


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    num_envs: int = 1024
    wm_hidden: tuple = (2048, 2048, 2048)
    wm_window: int = 8
    wm_batch: int = 2048
    wm_batches: int = 10
    pi_batch: int = 1024
    horizon: int = 32
    critic_epochs: int = 5
    critic_minibatches: int = 4
    lr: float = .0002
    gamma: float = .99
    lam: float = .95
    action_noise: float = .1
    compile: bool = True


def collection_steps(iteration):
    """One-based iteration, averaging 2.5 vector steps with no fractional budget drift."""
    return 3 - iteration % 2


def replay_buffer(capacity, worlds, device):
    fields = {k: (n, torch.float32) for k, n in dict(s=58, s1=58, u=20, xi=115, previous=20,
                                                      goal=(3, 3), history=(3, 69), hold=()).items()}
    # ReplayBuffer's failure sampler uses f to distinguish drops from timeout resets.
    fields.update(contact=(32, torch.bool), ep_step=((), torch.long), f=((), torch.bool), done=((), torch.bool))
    buffer = ReplayBuffer(capacity, worlds, device, fields, priorities=False)
    buffer.window_keys = ("s", "s1", "xi", "u", "contact", "done", "f")
    return buffer


def model_windows(replay, batch, horizon):
    """Choose up to one quarter of the windows near drops, with uniform fallback during warmup."""
    near = replay.pre_failure_windows(batch // 4, horizon, 16, lambda _, drop: drop) if batch >= 4 else None
    if near is None:
        return replay.sample_windows(batch, horizon)
    other = replay.sample_windows(batch - len(near["s"]), horizon)
    return {key: torch.cat((value, near[key])) for key, value in other.items()}


class Learner:
    def __init__(self, task, cfg, device):
        self.task, self.cfg, self.device = task, cfg, device
        self.actor = GoalPolicy().to(device)
        self.wm = WujiHandSuperMimic.world_model_cls(asdict(cfg)).to(device)
        self.critic = Critic(207 + 58 + 115).to(device)
        self.fail_head = mlp(193, [256, 128], 1, act=nn.SiLU).to(device)
        nn.init.constant_(self.fail_head[-1].bias, -5.)
        self.modules = dict(actor=self.actor, wm=self.wm, critic=self.critic, fail_head=self.fail_head)
        self.optimizers = {name: torch.optim.Adam(module.parameters(), lr=cfg.lr)
                           for name, module in self.modules.items()}
        self.optimizers["actor"] = torch.optim.AdamW(self.actor.parameters(), lr=cfg.lr, betas=(.9, .95))
        self.predict = torch.compile(self.wm.forward) if cfg.compile else self.wm.forward
        self.imagine = torch.compile(self._imagine) if cfg.compile else self._imagine
        if cfg.pi_batch * cfg.horizon % cfg.critic_minibatches:
            raise ValueError("The hand update requires equally sized critic minibatches")
        self.hand = WujiHandSuperMimic(self)
        self.num_updates = 0

    @torch.no_grad()
    def observe(self, tr):
        """Count each physical sample once, independent of replay frequency."""
        self.actor.norm.update(flatten_history(tr["history"]))
        self.wm.norm.update(self.wm.inputs(tr["s"], tr["u"], tr["xi"]))
        self.wm.delta_norm.update(self.wm.targets(tr["s"], tr["s1"]))

    def optimize(self, name, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.modules[name].parameters(), 1., error_if_nonfinite=True)
        opt.step()
        return norm.detach()

    def model_update(self, window):
        wm = self.wm
        state = window["s"][:, 0]
        predictions, logits = [], []
        for u, xi in zip(window["u"].unbind(1), window["xi"].unbind(1)):
            state, contact = self.predict(state, u, xi)
            predictions.append(state)
            logits.append(contact)
        scale = torch.maximum(wm.delta_norm.std(), wm.error_floor)
        delta = wm.targets(torch.stack(predictions, 1), window["s1"])
        state_loss = (delta / scale).square().mean(-1)
        contact_loss = F.binary_cross_entropy_with_logits(torch.stack(logits, 1), window["contact"].float(),
                                                          reduction="none").sum(-1)
        mask = window["mask"]
        loss = ((state_loss + .1 * contact_loss) * mask).sum(1).mean()
        self.optimize("wm", loss)

        # Supervise drop probability on actual inputs, never label timeouts as failures.
        features = wm.norm(wm.inputs(window["s"], window["u"], window["xi"]))
        failure = self.fail_head(features).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(failure, window["f"].float(), reduction="none")
        failure_loss = (bce * mask).sum() / mask.sum()
        self.optimize("fail_head", failure_loss)
        return torch.stack((loss.detach(), failure_loss.detach()))

    def _imagine(self, x, previous, history, age, hold, goal, xi):
        task = self.task
        action = self.actor(flatten_history(history))
        u = position_target(action, previous, age, task.home, task.lower, task.upper)
        features = self.wm.norm(self.wm.inputs(x, u, xi))
        failure = self.fail_head(features).squeeze(-1).sigmoid().clamp_max(.1)
        x1, logits = self.wm(x, u, xi)
        reward, hold = task.reward(x1, goal, logits.sigmoid(), action, u, history, hold)
        frame = task.frame(x1, goal, u, action)
        return x1, u, torch.cat((history[:, 1:], frame[:, None]), 1), age + 1, hold, reward, 1 - failure

    def improve_policy(self, replay):
        try:
            loss, last_value_loss, reward, grad, survival = self.hand.policy_update(replay)
        finally:
            self.hand.wm.requires_grad_(True)
            self.critic.requires_grad_(True)
        return dict(actor_loss=loss, actor_grad=grad, critic_last_loss=last_value_loss,
                    survival_weighted_reward=reward, survival=survival)

    def update(self, replay, policy):
        cfg = self.cfg
        for opt in self.optimizers.values():
            opt.param_groups[0]["lr"] = lr_at(self.num_updates, cfg.lr, 250000)
        losses = [self.model_update(model_windows(replay, cfg.wm_batch, cfg.wm_window)) for _ in range(cfg.wm_batches)]
        wm, failure = torch.stack(losses).mean(0)
        metrics = dict(wm_loss=wm, failure_loss=failure)
        if policy:
            metrics.update(self.improve_policy(replay))
        self.num_updates += 1
        return metrics

    def checkpoint(self, iteration, sim_steps, wall_seconds):
        config = dict(asdict(self.cfg), control_hz=50, task=TASK, algo=ALGO)
        names = [f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]
        return dict(format_version=NATIVE_FORMAT, config=config, wall_seconds=wall_seconds, iteration=iteration,
                    sim_steps=sim_steps, context_names=CONTEXT, contact_dim=32, joint_names=names,
                    modules={k: m.state_dict() for k, m in self.modules.items()},
                    optimizers={k: opt.state_dict() for k, opt in self.optimizers.items()})
