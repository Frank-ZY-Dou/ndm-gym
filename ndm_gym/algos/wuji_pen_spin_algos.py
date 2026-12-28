"""Wuji adapters for the existing hand objectives, with native MJCF dynamics."""

from types import SimpleNamespace

import torch

from ..policies.critic import Critic
from ..policies.hand_policy import HandPolicy
from ..tasks.wuji_pen_spin import features, reference_commands, residual, terms
from ..worldmodels.mjcf import MjcfWorldModel
from .door_supertrack import DoorSuperTrack
from .hand_algos import HandSuperMimic, HandSuperTrack
from .supertrack import LossBalancer


def with_preview(net, lookahead):
    # Extend the input projection without changing the initialization or RNG
    # stream for the original parameters. New columns learn from the first update.
    if lookahead:
        layer = net.net[0]
        extra = 26 * lookahead
        layer.weight = torch.nn.Parameter(torch.nn.functional.pad(layer.weight.detach(), (0, extra)))
        layer.in_features += extra
        net.norm = type(net.norm)(layer.in_features)
    return net


def actor(lookahead=0):
    return with_preview(HandPolicy(155, 0, 20, hidden=(512, 256, 128)), lookahead)


def imagination(replay, tables, horizon, batch, rng, lookahead=0):
    # Sample real states even at a failure. Only the exogenous reference must
    # have a full horizon, including the critic's final bootstrap frame.
    d, n = replay.data, replay.size
    eligible = d["valid"][:n] & (d["step"][:n] + horizon < d["end"][:n] - d["start"][:n])
    ids = eligible.nonzero()
    if not len(ids):
        raise ValueError(f"No valid replay starts with a reference horizon of {horizon} steps")
    t, b = ids[torch.randint(len(ids), (batch,), device=ids.device, generator=rng)].unbind(1)
    offset = d["step"][t, b] + torch.arange(horizon + 1, device=ids.device)[:, None]
    frames = d["start"][t, b] + offset.clamp_min(0)
    commands = reference_commands(tables[0], d["start"][t, b], d["end"][t, b], offset, lookahead) if lookahead else tables[0][frames]
    state = (d["q"][t, b], d["v"][t, b], d["ema"][t, b], commands, tables[1][frames])
    return dict(s=state, f=0, a_prev=d["prev"][t, b])


class PenAgent:
    """Bind the library policy updates to this task's replay state and differentiable control."""

    rollout = None
    no_sync = False
    world_model_cls = MjcfWorldModel

    def __init__(self, layout, device, plan, rng):
        self.dev, self.args, self.rng = device, plan, rng
        self.lookahead = getattr(plan, "lookahead", 0)
        self.horizon = plan.horizon
        self.task = SimpleNamespace(max_step_reward=1.0)
        self.pi = actor(self.lookahead).to(device)
        self.wm = self.world_model_cls(layout, hidden=plan.wm_hidden, amp=getattr(plan, "amp", True), kind=self.kind).to(device)
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=plan.lr)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=plan.lr, betas=(0.9, 0.95))

    @staticmethod
    def decode_replay_state(state):
        return state

    def wm_loss(self, *window):
        return self.wm.window_loss(*window)

    def sample_valid_starts_nosync(self, buffer, batch):
        replay, tables = buffer
        return imagination(replay, tables, self.horizon, batch, self.rng, self.lookahead), {}

    def imagine(self, state, f, prev, noise=0.0):
        q, v, ema, command, pose = state
        raw = self.pi.from_input(features(q, v, command[f], prev))
        # As in HandSuperTrack, perturb the imagined control only. The policy
        # receives the clean action as history and regularizes that same action.
        ema = residual(ema, raw + noise)
        goal = command[f, :, :20]
        q, v = self.wm.step(q, v, goal + ema)
        return (q, v, ema, command, pose), raw, *terms(q, pose[f], goal)


class PenSuperTrack(PenAgent, HandSuperTrack):
    imag_noise, reg, fail_w, step_worth, term_scale = 0.0, 0.01, 1.0, 1.0, 1.0
    wm_loss = DoorSuperTrack.wm_loss
    start_fk = None
    st_objective = HandSuperTrack._st_objective

    def __init__(self, layout, device, plan, rng):
        super().__init__(layout, device, plan, rng)
        self.imag_noise = getattr(plan, "imag_noise", 0.0)
        self.bal = LossBalancer(3)
        self.bal.w.fill_(1 / self.horizon)
        self.bal.ready.fill_(True)
        self.bal.to(device)

    def st_step(self, state, fk, f, prev, noise):
        new, raw, costs, death, reward = self.imagine(state, f, prev, noise)
        return new, None, f + 1, raw, costs, death, reward


class PenSuperMimic(PenAgent, HandSuperMimic):
    reuse_input, lap = False, None
    sm_objective = HandSuperMimic._sm_objective
    critic_targets = HandSuperMimic._critic_targets
    critic_loss = HandSuperMimic._critic_loss

    def __init__(self, layout, device, plan, rng):
        super().__init__(layout, device, plan, rng)
        self.critic = with_preview(Critic(155), self.lookahead).to(device)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=plan.lr)

    def start_features(self, state, f, prev):
        q, v, _, command, _ = state
        return None, features(q, v, command[f], prev)

    def imag_step(self, state, fk, f, prev):
        new, raw, _, death, reward = self.imagine(state, f, prev)
        return new, None, f + 1, raw, reward, death, self.start_features(new, f + 1, raw)[1]
