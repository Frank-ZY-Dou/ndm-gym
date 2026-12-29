"""Adapt the library hand policy and value update to goal-conditioned Wuji reorientation."""

from types import SimpleNamespace

import torch

from ..policies.hand_policy import HandPolicy
from ..tasks.wuji_reorientation import TASK, flatten_history, position_target
from ..worldmodels.wuji_reorientation import WujiReorientationWorldModel
from .hand_algos import HandSuperMimic

NATIVE_FORMAT = "ndm-wuji-reorientation-v1"
ALGO = "hand-supermimic"
# Early Wuji hand runs included the imagination horizon in the algorithm name.
LEGACY_HORIZONS = {f"{ALGO}-h{h}": h for h in (3, 32)}
CONTEXT = [("geom_friction", 66), ("actuator_kp_ratios", 20), ("actuator_kd_ratios", 20)]


class GoalPolicy(HandPolicy):
    """Three 69-value frames already include the relative goal."""

    def __init__(self):
        super().__init__(207, 0, 20, hidden=(512, 256, 128))

    def forward(self, obs):
        return self.from_input(obs)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _check_layout(state):
    cfg = state["config"]
    if state.get("format_version") != NATIVE_FORMAT or cfg.get("task") != TASK:
        raise ValueError("Expected an NDM Gym Wuji Hand 2 reorientation checkpoint")
    algo = cfg.get("algo")
    if algo != ALGO and (algo not in LEGACY_HORIZONS or cfg.get("horizon") != LEGACY_HORIZONS[algo]):
        raise ValueError("Unexpected Wuji algorithm or imagination horizon")
    if cfg["control_hz"] != 50:
        raise ValueError("Reference controller requires 50 Hz")
    if state["joint_names"] != [f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)]:
        raise ValueError("Unexpected Hand 2 joint order")


def _restore(module, weights):
    module.load_state_dict(weights, strict=True)
    for name, tensor in module.state_dict().items():
        if not torch.isfinite(tensor).all() or (name.endswith((".var", ".count")) and (tensor < 0).any()):
            raise ValueError(f"Invalid weights or normalization statistics in {name}")
    return module.eval()


class WujiHandSuperMimic(HandSuperMimic):
    """Use HandSuperMimic.policy_update with Wuji states, goals and learned drop probabilities.

    The base initializer builds the motion tracker. Here the Wuji learner owns the
    networks and optimizers, including the dynamics used by each imagined step.
    """

    no_sync, reuse_input, rollout, lap = False, False, None, None
    sm_objective = HandSuperMimic._sm_objective
    critic_targets = HandSuperMimic._critic_targets
    critic_loss = HandSuperMimic._critic_loss

    def __init__(self, learner):
        self.args = learner.cfg
        self.dev = learner.device
        self.horizon = self.args.horizon
        self.pi, self.critic = learner.actor, learner.critic
        self.opt_pi, self.opt_v = learner.optimizers["actor"], learner.optimizers["critic"]
        # The inherited update freezes both networks, including the learned drop probabilities.
        self.wm = torch.nn.ModuleList([learner.wm, learner.fail_head])
        self.imagine = learner.imagine
        # Only used for the logged reward fraction. Wuji's reward already has physical scaling.
        self.task = SimpleNamespace(max_step_reward=1.)

    @staticmethod
    def decode_replay_state(state):
        return state

    def sample_valid_starts_nosync(self, buffer, batch):
        idx = buffer.sample_start_points(batch)
        state = tuple(buffer.at(k, *idx) for k in ("s", "history", "hold", "goal", "xi"))
        return dict(s=state, f=buffer.at("ep_step", *idx), a_prev=buffer.at("previous", *idx)), {}

    @staticmethod
    def start_features(state, frame, previous):
        x, history, _, _, xi = state
        return None, torch.cat((flatten_history(history), x, xi), -1)

    def imag_step(self, state, fk, frame, previous):
        x, history, hold, goal, xi = state
        x, u, history, age, hold, reward, keep = self.imagine(x, previous, history, frame, hold, goal, xi)
        new = x, history, hold, goal, xi
        _, features = self.start_features(new, age, u)
        return new, None, age, u, reward, 1 - keep, features

    setpoint = staticmethod(position_target)

    @staticmethod
    def world_model_cls(args):
        return WujiReorientationWorldModel(args.get("wm_hidden", (2048, 2048, 2048)))

    @classmethod
    def world_model_from_checkpoint(cls, state):
        _check_layout(state)
        if state["context_names"] != CONTEXT or state["contact_dim"] != 32:
            raise ValueError("Unexpected simulator context or contact layout")
        return _restore(cls.world_model_cls(state["config"]), state["modules"]["wm"])

    @staticmethod
    def actor_from_checkpoint(state):
        _check_layout(state)
        return _restore(GoalPolicy(), state["modules"]["actor"])

    @staticmethod
    def learner(task, config, device):
        from .wuji_reorientation_learner import Learner

        return Learner(task, config, device)


WUJI_REORIENTATION_ALGOS = {ALGO: WujiHandSuperMimic}
