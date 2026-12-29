"""Wuji Hand 2 palm-frame dynamics and contact predictions for cube reorientation."""

import torch
from torch import nn

from ..core.nets import mlp
from ..core.normalizer import RunningNorm
from ..core.rotations import so3_exp, so3_log


class WujiReorientationWorldModel(nn.Module):
    """Predict palm-frame state and 32 contact logits from applied joint targets.

    State order is q, qdot, cube xyz, flattened rotation, linear and angular velocity.
    The 115 context values are 66 frictions, 40 actuator gain ratios and 9 disturbances.
    The rotation increment is a 3-vector in the cube frame. The failure head is separate.
    """

    def __init__(self, hidden=(2048, 2048, 2048)):
        super().__init__()
        self.net = mlp(193, list(hidden), 52 + 32, act=nn.SiLU, layer_norm=True)
        # Use double precision for sample counts over long parallel runs.
        self.norm = RunningNorm(193)
        self.delta_norm = RunningNorm(52, eps=1e-4)
        for norm in (self.norm, self.delta_norm):
            norm.count = norm.count.double()
        floors = torch.repeat_interleave(torch.tensor([.003, .05, .001, .005, .02, .05]), torch.tensor([20, 20, 3, 3, 3, 3]))
        self.register_buffer("error_floor", floors)
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias[:52].zero_()
            self.net[-1].bias[52:].fill_(-3)

    @property
    def in_norm(self):
        return self.norm

    @property
    def out_norm(self):
        return self.delta_norm

    @staticmethod
    def inputs(x, u, context):
        if x.shape[-1] != 58 or u.shape[-1] != 20 or context.shape[-1] != 115:
            raise ValueError("Expected Hand 2 state (...,58), applied targets (...,20) and context (...,115)")
        return torch.cat((x, context, u), -1)

    @staticmethod
    def targets(x, next_x):
        r = x[..., 43:52].unflatten(-1, (3, 3))
        next_r = next_x[..., 43:52].unflatten(-1, (3, 3))
        turn = so3_log(r.transpose(-2, -1) @ next_r)
        return torch.cat((next_x[..., :43] - x[..., :43], turn, next_x[..., 52:] - x[..., 52:]), -1)

    def forward(self, x, u, context):
        delta, contacts = self.net(self.in_norm(self.inputs(x, u, context))).split((52, 32), -1)
        offset = self.out_norm.mean + self.out_norm.std() * delta.float()
        r = x[..., 43:52].unflatten(-1, (3, 3))
        dr = so3_exp(offset[..., 43:46], elementwise=True)
        # Keep the small product in fp32 even with TF32 enabled.
        rotation = (r.unsqueeze(-1) * dr.unsqueeze(-3)).sum(-2)
        state = torch.cat((x[..., :43] + offset[..., :43], rotation.flatten(-2), x[..., 52:] + offset[..., 46:]), -1)
        return state, contacts.float()

    def step(self, x, u, context):
        return self(x, u, context)[0]
