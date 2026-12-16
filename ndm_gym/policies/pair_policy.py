"""Motion-tracking policy for a pair: one encoder and one decoder read both robots of an env (``--shared_state``)."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..core.nets import mlp, run_mlp
from ..core.normalizer import RunningNorm
from ..pair_order import pair_rows, unpair_rows
from ..robots.g1 import NUM_J


class PairTrackingPolicy(nn.Module):
    """TrackingPolicy for a pair: rows j and j + n/2 (dim -2) are an env's two robots (ndm_gym/pair_order.py).

    One latent z in R^32 (tanh) from both goals, in both rows; the decoder reads z and both histories and gives both setpoints.
    """

    def __init__(self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32):
        super().__init__()
        self.hist = hist
        self.enc = mlp(2 * goal_dim, [2048, 1024, 512, 256], z_dim)
        self.dec = mlp(z_dim + 2 * obs_dim * hist, [2048, 1024, 512, 256], 2 * NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (..., n, hist, obs_dim) noisy observations, newest last; goal: (..., n, goal_dim)."""
        return self.decode(self.encode(goal), obs_hist)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """The pair's latent z of ``forward``'s goals, in both of the pair's rows."""
        z = torch.tanh(run_mlp(self.enc, pair_rows(self.goal_norm(goal))))
        return torch.cat((z, z), -2)

    def decode(self, z: torch.Tensor, obs_hist: torch.Tensor) -> torch.Tensor:
        """``forward``'s actions from the pairs' latents (read from each pair's first row)."""
        z = z[..., : z.shape[-2] // 2, :]
        o = pair_rows(self.obs_norm(obs_hist).flatten(-2))
        return unpair_rows(run_mlp(self.dec, torch.cat((z, o), -1)))
