"""Tracking with the partner's root in each robot's observation and critic input (``--shared_state``).

Rows are in the pair order of :mod:`ndm_gym.pair_order`. Each robot gets 18 partner terms: its partner's root, actual
and in the reference, in the robot's own heading frame. Reward and termination stay per robot.
"""

from __future__ import annotations

import torch

from ..pair_order import PARTNER_DIM, partner, relative_root
from .tracking import MDP, OBS_DIM


class PairMDP(MDP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.obs_dim = OBS_DIM + PARTNER_DIM
        self.obs_noise = torch.cat((self.obs_noise, torch.zeros(PARTNER_DIM, device=self.obs_noise.device)))  # no noise on the partner terms

    def partner_terms(self, S, f, pair_dim: int = 0) -> torch.Tensor:
        """(..., 18): the partner's root in the robot's frame, then the reference's root at the partner's frame ``f`` in the
        reference's root at ``f``'s frame. ``pair_dim``: the rows' dim in ``S`` and ``f``."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        pp, pR = partner(p, pair_dim), partner(R, pair_dim)
        fp = partner(f, pair_dim)
        return torch.cat((relative_root(p, R, pp, pR), relative_root(rp, rR, self.motion.root_p[fp], self.motion.root_R[fp])), -1)

    def obs(self, S, a_prev, xi, f, root_R: torch.Tensor | None = None, pair_dim: int = 0) -> torch.Tensor:
        if f is None or root_R is not None:
            raise ValueError("PairMDP.obs reads the partner's reference root from the frame: pass f and no root_R (--imag_hoist is refused with --paired)")
        return torch.cat((super().obs(S, a_prev, xi, f), self.partner_terms(S, f, pair_dim)), -1)

    def critic_features(self, S, f, xi, pair_dim: int = 0) -> torch.Tensor:
        return torch.cat((super().critic_features(S, f, xi), self.partner_terms(S, f, pair_dim)), -1)
