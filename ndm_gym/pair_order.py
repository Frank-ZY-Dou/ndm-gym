"""The pair order of a batch of robots, and the partner's root in a robot's frame (``--shared_state``).

In every tensor whose rows are robots, rows j and j + n/2 (j < n/2) are an env's side 1 and side 2 (the order
``PairedTrackingSim`` gives its instances). These helpers look up a row's partner and join a pair's two rows into one;
``check_shared_state`` refuses the options that do not keep the order.
"""

from __future__ import annotations

import torch

from .core.rotations import mat_to_6d, yaw_mat

ROOT_DIM = 9  # a root in a robot's frame: position (3) and rotation in 6D (6)
PARTNER_DIM = 2 * ROOT_DIM  # the partner's actual root, and the reference's partner root
_REFUSED = {  # the options --shared_state refuses above 0, and why
    "pi_rollout_clip": "it picks rows on its own, not whole pairs",
    "imag_fail_starts": "it picks rows on its own, not whole pairs",
    "wm_fail_windows": "it picks rows on its own, not whole pairs",
    "wm_smooth_w": "it calls the world model's network outside the pair's step",
    "eprobe_share": "it builds its own policy",
}


def _half(n: int) -> int:
    if n % 2:
        raise ValueError(f"the pair order needs an even number of rows (rows j and j + n/2 are a pair), got {n}")
    return n // 2


def partner(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """``x`` with each row replaced by its partner's along ``dim`` (counted from the front): a roll by n/2."""
    return x.roll(_half(x.shape[dim]), dim)


def pair_rows(x: torch.Tensor) -> torch.Tensor:
    """(..., n, d) to (..., n/2, 2d): row j is cat(x[..., j, :], x[..., j + n/2, :])."""
    h = _half(x.shape[-2])
    return torch.cat((x[..., :h, :], x[..., h:, :]), -1)


def unpair_rows(y: torch.Tensor) -> torch.Tensor:
    """(..., n/2, 2d) to (..., n, d): the inverse of :func:`pair_rows`."""
    d = y.shape[-1]
    if d % 2:
        raise ValueError(f"a pair's row is two rows side by side, got a width of {d}")
    return torch.cat((y[..., : d // 2], y[..., d // 2 :]), -2)


def relative_root(p: torch.Tensor, R: torch.Tensor, p_o: torch.Tensor, R_o: torch.Tensor) -> torch.Tensor:
    """The root (``p_o``, ``R_o``) in the heading frame H of the root (``p``, ``R``): cat(H^T (p_o - p), 6D of H^T R_o)."""
    Ht = yaw_mat(R).transpose(-1, -2)
    return torch.cat(((Ht @ (p_o - p).unsqueeze(-1)).squeeze(-1), mat_to_6d(Ht @ R_o)), -1)


def check_shared_state(args) -> None:
    """The options a run with ``--shared_state`` refuses, each with a ValueError naming the flag and the option: those that do
    not keep an env's two robots together, those not checked with the pair order, and an odd batch. Options missing from
    ``args`` take their defaults. The callers check the flag (``Algo``, ``train.parse_args``)."""
    if not getattr(args, "paired", False):
        raise ValueError("--shared_state needs --paired (an env's two robots, one input of the networks)")
    if getattr(args, "wm_backbone", "mlp") == "rigidformer":  # the RigidFormer's pair inputs take one rotary point per body, in the pair's frame
        for opt, bad, why in (("rf_fused_inputs", getattr(args, "rf_fused_inputs", False), "its kernel writes one robot's inputs"),
                              ("rf_anchors", getattr(args, "rf_anchors", 1) > 1, "one rotary point per body"),
                              ("rf_rope_center", getattr(args, "rf_rope_center", False), "the pair's rotary positions are in side 1's frame")):  # fmt: skip
            if bad:
                raise ValueError(f"--shared_state: not with --{opt} ({why})")
    for opt, why in _REFUSED.items():
        if getattr(args, opt, 0.0) > 0:
            raise ValueError(f"--shared_state: not with --{opt} ({why})")
    if getattr(args, "wm_sample", "uniform") == "prioritized":
        raise ValueError("--shared_state: not with --wm_sample prioritized (it picks rows on its own, not whole pairs)")
    if getattr(args, "layout", "1GPU") != "1GPU":
        raise ValueError(f"--shared_state: --layout 1GPU only, not --layout {args.layout} (not checked with the pair order)")
    for opt in ("pi_batch", "wm_batch"):
        if getattr(args, opt, 0) % 2:
            raise ValueError(f"--shared_state: --{opt} must be even (rows j and j + B/2 are a pair), got {getattr(args, opt)}")
