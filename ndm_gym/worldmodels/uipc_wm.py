"""Token-based neural dynamics world models for ``libuipc`` IPC scenes (see ``docs/libuipc.md``).

Mirrors :mod:`ndm_gym.worldmodels.shell` so MLP and RigidFormer share the exact same input normalizations
(:class:`~ndm_gym.core.normalizer.RunningNorm`), output acceleration scaling, semi-implicit integration, multi-step
rollout loss, and masking of fixed/driven tokens — only the neural backbone differs:

- :class:`UipcMLP`: flattens all ``N`` tokens' normalized features into an MLP with SiLU + LayerNorm and a
  zero-initialized readout layer.
- :class:`UipcRigidFormer`: embeds each token linearly, optionally adds learned token-slot embeddings (off for
  permutation-symmetric multi-body scenes, on for heterogeneous articulated bodies) and register tokens, runs
  :class:`~ndm_gym.worldmodels.rigidformer.Block` layers with 3-D rotary attention (:class:`~ndm_gym.worldmodels.rigidformer.Rope3d`)
  over each token's 3-D position, and reads out per-token accelerations through a shared zero-initialized head.

Each token carries generalized coordinates ``q`` (width ``q_dim``, whose first 3 entries are the token's 3-D world
position ``pos``), generalized velocity ``v`` (width ``q_dim``), and static/action conditioning ``cond`` (width
``cond_dim``). Fixed or kinematically driven tokens (``dynamic_mask == False``) pass their ground-truth next state
through unchanged while still serving as attention keys/context for all dynamic tokens.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ..core.nets import ACTIVATIONS, mlp
from ..core.normalizer import RunningNorm
from ..sim.uipc.specs import (
    UIPC_ENCODERS as ENCODERS,
    encode_abd_fem_stack_episode,
    encode_kirchhoff_rod_episode,
    encode_robot_hand_episode,
)
from .rigidformer import Block, Rope3d
from .uipc_accel import run_net


class UipcMLP(nn.Module):
    """Flat MLP backbone mapping all ``N`` tokens' concatenated features to per-token normalized accelerations."""

    def __init__(self, n_tokens: int, in_token_dim: int, out_token_dim: int, hidden: tuple[int, ...] = (512, 512, 512)) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.out_token_dim = out_token_dim
        self.net = mlp(n_tokens * in_token_dim, list(hidden), n_tokens * out_token_dim, act=ACTIVATIONS["silu"], layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, tok_x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        del pos
        y = self.net(tok_x.flatten(-2))
        return y.unflatten(-1, (self.n_tokens, self.out_token_dim))


class UipcRigidFormer(nn.Module):
    """Token Transformer backbone with 3-D RoPE over token positions (reusing ``rigidformer.Block`` and ``Rope3d``)."""

    def __init__(
        self,
        n_tokens: int,
        in_token_dim: int,
        out_token_dim: int,
        dim: int = 128,
        layers: int = 4,
        heads: int = 4,
        ffn_mult: float = 2.5,
        registers: int = 2,
        rope_max_freq: float = 10.0,
        pos_scale: float = 0.25,
        use_token_id: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        hd = dim // heads
        rope_dim = 6 * ((3 * hd // 4) // 6)
        if rope_dim < 6:
            raise ValueError(f"head dim {hd} is too small for 3-D RoPE (need dim // heads >= 8)")
        self.n_tokens = n_tokens
        self.n_reg = registers
        self.pos_scale = pos_scale
        self.embed = nn.Linear(in_token_dim, dim)
        if use_token_id:
            self.token_id = nn.Parameter(torch.zeros(n_tokens, dim))
            nn.init.normal_(self.token_id, std=0.02)
        else:
            self.token_id = None
        self.registers = nn.Parameter(torch.zeros(registers, dim))
        nn.init.normal_(self.registers, std=0.02)
        self.rope = Rope3d(rope_dim, rope_max_freq)
        self.blocks = nn.ModuleList(Block(dim, heads, ffn_mult, 0) for _ in range(layers))
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, out_token_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tok_x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        lead = tok_x.shape[:-2]
        batch = math.prod(lead)
        h = self.embed(tok_x)
        if self.token_id is not None:
            h = h + self.token_id
        regs = self.registers.expand(lead + self.registers.shape)
        tok = torch.cat((h, regs), dim=-2).reshape(batch, self.n_tokens + self.n_reg, -1)
        reg_pos = torch.zeros(lead + (self.n_reg, 3), dtype=pos.dtype, device=pos.device)
        p = torch.cat((pos, reg_pos), dim=-2).reshape(batch, self.n_tokens + self.n_reg, 3) / self.pos_scale
        cos, sin = self.rope(p)
        for blk in self.blocks:
            tok = blk(tok, cos, sin, None)
        tok = self.norm(tok).reshape(lead + (self.n_tokens + self.n_reg, -1))
        return self.head(tok[..., : self.n_tokens, :])


class UipcWorldModel(nn.Module):
    """Unified semi-implicit acceleration world model supporting ``net='mlp'`` and ``net='rigidformer'``."""

    def __init__(
        self,
        n_tokens: int,
        q_dim: int,
        cond_dim: int,
        dt: float,
        acc_scale: torch.Tensor,
        *,
        net: str = "mlp",
        floor_y: float | None = None,
        floor_delta: float = 0.10,
        floor_mode: str = "exp_min_y",
        **net_kwargs,
    ) -> None:
        super().__init__()
        if q_dim < 3:
            raise ValueError(f"q_dim must be >= 3 (first 3 entries are 3-D world position), got {q_dim}")
        self.n_tokens = n_tokens
        self.q_dim = q_dim
        self.cond_dim = cond_dim
        self.dt = float(dt)
        self.kind = net
        self.floor_y = None if floor_y is None else float(floor_y)
        self.floor_delta = float(floor_delta)
        self.floor_mode = str(floor_mode)
        if self.floor_y is not None:
            if not np.isfinite(self.floor_delta) or self.floor_delta <= 0.0:
                raise ValueError(f"floor_delta must be finite and > 0, got {floor_delta}")
            if self.floor_mode not in ("exp_min_y", "exp_y"):
                raise ValueError(f"floor_mode must be 'exp_min_y' or 'exp_y', got {floor_mode!r}")
            if self.floor_mode == "exp_min_y" and q_dim < 27:
                raise ValueError(
                    f"floor_mode='exp_min_y' requires 27-D cube tokens [centroid(3), 8*rel_corner(24)], got q_dim={q_dim}"
                )
        in_token_dim = 2 * q_dim + cond_dim + (1 if self.floor_y is not None else 0)
        self.in_norm = RunningNorm(in_token_dim)
        self.register_buffer("acc_scale", acc_scale.detach().clone().to(torch.float32).reshape(1, 1, q_dim))
        if net == "mlp":
            self.net = UipcMLP(n_tokens, in_token_dim, q_dim, **net_kwargs)
        elif net == "rigidformer":
            self.net = UipcRigidFormer(n_tokens, in_token_dim, q_dim, **net_kwargs)
        else:
            raise ValueError(f"net must be 'mlp' or 'rigidformer', got {net!r}")

    def floor_feature(self, q: torch.Tensor) -> torch.Tensor:
        """Compute live non-affine IPC floor-clearance proximity ``exp(-max(h, 0) / delta)`` in ``(0, 1]``.

        - ``exp_min_y`` (27-D cube tokens ``[centroid(3), 8*rel_corner(24)]``): ``h = min_k (c_y + rel_{k,y}) - floor_y``.
        - ``exp_y`` (point/centroid tokens): ``h = q_y - floor_y``.
        """
        if self.floor_y is None:
            raise ValueError("floor_feature() called with floor_y=None")
        if self.floor_mode == "exp_min_y":
            cy = q[..., 1:2]
            rel_y = q[..., 4:27:3]
            h = cy + rel_y.amin(dim=-1, keepdim=True) - self.floor_y
        else:
            h = q[..., 1:2] - self.floor_y
        return torch.exp(-torch.clamp(h, min=0.0) / self.floor_delta)

    def features(self, q: torch.Tensor, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """The network's input per token, before the normalizer."""
        if self.floor_y is not None:
            # Dynamically recomputed non-affine floor-contact proximity at every rollout step.
            return torch.cat((q, v, cond, self.floor_feature(q)), dim=-1)
        return torch.cat((q, v, cond), dim=-1)

    def update_norms(self, q: torch.Tensor, v: torch.Tensor, cond: torch.Tensor) -> None:
        """The normalizer's update that ``step(..., update_norms=True)`` makes from the same arguments, on its own."""
        x = self.features(q, v, cond)
        self.in_norm.update(x.reshape(-1, x.shape[-1]))

    def step(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        cond: torch.Tensor,
        dynamic_mask: torch.Tensor,
        q_next_driven: torch.Tensor | None = None,
        v_next_driven: torch.Tensor | None = None,
        *,
        update_norms: bool = False,
        amp: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance ``(q, v)`` by one semi-implicit step ``v' = v + a * dt, q' = q + v' * dt``. ``amp``: the network alone under autocast."""
        x = self.features(q, v, cond)
        if update_norms:
            self.in_norm.update(x.reshape(-1, x.shape[-1]))
        x_n = self.in_norm(x)
        pos = q[..., :3]
        acc = run_net(self.net, amp, x_n, pos) * self.acc_scale
        v_pred = v + acc * self.dt
        q_pred = q + v_pred * self.dt

        mask = dynamic_mask[..., None]
        if q_next_driven is not None and v_next_driven is not None:
            q_out = torch.where(mask, q_pred, q_next_driven)
            v_out = torch.where(mask, v_pred, v_next_driven)
        else:
            q_out = torch.where(mask, q_pred, q)
            v_out = torch.where(mask, v_pred, torch.zeros_like(v))
        return q_out, v_out


def compute_dataset_scales(episodes: list[dict[str, np.ndarray]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel acceleration scale and state scale on dynamic tokens from training episodes."""
    accs = []
    pos_stds = []
    for ep in episodes:
        dyn = ep["dynamic_mask"]
        v = ep["v"][:, dyn, :]  # (T+1, N_dyn, D)
        dt = float(ep["dt"])
        a = (v[2:] - v[1:-1]) / dt  # skip t=0->1 zero-init velocity jump
        accs.append(a.reshape(-1, a.shape[-1]))
        pos_stds.append(ep["q"][:, dyn, :].reshape(-1, ep["q"].shape[-1]))
    all_a = np.concatenate(accs, axis=0)
    all_q = np.concatenate(pos_stds, axis=0)
    acc_scale = np.maximum(np.std(all_a, axis=0), 1e-3).astype(np.float32)
    q_scale = np.maximum(np.std(all_q, axis=0), 1e-3).astype(np.float32)
    return torch.from_numpy(acc_scale), torch.from_numpy(q_scale)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "ENCODERS",
    "UipcMLP",
    "UipcRigidFormer",
    "UipcWorldModel",
    "compute_dataset_scales",
    "count_parameters",
    "encode_abd_fem_stack_episode",
    "encode_kirchhoff_rod_episode",
    "encode_robot_hand_episode",
]
