"""Multi-body RigidFormer with pairwise 3-D contact geometry.

The model shares weights across body tokens. A flat MLP takes a fixed number of input slots and
can depend on their order. Both models use the same integration and normalization code.

1. **Body & boundary tokenization:** Every dynamic rigid/deformable body and every static collider or actuated
   pusher is a token ``i in {0, ..., N-1}`` carrying local state features (orientation, linear/angular velocity,
   geometry/material/action conditioning, and optional non-affine floor/boundary clearance), with global
   translation stripped from per-token self-features when ``translation_equivariant=True``.
2. **Pairwise 3-D geometric contact attention (:class:`GeometricContactBlock`):** Combines 3-D rotary attention
   (:class:`~ndm_gym.worldmodels.rigidformer.Rope3d`) with explicit translation-invariant pairwise contact features
   ``e_ij = [dp_ij / s, r_hat_ij, d_ij / s, exp(-d_ij / delta_k), dv_ij . r_hat_ij, ||dv_ij_perp||, 1_{i==j}]``
   that inject:
   - a per-head attention logit bias (encoding short-range contact locality), and
   - a zero-initialized edge-conditioned value message (encoding directional impulse / normal approach velocity).
3. **Symmetries and transfer to different object counts:**
   - Exact permutation equivariance over body tokens (when ``use_token_id=False``);
   - Exact 3-D (or horizontal, with floor clearance) translation equivariance;
   - Variable-``N`` inference (train on ``N_train`` bodies, roll out ``N_test != N_train`` with the
     identical weights).

:class:`MultiBodyMLP` and :class:`MultiBodyWorldModel` use the same normalizers, acceleration scaling,
semi-implicit integration and masking for static and driven tokens.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.nets import ACTIVATIONS, mlp
from ..core.normalizer import RunningNorm
from .rigidformer import Rope3d, rope_rotate

DEFAULT_CONTACT_DELTAS = (0.05, 0.15, 0.40, 1.00)


def pairwise_contact_geometry(
    pos: torch.Tensor,
    vel: torch.Tensor,
    *,
    pos_scale: float = 0.25,
    vel_scale: float = 1.0,
    deltas: tuple[float, ...] = DEFAULT_CONTACT_DELTAS,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute translation-invariant pairwise 3-D contact features ``(B, N, N, 10 + len(deltas))``.

    For each ordered token pair ``(i, j)``:
    - ``dp_ij / pos_scale`` (3): relative position ``p_j - p_i``
    - ``r_hat_ij`` (3): unit direction from ``i`` to ``j`` (zero on diagonal)
    - ``d_ij / pos_scale`` (1): Euclidean distance ``||p_j - p_i||``
    - ``exp(-d_ij / delta_k)`` (len(deltas)): multi-scale short-range contact proximity gates
    - ``dv_n / vel_scale`` (1): signed relative velocity along ``r_hat_ij`` (negative = approaching)
    - ``dv_t / vel_scale`` (1): tangential relative slip speed perpendicular to ``r_hat_ij``
    - ``is_self`` (1): diagonal indicator ``1_{i == j}``
    """
    dp = pos[:, None, :, :] - pos[:, :, None, :]  # (B, N, N, 3): p_j - p_i
    dist_sq = (dp * dp).sum(dim=-1, keepdim=True)
    dist = torch.sqrt(dist_sq + eps * eps)
    n_tok = pos.shape[1]
    eye = torch.eye(n_tok, device=pos.device, dtype=pos.dtype).view(1, n_tok, n_tok, 1)
    off_diag = 1.0 - eye
    r_hat = (dp / dist) * off_diag

    dv = vel[:, None, :, :] - vel[:, :, None, :]  # (B, N, N, 3): v_j - v_i
    dv_n = (dv * r_hat).sum(dim=-1, keepdim=True)
    dv_perp = dv - dv_n * r_hat
    dv_t = torch.sqrt((dv_perp * dv_perp).sum(dim=-1, keepdim=True) + eps * eps) * off_diag

    gates = [torch.exp(-dist / float(d)) * off_diag for d in deltas]
    return torch.cat(
        (
            dp / float(pos_scale),
            r_hat,
            dist / float(pos_scale),
            *gates,
            dv_n / float(vel_scale),
            dv_t / float(vel_scale),
            eye.expand(pos.shape[0], -1, -1, -1),
        ),
        dim=-1,
    )


class PairwiseGeoEncoder(nn.Module):
    """Shared encoder mapping pairwise 3-D contact invariants to attention logit bias and edge value messages."""

    def __init__(self, edge_dim: int, n_heads: int, head_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.trunk = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.bias_head = nn.Linear(hidden, n_heads)
        self.val_head = nn.Linear(hidden, n_heads * head_dim)
        nn.init.zeros_(self.bias_head.weight)
        nn.init.zeros_(self.bias_head.bias)
        nn.init.zeros_(self.val_head.weight)
        nn.init.zeros_(self.val_head.bias)

    def forward(self, edge_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(attn_bias (B, H, N, N), edge_val (B, H, N, N, hd))``."""
        b, n, _, _ = edge_feat.shape
        h = self.trunk(edge_feat)
        bias = self.bias_head(h).permute(0, 3, 1, 2).contiguous()
        val = self.val_head(h).view(b, n, n, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4).contiguous()
        return bias, val


class GeometricContactBlock(nn.Module):
    """Pre-norm gated Transformer block with 3-D RoPE, compact-support C^1 weighted attention, and edge values.

    When ``contact_weights`` is supplied (``w_ii = 1``, ``w_ij = (1 - min(d_ij / r_cut, 1)^2)^2`` for ``i != j``),
    attention uses the smooth C^1 weighted softmax ``a_ij = w_ij exp(l_ij) / sum_k w_ik exp(l_ik)`` computed without
    ``log(w)`` (avoiding NaN gradients where ``w == 0``). Bodies at ``d_ij >= r_cut`` have exact zero weight and exact
    zero gradient; within ``r_cut``, softmax still normalizes over active neighbors (dilution is eliminated for bodies
    beyond ``r_cut``). Pairwise edge messages are superposed additively via ``contact_env`` without softmax averaging.
    """

    def __init__(self, dim: int, n_heads: int, ffn_mult: float = 2.5, *, use_edge_values: bool = True) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.use_edge_values = use_edge_values
        self.n1 = nn.RMSNorm(dim, eps=1e-6)
        self.qkvg = nn.Linear(dim, 4 * dim, bias=False)
        self.qn = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.kn = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.proj = nn.Linear(dim, dim, bias=False)
        hidden = int(dim * ffn_mult)
        self.n2 = nn.RMSNorm(dim, eps=1e-6)
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        edge_val: torch.Tensor | None = None,
        contact_weights: torch.Tensor | None = None,
        contact_env: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        h, hd = self.n_heads, self.head_dim
        q, k, v, g = self.qkvg(self.n1(x)).view(b, n, 4, h, hd).unbind(2)
        q = rope_rotate(self.qn(q).transpose(1, 2), cos, sin)
        k = rope_rotate(self.kn(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)  # (B, H, N, hd)

        scale = 1.0 / math.sqrt(hd)
        logits = torch.matmul(q, k.transpose(-1, -2)) * scale
        if attn_bias is not None:
            logits = logits + attn_bias
        if contact_weights is not None:
            # Smooth C^1 compact-support weighted softmax: a_ij = w_ij * exp(l_ij) / sum_k w_ik * exp(l_ik),
            # shifted over active entries (w_ik > 0) without log(w) so w_ik == 0 stays finite with zero gradient.
            logits_f = logits.float()
            w_f = contact_weights.float()
            active = w_f > 0.0
            m = logits_f.masked_fill(~active, float("-inf")).amax(dim=-1, keepdim=True)
            safe_diff = torch.where(active, logits_f - m, torch.zeros_like(logits_f))
            w_exp = w_f * torch.exp(safe_diff)
            attn = (w_exp / w_exp.sum(dim=-1, keepdim=True).clamp_min(1e-30)).to(v.dtype)
        else:
            attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v)
        if self.use_edge_values and edge_val is not None:
            if contact_env is not None:
                # Compact-support C^1 additive contact impulse superposition: sum_{j != i} w_env(d_ij) * sigmoid(l_ij) * M_ij
                edge_gate = torch.sigmoid(logits) * contact_env
                out = out + torch.einsum("bhij,bhijd->bhid", edge_gate, edge_val)
            else:
                out = out + torch.einsum("bhij,bhijd->bhid", attn, edge_val)

        out = out.transpose(1, 2) * torch.sigmoid(g)
        x = x + self.proj(out.reshape(b, n, d))
        u, z = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(u * F.silu(z))


class MultiBodyMLP(nn.Module):
    """Fixed-``N`` flat MLP baseline concatenating all tokens (no permutation or translation equivariance)."""

    def __init__(self, n_tokens: int, in_token_dim: int, out_token_dim: int, hidden: tuple[int, ...] = (512, 512, 512)) -> None:
        super().__init__()
        self.n_tokens = n_tokens
        self.out_token_dim = out_token_dim
        self.net = mlp(n_tokens * in_token_dim, list(hidden), n_tokens * out_token_dim, act=ACTIVATIONS["silu"], layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, tok_x: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        del pos, vel
        if tok_x.shape[-2] != self.n_tokens:
            raise ValueError(
                f"MultiBodyMLP requires fixed n_tokens={self.n_tokens}, got {tok_x.shape[-2]} "
                "(flat MLPs cannot zero-shot generalize across token counts)"
            )
        y = self.net(tok_x.flatten(-2))
        return y.unflatten(-1, (self.n_tokens, self.out_token_dim))


class MultiBodyRigidFormer(nn.Module):
    """Variable-``N``, permutation- and translation-equivariant RigidFormer with pairwise 3-D contact attention."""

    def __init__(
        self,
        in_token_dim: int,
        out_token_dim: int,
        *,
        dim: int = 128,
        layers: int = 3,
        heads: int = 4,
        ffn_mult: float = 2.5,
        rope_max_freq: float = 10.0,
        pos_scale: float = 0.25,
        vel_scale: float = 1.0,
        deltas: tuple[float, ...] = DEFAULT_CONTACT_DELTAS,
        edge_hidden: int = 64,
        use_edge_values: bool = True,
        contact_radius: float | None = 0.55,
        use_token_id: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        hd = dim // heads
        rope_dim = 6 * ((3 * hd // 4) // 6)
        if rope_dim < 6:
            raise ValueError(f"head dim {hd} is too small for 3-D RoPE (need dim // heads >= 8)")
        if contact_radius is not None and contact_radius <= 0.0:
            raise ValueError(f"contact_radius must be > 0 or None, got {contact_radius}")
        self.pos_scale = float(pos_scale)
        self.vel_scale = float(vel_scale)
        self.rope_max_freq = float(rope_max_freq)
        self.deltas = tuple(float(d) for d in deltas)
        self.use_edge_values = bool(use_edge_values)
        self.contact_radius = None if contact_radius is None else float(contact_radius)

        self.embed = nn.Linear(in_token_dim, dim)
        if use_token_id:
            if max_tokens is None or max_tokens < 1:
                raise ValueError("use_token_id=True requires max_tokens >= 1")
            self.token_id = nn.Parameter(torch.zeros(max_tokens, dim))
            nn.init.normal_(self.token_id, std=0.02)
        else:
            self.token_id = None

        edge_dim = 10 + len(self.deltas)
        self.geo_enc = PairwiseGeoEncoder(edge_dim, heads, hd, hidden=edge_hidden)
        self.rope = Rope3d(rope_dim, rope_max_freq)
        self.blocks = nn.ModuleList(
            GeometricContactBlock(dim, heads, ffn_mult, use_edge_values=use_edge_values) for _ in range(layers)
        )
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, out_token_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tok_x: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        lead = tok_x.shape[:-2]
        n_tok = tok_x.shape[-2]
        batch = int(np.prod(lead)) if lead else 1

        h = self.embed(tok_x)
        if self.token_id is not None:
            if n_tok > self.token_id.shape[0]:
                raise ValueError(f"n_tokens={n_tok} exceeds max_tokens={self.token_id.shape[0]}")
            h = h + self.token_id[:n_tok]

        tok = h.reshape(batch, n_tok, -1)
        p = pos.reshape(batch, n_tok, 3)
        v = vel.reshape(batch, n_tok, 3)

        # Center RoPE coordinates per batch item for exact numerical translation invariance
        p_centered = (p - p.mean(dim=1, keepdim=True)) / self.pos_scale
        cos, sin = self.rope(p_centered)

        edge_feat = pairwise_contact_geometry(p, v, pos_scale=self.pos_scale, vel_scale=self.vel_scale, deltas=self.deltas)
        attn_bias, edge_val = self.geo_enc(edge_feat)

        contact_weights: torch.Tensor | None = None
        contact_env: torch.Tensor | None = None
        if self.contact_radius is not None:
            dp = p[:, None, :, :] - p[:, :, None, :]
            dist = torch.sqrt((dp * dp).sum(dim=-1) + 1e-12)  # (B, N, N)
            eye = torch.eye(n_tok, device=p.device, dtype=torch.bool).unsqueeze(0)
            u = torch.clamp(dist / self.contact_radius, max=1.0)
            env_off = (1.0 - u * u).pow(2) * (~eye).to(p.dtype)
            # C^1 compact-support attention weights: w_ii = 1, w_ij = (1 - min(d_ij / r_cut, 1)^2)^2 for i != j.
            contact_weights = torch.where(eye, torch.ones_like(env_off), env_off).unsqueeze(1)  # (B, 1, N, N)
            contact_env = env_off.unsqueeze(1)  # (B, 1, N, N)

        for blk in self.blocks:
            tok = blk(tok, cos, sin, attn_bias, edge_val if self.use_edge_values else None, contact_weights, contact_env)
        tok = self.norm(tok).reshape(lead + (n_tok, -1))
        return self.head(tok)


class MultiBodyWorldModel(nn.Module):
    """Unified semi-implicit acceleration world model supporting ``net='rigidformer'`` and ``net='mlp'``.

    Token state layout:
    - ``q``: ``(..., N, q_dim)`` whose first 3 coordinates ``q[..., :3]`` are the body's 3-D world position
      ``(x, y, z)``; remaining ``q[..., 3:]`` are translation-invariant internal coordinates (e.g., 6-D rotation
      or relative corners).
    - ``v``: ``(..., N, q_dim)`` whose first 3 coordinates ``v[..., :3]`` are 3-D world linear velocity.
    - ``cond``: ``(..., N, cond_dim)`` static/material/action conditioning per token.

    Translation equivariance:
    - When ``translation_mode='3d'``, ``q[..., :3]`` is omitted from per-token self-inputs (only ``q[..., 3:]``,
      ``v``, ``cond`` enter the per-token encoder); all 3-D positions act strictly through pairwise relative
      geometry + centered 3-D RoPE.
    - When ``translation_mode='xy'`` (Z-up gravity with horizontal floor at ``floor_z``), horizontal ``(x, y)`` is
      omitted from per-token self-inputs while height ``z - floor_z`` and non-affine floor clearance
      ``exp(-max(z - floor_z, 0) / delta)`` are retained.
    - When ``translation_mode='none'`` (used for flat MLP or explicit global-coordinate ablation), full ``q`` enters
      the token encoder.
    """

    def __init__(
        self,
        q_dim: int,
        cond_dim: int,
        dt: float,
        acc_scale: torch.Tensor,
        *,
        net: str = "rigidformer",
        n_tokens: int | None = None,
        translation_mode: str = "xy",
        floor_z: float | None = 0.0,
        floor_deltas: tuple[float, ...] = (0.04, 0.15),
        arena_half_xy: tuple[float, float] | None = None,
        wall_delta: float = 0.08,
        **net_kwargs,
    ) -> None:
        super().__init__()
        if q_dim < 3:
            raise ValueError(f"q_dim must be >= 3, got {q_dim}")
        if translation_mode not in ("none", "xy", "3d"):
            raise ValueError(f"translation_mode must be 'none', 'xy', or '3d', got {translation_mode!r}")
        self.q_dim = int(q_dim)
        self.cond_dim = int(cond_dim)
        self.dt = float(dt)
        self.kind = net
        self.translation_mode = translation_mode
        self.floor_z = None if floor_z is None else float(floor_z)
        self.floor_deltas = tuple(float(d) for d in floor_deltas)
        self.arena_half_xy = None if arena_half_xy is None else (float(arena_half_xy[0]), float(arena_half_xy[1]))
        self.wall_delta = float(wall_delta)

        q_self_dim = q_dim if translation_mode == "none" else (q_dim - 2 if translation_mode == "xy" else q_dim - 3)
        extra_dim = 0
        if self.floor_z is not None:
            extra_dim += len(self.floor_deltas)
        if self.arena_half_xy is not None:
            extra_dim += 4  # 4 wall proximity gates (-x, +x, -y, +y)
        in_token_dim = q_self_dim + q_dim + cond_dim + extra_dim

        self.in_norm = RunningNorm(in_token_dim)
        self.register_buffer("acc_scale", acc_scale.detach().clone().to(torch.float32).reshape(1, 1, q_dim))

        if net == "rigidformer":
            self.net: nn.Module = MultiBodyRigidFormer(in_token_dim, q_dim, **net_kwargs)
        elif net == "mlp":
            if n_tokens is None or n_tokens < 1:
                raise ValueError("net='mlp' requires n_tokens >= 1")
            self.net = MultiBodyMLP(n_tokens, in_token_dim, q_dim, **net_kwargs)
        else:
            raise ValueError(f"net must be 'rigidformer' or 'mlp', got {net!r}")

    def build_token_features(self, q: torch.Tensor, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.translation_mode == "none":
            parts.append(q)
        elif self.translation_mode == "xy":
            z_rel = q[..., 2:3] - (0.0 if self.floor_z is None else self.floor_z)
            parts.append(torch.cat((z_rel, q[..., 3:]), dim=-1))
        else:  # "3d"
            if self.q_dim > 3:
                parts.append(q[..., 3:])
        parts.extend((v, cond))
        if self.floor_z is not None:
            h = torch.clamp(q[..., 2:3] - self.floor_z, min=0.0)
            for d in self.floor_deltas:
                parts.append(torch.exp(-h / d))
        if self.arena_half_xy is not None:
            hx, hy = self.arena_half_xy
            dx_neg = torch.clamp(q[..., 0:1] + hx, min=0.0)
            dx_pos = torch.clamp(hx - q[..., 0:1], min=0.0)
            dy_neg = torch.clamp(q[..., 1:2] + hy, min=0.0)
            dy_pos = torch.clamp(hy - q[..., 1:2], min=0.0)
            for gap in (dx_neg, dx_pos, dy_neg, dy_pos):
                parts.append(torch.exp(-gap / self.wall_delta))
        return torch.cat(parts, dim=-1)

    def predict_acc(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        cond: torch.Tensor,
        *,
        update_norms: bool = False,
    ) -> torch.Tensor:
        x = self.build_token_features(q, v, cond)
        if update_norms:
            self.in_norm.update(x.reshape(-1, x.shape[-1]))
        x_n = self.in_norm(x)
        return self.net(x_n, q[..., :3], v[..., :3]) * self.acc_scale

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = dynamic_mask[..., None]
        v_in = torch.where(mask, v, v_next_driven) if v_next_driven is not None else v
        acc = self.predict_acc(q, v_in, cond, update_norms=update_norms)
        v_pred = v + acc * self.dt
        q_pred = q + v_pred * self.dt

        if q_next_driven is not None and v_next_driven is not None:
            q_out = torch.where(mask, q_pred, q_next_driven)
            v_out = torch.where(mask, v_pred, v_next_driven)
        else:
            q_out = torch.where(mask, q_pred, q)
            v_out = torch.where(mask, v_pred, torch.zeros_like(v))
        return q_out, v_out


__all__ = [
    "DEFAULT_CONTACT_DELTAS",
    "GeometricContactBlock",
    "MultiBodyMLP",
    "MultiBodyRigidFormer",
    "MultiBodyWorldModel",
    "PairwiseGeoEncoder",
    "pairwise_contact_geometry",
]
