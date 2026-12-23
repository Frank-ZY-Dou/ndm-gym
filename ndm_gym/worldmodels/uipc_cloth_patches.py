"""Patch-based neural dynamics world models for ``libuipc`` ``bunny_cloth`` (see ``docs/libuipc.md``).

Reuses :mod:`ndm_gym.worldmodels.shell_patches` directly (geodesic farthest-point patching, polar-decomposition
shape matching, uncentered PCA residual modes, exact moving-frame kinematics decode, and semi-implicit patch-frame
integration) on ``libuipc``'s 400-vertex ``grid20x20.obj`` cloth draping over the fixed ``bunny0.msh`` ABD bunny.

Both :class:`BunnyClothMLP` and :class:`BunnyClothRigidFormer` receive identical per-patch features
(``shell_patches.patch_tokens`` + nearest bunny-surface contact vector/distance in the patch frame + material moduli),
predict the same per-patch accelerations ``(a, alpha, qdd)``, and integrate/decode with identical kinematics.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ..core.nets import ACTIVATIONS, mlp
from ..core.normalizer import RunningNorm
from .rigidformer import Block, Rope3d
from .shell_patches import (
    PatchLayout,
    PatchState,
    decode,
    fit_modes,
    integrate,
    mesh_edges,
    patch_layout,
    patch_tokens,
    partition_patches,
    project,
    residual,
    shape_match,
)
from .uipc_accel import run_net

CONTACT_DIM = 4  # nearest bunny surface point in patch frame (3) + distance (1)
MATERIAL_DIM = 2  # log10(stretch_young) - 4, log10(bending_young) - 4
OBSTACLE_DIM = 6  # bunny centroid (3) + bounding-box half-extents (3)


def vertex_area_masses(rest: np.ndarray, faces: np.ndarray, density: float = 200.0, thickness: float = 0.002) -> np.ndarray:
    """Lumped positive vertex masses from rest triangle areas (1/3 of each incident triangle's mass)."""
    v = np.asarray(rest, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    if np.any(areas <= 0.0):
        raise ValueError("vertex_area_masses: degenerate rest triangle with non-positive area")
    tri_mass = areas * (density * thickness)
    masses = np.zeros(len(v), dtype=np.float64)
    for col in range(3):
        np.add.at(masses, f[:, col], tri_mass / 3.0)
    if np.any(masses <= 0.0):
        raise ValueError("vertex_area_masses: mesh contains isolated vertex with zero mass")
    return masses


def build_bunny_patch_encoding(
    rest: np.ndarray,
    faces: np.ndarray,
    train_x: torch.Tensor,
    *,
    k: int = 32,
    m: int = 6,
    start: int = 0,
) -> tuple[PatchLayout, torch.Tensor, np.ndarray]:
    """Partition the cloth rest mesh into ``k`` geodesic patches and fit ``m`` uncentered PCA residual modes.

    Args:
        rest: ``(n, 3)`` rest vertex coordinates.
        faces: ``(F, 3)`` triangle indices.
        train_x: ``(N_samples, n, 3)`` cloth vertex positions from training frames.
        k: number of connected geodesic patches (default 32 on the 400-vertex grid -> ~12.5 verts/patch).
        m: number of uncentered PCA modes per patch.
    """
    masses = vertex_area_masses(rest, faces)
    labels, _ = partition_patches(rest, faces, k=k, start=start)
    layout = patch_layout(labels, rest, masses, dtype=torch.float32, device=train_x.device)
    zero = torch.zeros_like(train_x)
    c, r, _, _ = shape_match(train_x, zero, layout)
    d, _ = residual(train_x, zero, c, r, torch.zeros_like(c), torch.zeros_like(c), layout)
    basis, _ = fit_modes(d, layout, m=m)
    return layout, basis, labels


def encode_cloth_sequence(x: torch.Tensor, layout: PatchLayout, basis: torch.Tensor, dt: float) -> PatchState:
    """Encode a vertex trajectory ``x (T, n, 3)`` into patch states with backward-difference rates matching ``integrate``."""
    from ..core.rotations import so3_log

    zero = torch.zeros_like(x)
    c, r, _, _ = shape_match(x, zero, layout)
    d, _ = residual(x, zero, c, r, torch.zeros_like(c), torch.zeros_like(c), layout)
    q = project(d, basis)
    v = torch.zeros_like(c)
    v[1:] = (c[1:] - c[:-1]) / dt
    w = torch.zeros_like(c)
    w[1:] = so3_log(r[1:] @ r[:-1].transpose(-1, -2)) / dt
    qd = torch.zeros_like(q)
    qd[1:] = (q[1:] - q[:-1]) / dt
    return PatchState(c, r, v, w, q, qd)


def nearest_surface_features(c: torch.Tensor, r: torch.Tensor, obstacle_pts: torch.Tensor) -> torch.Tensor:
    """For each patch centroid ``c (..., K, 3)`` and rotation ``r (..., K, 3, 3)``, find the nearest point in
    ``obstacle_pts (M, 3)`` and return ``[R^T (p_near - c), ||p_near - c||]`` of shape ``(..., K, 4)``."""
    lead = c.shape[:-2]
    k = c.shape[-2]
    c_flat = c.reshape(-1, k, 3)
    diff = obstacle_pts[None, None, :, :] - c_flat[:, :, None, :]  # (B, K, M, 3)
    dist2 = (diff * diff).sum(dim=-1)  # (B, K, M)
    min_d2, idx = dist2.min(dim=-1)  # (B, K)
    near_pts = obstacle_pts[idx]  # (B, K, 3)
    rel_w = (near_pts - c_flat).reshape(*lead, k, 3)
    rel_local = (r.transpose(-1, -2) @ rel_w.unsqueeze(-1)).squeeze(-1)
    dist = torch.sqrt(min_d2.clamp(min=0.0)).reshape(*lead, k, 1)
    return torch.cat((rel_local, dist), dim=-1)


def edge_strain_stats(x: np.ndarray, rest: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    """Return ``(p99_edge_strain, max_edge_strain)`` of a cloth mesh relative to rest."""
    edges = mesh_edges(faces)
    rest_len = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    cur_len = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    strain = np.abs(cur_len / rest_len - 1.0)
    return float(np.quantile(strain, 0.99)), float(strain.max())


def bunny_patch_feature_dim(m: int) -> int:
    return 15 + 2 * m + CONTACT_DIM + MATERIAL_DIM


class BunnyClothMLP(nn.Module):
    """Flat MLP concatenating all ``K`` patch tokens + bunny obstacle descriptor -> per-patch accelerations."""

    def __init__(self, k: int, m: int, hidden: tuple[int, ...] = (512, 512, 512)) -> None:
        super().__init__()
        self.k, self.m = k, m
        in_dim = k * bunny_patch_feature_dim(m) + OBSTACLE_DIM
        out_dim = k * (6 + m)
        self.net = mlp(in_dim, list(hidden), out_dim, act=ACTIVATIONS["silu"], layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, patch_x: torch.Tensor, obs_x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        del pos
        x = torch.cat((patch_x.flatten(-2), obs_x), dim=-1)
        return self.net(x).unflatten(-1, (self.k, 6 + self.m))


class BunnyClothRigidFormer(nn.Module):
    """Patch-token Transformer with 3-D RoPE on patch centroids and bunny centroid (``rigidformer.Block``)."""

    def __init__(
        self,
        k: int,
        m: int,
        *,
        dim: int = 128,
        layers: int = 3,
        heads: int = 4,
        ffn_mult: float = 2.5,
        registers: int = 2,
        rope_max_freq: float = 10.0,
        pos_scale: float = 0.25,
    ) -> None:
        super().__init__()
        hd = dim // heads
        rope_dim = 6 * ((3 * hd // 4) // 6)
        if dim % heads != 0 or rope_dim < 6:
            raise ValueError(f"Invalid (dim={dim}, heads={heads}) for 3-D RoPE")
        self.k, self.m, self.n_reg, self.pos_scale = k, m, registers, pos_scale
        self.embed_patch = nn.Linear(bunny_patch_feature_dim(m), dim)
        self.embed_obs = nn.Linear(OBSTACLE_DIM, dim)
        self.patch_id = nn.Parameter(torch.zeros(k, dim))
        self.registers = nn.Parameter(torch.zeros(registers, dim))
        nn.init.normal_(self.patch_id, std=0.02)
        nn.init.normal_(self.registers, std=0.02)
        self.rope = Rope3d(rope_dim, rope_max_freq)
        self.blocks = nn.ModuleList(Block(dim, heads, ffn_mult, 0) for _ in range(layers))
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, 6 + m)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, patch_x: torch.Tensor, obs_x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        lead = patch_x.shape[:-2]
        batch = math.prod(lead)
        p_tok = self.embed_patch(patch_x) + self.patch_id
        o_tok = self.embed_obs(obs_x).unsqueeze(-2)
        regs = self.registers.expand(lead + self.registers.shape)
        tok = torch.cat((p_tok, o_tok, regs), dim=-2).reshape(batch, self.k + 1 + self.n_reg, -1)
        reg_pos = torch.zeros(lead + (self.n_reg, 3), dtype=pos.dtype, device=pos.device)
        p = torch.cat((pos, reg_pos), dim=-2).reshape(batch, self.k + 1 + self.n_reg, 3) / self.pos_scale
        cos, sin = self.rope(p)
        for blk in self.blocks:
            tok = blk(tok, cos, sin, None)
        tok = self.norm(tok).reshape(lead + (self.k + 1 + self.n_reg, -1))
        return self.head(tok[..., : self.k, :])


class BunnyClothWorldModel(nn.Module):
    """Patch-NDM wrapper for ``bunny_cloth`` supporting ``net='mlp'`` and ``net='rigidformer'`` identically."""

    def __init__(
        self,
        layout: PatchLayout,
        basis: torch.Tensor,
        bunny_surface_verts: torch.Tensor,
        dt: float,
        out_scale: torch.Tensor,
        *,
        net: str = "mlp",
        **net_kwargs,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.dt = float(dt)
        self.k = layout.k
        self.m = basis.shape[-1]
        self.kind = net
        self.register_buffer("basis", basis.detach().clone().to(torch.float32))
        pts = bunny_surface_verts.detach().clone().to(torch.float32).reshape(-1, 3)
        self.register_buffer("bunny_pts", pts)
        c_min, c_max = pts.min(dim=0).values, pts.max(dim=0).values
        obs_desc = torch.cat((0.5 * (c_min + c_max), 0.5 * (c_max - c_min)), dim=0)
        self.register_buffer("obs_desc", obs_desc)
        self.register_buffer("obs_center", 0.5 * (c_min + c_max))
        self.register_buffer("out_scale", out_scale.detach().clone().to(torch.float32).reshape(1, 1, 6 + self.m))
        self.norm_patch = RunningNorm(bunny_patch_feature_dim(self.m))
        if net == "mlp":
            self.net = BunnyClothMLP(self.k, self.m, **net_kwargs)
        elif net == "rigidformer":
            self.net = BunnyClothRigidFormer(self.k, self.m, **net_kwargs)
        else:
            raise ValueError(f"net must be 'mlp' or 'rigidformer', got {net!r}")

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse)
        self.layout = self.layout.to(self.basis.device, self.basis.dtype)
        return out

    def features(self, state: PatchState, material: torch.Tensor) -> torch.Tensor:
        """The network's input per patch, before the normalizer."""
        near = nearest_surface_features(state.c, state.r, self.bunny_pts)
        mat = material[..., None, :].expand(*state.c.shape[:-2], self.k, MATERIAL_DIM)
        return torch.cat((patch_tokens(state), near, mat), dim=-1)

    def update_norms(self, state: PatchState, material: torch.Tensor) -> None:
        """The normalizer's update that ``step(..., update_norms=True)`` makes from the same arguments, on its own."""
        p_feat = self.features(state, material)
        self.norm_patch.update(p_feat.reshape(-1, p_feat.shape[-1]))

    def step(self, state: PatchState, material: torch.Tensor, *, update_norms: bool = False, amp: torch.dtype | None = None) -> PatchState:
        """Advance cloth ``PatchState`` by one step given per-batch material descriptor ``(..., 2)``. ``amp``: the network alone under autocast."""
        lead = state.c.shape[:-2]
        p_feat = self.features(state, material)
        if update_norms:
            self.norm_patch.update(p_feat.reshape(-1, p_feat.shape[-1]))
        p_n = self.norm_patch(p_feat)
        obs_x = self.obs_desc.expand(*lead, OBSTACLE_DIM)
        obs_pos = self.obs_center.expand(*lead, 1, 3)
        pos = torch.cat((state.c, obs_pos), dim=-2)
        acc = run_net(self.net, amp, p_n, obs_x, pos) * self.out_scale
        return integrate(state, acc[..., :3], acc[..., 3:6], acc[..., 6:], self.dt)

    def decode_vertices(self, state: PatchState) -> torch.Tensor:
        x, _, _ = decode(state, self.layout, self.basis)
        return x
