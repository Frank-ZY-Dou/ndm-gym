"""High-resolution, high-stiffness, and multi-layer deformable scenes for Newton ``SolverNeDO`` beside ``SolverVBD``.

Adds five procedural 4K–10K-vertex scenes (zero external assets, leaving the existing four scenes in ``newton_env.py``
untouched) plus full-trajectory analytical static/dynamic collider-penetration, mesh edge-strain, sliding-invariant
closest-point multi-layer signed-distance non-inversion, and threshold-quality pass evaluators.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from .newton_env import (
    CLOTH_DENSITY,
    FRAME_DT,
    NedoNewtonEnv,
    _finish_model,
    _import_newton_deps,
    _shape_cfg,
    _xform,
    default_cloth_grasp_action,
)

HighResSceneName = Literal[
    "cloth_drape_4k_stiff",
    "cloth_drape_10k_stiff",
    "multilayer_cloth_5k",
    "grasp_cloth_4k_stiff",
    "soft_beam_4k_stiff",
]

HIGHRES_SCENES: tuple[HighResSceneName, ...] = (
    "cloth_drape_4k_stiff",
    "cloth_drape_10k_stiff",
    "multilayer_cloth_5k",
    "grasp_cloth_4k_stiff",
    "soft_beam_4k_stiff",
)

HIGHRES_PARTICLE_COUNTS: dict[HighResSceneName, int] = {
    "cloth_drape_4k_stiff": 65 * 65,
    "cloth_drape_10k_stiff": 101 * 101,
    "multilayer_cloth_5k": 2 * 49 * 49,
    "grasp_cloth_4k_stiff": 65 * 65,
    "soft_beam_4k_stiff": 25 * 13 * 13,
}

HIGHRES_DEFAULT_FRAMES: dict[HighResSceneName, int] = {
    "cloth_drape_4k_stiff": 180,
    "cloth_drape_10k_stiff": 180,
    "multilayer_cloth_5k": 180,
    "grasp_cloth_4k_stiff": 240,
    "soft_beam_4k_stiff": 150,
}

MULTILAYER_GRID_N = 49  # 48x48 cells -> 49x49 = 2,401 vertices per cloth layer
MULTILAYER_LAYER_VERTS = MULTILAYER_GRID_N * MULTILAYER_GRID_N
SOFT_BEAM_ANVIL_X_MIN = 0.09
SOFT_BEAM_ANVIL_Y_HALF = 0.12


@dataclass(frozen=True)
class HighResNedoConfig:
    """Validated configuration for :class:`HighResNedoNewtonEnv` (independent of the 4-scene ``NedoNewtonConfig``)."""

    scene: HighResSceneName
    solver: Literal["nedo", "vbd"] = "nedo"
    iterations: int = 10
    sim_dt: float = 1.0 / 300.0
    frame_dt: float = FRAME_DT
    device: str | None = None
    use_cuda_graph: bool = False
    soft_contact_gap: float = 0.01

    def __post_init__(self) -> None:
        if self.scene not in HIGHRES_SCENES:
            raise ValueError(f"scene must be one of {HIGHRES_SCENES}, got {self.scene!r}")
        if self.solver not in ("nedo", "vbd"):
            raise ValueError(f"solver must be 'nedo' or 'vbd', got {self.solver!r}")
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if self.sim_dt <= 0.0 or self.frame_dt <= 0.0 or self.frame_dt < self.sim_dt:
            raise ValueError(f"Require 0 < sim_dt <= frame_dt, got sim_dt={self.sim_dt}, frame_dt={self.frame_dt}")
        substeps = round(self.frame_dt / self.sim_dt)
        if substeps < 1 or abs(substeps * self.sim_dt - self.frame_dt) > 1e-6 * self.frame_dt:
            raise ValueError(
                f"frame_dt ({self.frame_dt}) must be an integer multiple of sim_dt ({self.sim_dt})"
            )
        if self.soft_contact_gap < 0.0:
            raise ValueError(f"soft_contact_gap must be >= 0, got {self.soft_contact_gap}")


@dataclass(frozen=True)
class StaticCollider:
    """Analytical collider specification for exact penetration depth verification."""

    kind: Literal["ground", "sphere", "box"]
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.0
    half_extents: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class HighResQualityMetrics:
    """Full-trajectory physical quality diagnostics for threshold-based comparison of NeDO and VBD."""

    finite: bool
    max_penetration_mm: float | None
    penetrating_pct: float | None
    max_penetration_frame: int | None
    edge_strain_p99: float | None
    max_edge_ratio: float | None
    interlayer_min_gap_mm: float | None
    interlayer_inverted_pct: float | None
    soft_min_z: float | None
    soft_max_z: float | None
    soft_mean_z: float | None
    traj_min_z: float | None
    ref_rmse_mm: float | None
    ref_traj_rmse_mm: float | None
    passed_equal_quality: bool
    detail: str


def mesh_edges_from_faces(faces: np.ndarray) -> np.ndarray:
    """Unique undirected mesh edges ``(E, 2)`` from triangle faces ``(F, 3)``."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0:
        return np.empty((0, 2), dtype=np.int64)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    return np.unique(np.sort(edges, axis=1), axis=0)


def _quat_inv_rotate(pts: np.ndarray, q_xyzw: np.ndarray) -> np.ndarray:
    """Rotate vectors ``pts (N, 3)`` by the inverse of unit quaternion ``(qx, qy, qz, qw)``."""
    qx, qy, qz, qw = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
    qv = np.array([-qx, -qy, -qz], dtype=np.float64)
    t = 2.0 * np.cross(qv[None, :], pts)
    return pts + qw * t + np.cross(qv[None, :], t)


def compute_collider_penetration(
    points: np.ndarray,
    colliders: tuple[StaticCollider, ...],
    *,
    body_q: np.ndarray | None = None,
    body_box_extents: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return ``(max_penetration_mm, penetrating_pct)`` for ``points (N, 3)`` against static & dynamic box colliders."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or (not colliders and (body_q is None or body_box_extents is None)):
        return 0.0, 0.0
    max_depth_per_pt = np.zeros(len(pts), dtype=np.float64)
    for col in colliders:
        if col.kind == "ground":
            z0 = float(col.center[2])
            depth = np.maximum(0.0, z0 - pts[:, 2])
        elif col.kind == "sphere":
            c = np.asarray(col.center, dtype=np.float64)
            dist = np.linalg.norm(pts - c[None, :], axis=-1)
            depth = np.maximum(0.0, float(col.radius) - dist)
        elif col.kind == "box":
            c = np.asarray(col.center, dtype=np.float64)
            he = np.asarray(col.half_extents, dtype=np.float64)
            rel = np.abs(pts - c[None, :])
            inside = np.all(rel < he[None, :], axis=-1)
            depth = np.where(inside, np.min(he[None, :] - rel, axis=-1), 0.0)
        else:
            raise ValueError(f"Unknown collider kind {col.kind!r}")
        max_depth_per_pt = np.maximum(max_depth_per_pt, depth)

    if body_q is not None and body_box_extents is not None:
        bq = np.asarray(body_q, dtype=np.float64).reshape(-1, 7)
        ext = np.asarray(body_box_extents, dtype=np.float64).reshape(-1, 3)
        for bi in range(min(len(bq), len(ext))):
            local = _quat_inv_rotate(pts - bq[bi, :3][None, :], bq[bi, 3:7])
            rel = np.abs(local)
            he = ext[bi]
            inside = np.all(rel < he[None, :], axis=-1)
            depth = np.where(inside, np.min(he[None, :] - rel, axis=-1), 0.0)
            max_depth_per_pt = np.maximum(max_depth_per_pt, depth)

    max_pen_mm = float(max_depth_per_pt.max() * 1e3)
    if max_pen_mm <= 1e-9:
        max_pen_mm = 0.0
    pen_pct = float(100.0 * np.mean(max_depth_per_pt > 1e-4))
    return max_pen_mm, pen_pct


def compute_edge_strain(
    rest_points: np.ndarray,
    curr_points: np.ndarray,
    edges: np.ndarray,
) -> tuple[float, float]:
    """Return ``(edge_strain_p99, max_edge_ratio)`` across all ``edges (E, 2)``."""
    if len(edges) == 0:
        return 0.0, 1.0
    l0 = np.linalg.norm(rest_points[edges[:, 0]] - rest_points[edges[:, 1]], axis=-1)
    l1 = np.linalg.norm(curr_points[edges[:, 0]] - curr_points[edges[:, 1]], axis=-1)
    ratio = l1 / np.maximum(l0, 1e-9)
    strain = np.abs(ratio - 1.0)
    return float(np.percentile(strain, 99)), float(np.max(ratio))


@lru_cache(maxsize=8)
def _cloth_grid_topology(grid_n: int) -> dict[str, np.ndarray]:
    """Precompute triangulated ``grid_n x grid_n`` cloth topology for angle-weighted closest-point signed distance."""
    n_verts = grid_n * grid_n
    tris_list: list[tuple[int, int, int]] = []
    for r in range(grid_n - 1):
        for c in range(grid_n - 1):
            v00 = r * grid_n + c
            v10 = (r + 1) * grid_n + c
            v01 = r * grid_n + (c + 1)
            v11 = (r + 1) * grid_n + (c + 1)
            tris_list.append((v00, v10, v11))
            tris_list.append((v00, v11, v01))
    tris = np.asarray(tris_list, dtype=np.int64)  # (F, 3)
    n_tris = len(tris)

    # Incident triangles per vertex (padded to max 6 with -1).
    v_inc: list[list[int]] = [[] for _ in range(n_verts)]
    for ti, (a, b, c) in enumerate(tris_list):
        v_inc[a].append(ti)
        v_inc[b].append(ti)
        v_inc[c].append(ti)
    vert_tris = np.full((n_verts, 6), -1, dtype=np.int64)
    for vi, lst in enumerate(v_inc):
        vert_tris[vi, : len(lst)] = lst

    # Unique undirected edges, edge -> incident triangles (up to 2), and triangle -> 3 edge indices (ab, bc, ca).
    edge_map: dict[tuple[int, int], int] = {}
    edge_tris_list: list[list[int]] = []
    tri_edges = np.empty((n_tris, 3), dtype=np.int64)
    for ti, (a, b, c) in enumerate(tris_list):
        for slot, (u, v) in enumerate(((a, b), (b, c), (c, a))):
            key = (u, v) if u < v else (v, u)
            eid = edge_map.get(key)
            if eid is None:
                eid = len(edge_tris_list)
                edge_map[key] = eid
                edge_tris_list.append([ti])
            else:
                edge_tris_list[eid].append(ti)
            tri_edges[ti, slot] = eid

    n_edges = len(edge_tris_list)
    edge_tris = np.full((n_edges, 2), -1, dtype=np.int64)
    is_boundary_edge = np.zeros(n_edges, dtype=bool)
    for eid, tlist in enumerate(edge_tris_list):
        edge_tris[eid, : len(tlist)] = tlist
        if len(tlist) == 1:
            is_boundary_edge[eid] = True

    is_boundary_vert = np.zeros(n_verts, dtype=bool)
    for r in range(grid_n):
        for c in range(grid_n):
            if r == 0 or r == grid_n - 1 or c == 0 or c == grid_n - 1:
                is_boundary_vert[r * grid_n + c] = True

    return {
        "tris": tris,
        "vert_tris": vert_tris,
        "tri_edges": tri_edges,
        "edge_tris": edge_tris,
        "is_boundary_edge": is_boundary_edge,
        "is_boundary_vert": is_boundary_vert,
    }


def _closest_point_on_triangles(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized closest point on triangles ``(a, b, c)`` to points ``p`` (Ericson §5.1.5).

    Inputs have matching shape ``(..., 3)``. Returns ``(q_star (..., 3), dist2 (...), region (...))`` with
    ``region`` codes: ``0`` = face interior, ``1`` = edge AB, ``2`` = edge BC, ``3`` = edge CA,
    ``4`` = vertex A, ``5`` = vertex B, ``6`` = vertex C.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = p - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = p - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: face interior barycentric projection.
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v_face = vb / safe_denom
    w_face = vc / safe_denom
    q = a + ab * v_face[..., None] + ac * w_face[..., None]
    reg = np.zeros(p.shape[:-1], dtype=np.int8)

    # Edge BC (region 2)
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    bc_den = (d4 - d3) + (d5 - d6)
    w_bc = np.where(np.abs(bc_den) > 1e-18, (d4 - d3) / np.where(np.abs(bc_den) > 1e-18, bc_den, 1.0), 0.0)
    w_bc = np.clip(w_bc, 0.0, 1.0)
    q = np.where(m_bc[..., None], b + (c - b) * w_bc[..., None], q)
    reg = np.where(m_bc, 2, reg)

    # Edge CA (region 3)
    m_ca = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    ca_den = d2 - d6
    w_ca = np.where(np.abs(ca_den) > 1e-18, d2 / np.where(np.abs(ca_den) > 1e-18, ca_den, 1.0), 0.0)
    w_ca = np.clip(w_ca, 0.0, 1.0)
    q = np.where(m_ca[..., None], a + ac * w_ca[..., None], q)
    reg = np.where(m_ca, 3, reg)

    # Edge AB (region 1)
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    ab_den = d1 - d3
    v_ab = np.where(np.abs(ab_den) > 1e-18, d1 / np.where(np.abs(ab_den) > 1e-18, ab_den, 1.0), 0.0)
    v_ab = np.clip(v_ab, 0.0, 1.0)
    q = np.where(m_ab[..., None], a + ab * v_ab[..., None], q)
    reg = np.where(m_ab, 1, reg)

    # Vertex C (region 6)
    m_c = (d6 >= 0.0) & (d5 <= d6)
    q = np.where(m_c[..., None], c, q)
    reg = np.where(m_c, 6, reg)

    # Vertex B (region 5)
    m_b = (d3 >= 0.0) & (d4 <= d3)
    q = np.where(m_b[..., None], b, q)
    reg = np.where(m_b, 5, reg)

    # Vertex A (region 4)
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    q = np.where(m_a[..., None], a, q)
    reg = np.where(m_a, 4, reg)

    diff = p - q
    dist2 = np.sum(diff * diff, axis=-1)
    return q, dist2, reg


def _nearest_k_vertices(top: np.ndarray, bot: np.ndarray, k_use: int, chunk_size: int = 128) -> np.ndarray:
    """Return indices ``(V, k_use)`` of the ``k_use`` closest ``bot`` vertices per ``top`` vertex using L2-cached float32 chunks."""
    n_top = len(top)
    t32 = np.ascontiguousarray(top, dtype=np.float32)
    b32 = np.ascontiguousarray(bot, dtype=np.float32)
    b32_t = np.ascontiguousarray(b32.T)
    b_sq = np.sum(b32 * b32, axis=-1)[None, :]
    out = np.empty((n_top, k_use), dtype=np.int64)
    for start in range(0, n_top, chunk_size):
        tc = t32[start : start + chunk_size]
        rows = np.arange(len(tc))
        # top_sq is constant per row, so minimizing b_sq - 2 * tc @ b32_t is identical to minimizing ||tc - b32||^2.
        d2 = b_sq - 2.0 * (tc @ b32_t)
        if k_use <= 4:
            for j in range(k_use):
                idx = np.argmin(d2, axis=1)
                out[start : start + len(tc), j] = idx
                if j + 1 < k_use:
                    d2[rows, idx] = np.inf
        else:
            out[start : start + len(tc)] = np.argpartition(d2, kth=k_use - 1, axis=1)[:, :k_use]
    return out


def compute_multilayer_inversion(
    points: np.ndarray,
    *,
    rest_points: np.ndarray | None = None,
    grid_n: int = MULTILAYER_GRID_N,
    tol_m: float = 0.002,
    nearest_k: int = 2,
    _orient: float | None = None,
) -> tuple[float, float]:
    """Sliding-invariant closest-point signed surface distance for two stacked ``grid_n x grid_n`` cloth layers.

    For each top-layer vertex, finds the exact closest point ``q*`` on the triangulated bottom-layer surface (searching
    all triangles incident to the ``nearest_k`` closest bottom vertices) and signs the displacement ``(p - q*)`` with
    the Bærentzen–Aanæs angle-weighted pseudonormal at ``q*`` (face normal in triangle interiors, adjacent-face average
    on shared edges, angle-weighted vertex normal at vertices). Vertices whose closest point clamps onto the open outer
    rim of the bottom cloth (lateral overhang past the hem) are excluded from pass-through counting.

    Returns ``(min_signed_gap_mm, inverted_pct)`` over overlapping top-layer vertices, where ``inverted_pct`` is the
    percentage with signed distance ``< -tol_m``.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n_layer = grid_n * grid_n
    if len(pts) != 2 * n_layer:
        raise ValueError(f"Expected {2 * n_layer} vertices for 2 x {grid_n}x{grid_n} multilayer cloth, got {len(pts)}")
    bot = pts[:n_layer]
    top = pts[n_layer:]

    topo = _cloth_grid_topology(grid_n)
    tris = topo["tris"]
    vert_tris = topo["vert_tris"]
    tri_edges = topo["tri_edges"]
    edge_tris = topo["edge_tris"]
    is_boundary_edge = topo["is_boundary_edge"]
    is_boundary_vert = topo["is_boundary_vert"]

    # Determine consistent outward (+z at rest) winding orientation once from rest_points (or current frame if omitted).
    if _orient is None:
        ref_bot = bot if rest_points is None else np.asarray(rest_points, dtype=np.float64).reshape(-1, 3)[:n_layer]
        ra, rb, rc = ref_bot[tris[:, 0]], ref_bot[tris[:, 1]], ref_bot[tris[:, 2]]
        orient = 1.0 if float(np.mean(np.cross(rb - ra, rc - ra)[:, 2])) >= 0.0 else -1.0
    else:
        orient = float(_orient)

    # Unit face normals, edge pseudonormals, and angle-weighted vertex pseudonormals on the deformed bottom surface.
    va, vb, vc = bot[tris[:, 0]], bot[tris[:, 1]], bot[tris[:, 2]]
    fn_raw = orient * np.cross(vb - va, vc - va)
    fn_len = np.linalg.norm(fn_raw, axis=-1, keepdims=True)
    fn = np.where(fn_len > 1e-12, fn_raw / np.maximum(fn_len, 1e-12), np.array([0.0, 0.0, 1.0]))

    e_t0 = edge_tris[:, 0]
    e_t1 = edge_tris[:, 1]
    en_raw = fn[e_t0] + np.where((e_t1 >= 0)[:, None], fn[np.maximum(e_t1, 0)], 0.0)
    en_len = np.linalg.norm(en_raw, axis=-1, keepdims=True)
    en = np.where(en_len > 1e-12, en_raw / np.maximum(en_len, 1e-12), fn[e_t0])

    def _corner_angle(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        un = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        vn_v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        return np.arccos(np.clip(np.sum(un * vn_v, axis=-1), -1.0, 1.0))

    ang_a = _corner_angle(vb - va, vc - va)
    ang_b = _corner_angle(vc - vb, va - vb)
    ang_c = _corner_angle(va - vc, vb - vc)
    vn_raw = np.empty((n_layer, 3), dtype=np.float64)
    t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
    for ax in range(3):
        vn_raw[:, ax] = (
            np.bincount(t0, weights=ang_a * fn[:, ax], minlength=n_layer)
            + np.bincount(t1, weights=ang_b * fn[:, ax], minlength=n_layer)
            + np.bincount(t2, weights=ang_c * fn[:, ax], minlength=n_layer)
        )
    vn_len = np.linalg.norm(vn_raw, axis=-1, keepdims=True)
    vn = np.where(vn_len > 1e-12, vn_raw / np.maximum(vn_len, 1e-12), np.array([0.0, 0.0, 1.0]))

    # Find nearest_k bottom vertices per top vertex via cache-friendly chunked BLAS distance search.
    k_use = min(max(1, int(nearest_k)), n_layer)
    nn_verts = _nearest_k_vertices(top, bot, k_use)

    # Gather all incident triangles of those K nearest bottom vertices: shape (V, 6*K).
    cand_tris = vert_tris[nn_verts].reshape(n_layer, -1)  # (V, M) with -1 padding
    valid_c = cand_tris >= 0
    safe_tris = np.maximum(cand_tris, 0)

    pa = bot[tris[safe_tris, 0]]  # (V, M, 3)
    pb = bot[tris[safe_tris, 1]]
    pc = bot[tris[safe_tris, 2]]
    p_exp = np.broadcast_to(top[:, None, :], pa.shape)
    q_cand, d2_cand, reg_cand = _closest_point_on_triangles(p_exp, pa, pb, pc)
    d2_cand = np.where(valid_c, d2_cand, np.inf)

    best_idx = np.argmin(d2_cand, axis=1)
    row_idx = np.arange(n_layer)
    best_tri = safe_tris[row_idx, best_idx]
    best_q = q_cand[row_idx, best_idx]
    best_reg = reg_cand[row_idx, best_idx]

    # Select angle-weighted pseudonormal and open-rim flag for each top vertex's closest feature.
    pseudo_n = fn[best_tri].copy()
    on_open_rim = np.zeros(n_layer, dtype=bool)
    for slot, reg_code in enumerate((1, 2, 3)):
        m = best_reg == reg_code
        if np.any(m):
            eids = tri_edges[best_tri[m], slot]
            pseudo_n[m] = en[eids]
            on_open_rim[m] = is_boundary_edge[eids]
    for slot, reg_code in enumerate((4, 5, 6)):
        m = best_reg == reg_code
        if np.any(m):
            vids = tris[best_tri[m], slot]
            pseudo_n[m] = vn[vids]
            on_open_rim[m] = is_boundary_vert[vids]

    signed_gap = np.sum((top - best_q) * pseudo_n, axis=-1)
    interior = ~on_open_rim
    if not np.any(interior):
        return 0.0, 0.0
    int_gaps = signed_gap[interior]
    min_gap_mm = float(int_gaps.min() * 1e3)
    inverted_pct = float(100.0 * np.mean(int_gaps < -float(tol_m)))
    return min_gap_mm, inverted_pct


def evaluate_highres_quality(
    scene: HighResSceneName,
    rest_q: np.ndarray,
    particle_q: np.ndarray,
    surface_faces: np.ndarray,
    colliders: tuple[StaticCollider, ...],
    *,
    finite: bool = True,
    ref_q: np.ndarray | None = None,
    body_q: np.ndarray | None = None,
    body_box_extents: np.ndarray | None = None,
    max_pen_thresh_mm: float = 3.0,
    max_strain_p99: float = 0.15,
    max_ratio_thresh: float = 2.5,
    max_interlayer_inv_pct: float = 0.5,
) -> HighResQualityMetrics:
    """Evaluate full-trajectory physical quality gates across all frames of ``particle_q`` (``(T, N, 3)`` or ``(N, 3)``).

    ``ref_q`` (if supplied) is used strictly to compute reported distance to the VBD reference (``ref_rmse_mm`` /
    ``ref_traj_rmse_mm``) and does NOT enter the physics pass/fail gate. Raises loudly instead of silently dropping
    the multilayer gate on wrong vertex count or the dynamic-box gate on missing ``body_q`` in ``grasp_cloth_4k_stiff``.
    """
    if scene not in HIGHRES_SCENES:
        raise ValueError(f"Unknown high-res scene {scene!r}; expected one of {HIGHRES_SCENES}")
    rq = np.asarray(rest_q, dtype=np.float64)
    pq_raw = np.asarray(particle_q, dtype=np.float64)
    if pq_raw.ndim == 2:
        q_seq = pq_raw[None, :, :]
    elif pq_raw.ndim == 3:
        q_seq = pq_raw
    else:
        raise ValueError(f"Expected particle_q with 2 or 3 dims, got shape {pq_raw.shape}")

    if scene == "multilayer_cloth_5k" and q_seq.shape[1] != 2 * MULTILAYER_LAYER_VERTS:
        raise ValueError(
            f"multilayer_cloth_5k requires {2 * MULTILAYER_LAYER_VERTS} vertices for inter-layer checking; "
            f"got {q_seq.shape[1]}"
        )
    if scene == "grasp_cloth_4k_stiff" and (body_q is None or body_box_extents is None):
        raise ValueError("grasp_cloth_4k_stiff requires body_q and body_box_extents for dynamic gripper box checking")

    bq_seq: np.ndarray | None = None
    if body_q is not None and body_box_extents is not None:
        bq_raw = np.asarray(body_q, dtype=np.float64)
        bq_seq = bq_raw[None, :, :] if bq_raw.ndim == 2 else bq_raw

    is_fin = bool(finite) and bool(np.isfinite(q_seq).all()) and (bq_seq is None or bool(np.isfinite(bq_seq).all()))
    if not is_fin:
        return HighResQualityMetrics(
            finite=False,
            max_penetration_mm=None,
            penetrating_pct=None,
            max_penetration_frame=None,
            edge_strain_p99=None,
            max_edge_ratio=None,
            interlayer_min_gap_mm=None,
            interlayer_inverted_pct=None,
            soft_min_z=None,
            soft_max_z=None,
            soft_mean_z=None,
            traj_min_z=None,
            ref_rmse_mm=None,
            ref_traj_rmse_mm=None,
            passed_equal_quality=False,
            detail="non-finite state",
        )

    edges = mesh_edges_from_faces(surface_faces)
    max_pen_mm = 0.0
    max_pen_pct = 0.0
    max_pen_frame: int | None = None
    worst_strain_p99 = 0.0
    worst_ratio = 1.0
    worst_inv_pct: float | None = 0.0 if scene == "multilayer_cloth_5k" else None
    min_gap_mm: float | None = float("inf") if scene == "multilayer_cloth_5k" else None
    ml_orient: float | None = None
    if scene == "multilayer_cloth_5k":
        ml_tris = _cloth_grid_topology(MULTILAYER_GRID_N)["tris"]
        rbot = rq[:MULTILAYER_LAYER_VERTS]
        ra, rb, rc = rbot[ml_tris[:, 0]], rbot[ml_tris[:, 1]], rbot[ml_tris[:, 2]]
        ml_orient = 1.0 if float(np.mean(np.cross(rb - ra, rc - ra)[:, 2])) >= 0.0 else -1.0

    for t in range(q_seq.shape[0]):
        bq_t = None if bq_seq is None else bq_seq[min(t, bq_seq.shape[0] - 1)]
        pen_mm, pen_pct = compute_collider_penetration(q_seq[t], colliders, body_q=bq_t, body_box_extents=body_box_extents)
        if pen_mm > max_pen_mm:
            max_pen_mm = pen_mm
            max_pen_frame = t
        max_pen_pct = max(max_pen_pct, pen_pct)

        s_p99, m_ratio = compute_edge_strain(rq, q_seq[t], edges)
        worst_strain_p99 = max(worst_strain_p99, s_p99)
        worst_ratio = max(worst_ratio, m_ratio)

        if scene == "multilayer_cloth_5k":
            gap_mm, inv_pct = compute_multilayer_inversion(q_seq[t], _orient=ml_orient)
            assert min_gap_mm is not None and worst_inv_pct is not None
            min_gap_mm = min(min_gap_mm, gap_mm)
            worst_inv_pct = max(worst_inv_pct, inv_pct)

    if min_gap_mm == float("inf"):
        min_gap_mm = None
        worst_inv_pct = None

    fq = q_seq[-1]
    lo_z, hi_z, mean_z = float(fq[:, 2].min()), float(fq[:, 2].max()), float(fq[:, 2].mean())
    if scene == "soft_beam_4k_stiff":
        over_anvil = (q_seq[:, :, 0] >= SOFT_BEAM_ANVIL_X_MIN) & (np.abs(q_seq[:, :, 1]) <= SOFT_BEAM_ANVIL_Y_HALF)
        if not np.any(over_anvil):
            raise ValueError("soft_beam_4k_stiff trajectory has no particles over the anvil footprint (x >= 0.09, |y| <= 0.12)")
        traj_min_z = float(q_seq[:, :, 2][over_anvil].min())
    else:
        traj_min_z = float(q_seq[:, :, 2].min())

    ref_rmse: float | None = None
    ref_traj_rmse: float | None = None
    if ref_q is not None:
        ref_arr = np.asarray(ref_q, dtype=np.float64)
        if not np.isfinite(ref_arr).all():
            raise ValueError("Reference trajectory contains non-finite values")
        if ref_arr.ndim == 3:
            if ref_arr.shape != q_seq.shape:
                raise ValueError(f"Reference trajectory shape {ref_arr.shape} != simulated shape {q_seq.shape}")
            diff_all = q_seq - ref_arr
            ref_traj_rmse = float(np.sqrt(np.mean(np.sum(diff_all * diff_all, axis=-1))) * 1e3)
            diff_last = fq - ref_arr[-1]
            ref_rmse = float(np.sqrt(np.mean(np.sum(diff_last * diff_last, axis=-1))) * 1e3)
        elif ref_arr.ndim == 2:
            if ref_arr.shape != fq.shape:
                raise ValueError(f"Reference final frame shape {ref_arr.shape} != simulated shape {fq.shape}")
            diff_last = fq - ref_arr
            ref_rmse = float(np.sqrt(np.mean(np.sum(diff_last * diff_last, axis=-1))) * 1e3)
        else:
            raise ValueError(f"Expected ref_q with 2 or 3 dims, got shape {ref_arr.shape}")

    if scene in ("cloth_drape_4k_stiff", "cloth_drape_10k_stiff", "multilayer_cloth_5k"):
        # Central sphere apex is 0.295 m (0.305 m multilayer); taller side box top is 0.20 m.
        # Requiring hi_z > 0.25 m guarantees cloth remains draped over the central sphere, not merely the 0.20 m box.
        scene_ok = (lo_z > -0.005) and (hi_z > 0.25)
        if scene == "multilayer_cloth_5k" and worst_inv_pct is not None:
            scene_ok = scene_ok and (worst_inv_pct <= max_interlayer_inv_pct)
    elif scene == "grasp_cloth_4k_stiff":
        scene_ok = (lo_z > -0.01) and (hi_z > 0.08)
    elif scene == "soft_beam_4k_stiff":
        # Beam starts at z=0.140 m (20 mm above anvil top z=0.120 m); traj_min_z over the anvil footprint (x >= 0.09 m)
        # must descend >= 8 mm toward/onto the anvil without blowing up.
        scene_ok = (traj_min_z <= 0.132) and (lo_z > 0.10) and (hi_z < 0.45)
    else:
        raise AssertionError(scene)

    passed = (
        is_fin
        and scene_ok
        and (max_pen_mm <= max_pen_thresh_mm)
        and (worst_strain_p99 <= max_strain_p99)
        and (worst_ratio <= max_ratio_thresh)
    )
    frame_tag = "none" if max_pen_frame is None else f"f{max_pen_frame}"
    detail = (
        f"pen={max_pen_mm:.2f}mm@{frame_tag}(<={max_pen_thresh_mm:.1f}), "
        f"strain_p99={worst_strain_p99:.4f}(<={max_strain_p99:.2f}), "
        f"max_ratio={worst_ratio:.2f}, z=[{lo_z:.3f},{hi_z:.3f}]m"
    )
    if worst_inv_pct is not None and min_gap_mm is not None:
        detail += f", inv={worst_inv_pct:.2f}%(min_gap={min_gap_mm:.1f}mm)"
    if ref_rmse is not None:
        detail += f", dist_vbd_ref={ref_rmse:.2f}mm"
    return HighResQualityMetrics(
        finite=is_fin,
        max_penetration_mm=max_pen_mm,
        penetrating_pct=max_pen_pct,
        max_penetration_frame=max_pen_frame,
        edge_strain_p99=worst_strain_p99,
        max_edge_ratio=worst_ratio,
        interlayer_min_gap_mm=min_gap_mm,
        interlayer_inverted_pct=worst_inv_pct,
        soft_min_z=lo_z,
        soft_max_z=hi_z,
        soft_mean_z=mean_z,
        traj_min_z=traj_min_z,
        ref_rmse_mm=ref_rmse,
        ref_traj_rmse_mm=ref_traj_rmse,
        passed_equal_quality=passed,
        detail=detail,
    )


def build_highres_newton_scene_model(
    scene: HighResSceneName,
    *,
    device: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build one of the five high-resolution / stiff / multi-layer procedural Newton models."""
    newton, wp, _ = _import_newton_deps(need_nedo=False)
    builder = newton.ModelBuilder()

    if scene in ("cloth_drape_4k_stiff", "cloth_drape_10k_stiff"):
        is_10k = scene == "cloth_drape_10k_stiff"
        n = 100 if is_10k else 64
        span = 0.64
        cell = span / n
        stiff_mult = 10.0 if is_10k else 5.0
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=2.0e4))
        colliders = [StaticCollider("ground", (0.0, 0.0, 0.0))]

        for bx, by, hz in ((-0.15, -0.06, 0.07), (0.15, 0.06, 0.10)):
            builder.add_shape_box(-1, xform=_xform(wp, bx, by, hz), hx=0.075, hy=0.075, hz=hz, cfg=_shape_cfg(newton, ke=2.0e4))
            colliders.append(StaticCollider("box", (bx, by, hz), half_extents=(0.075, 0.075, hz)))
        builder.add_shape_sphere(-1, xform=_xform(wp, 0.0, 0.0, 0.22), radius=0.075, cfg=_shape_cfg(newton, ke=2.0e4))
        colliders.append(StaticCollider("sphere", (0.0, 0.0, 0.22), radius=0.075))

        half = 0.5 * span
        builder.add_cloth_grid(
            pos=wp.vec3(-half, -half, 0.36),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            cell_x=cell,
            cell_y=cell,
            mass=CLOTH_DENSITY * cell * cell,
            particle_radius=max(0.002, 0.45 * cell),
            tri_ke=10.0 * stiff_mult,
            tri_ka=20.0 * stiff_mult,
            tri_kd=0.0,
            edge_ke=1.0e-3 * stiff_mult,
            edge_kd=0.0,
        )
        model = _finish_model(builder, device=device, soft_ke=2.0e3, soft_mu=0.5)
        solver_opts = {
            "particle_enable_self_contact": True,
            "particle_self_contact_margin": 0.004,
            "particle_self_contact_gap": 0.004,
        }
        return model, {
            "solver_options": solver_opts,
            "action_dim": 0,
            "default_frames": 180,
            "colliders": tuple(colliders),
            "body_box_extents": None,
        }

    if scene == "multilayer_cloth_5k":
        # Two vertically aligned 48x48 stiff cloth layers (2 x 2,401 = 4,802 vertices, 25 mm initial vertical gap)
        # draping directly atop each other over a static sphere and twin pedestals.
        n = MULTILAYER_GRID_N - 1  # 48
        span = 0.60
        cell = span / n
        stiff_mult = 5.0
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=2.0e4))
        colliders = [StaticCollider("ground", (0.0, 0.0, 0.0))]
        builder.add_shape_sphere(-1, xform=_xform(wp, 0.0, 0.0, 0.22), radius=0.085, cfg=_shape_cfg(newton, ke=2.0e4))
        colliders.append(StaticCollider("sphere", (0.0, 0.0, 0.22), radius=0.085))
        for bx, by, hz in ((-0.16, 0.0, 0.08), (0.16, 0.0, 0.08)):
            builder.add_shape_box(-1, xform=_xform(wp, bx, by, hz), hx=0.06, hy=0.14, hz=hz, cfg=_shape_cfg(newton, ke=2.0e4))
            colliders.append(StaticCollider("box", (bx, by, hz), half_extents=(0.06, 0.14, hz)))

        half = 0.5 * span
        for z0 in (0.34, 0.365):
            builder.add_cloth_grid(
                pos=wp.vec3(-half, -half, z0),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=n,
                dim_y=n,
                cell_x=cell,
                cell_y=cell,
                mass=CLOTH_DENSITY * cell * cell,
                particle_radius=0.003,
                tri_ke=10.0 * stiff_mult,
                tri_ka=20.0 * stiff_mult,
                tri_kd=0.0,
                edge_ke=1.0e-3 * stiff_mult,
                edge_kd=0.0,
            )
        model = _finish_model(builder, device=device, soft_ke=2.0e3, soft_mu=0.5)
        solver_opts = {
            "particle_enable_self_contact": True,
            "particle_self_contact_margin": 0.005,
            "particle_self_contact_gap": 0.005,
        }
        return model, {
            "solver_options": solver_opts,
            "action_dim": 0,
            "default_frames": 180,
            "colliders": tuple(colliders),
            "body_box_extents": None,
        }

    if scene == "grasp_cloth_4k_stiff":
        # 64x64 (4,225 vertices, 9.6x finer) and 5x stiffer upgrade of grasp_cloth with the same 3-DoF robotic gripper.
        n = 64
        span = 0.32
        cell = span / n
        stiff_mult = 5.0
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=1.0e4))
        half = 0.5 * span
        builder.add_cloth_grid(
            pos=wp.vec3(-half, -half, 0.012),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            cell_x=cell,
            cell_y=cell,
            mass=CLOTH_DENSITY * cell * cell,
            particle_radius=0.0025,
            tri_ke=10.0 * stiff_mult,
            tri_ka=20.0 * stiff_mult,
            tri_kd=0.0,
            edge_ke=1.0e-3 * stiff_mult,
            edge_kd=0.0,
        )
        palm = builder.add_link(xform=_xform(wp, 0.0, 0.0, 0.24))
        builder.add_shape_box(palm, hx=0.13, hy=0.03, hz=0.015, cfg=_shape_cfg(newton, ke=1.0e4))
        lift = builder.add_joint_prismatic(
            parent=-1,
            child=palm,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=_xform(wp, 0.0, 0.0, 0.24),
            child_xform=_xform(wp, 0.0, 0.0, 0.0),
            target_pos=0.0,
            target_ke=4.0e3,
            target_kd=40.0,
            limit_lower=-0.25,
            limit_upper=0.5,
        )
        joints = [lift]
        for side in (-1.0, 1.0):
            finger = builder.add_link(xform=_xform(wp, side * 0.09, 0.0, 0.14))
            builder.add_shape_box(finger, hx=0.012, hy=0.03, hz=0.085, cfg=_shape_cfg(newton, ke=1.0e4, mu=1.0))
            joints.append(
                builder.add_joint_prismatic(
                    parent=palm,
                    child=finger,
                    axis=wp.vec3(1.0, 0.0, 0.0),
                    parent_xform=_xform(wp, side * 0.09, 0.0, -0.10),
                    child_xform=_xform(wp, 0.0, 0.0, 0.0),
                    target_pos=0.0,
                    target_ke=3.0e3,
                    target_kd=30.0,
                    limit_lower=-0.085,
                    limit_upper=0.085,
                )
            )
        builder.add_articulation(joints)
        model = _finish_model(builder, device=device, soft_ke=1.0e4, soft_mu=1.0)
        solver_opts = {
            "particle_enable_self_contact": True,
            "particle_self_contact_margin": 0.004,
            "particle_self_contact_gap": 0.004,
        }
        extents = np.array([[0.13, 0.03, 0.015], [0.012, 0.03, 0.085], [0.012, 0.03, 0.085]], dtype=np.float32)
        return model, {
            "solver_options": solver_opts,
            "action_dim": 3,
            "default_frames": 240,
            "colliders": (StaticCollider("ground", (0.0, 0.0, 0.0)),),
            "body_box_extents": extents,
        }

    if scene == "soft_beam_4k_stiff":
        # 24x12x12 (4,225 vertices, 19.6x finer than grasp_soft) 10x stiffer volumetric Neo-Hookean cantilever beam
        # (L=0.528 m, b=0.144 m, h=0.120 m, L/h=4.4, rho=1000 kg/m^3, E=1.5e6 Pa -> Euler-Bernoulli static sag ~53 mm)
        # clamped at x=-0.26 m with bottom at z=0.140 m, 20 mm above the static rigid anvil top (z=0.120 m) so the
        # beam visibly deflects onto and impacts the anvil under self-weight.
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=2.0e4))
        anvil_c, anvil_he = (0.18, 0.0, 0.060), (0.09, 0.12, 0.060)
        builder.add_shape_box(
            -1,
            xform=_xform(wp, *anvil_c),
            hx=anvil_he[0],
            hy=anvil_he[1],
            hz=anvil_he[2],
            cfg=_shape_cfg(newton, ke=2.0e4),
        )
        colliders = (
            StaticCollider("ground", (0.0, 0.0, 0.0)),
            StaticCollider("box", anvil_c, half_extents=anvil_he),
        )
        nx, ny, nz = 24, 12, 12
        cell_x, cell_y, cell_z = 0.022, 0.012, 0.010
        young, nu = 1.5e6, 0.35
        builder.add_soft_grid(
            pos=wp.vec3(-0.26, -0.5 * ny * cell_y, 0.140),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=nx,
            dim_y=ny,
            dim_z=nz,
            cell_x=cell_x,
            cell_y=cell_y,
            cell_z=cell_z,
            density=1000.0,
            k_mu=young / (2.0 * (1.0 + nu)),
            k_lambda=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
            k_damp=0.0,
            particle_radius=0.004,
            fix_left=True,
        )
        model = _finish_model(builder, device=device, soft_ke=2.0e4, soft_mu=0.6)
        return model, {
            "solver_options": {},
            "action_dim": 0,
            "default_frames": 150,
            "colliders": colliders,
            "body_box_extents": None,
        }

    raise ValueError(f"Unsupported high-res scene: {scene!r}")


class HighResNedoNewtonEnv(NedoNewtonEnv):
    """Subclass of :class:`NedoNewtonEnv` supporting the five 4K–10K-vertex stiff scenes."""

    def __init__(
        self,
        scene: HighResSceneName,
        solver: Literal["nedo", "vbd"] = "nedo",
        *,
        iterations: int = 10,
        sim_dt: float = 1.0 / 300.0,
        frame_dt: float = FRAME_DT,
        device: str | None = None,
        use_cuda_graph: bool = False,
        soft_contact_gap: float = 0.01,
    ) -> None:
        self.highres_scene: HighResSceneName = scene
        self.cfg: Any = HighResNedoConfig(
            scene=scene,
            solver=solver,
            iterations=iterations,
            sim_dt=sim_dt,
            frame_dt=frame_dt,
            device=device,
            use_cuda_graph=use_cuda_graph,
            soft_contact_gap=soft_contact_gap,
        )
        self._newton, self._wp, solver_nedo_cls = _import_newton_deps(need_nedo=(solver == "nedo"))
        self.model, meta = build_highres_newton_scene_model(scene, device=device)
        if use_cuda_graph and not bool(self.model.device.is_cuda):
            raise ValueError(f"use_cuda_graph=True requires a CUDA device, got model device {self.model.device!s}")
        self.action_dim = int(meta["action_dim"])
        self.default_frames = int(meta["default_frames"])
        self.body_box_extents = meta["body_box_extents"]
        self.colliders: tuple[StaticCollider, ...] = meta["colliders"]
        self.substeps = round(frame_dt / sim_dt)
        self.sim_dt = sim_dt
        self._solver_opts = dict(meta["solver_options"])

        self.pipeline = self._newton.CollisionPipeline(self.model, soft_contact_gap=soft_contact_gap)
        if solver == "nedo":
            assert solver_nedo_cls is not None
            self.solver = solver_nedo_cls(
                self.model,
                iterations=iterations,
                collision_pipeline=self.pipeline,
                **self._solver_opts,
            )
        else:
            self.solver = self._newton.solvers.SolverVBD(
                self.model,
                iterations=iterations,
                collision_pipeline=self.pipeline,
                **self._solver_opts,
            )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self._rest_particle_mean_z = (
            float(self.model.particle_q.numpy()[:, 2].mean()) if self.model.particle_count > 0 else None
        )
        self.sim_time = 0.0
        self.frame = 0
        self._graph = None
        self.cuda_graph_captured = False
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    def default_action(self, sim_time: float | None = None) -> np.ndarray | None:
        if self.highres_scene == "grasp_cloth_4k_stiff":
            return default_cloth_grasp_action(self.sim_time if sim_time is None else sim_time)
        return None
