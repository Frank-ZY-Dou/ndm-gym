"""Patch encoding of a thin shell for world models: one state per patch of vertices, used
alike by the MLP world models (all patches concatenated) and by the RigidFormer (one token per patch, beside the rigid bodies).

The rest mesh is split once into K patches (``partition_patches``: farthest-point seeds by distance along the mesh edges, each
vertex to its nearest seed, so every patch is connected). A patch's state is

- a best-fit rigid frame by shape matching (``shape_match``): the mass-weighted centroid c and the rotation R of the polar
  decomposition A = R S of A = sum_i m_i (x_i - c) Xbar_i^T, Xbar_i the vertex's rest offset from the patch's rest centroid;
  the centroid's velocity v and the frame's angular velocity w, the exact rate of R: with Omega = R^T Rdot,
  R^T Adot - Adot^T R = Omega S + S Omega, so (tr(S) I - S) w_body = vee(R^T Adot - Adot^T R) and w = R w_body;
- the residual in that frame, d_i = R^T (x_i - c) - Xbar_i, on the patch's first m modes (``fit_modes``: the uncentred
  principal components of d over a dataset, so q = 0 is the rest shape), and its rate
  ddot_i = R^T (v_i - v - w x (x_i - c)), the exact time derivative of d_i.

A rigidly moving patch has d = 0 and returns its motion exactly. ``decode`` maps patch states, and accelerations
(a, alpha, qddot) when given, back to the vertices by the kinematics of a point in a moving frame:
x_i = c + r_i with r_i = R (Xbar_i + U_i q); v_i = v + w x r_i + R U_i qdot;
a_i = a + alpha x r_i + w x (w x r_i) + 2 w x (R U_i qdot) + R U_i qddot.
What the modes do not span is what the encoding loses (``decode(encode(x)) - x``).

Every residual of a shape-matched patch satisfies sum_i m_i d_i = 0 and has a symmetric sum_i m_i d_i Xbar_i^T, so the modes
fitted to such residuals do too, and a decoded patch shape-matches back to its own frame while its stretch stays positive
definite: ``encode(decode(state)) == state`` for coefficients in the modes' span.

Patches are stored padded to the largest patch (``PatchLayout``: vertex index, mask, mass with zeros on the padding, rest
offsets), so every operation is a batched tensor operation over (..., K, P).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..core.rotations import mat_to_6d, so3_exp

STATE_DIMS = {"c": 3, "R6": 6, "v": 3, "w": 3}  # per patch, before the 2 m mode coefficients and rates (``patch_tokens``)


def mesh_edges(faces: np.ndarray) -> np.ndarray:
    """The unique undirected edges (E, 2) of a triangle mesh (F, 3), each as (low, high), sorted."""
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def partition_patches(rest: np.ndarray, faces: np.ndarray, k: int, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split a connected triangle mesh into ``k`` patches by distance along its edges (lengths at rest).

    Farthest-point seeds: the first is vertex ``start``, each next one the vertex farthest from all seeds so far (the lowest
    index on ties). Each vertex joins its nearest seed (one multi-source Dijkstra); a vertex's predecessor on its shortest path
    joins the same seed, so every patch is connected. Returns (labels (n,) in 0..k-1, the seeds' vertex ids (k,)). Raises on a
    disconnected mesh or k outside 1..n."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    rest = np.asarray(rest, dtype=np.float64)
    n = rest.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"partition_patches: k={k} must be in 1..{n} (the vertex count)")
    e = mesh_edges(faces)
    if e.size and (e.min() < 0 or e.max() >= n):
        raise ValueError("partition_patches: a face indexes a vertex outside 0..n-1")
    length = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
    if np.any(length <= 0.0):
        raise ValueError("partition_patches: the rest mesh has a zero-length edge")
    graph = coo_matrix((length, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    seeds = [int(start)]
    dist = dijkstra(graph, directed=False, indices=seeds[0])
    if not np.all(np.isfinite(dist)):
        raise ValueError(f"partition_patches: the mesh is not connected ({int(np.sum(~np.isfinite(dist)))} vertices unreachable)")
    for _ in range(1, k):
        nxt = int(np.argmax(dist))
        seeds.append(nxt)
        dist = np.minimum(dist, dijkstra(graph, directed=False, indices=nxt))
    _, _, source = dijkstra(graph, directed=False, indices=seeds, min_only=True, return_predecessors=True)
    seed_pos = {s: i for i, s in enumerate(seeds)}
    labels = np.array([seed_pos[int(s)] for s in source], dtype=np.int64)
    return labels, np.array(seeds, dtype=np.int64)


@dataclass(frozen=True)
class PatchLayout:
    """K patches padded to P vertices. ``index`` (K, P) the vertex ids (padding repeats the patch's first vertex), ``mask``
    (K, P), ``mass`` (K, P) with zeros on the padding, ``rest`` (K, P, 3) the rest offsets from each patch's mass-weighted rest
    centroid ``rest_centroid`` (K, 3) (zeros on the padding), ``n`` the vertex count."""

    index: torch.Tensor
    mask: torch.Tensor
    mass: torch.Tensor
    rest: torch.Tensor
    rest_centroid: torch.Tensor
    n: int

    @property
    def k(self) -> int:
        return self.index.shape[0]

    @property
    def p(self) -> int:
        return self.index.shape[1]

    def to(self, device=None, dtype=None) -> PatchLayout:
        return PatchLayout(self.index.to(device), self.mask.to(device), self.mass.to(device, dtype), self.rest.to(device, dtype),
                           self.rest_centroid.to(device, dtype), self.n)  # fmt: skip


def patch_layout(labels: np.ndarray, rest: np.ndarray, mass: np.ndarray, dtype=torch.float32, device=None) -> PatchLayout:
    """The padded layout of a partition. Raises unless every patch has at least three vertices, positive masses and rest
    offsets that span a plane (shape matching needs a rotation that is determined)."""
    labels = np.asarray(labels, dtype=np.int64)
    rest = np.asarray(rest, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    n = labels.shape[0]
    if rest.shape != (n, 3) or mass.shape != (n,):
        raise ValueError(f"patch_layout: rest {rest.shape} and mass {mass.shape} must be ({n}, 3) and ({n},)")
    if np.any(mass <= 0.0):
        raise ValueError("patch_layout: every vertex needs a positive mass")
    k = int(labels.max()) + 1
    members = [np.flatnonzero(labels == i) for i in range(k)]
    sizes = np.array([len(m) for m in members])
    if np.any(sizes < 3):
        raise ValueError(f"patch_layout: patches {np.flatnonzero(sizes < 3).tolist()} have fewer than three vertices")
    p = int(sizes.max())
    index = np.zeros((k, p), dtype=np.int64)
    mask = np.zeros((k, p), dtype=bool)
    pm = np.zeros((k, p))
    off = np.zeros((k, p, 3))
    cen = np.zeros((k, 3))
    for i, m in enumerate(members):
        index[i, : len(m)], index[i, len(m) :] = m, m[0]
        mask[i, : len(m)] = True
        pm[i, : len(m)] = mass[m]
        cen[i] = (mass[m, None] * rest[m]).sum(0) / mass[m].sum()
        off[i, : len(m)] = rest[m] - cen[i]
        sv = np.linalg.svd(off[i, : len(m)], compute_uv=False)
        if sv[1] <= 1e-9 * max(sv[0], 1e-30):
            raise ValueError(f"patch_layout: patch {i}'s rest vertices are collinear")
    as_t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    return PatchLayout(torch.as_tensor(index, device=device), torch.as_tensor(mask, device=device), as_t(pm), as_t(off), as_t(cen), n)


def gather(x: torch.Tensor, layout: PatchLayout) -> torch.Tensor:
    """Per-vertex values (..., n, D) -> per-patch (..., K, P, D) (padding repeats a vertex; weigh it by ``layout.mass``)."""
    return x.index_select(-2, layout.index.reshape(-1)).reshape(x.shape[:-2] + layout.index.shape + x.shape[-1:])


def _scatter_index(layout: PatchLayout) -> tuple[torch.Tensor, torch.Tensor]:
    """The vertex ids of the layout's real (unpadded) entries and their flat (K x P) positions, found once per layout object, so a
    scatter after the first copies nothing from the device to the host (a step captured in a CUDA graph can hold it)."""
    cached = getattr(layout, "_scatter_cache", None)
    if cached is None or cached[0].device != layout.index.device:
        kp = torch.nonzero(layout.mask.reshape(-1)).reshape(-1)
        cached = (layout.index.reshape(-1)[kp], kp)
        object.__setattr__(layout, "_scatter_cache", cached)  # a cache on the frozen layout
    return cached


def scatter(xp: torch.Tensor, layout: PatchLayout) -> torch.Tensor:
    """Per-patch values (..., K, P, D) -> per-vertex (..., n, D); every vertex is in exactly one patch."""
    vid, kp = _scatter_index(layout)
    out = xp.new_zeros(xp.shape[:-3] + (layout.n,) + xp.shape[-1:])
    out[..., vid, :] = xp.reshape(xp.shape[:-3] + (-1,) + xp.shape[-1:])[..., kp, :]
    return out


def _vee(m: torch.Tensor) -> torch.Tensor:
    return torch.stack((m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]), -1)


def shape_match(x: torch.Tensor, v: torch.Tensor, layout: PatchLayout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Best-fit rigid frames of the patches from vertex positions and velocities (..., n, 3): the centroids c (..., K, 3), the
    polar rotations R (..., K, 3, 3), the centroids' velocities v (..., K, 3) and the frames' angular velocities w (..., K, 3),
    world frame. See the module's docstring for the formulas."""
    xp, vp = gather(x, layout), gather(v, layout)
    m = layout.mass
    mt = m.sum(-1)[..., None]
    c = (m[..., None] * xp).sum(-2) / mt
    vc = (m[..., None] * vp).sum(-2) / mt
    a = torch.einsum("...kp,...kpi,kpj->...kij", m.expand(xp.shape[:-1]), xp - c[..., None, :], layout.rest)
    u, _, vh = torch.linalg.svd(a)
    flip = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0).to(a.dtype)
    u = torch.cat((u[..., :2], u[..., 2:] * flip[..., None, None]), -1)
    r = u @ vh
    s = r.transpose(-1, -2) @ a
    s = 0.5 * (s + s.transpose(-1, -2))
    adot = torch.einsum("...kp,...kpi,kpj->...kij", m.expand(vp.shape[:-1]), vp - vc[..., None, :], layout.rest)
    g = r.transpose(-1, -2) @ adot
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    tr = s.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    w_body = torch.linalg.solve(tr * eye - s, _vee(g - g.transpose(-1, -2)).unsqueeze(-1)).squeeze(-1)
    return c, r, vc, (r @ w_body.unsqueeze(-1)).squeeze(-1)


def residual(x: torch.Tensor, v: torch.Tensor, c: torch.Tensor, r: torch.Tensor, vc: torch.Tensor, w: torch.Tensor,
             layout: PatchLayout) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """The residuals in the patch frames d = R^T (x - c) - Xbar and their rates R^T (v - vc - w x (x - c)), (..., K, P, 3),
    zero on the padding."""
    rel = gather(x, layout) - c[..., None, :]
    vrel = gather(v, layout) - vc[..., None, :] - torch.linalg.cross(w[..., None, :].expand_as(rel), rel)
    rt = r.transpose(-1, -2)[..., None, :, :]
    keep = layout.mask[..., None].to(rel.dtype)
    d = ((rt @ rel.unsqueeze(-1)).squeeze(-1) - layout.rest) * keep
    dd = (rt @ vrel.unsqueeze(-1)).squeeze(-1) * keep
    return d, dd


def fit_modes(d: torch.Tensor, layout: PatchLayout, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each patch's first ``m`` modes from residual samples d (N, K, P, 3): the right singular vectors of the uncentred
    (N, 3P) sample matrix, as columns of the basis (K, 3P, m), zero on the padding, each signed so that its largest entry is
    positive; and every patch's singular values (K, min(N, 3P)). Raises when a patch cannot carry m modes (3 x its vertex count
    - 6, the residual's dimension) or the samples are fewer than m."""
    n_samples = d.shape[0]
    sizes = layout.mask.sum(-1)
    if n_samples < m:
        raise ValueError(f"fit_modes: {n_samples} samples for {m} modes")
    if torch.any(3 * sizes - 6 < m):
        raise ValueError(f"fit_modes: patches {torch.nonzero(3 * sizes - 6 < m).flatten().tolist()} have fewer than {m} residual dimensions")
    mat = d.reshape(n_samples, layout.k, 3 * layout.p).transpose(0, 1)
    _, sv, vh = torch.linalg.svd(mat, full_matrices=False)
    basis = vh[:, :m].transpose(-1, -2)
    peak = basis.gather(-2, basis.abs().argmax(-2, keepdim=True))
    return basis * torch.where(peak < 0, -1.0, 1.0).to(basis.dtype), sv


def project(d: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Residuals (..., K, P, 3) -> mode coefficients (..., K, m)."""
    return torch.einsum("...kp,kpm->...km", d.reshape(d.shape[:-2] + (-1,)), basis)


@dataclass
class PatchState:
    """Per patch, world frame: centroid c (..., K, 3), rotation r (..., K, 3, 3), centroid velocity v, angular velocity w
    (..., K, 3), mode coefficients q and rates qd (..., K, m)."""

    c: torch.Tensor
    r: torch.Tensor
    v: torch.Tensor
    w: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor


def encode(x: torch.Tensor, v: torch.Tensor, layout: PatchLayout, basis: torch.Tensor) -> PatchState:
    """Vertex positions and velocities (..., n, 3) -> patch states."""
    c, r, vc, w = shape_match(x, v, layout)
    d, dd = residual(x, v, c, r, vc, w, layout)
    return PatchState(c, r, vc, w, project(d, basis), project(dd, basis))


def decode(state: PatchState, layout: PatchLayout, basis: torch.Tensor, a: torch.Tensor | None = None, alpha: torch.Tensor | None = None,
           qdd: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:  # fmt: skip
    """Patch states -> vertex positions and velocities (..., n, 3), and accelerations when the patches' linear and angular
    accelerations a, alpha (..., K, 3) and mode accelerations qdd (..., K, m) are given (all three or none)."""
    if (a is None) != (alpha is None) or (a is None) != (qdd is None):
        raise ValueError("decode: give all of a, alpha and qdd, or none")
    shape = state.q.shape[:-1] + (layout.p, 3)

    def modal(coef: torch.Tensor) -> torch.Tensor:  # R U coef in world axes, (..., K, P, 3)
        local = (basis @ coef.unsqueeze(-1)).reshape(shape)
        return (state.r[..., None, :, :] @ local.unsqueeze(-1)).squeeze(-1)

    rel = (state.r[..., None, :, :] @ (layout.rest + (basis @ state.q.unsqueeze(-1)).reshape(shape)).unsqueeze(-1)).squeeze(-1)
    w = state.w[..., None, :].expand_as(rel)
    vmode = modal(state.qd)
    x = state.c[..., None, :] + rel
    v = state.v[..., None, :] + torch.linalg.cross(w, rel) + vmode
    acc = None
    if a is not None:
        acc = (a[..., None, :] + torch.linalg.cross(alpha[..., None, :].expand_as(rel), rel) + torch.linalg.cross(w, torch.linalg.cross(w, rel))
               + 2.0 * torch.linalg.cross(w, vmode) + modal(qdd))  # fmt: skip
        acc = scatter(acc, layout)
    return scatter(x, layout), scatter(v, layout), acc


def integrate(state: PatchState, a: torch.Tensor, alpha: torch.Tensor, qdd: torch.Tensor, dt: float) -> PatchState:
    """One semi-implicit Euler step of the patch states (velocities first, then positions with the new velocities; the
    rotation by the exponential of the new angular velocity, applied on the left: world frame)."""
    v = state.v + a * dt
    w = state.w + alpha * dt
    qd = state.qd + qdd * dt
    return PatchState(state.c + v * dt, so3_exp(w * dt) @ state.r, v, w, state.q + qd * dt, qd)


def patch_tokens(state: PatchState) -> torch.Tensor:
    """The per-patch features (..., K, 15 + 2 m): c, R's first two columns, v, w, q, qd (STATE_DIMS, then the modes)."""
    return torch.cat((state.c, mat_to_6d(state.r), state.v, state.w, state.q, state.qd), -1)


def sphere_distance(xp: torch.Tensor, layout: PatchLayout, centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """Each patch's nearest vertex's signed distance to each sphere's surface: xp (..., K, P, 3), centers (..., N, 3), radii (N,)
    -> (..., K, N)."""
    dist = torch.linalg.norm(xp[..., None, :] - centers[..., None, None, :, :], dim=-1) - radii
    return dist.masked_fill(~layout.mask[..., None], float("inf")).amin(-2)


def box_distance(xp: torch.Tensor, layout: PatchLayout, centers: torch.Tensor, rots: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Each patch's nearest vertex's signed distance to each box (the box's exact signed distance field): xp (..., K, P, 3),
    centers (..., N, 3), rotations (..., N, 3, 3), half extents (N, 3) -> (..., K, N)."""
    rel = xp[..., None, :] - centers[..., None, None, :, :]
    local = (rots.transpose(-1, -2)[..., None, None, :, :, :] @ rel.unsqueeze(-1)).squeeze(-1)
    q = local.abs() - half
    sdf = torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.amax(-1).clamp(max=0.0)
    return sdf.masked_fill(~layout.mask[..., None], float("inf")).amin(-2)


def nearest_features(dist: torch.Tensor, centers: torch.Tensor, c: torch.Tensor, r: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """For each patch the ``k`` nearest bodies by ``dist`` (..., K, N), nearest first: the body's centre in the patch frame,
    R^T (center - c), and its distance, (..., K, k, 4); and the bodies' indices (..., K, k)."""
    dk, idx = torch.topk(dist, k, dim=-1, largest=False, sorted=True)
    picked = torch.gather(centers[..., None, :, :].expand(dist.shape + (3,)), -2, idx[..., None].expand(idx.shape + (3,)))
    rel = (r.transpose(-1, -2)[..., None, :, :] @ (picked - c[..., None, :]).unsqueeze(-1)).squeeze(-1)
    return torch.cat((rel, dk[..., None]), -1), idx
