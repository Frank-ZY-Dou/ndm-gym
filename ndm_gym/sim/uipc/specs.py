"""Pure-NumPy scene catalog, geometry helpers, and state encoders for libuipc benchmarks.

Adapted from ``spiriMirror/libuipc-samples`` (Apache-2.0, commit ``6f53ba0``),
``examples/forward/{8,11,23,48,52,53}/main.py``. Remains importable without ``pyuipc`` installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UipcSceneSpec:
    """Declarative specification for one supported ``libuipc`` benchmark scene."""

    name: str
    sample_id: str
    modality: str
    dt: float
    substeps_per_frame: int
    default_frames: int
    requires_samples_assets: bool
    state_mode: str
    token_summary: str
    description: str

    @property
    def frame_dt(self) -> float:
        return self.dt * self.substeps_per_frame


UIPC_SCENES: dict[str, UipcSceneSpec] = {
    "robot_hand_grasp_apple": UipcSceneSpec(
        name="robot_hand_grasp_apple",
        sample_id="52_robot_hand_grasp_apple",
        modality="urdf_abd_manipulation",
        dt=1.0 / 120.0,
        substeps_per_frame=4,
        default_frames=499,  # Matches sample 52: output frames 2..500 (499 frames, 1,996 substeps).
        requires_samples_assets=True,
        state_mode="abd_transforms",
        token_summary="18 ABD bodies (17 URDF hand links + 1 free apple), 16 revolute joint targets + 3-D root target",
        description="Four-finger 16-DOF URDF hand picks, lifts (0.22 m), transports (0.45 m), and places a free ABD apple with IPC friction.",
    ),
    "bunny_cloth": UipcSceneSpec(
        name="bunny_cloth",
        sample_id="11_bunny_cloth",
        modality="cloth_rigid_ipc",
        dt=0.01,
        substeps_per_frame=1,
        default_frames=200,
        requires_samples_assets=True,
        state_mode="vertex_positions",
        token_summary="400 cloth vertices (722 tris, patch-encoded for RigidFormer) draping over 1 fixed ABD bunny (1,869 verts)",
        description="Strain-limiting Baraff-Witkin cloth draping under gravity onto a fixed high-detail ABD bunny under IPC contact.",
    ),
    "anisotropic_cloth": UipcSceneSpec(
        name="anisotropic_cloth",
        sample_id="53_anisotropic_cloth",
        modality="anisotropic_shell",
        dt=0.01,
        substeps_per_frame=1,
        default_frames=120,
        requires_samples_assets=False,
        state_mode="vertex_positions",
        token_summary="3 procedural cloth sheets (default 16x16 grid = 289 verts each) under biaxial traction with shared / a-stiff / b-stiff moduli",
        description="Directional StrainLimitingBaraffWitkinShell comparison verifying warp/weft anisotropy under uniform boundary traction.",
    ),
    "kirchhoff_rod_bending": UipcSceneSpec(
        name="kirchhoff_rod_bending",
        sample_id="23_kirchoff_rod_bending",
        modality="kirchhoff_rod",
        dt=0.01,
        substeps_per_frame=1,
        default_frames=150,
        requires_samples_assets=False,
        state_mode="vertex_positions",
        token_summary="6 codimensional 1-D Kirchhoff rods x 8 vertices (48 verts total) spanning a 6x bending-stiffness sweep (1e5..6e5)",
        description="Codimensional 1-D HookeanSpring + KirchhoffRodBending cantilevers sagging under gravity above a ground plane.",
    ),
    "screw_and_nut": UipcSceneSpec(
        name="screw_and_nut",
        sample_id="8_screw_and_nut",
        modality="mechanical_ipc",
        dt=0.005,
        substeps_per_frame=1,
        default_frames=200,
        requires_samples_assets=True,
        state_mode="abd_transforms",
        token_summary="2 ABD bodies (1 rotating-motor screw 1,416 verts + 1 fixed nut 1,209 verts), tight-clearance helical thread IPC",
        description="Motor-driven ABD screw engaging a fixed ABD nut via intersection-free helical thread IPC contact.",
    ),
    "abd_fem_cube_stack": UipcSceneSpec(
        name="abd_fem_cube_stack",
        sample_id="48_abd_fem_cube_stack",
        modality="abd_fem_stack",
        dt=0.01,
        substeps_per_frame=1,
        default_frames=100,
        requires_samples_assets=True,
        state_mode="hybrid",
        token_summary="64 StableNeoHookean FEM cubes (512 verts, 320 tets) + 64 ABD cubes interleaved in a 4x4x8 falling stack",
        description="Interleaved volumetric FEM (StableNeoHookean) and ABD cube layers collapsing onto a floor under IPC friction.",
    ),
}


def make_unit_grid(resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices, triangles)`` for a unit square in XY matching ``53_anisotropic_cloth``."""
    if resolution < 2:
        raise ValueError(f"resolution must be >= 2, got {resolution}")
    xs = np.linspace(0.0, 1.0, resolution + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, resolution + 1, dtype=np.float64)
    x, y = np.meshgrid(xs, ys)
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size, dtype=np.float64)))
    cells = []
    stride = resolution + 1
    for j in range(resolution):
        for i in range(resolution):
            v = j * stride + i
            cells.append((v, v + 1, v + stride + 1))
            cells.append((v, v + stride + 1, v + stride))
    return vertices, np.asarray(cells, dtype=np.int32)


def make_rod_line_meshes(
    num_rods: int = 6,
    num_verts: int = 8,
    segment_length: float = 0.03,
    rod_spacing: float = 0.04,
    height: float = 0.1,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return ``(rod_vertices_list, edges)`` matching ``23_kirchoff_rod_bending``."""
    if num_rods < 1 or num_verts < 3:
        raise ValueError(f"num_rods must be >= 1 and num_verts >= 3, got ({num_rods}, {num_verts})")
    base = np.zeros((num_verts, 3), dtype=np.float64)
    base[:, 2] = np.arange(num_verts, dtype=np.float64) * segment_length
    base[:, 1] = height
    edges = np.column_stack((np.arange(num_verts - 1, dtype=np.int32), np.arange(1, num_verts, dtype=np.int32)))
    rods = [base + np.array([rod_spacing * (idx + 1), 0.0, 0.0], dtype=np.float64) for idx in range(num_rods)]
    return rods, edges


def make_icosphere_tetmesh(
    radii: tuple[float, float, float] | np.ndarray = (0.0395, 0.036, 0.0395),
    subdivisions: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a symmetric star-tetrahedralized ellipsoid matching ``52_robot_hand_grasp_apple``'s apple mesh.

    Pure-NumPy midpoint subdivision of a regular icosahedron projected onto the unit sphere, keeping the volume
    centroid exactly at the origin (``subdivisions=2`` gives 162 surface vertices + 1 center vertex = 163 vertices,
    320 positive-volume tetrahedra).
    """
    if subdivisions < 0:
        raise ValueError(f"subdivisions must be >= 0, got {subdivisions}")
    radii_arr = np.asarray(radii, dtype=np.float64).reshape(3)
    if np.any(radii_arr <= 0.0) or not np.isfinite(radii_arr).all():
        raise ValueError(f"radii must be positive and finite, got {radii_arr}")

    phi = (1.0 + np.sqrt(5.0)) * 0.5
    verts = np.array(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )

    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        v_list = verts.tolist()

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            idx = edge_mid.get(key)
            if idx is not None:
                return idx
            mid = np.asarray(v_list[a], dtype=np.float64) + np.asarray(v_list[b], dtype=np.float64)
            mid /= np.linalg.norm(mid)
            idx = len(v_list)
            v_list.append(mid.tolist())
            edge_mid[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces.tolist():
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    positions = verts * radii_arr
    center_idx = len(positions)
    positions = np.vstack((positions, np.zeros((1, 3), dtype=np.float64)))
    cells = np.column_stack((np.full(len(faces), center_idx, dtype=np.int32), faces))
    p = positions[cells]
    signed = np.linalg.det(np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=2))
    cells[signed < 0.0, 2:4] = cells[signed < 0.0, 3:1:-1]
    if np.any(signed == 0.0):
        raise ValueError("Degenerate tetrahedron generated in make_icosphere_tetmesh")
    return positions, cells


def pack_affine_transforms(transforms: np.ndarray) -> np.ndarray:
    """Pack ``(..., 4, 4)`` homogeneous ABD transform matrices into ``(..., 12)`` ``[t(3), A_rowmajor(9)]`` vectors."""
    arr = np.asarray(transforms, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) transform array, got shape {arr.shape}")
    prefix = arr.shape[:-2]
    trans = arr[..., :3, 3]
    linear = arr[..., :3, :3].reshape(*prefix, 9)
    return np.concatenate((trans, linear), axis=-1)


def unpack_affine_transforms(q12: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_affine_transforms`: restore ``(..., 12)`` vectors to ``(..., 4, 4)`` matrices."""
    arr = np.asarray(q12, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 12:
        raise ValueError(f"Expected (..., 12) affine-body state array, got shape {arr.shape}")
    prefix = arr.shape[:-1]
    out = np.zeros((*prefix, 4, 4), dtype=np.float64)
    out[..., 3, 3] = 1.0
    out[..., :3, 3] = arr[..., :3]
    out[..., :3, :3] = arr[..., 3:].reshape(*prefix, 3, 3)
    return out


def check_state_finite(snapshot: dict[str, np.ndarray]) -> None:
    """Raise ``ValueError`` if any array in a state snapshot contains NaN or Inf."""
    for key, arr in snapshot.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in libuipc state field {key!r}")


def encode_kirchhoff_rod_episode(rec: dict) -> dict[str, np.ndarray]:
    """Encode a recorded ``kirchhoff_rod_bending`` episode into ``(T+1, N=num_rods*num_verts, ...)`` tokens."""
    pos = np.asarray(rec["vertex_positions"], dtype=np.float32)
    dt = float(rec["dt"]) * int(rec["substeps_per_frame"])
    n_rods = int(rec["metadata"]["num_rods"])
    n_verts = int(rec["metadata"]["num_verts_per_rod"])
    stiff = np.asarray(rec["metadata"]["bending_stiffnesses"], dtype=np.float32)
    t_len, n_tok, _ = pos.shape
    if n_tok != n_rods * n_verts:
        raise ValueError(f"Expected {n_rods * n_verts} vertices, got {n_tok}")

    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) / dt

    cond_static = np.zeros((n_rods, n_verts, 4), dtype=np.float32)
    dyn = np.ones((n_rods, n_verts), dtype=bool)
    for r in range(n_rods):
        log_k = float(np.log10(max(stiff[r], 1.0)) - 5.0)
        for v_idx in range(n_verts):
            is_fix = 1.0 if v_idx < 2 else 0.0
            cond_static[r, v_idx] = (is_fix, v_idx / max(n_verts - 1, 1), log_k, r / max(n_rods - 1, 1))
            if v_idx < 2:
                dyn[r, v_idx] = False
    cond = np.broadcast_to(cond_static.reshape(1, n_tok, 4), (t_len, n_tok, 4)).copy()
    return {"q": pos, "v": vel, "cond": cond, "dynamic_mask": dyn.reshape(n_tok), "dt": np.float32(dt)}


def encode_abd_fem_stack_episode(rec: dict) -> dict[str, np.ndarray]:
    """Encode an ``abd_fem_cube_stack`` episode into ``N = N_abd + N_fem`` uniform cube tokens (``q_dim = 27``)."""
    fem_pos = np.asarray(rec["vertex_positions"], dtype=np.float32)
    abd_t = np.asarray(rec["abd_transforms"], dtype=np.float32)
    dt = float(rec["dt"]) * int(rec["substeps_per_frame"])
    meta = rec["metadata"]
    n_fem = int(meta["num_fem_cubes"])
    n_abd = int(meta["num_abd_cubes"])
    fem_young = float(meta["fem_young"])
    friction = float(meta["friction"])
    t_len = fem_pos.shape[0]

    fem_v = fem_pos.reshape(t_len, n_fem, 8, 3)
    fem_c = fem_v.mean(axis=2)
    fem_rel = (fem_v - fem_c[:, :, None, :]).reshape(t_len, n_fem, 24)
    fem_q = np.concatenate((fem_c, fem_rel), axis=-1)

    corners_local = np.array(
        [[sx, sy, sz] for sx in (-0.08, 0.08) for sy in (-0.08, 0.08) for sz in (-0.08, 0.08)],
        dtype=np.float32,
    )
    abd_rest_c = np.asarray(meta["abd_rest_centroids"], dtype=np.float32).reshape(n_abd, 3)
    abd_a = abd_t[:, :, :3, :3]
    abd_tr = abd_t[:, :, :3, 3]
    abd_c = np.einsum("tnij,nj->tni", abd_a, abd_rest_c) + abd_tr
    abd_rel = np.einsum("tnij,kj->tnki", abd_a, corners_local).reshape(t_len, n_abd, 24)
    abd_q = np.concatenate((abd_c, abd_rel), axis=-1)

    q = np.concatenate((fem_q, abd_q), axis=1)
    vel = np.zeros_like(q)
    vel[1:] = (q[1:] - q[:-1]) / dt

    n_tok = n_fem + n_abd
    cond_static = np.zeros((n_tok, 3), dtype=np.float32)
    cond_static[:n_fem, 0] = 1.0
    cond_static[:, 1] = float(np.log10(max(fem_young, 1.0)) - 4.0)
    cond_static[:, 2] = friction
    cond = np.broadcast_to(cond_static[None, :, :], (t_len, n_tok, 3)).copy()
    dyn = np.ones((n_tok,), dtype=bool)
    return {"q": q, "v": vel, "cond": cond, "dynamic_mask": dyn, "dt": np.float32(dt)}


def encode_robot_hand_episode(rec: dict) -> dict[str, np.ndarray]:
    """Encode a ``robot_hand_grasp_apple`` episode into ``N = 18`` ABD body tokens (17 driven links + 1 free apple)."""
    q = np.asarray(rec["abd_q12"], dtype=np.float32)
    dt = float(rec["dt"]) * int(rec["substeps_per_frame"])
    t_len, n_tok, q_dim = q.shape
    if n_tok < 2 or q_dim != 12:
        raise ValueError(f"Expected (T+1, >=2, 12) ABD states, got {q.shape}")
    vel = np.zeros_like(q)
    vel[1:] = (q[1:] - q[:-1]) / dt

    meta = rec["metadata"]
    hand_friction = float(meta["hand_friction"])
    apple_radii_scale = float(meta["apple_radii_scale"])
    apple_density = float(meta["apple_density"])
    cond = np.zeros((t_len, n_tok, 28), dtype=np.float32)
    cond[:, -1, 0] = 1.0
    cond[:, :, 1] = hand_friction
    cond[:, :, 2] = apple_radii_scale
    cond[:, :, 3] = apple_density / 1000.0
    q_next = np.concatenate((q[1:], q[-1:]), axis=0)
    v_next = np.concatenate((vel[1:], vel[-1:]), axis=0)
    cond[:, :-1, 4:16] = q_next[:, :-1, :]
    cond[:, :-1, 16:28] = v_next[:, :-1, :]

    dyn = np.zeros((n_tok,), dtype=bool)
    dyn[-1] = True
    return {"q": q, "v": vel, "cond": cond, "dynamic_mask": dyn, "dt": np.float32(dt)}


def encode_bunny_cloth_episode(rec: dict) -> dict[str, np.ndarray]:
    """Store raw ``bunny_cloth`` vertex trajectory + metadata for ``ndm_gym.worldmodels.uipc_cloth_patches``."""
    pos = np.asarray(rec["vertex_positions"], dtype=np.float32)
    dt = float(rec["dt"]) * int(rec["substeps_per_frame"])
    meta = rec["metadata"]
    return {
        "x": pos,
        "dt": np.float32(dt),
        "stretch_young": np.float32(meta["stretch_young"]),
        "bending_young": np.float32(meta["bending_young"]),
        "cloth_offset": np.asarray(meta["cloth_offset"], dtype=np.float32),
        "cloth_faces": np.asarray(meta["cloth_faces"], dtype=np.int32),
        "cloth_rest": np.asarray(meta["cloth_rest"], dtype=np.float32),
        "bunny_surface_verts": np.asarray(meta["bunny_surface_verts"], dtype=np.float32),
    }


UIPC_ENCODERS = {
    "kirchhoff_rod_bending": encode_kirchhoff_rod_episode,
    "abd_fem_cube_stack": encode_abd_fem_stack_episode,
    "robot_hand_grasp_apple": encode_robot_hand_episode,
    "bunny_cloth": encode_bunny_cloth_episode,
}
