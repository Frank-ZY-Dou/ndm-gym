"""Headless studio PBR renderer for NDM Gym libuipc ``.npz`` rollouts (``.npz`` -> animated ``.webp``).

Uses Open3D Filament offscreen rendering with IBL, soft PCF shadows, SSAO, ACES tone mapping, beveled fixtures, and a
seamless white shadow-catcher studio floor (reusing the studio primitives in ``tools/render_nedo_rollout.py``). Heavy
rendering libraries (``open3d``, ``trimesh``, ``scipy``, ``PIL``) are imported lazily so pure-NumPy mesh utilities
remain importable without optional rendering dependencies.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ndm_gym.sim.uipc.scenes import _rpy_matrix

SUPPORTED_RENDER_SCENES = (
    "kirchhoff_rod_bending",
    "abd_fem_cube_stack",
    "robot_hand_grasp_apple",
    "bunny_cloth",
)


def _parse_gmsh2(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read vertices ``(V, 3)`` and tetrahedra ``(T, 4)`` from a Gmsh 2 ASCII ``.msh`` file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    i, verts, tets = 0, None, []
    while i < len(lines):
        tok = lines[i].strip()
        if tok == "$Nodes":
            n = int(lines[i + 1].strip())
            v = np.empty((n, 3), dtype=np.float64)
            for k in range(n):
                p = lines[i + 2 + k].split()
                v[int(p[0]) - 1] = [float(p[1]), float(p[2]), float(p[3])]
            verts = v
            i += n + 3
        elif tok == "$Elements":
            m = int(lines[i + 1].strip())
            for k in range(m):
                p = lines[i + 2 + k].split()
                if int(p[1]) == 4:
                    nt = int(p[2])
                    tets.append([int(x) - 1 for x in p[3 + nt : 7 + nt]])
            i += m + 3
        else:
            i += 1
    if verts is None:
        raise ValueError(f"No $Nodes block found in Gmsh file: {path}")
    return verts, np.asarray(tets, dtype=np.int64)


def _tet_boundary_faces(verts: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Extract outward-oriented boundary triangles ``(F, 3)`` from a tetrahedral mesh."""
    f_cand = np.concatenate(
        [tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [1, 2, 3]], tets[:, [2, 0, 3]]],
        axis=0,
    )
    _, idx, counts = np.unique(np.sort(f_cand, axis=1), axis=0, return_index=True, return_counts=True)
    faces = f_cand[idx[counts == 1]]
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    if float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0) < 0.0:
        faces = faces[:, [0, 2, 1]]
    return faces


def _load_obj_triangles(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read vertices ``(V, 3)`` and triangulated faces ``(F, 3)`` from a Wavefront ``.obj`` file."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("v "):
            p = s.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif s.startswith("f "):
            idx = [int(tok.split("/")[0]) - 1 for tok in s.split()[1:]]
            for k in range(1, len(idx) - 1):
                tris.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _infer_scene_name(npz_path: Path, scene: str | None) -> str:
    if scene is not None:
        if scene not in SUPPORTED_RENDER_SCENES:
            raise ValueError(f"Unsupported scene {scene!r}; expected one of {SUPPORTED_RENDER_SCENES}")
        return scene
    stem = npz_path.stem.lower()
    for candidate in SUPPORTED_RENDER_SCENES:
        if candidate in stem:
            return candidate
    raise ValueError(f"Cannot infer libuipc scene from {npz_path.name!r}; pass --scene explicitly.")


def _frame_indices(total: int, *, start: int, end: int | None, stride: int) -> list[int]:
    if total <= 0:
        raise ValueError("Rollout contains zero frames")
    lo = max(0, int(start))
    hi = total if end is None else min(total, int(end))
    if hi <= lo:
        raise ValueError(f"Empty frame range [{lo}, {hi}) for rollout length {total}")
    return list(range(lo, hi, max(1, int(stride))))


def _sweep_smooth_rod(pts: np.ndarray, *, radius: float = 0.0056, n_seg: int = 36, n_ring: int = 18):
    """Sweep a smooth cubic-spline circular tube with a rounded tip cap along a rod centerline."""
    import open3d as o3d
    from scipy.interpolate import CubicSpline

    s_in = np.linspace(0.0, 1.0, len(pts))
    cs = CubicSpline(s_in, pts, bc_type="natural")
    s_out = np.linspace(0.0, 1.0, n_seg)
    curve = cs(s_out)
    tang = cs(s_out, 1)
    tang = tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-12)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(tang[0], up))) > 0.9:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n0 = np.cross(tang[0], up)
    n0 /= max(float(np.linalg.norm(n0)), 1e-12)
    normals, binorms = [n0], [np.cross(tang[0], n0)]
    for i in range(1, n_seg):
        nc = normals[-1] - np.dot(normals[-1], tang[i]) * tang[i]
        nc /= max(float(np.linalg.norm(nc)), 1e-12)
        normals.append(nc)
        binorms.append(np.cross(tang[i], nc))
    normals_arr, binorms_arr = np.asarray(normals), np.asarray(binorms)

    theta = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
    ring_dir = np.cos(theta)[None, :, None] * normals_arr[:, None, :] + np.sin(theta)[None, :, None] * binorms_arr[:, None, :]
    ring_pts = curve[:, None, :] + radius * ring_dir
    cap_rings, cap_norms = [], []
    for phi in (np.pi / 6.0, np.pi / 3.0):
        d = np.cos(phi) * ring_dir[-1] + np.sin(phi) * tang[-1][None, :]
        cap_norms.append(d)
        cap_rings.append(curve[-1][None, :] + radius * d)
    all_rings = np.concatenate([ring_pts, np.asarray(cap_rings)], axis=0)
    all_norms = np.concatenate([ring_dir, np.asarray(cap_norms)], axis=0)
    n_rings = len(all_rings)
    verts = np.vstack([all_rings.reshape(-1, 3), (curve[-1] + radius * tang[-1])[None, :]])
    vnorms = np.vstack([all_norms.reshape(-1, 3), tang[-1][None, :]])
    tip_idx = len(verts) - 1

    tris = []
    for r in range(n_rings - 1):
        for k in range(n_ring):
            kn = (k + 1) % n_ring
            a, b, c, d_i = r * n_ring + k, r * n_ring + kn, (r + 1) * n_ring + k, (r + 1) * n_ring + kn
            tris.extend(([a, c, b], [b, c, d_i]))
    last_base = (n_rings - 1) * n_ring
    for k in range(n_ring):
        tris.append([last_base + k, tip_idx, last_base + (k + 1) % n_ring])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32))
    mesh.vertex_normals = o3d.utility.Vector3dVector(vnorms)
    return mesh


def _save_webp(frames: list, out_webp: Path, *, fps: int, quality: int) -> Path:
    out_webp.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_webp,
        save_all=True,
        append_images=frames[1:],
        duration=int(round(1000.0 / max(1, fps))),
        loop=0,
        quality=quality,
    )
    return out_webp


def _render_rods(
    npz_path: Path,
    out_webp: Path,
    *,
    start: int,
    end: int | None,
    stride: int,
    fps: int,
    width: int,
    height: int,
    quality: int,
) -> Path:
    from tools.render_nedo_rollout import (
        _draw_house_mark,
        _filament_beveled_box,
        _filament_composite_shadow_catcher,
        _filament_floor_yup,
        _filament_mat_pbr,
        _filament_setup_studio,
        _filament_split_crease_mesh,
    )

    with np.load(npz_path) as d:
        seq = np.asarray(d["vertex_positions"], dtype=np.float64)
    n_frames = len(seq)
    n_rods = 6
    n_v = seq.shape[1] // n_rods
    rods_seq = seq.reshape(n_frames, n_rods, n_v, 3)
    idxs = _frame_indices(n_frames, start=start, end=end, stride=stride)

    ren = _filament_setup_studio(width, height, [-0.28, -0.82, -0.50], [0.55, -0.35, -0.30], sun_i=84000.0, ibl_i=52000.0)
    s = ren.scene
    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    mat_clamp = _filament_mat_pbr((0.26, 0.30, 0.36), roughness=0.38, metallic=0.32, clearcoat=0.12, reflectance=0.45)
    palette = [
        (0.86, 0.28, 0.42),
        (0.92, 0.46, 0.24),
        (0.94, 0.68, 0.20),
        (0.16, 0.66, 0.58),
        (0.18, 0.58, 0.84),
        (0.20, 0.40, 0.80),
    ]
    rod_mats = [_filament_mat_pbr(c, roughness=0.56, metallic=0.0, clearcoat=0.06, reflectance=0.28) for c in palette]

    base_pts = rods_seq[0, :, :2, :].reshape(-1, 3)
    b_lo, b_hi = base_pts.min(0), base_pts.max(0)
    bv, bf = _filament_beveled_box(0.5 * (b_hi - b_lo) + np.array([0.020, 0.015, 0.008]), bevel=0.0035)
    clamp_mesh = _filament_split_crease_mesh(bv + 0.5 * (b_lo + b_hi)[None, :], bf, crease_deg=35.0)
    s.add_geometry("clamp", clamp_mesh, mat_clamp)

    center = np.array([0.14, 0.015, 0.095], dtype=np.float64)
    eye = center + np.array([0.41, 0.245, 0.37], dtype=np.float64)
    floor = _filament_floor_yup((float(center[0]), float(center[2])), -0.095, radius=2.5)

    frames = []
    for k_i, t in enumerate(idxs):
        if k_i > 0:
            for ri in range(n_rods):
                s.remove_geometry(f"rod_{ri}")
        for ri in range(n_rods):
            s.add_geometry(f"rod_{ri}", _sweep_smooth_rod(rods_seq[t, ri], radius=0.0056), rod_mats[ri])
        ren.setup_camera(30.0, center.tolist(), eye.tolist(), [0.0, 1.0, 0.0])
        rgb = _filament_composite_shadow_catcher(ren, floor, mat_floor, shadow_strength=0.90, shadow_blur=4.0)
        frames.append(_draw_house_mark(rgb))

    del ren
    return _save_webp(frames, out_webp, fps=fps, quality=quality)


def _render_cube_stack(
    npz_path: Path,
    out_webp: Path,
    *,
    samples_dir: Path,
    start: int,
    end: int | None,
    stride: int,
    fps: int,
    width: int,
    height: int,
    quality: int,
) -> Path:
    from tools.render_nedo_rollout import (
        _draw_house_mark,
        _filament_beveled_box,
        _filament_composite_shadow_catcher,
        _filament_floor_yup,
        _filament_mat_pbr,
        _filament_setup_studio,
        _filament_split_crease_mesh,
    )

    sim_data = samples_dir / "assets" / "sim_data"
    cube_msh = sim_data / "tetmesh" / "stiff_cube.msh"
    if not cube_msh.is_file():
        raise FileNotFoundError(f"Missing libuipc sample asset: {cube_msh}")

    with np.load(npz_path) as d:
        abd_seq = np.asarray(d["abd_transforms"], dtype=np.float64)
        fem_seq = np.asarray(d["vertex_positions"], dtype=np.float64)
    n_frames = len(abd_seq)
    n_cubes = abd_seq.shape[1]
    fem_cubes = fem_seq.reshape(n_frames, n_cubes, 8, 3)
    idxs = _frame_indices(n_frames, start=start, end=end, stride=stride)

    cube_v, cube_tets = _parse_gmsh2(cube_msh)
    cube_f = _tet_boundary_faces(cube_v, cube_tets)
    dist, scale, abd_top = 0.2, 0.4, 0.6
    rest_v = cube_v * scale
    c_lo, c_hi = rest_v.min(0), rest_v.max(0)
    bv_local, bf_local = _filament_beveled_box(0.5 * (c_hi - c_lo), bevel=0.008)
    bv_local = bv_local + 0.5 * (c_lo + c_hi)[None, :]

    count_y = 4
    count_xz = int(round((n_cubes / count_y) ** 0.5))
    abd_rest_verts: list[tuple[np.ndarray, str]] = []
    fem_groups: list[str] = []
    for k in range(count_y):
        for i in range(count_xz):
            for j in range(count_xz):
                x0 = i * dist - dist * 0.5 * (count_xz - 1)
                z0 = j * dist - dist * 0.5 * (count_xz - 1)
                y_abd = abd_top - 2.0 * dist * k
                abd_rest_verts.append((bv_local + np.array([x0, y_abd, z0])[None, :], "al" if k % 2 == 0 else "as"))
                fem_groups.append("fg" if k % 2 == 0 else "ft")

    ren = _filament_setup_studio(width, height, [0.32, -0.82, -0.48], [-0.55, -0.35, -0.30], sun_i=84000.0, ibl_i=56000.0)
    s = ren.scene
    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    mats = {
        "al": _filament_mat_pbr((0.91, 0.93, 0.96), roughness=0.30, metallic=0.08, clearcoat=0.25, reflectance=0.50),
        "as": _filament_mat_pbr((0.36, 0.41, 0.49), roughness=0.34, metallic=0.30, clearcoat=0.18, reflectance=0.52),
        "fg": _filament_mat_pbr((0.95, 0.60, 0.22), roughness=0.42, metallic=0.0, clearcoat=0.24, reflectance=0.42),
        "ft": _filament_mat_pbr((0.18, 0.64, 0.58), roughness=0.44, metallic=0.0, clearcoat=0.22, reflectance=0.42),
    }
    floor = _filament_floor_yup((0.0, 0.0), -1.003, radius=9.0)
    cam_target, cam_eye = [0.0, -0.25, 0.0], [3.65, 1.65, 4.18]

    frames = []
    for t in idxs:
        s.clear_geometry()
        buckets: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in mats}
        abd_t = abd_seq[t]
        fem_t = fem_cubes[t]
        for ci in range(n_cubes):
            v_rest, ak = abd_rest_verts[ci]
            tm = abd_t[ci]
            buckets[ak].append((v_rest @ tm[:3, :3].T + tm[:3, 3][None, :], bf_local))
            buckets[fem_groups[ci]].append((fem_t[ci], cube_f))
        for key, parts in buckets.items():
            all_v, all_f, off = [], [], 0
            for pv, pf in parts:
                all_v.append(pv)
                all_f.append(pf + off)
                off += len(pv)
            s.add_geometry(f"cubes_{key}", _filament_split_crease_mesh(np.vstack(all_v), np.vstack(all_f), crease_deg=35.0), mats[key])
        ren.setup_camera(30.0, cam_target, cam_eye, [0.0, 1.0, 0.0])
        rgb = _filament_composite_shadow_catcher(ren, floor, mat_floor, shadow_strength=0.90, shadow_blur=4.2)
        frames.append(_draw_house_mark(rgb))

    del ren
    return _save_webp(frames, out_webp, fps=fps, quality=quality)


def _render_hand_apple(
    npz_path: Path,
    out_webp: Path,
    *,
    samples_dir: Path,
    start: int,
    end: int | None,
    stride: int,
    fps: int,
    width: int,
    height: int,
    quality: int,
) -> Path:
    import open3d as o3d
    import trimesh
    from tools.render_nedo_rollout import (
        _draw_house_mark,
        _filament_assign_box_uvs,
        _filament_beveled_box,
        _filament_composite_shadow_catcher,
        _filament_floor_yup,
        _filament_mat_pbr,
        _filament_setup_studio,
        _filament_slate_material,
        _filament_smooth_mesh,
        _filament_split_crease_mesh,
    )

    urdf_dir = samples_dir / "assets" / "sim_data" / "urdf" / "robot_hand"
    urdf_path = urdf_dir / "robot_hand.urdf"
    if not urdf_path.is_file():
        raise FileNotFoundError(f"Missing libuipc URDF asset: {urdf_path}")

    with np.load(npz_path) as d:
        t_seq = np.asarray(d["abd_transforms"], dtype=np.float64)
    idxs = _frame_indices(len(t_seq), start=start, end=end, stride=stride)

    # Preload, origin-bake, and crease-split all 17 rigid URDF link meshes once outside the frame loop.
    root = ET.parse(urdf_path).getroot()
    link_names = sorted(el.attrib["name"] for el in root.findall("link"))
    link_assets: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
    for name in link_names:
        vis = root.find(f"link[@name='{name}']/visual")
        if vis is None:
            raise ValueError(f"Missing <visual> block for link {name!r} in {urdf_path}")
        mesh_el = vis.find("geometry/mesh")
        orig_el = vis.find("origin")
        assert mesh_el is not None and orig_el is not None
        tm = trimesh.load(urdf_dir / mesh_el.attrib["filename"], force="mesh")
        xyz = np.fromstring(orig_el.attrib["xyz"], sep=" ")
        rpy = np.fromstring(orig_el.attrib["rpy"], sep=" ")
        v_loc = np.asarray(tm.vertices, dtype=np.float64) @ _rpy_matrix(*rpy).T + xyz[None, :]
        split_m = _filament_split_crease_mesh(v_loc, np.asarray(tm.faces, dtype=np.int64), crease_deg=42.0)
        mat_key = "tip" if "fingertip" in name else ("joint" if "mcp_joint" in name else "white")
        link_assets.append(
            (
                np.asarray(split_m.vertices, dtype=np.float64),
                np.asarray(split_m.vertex_normals, dtype=np.float64),
                np.asarray(split_m.triangles, dtype=np.int32),
                mat_key,
            )
        )

    sph = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=28)
    apple_v_loc = np.asarray(sph.vertices, dtype=np.float64) * np.array([0.0395, 0.036, 0.0395])[None, :]
    apple_f = np.asarray(sph.triangles, dtype=np.int64)

    ren = _filament_setup_studio(width, height, [0.28, -0.82, -0.50], [-0.55, -0.35, -0.30], sun_i=84000.0, ibl_i=56000.0)
    s = ren.scene
    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    mats = {
        "white": _filament_mat_pbr((0.93, 0.945, 0.965), roughness=0.28, metallic=0.06, clearcoat=0.24, reflectance=0.48),
        "joint": _filament_mat_pbr((0.36, 0.40, 0.47), roughness=0.34, metallic=0.42, clearcoat=0.14, reflectance=0.52),
        "tip": _filament_mat_pbr((0.24, 0.27, 0.32), roughness=0.52, metallic=0.12, clearcoat=0.10, reflectance=0.40),
    }
    mat_apple = _filament_mat_pbr((0.88, 0.22, 0.20), roughness=0.26, metallic=0.0, clearcoat=0.48, reflectance=0.48)

    pv, pf = _filament_beveled_box(np.array([0.34, 0.016, 0.165]), bevel=0.004)
    pad_mesh = _filament_split_crease_mesh(pv + np.array([0.225, -0.016, 0.0])[None, :], pf, crease_deg=35.0)
    _filament_assign_box_uvs(pad_mesh, scale=0.6)
    s.add_geometry("workpad", pad_mesh, _filament_slate_material())

    floor = _filament_floor_yup((0.225, 0.0), -0.033, radius=4.0)
    cam_target, cam_eye = [0.225, 0.16, 0.0], [0.225, 0.43, 1.34]

    frames = []
    for k_i, t in enumerate(idxs):
        if k_i > 0:
            for li in range(len(link_assets)):
                s.remove_geometry(f"link_{li}")
            s.remove_geometry("apple")
        tm_f = t_seq[t]
        for li, (v_loc, n_loc, tris_i32, mkey) in enumerate(link_assets):
            rot = tm_f[li, :3, :3]
            v_w = v_loc @ rot.T + tm_f[li, :3, 3][None, :]
            n_w = n_loc @ rot.T
            n_w /= np.maximum(np.linalg.norm(n_w, axis=-1, keepdims=True), 1e-12)
            lm = o3d.geometry.TriangleMesh()
            lm.vertices = o3d.utility.Vector3dVector(v_w)
            lm.triangles = o3d.utility.Vector3iVector(tris_i32)
            lm.vertex_normals = o3d.utility.Vector3dVector(n_w)
            s.add_geometry(f"link_{li}", lm, mats[mkey])
        av_w = apple_v_loc @ tm_f[17, :3, :3].T + tm_f[17, :3, 3][None, :]
        s.add_geometry("apple", _filament_smooth_mesh(av_w, apple_f, double_sided=False), mat_apple)
        ren.setup_camera(28.0, cam_target, cam_eye, [0.0, 1.0, 0.0])
        rgb = _filament_composite_shadow_catcher(ren, floor, mat_floor, shadow_strength=0.90, shadow_blur=4.2)
        frames.append(_draw_house_mark(rgb))

    del ren
    return _save_webp(frames, out_webp, fps=fps, quality=quality)


def _render_bunny_cloth(
    npz_path: Path,
    out_webp: Path,
    *,
    samples_dir: Path,
    start: int,
    end: int | None,
    stride: int,
    fps: int,
    width: int,
    height: int,
    quality: int,
) -> Path:
    from tools.render_nedo_rollout import (
        _draw_house_mark,
        _filament_composite_shadow_catcher,
        _filament_floor_yup,
        _filament_mat_pbr,
        _filament_setup_studio,
        _filament_smooth_mesh,
    )

    sim_data = samples_dir / "assets" / "sim_data"
    grid_obj = sim_data / "trimesh" / "grid20x20.obj"
    bunny_msh = sim_data / "tetmesh" / "bunny0.msh"
    for req in (grid_obj, bunny_msh):
        if not req.is_file():
            raise FileNotFoundError(f"Missing libuipc sample asset: {req}")

    with np.load(npz_path) as d:
        cloth_seq = np.asarray(d["vertex_positions"], dtype=np.float64)
    idxs = _frame_indices(len(cloth_seq), start=start, end=end, stride=stride)

    _, cloth_f = _load_obj_triangles(grid_obj)
    bv, btets = _parse_gmsh2(bunny_msh)
    bf = _tet_boundary_faces(bv, btets)
    bv_w = bv + np.array([1.0, 0.0, 1.0], dtype=np.float64)[None, :]

    ren = _filament_setup_studio(width, height, [-0.42, -0.76, -0.50], [0.55, -0.32, -0.35], sun_i=80000.0, ibl_i=52000.0)
    s = ren.scene
    mat_floor = _filament_mat_pbr((0.96, 0.96, 0.96), roughness=0.98, metallic=0.0, reflectance=0.10)
    mat_bunny = _filament_mat_pbr((0.84, 0.80, 0.74), roughness=0.56, metallic=0.0, clearcoat=0.05, reflectance=0.34)
    mat_cloth = _filament_mat_pbr((0.20, 0.48, 0.86), roughness=0.82, metallic=0.0, reflectance=0.28)

    # Pre-subdivide static bunny once outside the frame loop.
    bunny_mesh = _filament_smooth_mesh(bv_w, bf, double_sided=False).subdivide_loop(number_of_iterations=1)
    bunny_mesh.compute_vertex_normals()
    s.add_geometry("bunny", bunny_mesh, mat_bunny)

    center = np.array([1.0, 0.28, 1.0], dtype=np.float64)
    eye = center + np.array([-3.05, 1.72, 3.30], dtype=np.float64)
    floor = _filament_floor_yup((1.0, 1.0), float(bv_w[:, 1].min()) - 0.005, radius=9.0)

    frames = []
    for k_i, t in enumerate(idxs):
        if k_i > 0:
            s.remove_geometry("cloth")
        cm_single = _filament_smooth_mesh(cloth_seq[t], cloth_f, double_sided=False).subdivide_loop(number_of_iterations=1)
        cm = _filament_smooth_mesh(
            np.asarray(cm_single.vertices, dtype=np.float64),
            np.asarray(cm_single.triangles, dtype=np.int64),
            double_sided=True,
            offset=0.0025,
        )
        s.add_geometry("cloth", cm, mat_cloth)
        ren.setup_camera(30.0, center.tolist(), eye.tolist(), [0.0, 1.0, 0.0])
        rgb = _filament_composite_shadow_catcher(ren, floor, mat_floor, shadow_strength=0.90, shadow_blur=4.4, lift_gamma=0.93)
        frames.append(_draw_house_mark(rgb))

    del ren
    return _save_webp(frames, out_webp, fps=fps, quality=quality)


def render_libuipc_webp(
    npz_path: Path,
    out_webp: Path,
    *,
    scene: str | None = None,
    samples_dir: Path | None = None,
    start: int = 0,
    end: int | None = None,
    stride: int = 2,
    fps: int = 16,
    width: int = 640,
    height: int = 480,
    quality: int = 86,
) -> Path:
    """Render a libuipc ``.npz`` trajectory into a studio PBR animated ``.webp``."""
    resolved = _infer_scene_name(npz_path, scene)
    if resolved == "kirchhoff_rod_bending":
        return _render_rods(npz_path, out_webp, start=start, end=end, stride=stride, fps=fps, width=width, height=height, quality=quality)
    if samples_dir is None:
        raise ValueError(f"Scene {resolved!r} requires --samples-dir pointing to a libuipc-samples checkout")
    if resolved == "abd_fem_cube_stack":
        return _render_cube_stack(
            npz_path,
            out_webp,
            samples_dir=samples_dir,
            start=start,
            end=end,
            stride=stride,
            fps=fps,
            width=width,
            height=height,
            quality=quality,
        )
    if resolved == "robot_hand_grasp_apple":
        return _render_hand_apple(
            npz_path,
            out_webp,
            samples_dir=samples_dir,
            start=start,
            end=end,
            stride=stride,
            fps=fps,
            width=width,
            height=height,
            quality=quality,
        )
    return _render_bunny_cloth(
        npz_path,
        out_webp,
        samples_dir=samples_dir,
        start=start,
        end=end,
        stride=stride,
        fps=fps,
        width=width,
        height=height,
        quality=quality,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render a libuipc .npz trajectory into a studio PBR .webp animation")
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scene", choices=list(SUPPORTED_RENDER_SCENES), default=None)
    ap.add_argument("--samples-dir", type=Path, default=None, help="Path to spiriMirror/libuipc-samples checkout")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--quality", type=int, default=86)
    args = ap.parse_args(argv)
    out = render_libuipc_webp(
        args.npz,
        args.out,
        scene=args.scene,
        samples_dir=args.samples_dir,
        start=args.start,
        end=args.end,
        stride=args.stride,
        fps=args.fps,
        width=args.width,
        height=args.height,
        quality=args.quality,
    )
    print(f"Rendered {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
