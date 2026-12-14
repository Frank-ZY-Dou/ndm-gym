"""CPU unit tests for the ``ndm_gym.sim.uipc`` adapter and headless smoke guards.

Runs under ``pytest`` in the main ``ndm_gym`` environment (where ``pyuipc`` is absent) and can also be invoked directly
via ``python tests/test_uipc_scenes.py`` inside the isolated ``libuipc`` venv (which does not require ``pytest``).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile

import numpy as np

from benchmarks.libuipc.step0_gpu_smoke import parse_args as smoke_parse_args, run_smoke
from ndm_gym.sim import SimulatorNotInstalled
from ndm_gym.sim.uipc import (
    UIPC_SCENES,
    build_uipc_scene,
    check_state_finite,
    default_samples_root,
    make_icosphere_tetmesh,
    make_rod_line_meshes,
    make_unit_grid,
    pack_affine_transforms,
    require_single_cuda_device,
    require_uipc,
    unpack_affine_transforms,
)
from ndm_gym.sim.uipc.scenes import _rpy_matrix
from tools.render_libuipc_rollout import (
    _frame_indices,
    _infer_scene_name,
    _load_obj_triangles,
    _parse_gmsh2,
    _tet_boundary_faces,
)

HAVE_UIPC = importlib.util.find_spec("uipc") is not None


def _samples_dir_from_env() -> Path | None:
    raw = os.environ.get("UIPC_SAMPLES_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser().resolve()
    return p if (p / "assets" / "sim_data").is_dir() else None


def test_scene_catalog_invariants():
    expected = {
        "robot_hand_grasp_apple",
        "bunny_cloth",
        "anisotropic_cloth",
        "kirchhoff_rod_bending",
        "screw_and_nut",
        "abd_fem_cube_stack",
    }
    assert set(UIPC_SCENES) == expected
    assert UIPC_SCENES["robot_hand_grasp_apple"].default_frames == 499
    for key, spec in UIPC_SCENES.items():
        assert spec.name == key
        assert spec.dt > 0.0
        assert spec.substeps_per_frame >= 1
        assert spec.default_frames >= 1
        assert abs(spec.frame_dt - spec.dt * spec.substeps_per_frame) < 1e-12
        assert spec.state_mode in {"abd_transforms", "vertex_positions", "hybrid"}


def test_procedural_geometry_helpers():
    verts, tris = make_unit_grid(4)
    assert verts.shape == (25, 3)
    assert tris.shape == (32, 3)
    assert verts[:, 2].max() == 0.0 and verts[:, 2].min() == 0.0

    rods, edges = make_rod_line_meshes(num_rods=6, num_verts=8)
    assert len(rods) == 6
    assert all(r.shape == (8, 3) for r in rods)
    assert edges.shape == (7, 2)
    np.testing.assert_array_equal(edges[0], [0, 1])
    np.testing.assert_array_equal(edges[-1], [6, 7])

    pos, cells = make_icosphere_tetmesh(subdivisions=2)
    assert pos.shape == (163, 3)
    assert cells.shape == (320, 4)
    p = pos[cells]
    dets = np.linalg.det(np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=2))
    assert np.all(dets > 0.0)
    tet_centroids = p.mean(axis=1)
    vol_centroid = (tet_centroids * dets[:, None]).sum(axis=0) / dets.sum()
    np.testing.assert_allclose(vol_centroid, 0.0, atol=1e-12)


def test_affine_transform_packing_roundtrip():
    rng = np.random.default_rng(7)
    mats = np.zeros((5, 4, 4), dtype=np.float64)
    mats[:, :3, :3] = rng.normal(size=(5, 3, 3))
    mats[:, :3, 3] = rng.normal(size=(5, 3))
    mats[:, 3, 3] = 1.0

    q12 = pack_affine_transforms(mats)
    assert q12.shape == (5, 12)
    restored = unpack_affine_transforms(q12)
    np.testing.assert_array_equal(restored, mats)

    check_state_finite({"q12": q12})
    bad = q12.copy()
    bad[0, 0] = np.nan
    try:
        check_state_finite({"q12": bad})
        raise AssertionError("Expected ValueError on NaN")
    except ValueError as exc:
        assert "Non-finite" in str(exc)


def test_rpy_matrix_is_proper_rotation():
    r = _rpy_matrix(0.3, -0.7, 1.2)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert abs(float(np.linalg.det(r)) - 1.0) < 1e-12


def test_render_libuipc_pure_numpy_helpers(tmp_path=None):
    owned = tmp_path is None
    td = tempfile.TemporaryDirectory() if owned else None
    base = Path(td.name) if owned else Path(tmp_path)
    try:
        assert _infer_scene_name(Path("bunny_cloth_traj.npz"), None) == "bunny_cloth"
        assert _frame_indices(10, start=1, end=8, stride=2) == [1, 3, 5, 7]

        msh = base / "tet.msh"
        msh.write_text(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
            "$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n$EndNodes\n"
            "$Elements\n1\n1 4 2 0 1 1 2 3 4\n$EndElements\n",
            encoding="utf-8",
        )
        v, tets = _parse_gmsh2(msh)
        assert v.shape == (4, 3) and tets.shape == (1, 4)
        faces = _tet_boundary_faces(v, tets)
        assert faces.shape == (4, 3)
        p0, p1, p2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
        assert float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0) > 0.0

        obj = base / "quad.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1/1 2/2 3/3 4/4\n", encoding="utf-8")
        ov, of = _load_obj_triangles(obj)
        assert ov.shape == (4, 3) and of.shape == (2, 3)
    finally:
        if td is not None:
            td.cleanup()


def test_loud_guards_and_cuda_device_validation(tmp_path=None):
    owned = tmp_path is None
    td = tempfile.TemporaryDirectory() if owned else None
    base = Path(td.name) if owned else Path(tmp_path)
    try:
        # Unknown scene & backend
        for bad_call in (
            lambda: build_uipc_scene("does_not_exist", workspace=base, backend="none"),
            lambda: build_uipc_scene("kirchhoff_rod_bending", workspace=base, backend="cpu_fake"),
            lambda: build_uipc_scene("kirchhoff_rod_bending", workspace=base, backend="none", typo_override=123),
        ):
            try:
                bad_call()
                raise AssertionError("Expected ValueError")
            except ValueError:
                pass

        # Single CUDA card guard
        old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            for bad_val in ("", "0,1"):
                os.environ["CUDA_VISIBLE_DEVICES"] = bad_val
                try:
                    require_single_cuda_device("test")
                    raise AssertionError(f"Expected RuntimeError for CUDA_VISIBLE_DEVICES={bad_val!r}")
                except RuntimeError:
                    pass
            os.environ["CUDA_VISIBLE_DEVICES"] = "6"
            assert require_single_cuda_device("test") == "6"
        finally:
            if old_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

        # Frames > default and existing non-empty out-dir refused
        out_nonempty = base / "existing_out"
        out_nonempty.mkdir()
        (out_nonempty / "marker.txt").write_text("x", encoding="utf-8")
        try:
            run_smoke(smoke_parse_args(["--scenes", "kirchhoff_rod_bending", "--backend", "none", "--out-dir", str(out_nonempty)]))
            raise AssertionError("Expected FileExistsError")
        except FileExistsError:
            pass
        try:
            run_smoke(
                smoke_parse_args(
                    ["--scenes", "kirchhoff_rod_bending", "--backend", "none", "--frames", "999", "--out-dir", str(base / "fresh")]
                )
            )
            raise AssertionError("Expected ValueError for frames > default")
        except ValueError:
            pass

        # Missing UIPC_SAMPLES_DIR
        old_sdir = os.environ.pop("UIPC_SAMPLES_DIR", None)
        try:
            try:
                default_samples_root(None)
                raise AssertionError("Expected FileNotFoundError")
            except FileNotFoundError:
                pass
        finally:
            if old_sdir is not None:
                os.environ["UIPC_SAMPLES_DIR"] = old_sdir

        if not HAVE_UIPC:
            for call in (
                lambda: require_uipc("test"),
                lambda: build_uipc_scene("kirchhoff_rod_bending", workspace=base, backend="none"),
            ):
                try:
                    call()
                    raise AssertionError("Expected SimulatorNotInstalled")
                except SimulatorNotInstalled:
                    pass
    finally:
        if td is not None:
            td.cleanup()


def test_uipc_procedural_scenes_build_on_cpu_none_backend(tmp_path=None):
    if not HAVE_UIPC:
        import pytest

        pytest.skip("pyuipc not installed in this environment")
    owned = tmp_path is None
    td = tempfile.TemporaryDirectory() if owned else None
    base = Path(td.name) if owned else Path(tmp_path)
    try:
        rods = build_uipc_scene("kirchhoff_rod_bending", workspace=base / "rods", backend="none")
        snap_rods = rods.snapshot()
        check_state_finite(snap_rods)
        assert snap_rods["vertex_positions"].shape == (48, 3)

        cloth = build_uipc_scene("anisotropic_cloth", workspace=base / "cloth", backend="none", resolution=4)
        snap_cloth = cloth.snapshot()
        check_state_finite(snap_cloth)
        assert snap_cloth["vertex_positions"].shape == (3 * 25, 3)
    finally:
        if td is not None:
            td.cleanup()


def test_uipc_asset_scenes_build_on_cpu_none_backend(tmp_path=None):
    if not HAVE_UIPC:
        import pytest

        pytest.skip("pyuipc not installed in this environment")
    samples = _samples_dir_from_env()
    if samples is None:
        if tmp_path is not None:
            import pytest

            pytest.skip("Set UIPC_SAMPLES_DIR to run asset-backed libuipc scene tests")
        return
    owned = tmp_path is None
    td = tempfile.TemporaryDirectory() if owned else None
    base = Path(td.name) if owned else Path(tmp_path)
    try:
        bunny = build_uipc_scene("bunny_cloth", workspace=base / "bunny", backend="none", samples_root=samples)
        snap_b = bunny.snapshot()
        check_state_finite(snap_b)
        assert snap_b["vertex_positions"].shape == (400, 3)
        assert snap_b["abd_q12"].shape == (1, 12)
        assert bunny.metadata["cloth_faces"].shape == (722, 3)

        screw = build_uipc_scene("screw_and_nut", workspace=base / "screw", backend="none", samples_root=samples)
        snap_s = screw.snapshot()
        check_state_finite(snap_s)
        assert snap_s["abd_q12"].shape == (2, 12)

        stack = build_uipc_scene("abd_fem_cube_stack", workspace=base / "stack", backend="none", samples_root=samples, count=2, count_y=2)
        snap_k = stack.snapshot()
        check_state_finite(snap_k)
        assert snap_k["abd_q12"].shape == (8, 12)
        assert snap_k["vertex_positions"].shape == (8 * 8, 3)
        assert len(stack.metadata["abd_rest_centroids"]) == 8

        hand = build_uipc_scene("robot_hand_grasp_apple", workspace=base / "hand", backend="none", samples_root=samples)
        snap_h = hand.snapshot()
        check_state_finite(snap_h)
        assert snap_h["abd_q12"].shape == (18, 12)
        assert len(hand.metadata["link_names"]) == 17
    finally:
        if td is not None:
            td.cleanup()


if __name__ == "__main__":
    test_scene_catalog_invariants()
    test_procedural_geometry_helpers()
    test_affine_transform_packing_roundtrip()
    test_rpy_matrix_is_proper_rotation()
    test_render_libuipc_pure_numpy_helpers()
    test_loud_guards_and_cuda_device_validation()
    if HAVE_UIPC:
        test_uipc_procedural_scenes_build_on_cpu_none_backend()
        test_uipc_asset_scenes_build_on_cpu_none_backend()
    print(f"test_uipc_scenes.py standalone OK (HAVE_UIPC={HAVE_UIPC}, samples={_samples_dir_from_env()})")
