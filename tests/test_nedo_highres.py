"""CPU unit tests for high-resolution / stiff NeDO and VBD scenes, full-trajectory gates, and benchmark runner."""

from __future__ import annotations

import importlib.util
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.nedo_interaction.bench_highres_nedo_vbd import (
    HIGHRES_PROVENANCE_PATHS,
    collect_highres_provenance,
    parse_cell,
    summarize_highres_rows,
)
from benchmarks.nedo_interaction.bench_highres_nedo_vbd import main as bench_main
from benchmarks.nedo_interaction.bench_nedo_vbd import _REPO_ROOT
from ndm_gym.sim.nedo.highres_scenes import (
    HIGHRES_SCENES,
    MULTILAYER_GRID_N,
    HighResNedoConfig,
    HighResNedoNewtonEnv,
    StaticCollider,
    compute_collider_penetration,
    compute_edge_strain,
    compute_multilayer_inversion,
    evaluate_highres_quality,
    mesh_edges_from_faces,
)
from ndm_gym.sim.nedo.newton_env import NedoStepMetrics

HAVE_NEWTON = importlib.util.find_spec("newton") is not None
HAVE_NEDO = importlib.util.find_spec("newton_neural") is not None


def _import_or_skip(mod: str):
    try:
        import pytest  # type: ignore[import-not-found]

        return pytest.importorskip(mod)
    except ImportError:
        return __import__(mod)


def _eval_rounded_fold(u: np.ndarray, radius_m: float, offset_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 90-degree rounded fold curve (flat -> circular arc of radius R -> vertical drop) at normal offset."""
    arc_len = 0.5 * math.pi * radius_m
    x = np.empty_like(u)
    z = np.empty_like(u)
    nx = np.empty_like(u)
    nz = np.empty_like(u)

    m_flat = u < 0.0
    m_arc = (u >= 0.0) & (u <= arc_len)
    m_drop = u > arc_len

    # Flat top (z = R + offset, outward normal +z)
    x[m_flat] = u[m_flat]
    z[m_flat] = radius_m + offset_m
    nx[m_flat] = 0.0
    nz[m_flat] = 1.0

    # Quarter-circle arc centered at (0, 0) from angle 0 (+z) to pi/2 (+x)
    theta = u[m_arc] / radius_m
    r_eff = radius_m + offset_m
    x[m_arc] = r_eff * np.sin(theta)
    z[m_arc] = r_eff * np.cos(theta)
    nx[m_arc] = np.sin(theta)
    nz[m_arc] = np.cos(theta)

    # Vertical hanging drop (x = R + offset, outward normal +x)
    x[m_drop] = radius_m + offset_m
    z[m_drop] = -(u[m_drop] - arc_len)
    nx[m_drop] = 1.0
    nz[m_drop] = 0.0

    return x, z, nx, nz


def _make_rounded_fold_layers(
    *,
    grid_n: int = MULTILAYER_GRID_N,
    radius_m: float = 0.02,
    gap_m: float = 0.005,
    slide_m: float = 0.02,
    span: float = 0.62,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(rest_stacked, folded_stacked, top_outward_normals)`` for two 49x49 layers draped over a rounded fold."""
    us = np.linspace(-0.5 * span, 0.5 * span, grid_n)
    ys = np.linspace(-0.5 * span, 0.5 * span, grid_n)
    uu, yy = np.meshgrid(us, ys)  # row-major matching add_cloth_grid
    rest_bot = np.stack([uu, yy, np.full_like(uu, 0.34)], axis=-1).reshape(-1, 3)
    rest_top = np.stack([uu, yy, np.full_like(uu, 0.365)], axis=-1).reshape(-1, 3)
    rest_stacked = np.vstack([rest_bot, rest_top])

    bx, bz, _, _ = _eval_rounded_fold(uu, radius_m, 0.0)
    tx, tz, tnx, tnz = _eval_rounded_fold(uu + slide_m, radius_m, gap_m)
    bot = np.stack([bx, yy, bz], axis=-1).reshape(-1, 3)
    top = np.stack([tx, yy, tz], axis=-1).reshape(-1, 3)
    top_n = np.stack([tnx, np.zeros_like(tnx), tnz], axis=-1).reshape(-1, 3)
    return rest_stacked, np.vstack([bot, top]), top_n


def test_full_trajectory_penetration_strain_multilayer_and_beam_gates():
    # Ground z=0, sphere (0,0,0.20) r=0.10, static box (0.5,0,0.05) he=(0.05,0.05,0.05)
    cols = (
        StaticCollider("ground", (0.0, 0.0, 0.0)),
        StaticCollider("sphere", (0.0, 0.0, 0.20), radius=0.10),
        StaticCollider("box", (0.5, 0.0, 0.05), half_extents=(0.05, 0.05, 0.05)),
    )
    pts_clear = np.array([[0.0, 0.0, 0.35], [0.5, 0.0, 0.12], [-0.3, 0.0, 0.01]], dtype=np.float64)
    pen_mm, pen_pct = compute_collider_penetration(pts_clear, cols)
    assert pen_mm == 0.0 and pen_pct == 0.0

    # Dynamic box penetration (e.g. grasp_cloth_4k_stiff gripper fingers)
    bq = np.array([[0.0, 0.0, 0.35, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    bext = np.array([[0.02, 0.02, 0.02]], dtype=np.float64)
    dyn_pen_mm, dyn_pen_pct = compute_collider_penetration(pts_clear, cols, body_q=bq, body_box_extents=bext)
    assert abs(dyn_pen_mm - 20.0) < 1e-6 and dyn_pen_pct > 30.0

    # Static penetration check
    pts_pen = np.array([[0.0, 0.0, 0.29], [0.0, 0.0, -0.006], [0.5, 0.0, 0.088]], dtype=np.float64)
    pen_mm2, pen_pct2 = compute_collider_penetration(pts_pen, cols)
    assert abs(pen_mm2 - 12.0) < 1e-6 and abs(pen_pct2 - 100.0) < 1e-6

    # Edge strain check
    rest = np.array([[0.0, 0.0, 0.3], [0.1, 0.0, 0.3], [0.0, 0.1, 0.3]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    edges = mesh_edges_from_faces(faces)
    assert len(edges) == 3
    s0, r0 = compute_edge_strain(rest, rest, edges)
    assert s0 == 0.0 and abs(r0 - 1.0) < 1e-9
    s1, r1 = compute_edge_strain(rest, rest * 1.25, edges)
    assert abs(s1 - 0.25) < 1e-6 and abs(r1 - 1.25) < 1e-6

    # Full-trajectory gate: clean trajectory has max_penetration_frame is None; frame-0 penetration has frame == 0;
    # transient mid-trajectory penetration is caught even when frame -1 is clean.
    seq_clean = np.stack([rest, rest, rest], axis=0)
    ok = evaluate_highres_quality("cloth_drape_4k_stiff", rest, seq_clean, faces, cols)
    assert ok.passed_equal_quality is True and ok.max_penetration_frame is None

    seq_f0_pen = np.stack([pts_pen, rest, rest], axis=0)
    bad_f0 = evaluate_highres_quality("cloth_drape_4k_stiff", rest, seq_f0_pen, faces, cols)
    assert bad_f0.passed_equal_quality is False and bad_f0.max_penetration_frame == 0

    seq_transient_pen = np.stack([rest, pts_pen, rest], axis=0)
    bad_mid = evaluate_highres_quality("cloth_drape_4k_stiff", rest, seq_transient_pen, faces, cols)
    assert bad_mid.passed_equal_quality is False
    assert bad_mid.max_penetration_frame == 1 and abs(bad_mid.max_penetration_mm - 12.0) < 1e-6

    # Tightened drape height gate: cloth slid off the sphere onto the 0.20 m tall box top fails (hi_z > 0.25).
    rest_box_top = rest.copy()
    rest_box_top[:, 2] = 0.205
    q_off_sphere = evaluate_highres_quality(
        "cloth_drape_4k_stiff", rest_box_top, np.stack([rest_box_top, rest_box_top]), faces, (StaticCollider("ground", (0.0, 0.0, 0.0)),)
    )
    assert q_off_sphere.passed_equal_quality is False

    # Grasp scene: missing body_q/body_box_extents raises; supplied gripper boxes pass/fail properly.
    try:
        evaluate_highres_quality("grasp_cloth_4k_stiff", rest, seq_clean, faces, cols)
        raise AssertionError("Expected ValueError when body_q is missing for grasp_cloth_4k_stiff")
    except ValueError:
        pass
    bq_clear = np.array([[[0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0]]] * 3, dtype=np.float64)
    q_grasp_ok = evaluate_highres_quality(
        "grasp_cloth_4k_stiff", rest, seq_clean, faces, cols, body_q=bq_clear, body_box_extents=bext
    )
    assert q_grasp_ok.passed_equal_quality is True
    bq_hit = np.array([[[0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]]] * 3, dtype=np.float64)
    q_grasp_pen = evaluate_highres_quality(
        "grasp_cloth_4k_stiff", rest, seq_clean, faces, cols, body_q=bq_hit, body_box_extents=bext
    )
    assert q_grasp_pen.passed_equal_quality is False and q_grasp_pen.max_penetration_mm > 3.0

    # Wrong particle count on multilayer_cloth_5k raises (never silently drop the gate).
    try:
        evaluate_highres_quality("multilayer_cloth_5k", rest, seq_clean, faces, cols)
        raise AssertionError("Expected ValueError on wrong particle count for multilayer_cloth_5k")
    except ValueError:
        pass

    # Multilayer inter-layer check: flat aligned -> 0% inv (+25 mm); swapped -> 100% inv (-25 mm).
    g = MULTILAYER_GRID_N
    xs = np.linspace(-0.31, 0.31, g)
    yy, xx = np.meshgrid(xs, xs)
    bot = np.stack([xx, yy, np.full_like(xx, 0.34)], axis=-1).reshape(-1, 3)
    top = np.stack([xx, yy, np.full_like(xx, 0.365)], axis=-1).reshape(-1, 3)
    stacked_ok = np.vstack([bot, top])
    stacked_inv = np.vstack([top, bot])
    gap_ok, inv_ok = compute_multilayer_inversion(stacked_ok, rest_points=stacked_ok)
    gap_inv, inv_bad = compute_multilayer_inversion(stacked_inv, rest_points=stacked_ok)
    assert abs(gap_ok - 25.0) < 1e-6 and inv_ok == 0.0
    assert abs(gap_inv + 25.0) < 1e-6 and inv_bad == 100.0

    q_ml_bad = evaluate_highres_quality("multilayer_cloth_5k", stacked_ok, np.stack([stacked_ok, stacked_inv]), faces, cols)
    assert q_ml_bad.passed_equal_quality is False and q_ml_bad.interlayer_inverted_pct == 100.0

    # Sliding invariance over folds: 5 mm gap over folds of radius 5, 10, 20, 85 mm slid tangentially
    # by 10, 20, 40 mm with zero pass-through must report 0.0% inverted on all 12 combinations.
    for radius_mm in (5.0, 10.0, 20.0, 85.0):
        for slide_mm in (10.0, 20.0, 40.0):
            rest_fold, folded, _ = _make_rounded_fold_layers(
                radius_m=radius_mm * 1e-3,
                gap_m=0.005,
                slide_m=slide_mm * 1e-3,
            )
            min_gap, inv_pct = compute_multilayer_inversion(folded, rest_points=rest_fold)
            assert inv_pct == 0.0 and min_gap > 0.0, (radius_mm, slide_mm, min_gap, inv_pct)

    # Pass-through patch check: a 5x5 interior patch pushed -5 mm through the bottom layer (even while
    # sliding 20 mm over a 20 mm fold) must flag > 0.5% inverted and fail evaluate_highres_quality.
    rest_fold, folded_patch, top_n = _make_rounded_fold_layers(radius_m=0.020, gap_m=0.005, slide_m=0.020)
    n_layer = g * g
    top_grid = folded_patch[n_layer:].reshape(g, g, 3)
    top_n_grid = top_n.reshape(g, g, 3)
    # Push an interior 5x5 patch (rows 20..24, cols 10..14 on the flat/near-fold overlap) 10 mm inward -> -5 mm signed gap.
    top_grid[20:25, 10:15] -= 0.010 * top_n_grid[20:25, 10:15]
    folded_patch[n_layer:] = top_grid.reshape(-1, 3)
    patch_gap, patch_inv = compute_multilayer_inversion(folded_patch, rest_points=rest_fold)
    assert patch_gap < -2.0 and patch_inv > 0.5, (patch_gap, patch_inv)

    # Same 5x5 pass-through patch on elevated sheet -> evaluate_highres_quality fails.
    stacked_patch = stacked_ok.copy()
    tp = stacked_patch[n_layer:].reshape(g, g, 3)
    tp[20:25, 20:25, 2] = 0.335  # 5 mm below bottom layer at z=0.340
    stacked_patch[n_layer:] = tp.reshape(-1, 3)
    q_ml_patch = evaluate_highres_quality(
        "multilayer_cloth_5k",
        stacked_ok,
        np.stack([stacked_ok, stacked_patch]),
        faces,
        (StaticCollider("ground", (0.0, 0.0, 0.0)),),
    )
    assert q_ml_patch.passed_equal_quality is False and q_ml_patch.interlayer_inverted_pct > 0.5

    # soft_beam_4k_stiff: tightened anvil-footprint gate (x >= 0.09, |y| <= 0.12).
    anvil = (
        StaticCollider("ground", (0.0, 0.0, 0.0)),
        StaticCollider("box", (0.18, 0.0, 0.060), half_extents=(0.09, 0.12, 0.060)),
    )
    beam_rest = np.array([[-0.20, 0.0, 0.140], [0.15, 0.0, 0.140], [0.20, 0.05, 0.140]], dtype=np.float64)
    q_frozen = evaluate_highres_quality("soft_beam_4k_stiff", beam_rest, np.stack([beam_rest, beam_rest]), faces, anvil)
    assert q_frozen.passed_equal_quality is False

    # Dipping only near the root (x = -0.20 < 0.09) while staying at z = 0.140 over the anvil fails.
    beam_root_only = beam_rest.copy()
    beam_root_only[0, 2] = 0.122
    q_root_only = evaluate_highres_quality("soft_beam_4k_stiff", beam_rest, np.stack([beam_rest, beam_root_only]), faces, anvil)
    assert q_root_only.passed_equal_quality is False and abs(q_root_only.traj_min_z - 0.140) < 1e-9

    # Deflecting over the anvil footprint (x >= 0.09) onto z = 0.122 (above z = 0.120 anvil top) passes.
    beam_hit = beam_rest.copy()
    beam_hit[1:, 2] = 0.122
    q_deflected = evaluate_highres_quality("soft_beam_4k_stiff", beam_rest, np.stack([beam_rest, beam_hit]), faces, anvil)
    assert q_deflected.passed_equal_quality is True and q_deflected.max_penetration_mm == 0.0
    assert abs(q_deflected.traj_min_z - 0.122) < 1e-9


def test_config_validation_cell_parser_and_summary():
    cfg = HighResNedoConfig(scene="soft_beam_4k_stiff", solver="vbd", iterations=5, sim_dt=1.0 / 300.0)
    assert cfg.scene == "soft_beam_4k_stiff"
    # Non-integer frame_dt / sim_dt ratio raises ValueError.
    try:
        HighResNedoConfig(scene="soft_beam_4k_stiff", solver="vbd", iterations=5, sim_dt=1.0 / 130.0)
        raise AssertionError("Expected ValueError for non-integer frame_dt/sim_dt ratio")
    except ValueError:
        pass

    assert parse_cell("5x10") == (5, 10) and parse_cell("20X40") == (20, 40)
    assert "benchmarks/nedo_interaction/bench_highres_nedo_vbd.py" in HIGHRES_PROVENANCE_PATHS
    assert "ndm_gym/sim/nedo/highres_scenes.py" in HIGHRES_PROVENANCE_PATHS
    assert "ndm_gym/sim/__init__.py" in HIGHRES_PROVENANCE_PATHS

    # Test provenance both inside the live checkout (git or git-archive export) AND on an explicit non-git dir.
    prov = collect_highres_provenance(require_newton_neural=False)
    assert "highres_scenes" in prov["module_files"] and "ndm_gym" in prov["module_files"]
    if (_REPO_ROOT / ".git").exists():
        ndm_paths = prov["git_dirty_paths"]["ndm_gym"]
        assert "ndm_gym/sim/nedo/highres_scenes.py" in ndm_paths
        assert "benchmarks/nedo_interaction/bench_highres_nedo_vbd.py" in ndm_paths
        assert "ndm_gym/sim/__init__.py" in ndm_paths
    else:
        assert prov["provenance_notes"]["ndm_gym_commit"] == "unavailable (not a .git checkout)"
        assert "ndm_gym" not in prov.get("git_dirty_paths", {})

    if HAVE_NEDO:
        assert "newton_neural" in prov["module_files"]
        if "newton_neural" in prov.get("git_dirty_paths", {}):
            assert prov["git_dirty_paths"]["newton_neural"] == ["newton_neural"]
            assert prov.get("newton_neural_tracked_files", 0) > 10

    # Always exercise the non-git export branch directly via repo_root=non_git_td.
    with tempfile.TemporaryDirectory() as non_git_td:
        prov_nogit = collect_highres_provenance(require_newton_neural=False, repo_root=Path(non_git_td))
        assert prov_nogit["provenance_notes"]["ndm_gym_commit"] == "unavailable (not a .git checkout)"
        assert "ndm_gym" not in prov_nogit.get("git_dirty_paths", {})

    rows = [
        {
            "scene": "cloth_drape_4k_stiff",
            "solver": "nedo",
            "substeps": 2,
            "iterations": 5,
            "steady_median_ms": 6.0,
            "max_penetration_mm": 0.5,
            "edge_strain_p99": 0.03,
            "ref_rmse_mm": 4.2,
            "passed_equal_quality": True,
        },
        {
            "scene": "cloth_drape_4k_stiff",
            "solver": "vbd",
            "substeps": 2,
            "iterations": 5,
            "steady_median_ms": 5.5,
            "max_penetration_mm": None,
            "edge_strain_p99": None,
            "ref_rmse_mm": None,
            "passed_equal_quality": False,
        },
        {
            "scene": "cloth_drape_4k_stiff",
            "solver": "vbd",
            "substeps": 10,
            "iterations": 10,
            "steady_median_ms": 30.0,
            "max_penetration_mm": 0.8,
            "edge_strain_p99": 0.04,
            "ref_rmse_mm": 1.8,
            "passed_equal_quality": True,
        },
    ]
    summ = summarize_highres_rows(rows)
    best = summ["best_at_quality_threshold"]["cloth_drape_4k_stiff"]
    assert best["nedo"]["cell"] == "2x5" and best["vbd"]["cell"] == "10x10"
    assert abs(best["vbd_over_nedo_ratio_at_threshold"] - 5.0) < 1e-6


def test_fake_solver_end_to_end_abba_refs_and_overwrite_guard(tmp_path: Path):
    """Test AB, BA, BA, AB solver order, reference checks, overwrite guards and strict JSON with a fake solver."""
    calls: list[tuple[str, str, int, float, bool]] = []
    record_calls: list[str] = []
    rest = np.array([[0.0, 0.0, 0.30], [0.1, 0.0, 0.30], [0.0, 0.1, 0.30]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    emit_nan = {"flag": False}

    class _FakeHighResEnv:
        def __init__(self, scene, solver="nedo", *, iterations=10, sim_dt=1 / 300.0, frame_dt=1 / 60.0, device=None, use_cuda_graph=False):
            calls.append((scene, solver, iterations, round(sim_dt, 8), use_cuda_graph))
            self.scene = scene
            self.solver_name = solver
            self.frame_dt = frame_dt
            self.default_frames = 5
            self.rest_particles = rest.copy()
            self.colliders = (StaticCollider("ground", (0.0, 0.0, 0.0)),)
            self.body_box_extents = (
                np.array([[0.02, 0.02, 0.02]], dtype=np.float64) if scene == "grasp_cloth_4k_stiff" else None
            )
            self.cuda_graph_captured = bool(use_cuda_graph)
            self.model = SimpleNamespace(
                device=device or "cpu",
                particle_count=len(rest),
                body_count=1 if scene == "grasp_cloth_4k_stiff" else 0,
            )

        def solver_info(self):
            return {
                "solver_class": "SolverNeDO" if self.solver_name == "nedo" else "SolverVBD",
                "precision": "tf32" if self.solver_name == "nedo" else "fp32",
                "compiled": self.solver_name == "nedo",
                "cuda_graph_used": self.cuda_graph_captured,
            }

        def record_episode(self, num_frames=None, save_path=None):
            record_calls.append(f"{self.scene}:{self.solver_name}")
            n = self.default_frames if num_frames is None else int(num_frames)
            shift = 0.001 if self.solver_name == "nedo" else 0.0
            pq = np.stack([rest + np.array([0.0, 0.0, shift * t]) for t in range(n + 1)], axis=0)
            if emit_nan["flag"]:
                pq[-1, 0, 0] = np.nan
            traj: dict[str, np.ndarray] = {
                "rest_particles": rest,
                "particle_q": pq,
                "surface_faces": faces,
                "frame_dt": np.array([self.frame_dt], dtype=np.float32),
            }
            if self.scene == "grasp_cloth_4k_stiff":
                traj["body_q"] = np.tile(np.array([[[0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float64), (n + 1, 1, 1))
                assert self.body_box_extents is not None
                traj["body_box_extents"] = self.body_box_extents
            if save_path is not None:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(save_path, **traj)
            ms = [50.0 if self.solver_name == "nedo" else 8.0] + [4.0] * (n - 1)
            metrics = [
                NedoStepMetrics(
                    frame=i + 1,
                    sim_time=(i + 1) / 60.0,
                    step_ms=ms[i],
                    finite=not emit_nan["flag"],
                    soft_mean_z=0.30,
                    soft_min_z=0.30,
                    soft_max_z=0.30,
                    soft_lift_m=0.0,
                    body_heights_m=(),
                    body_max_speed=None,
                )
                for i in range(n)
            ]
            return traj, metrics

    ref_dir = tmp_path / "refs"
    out_pass1 = tmp_path / "pass1.json"

    # Missing ref must raise FileNotFoundError before any run!
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--ref-npz-dir", str(ref_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "missing.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected FileNotFoundError on missing ref")
    except FileNotFoundError:
        assert len(calls) == 0

    # Pass 1: generate independent 20x40 VBD reference (for both drape and grasp scenes).
    rc1 = bench_main(
        ["--scenes", "cloth_drape_4k_stiff", "grasp_cloth_4k_stiff", "--solvers", "vbd", "--cells", "20x40",
         "--repeats", "1", "--frames", "4", "--save-npz-dir", str(ref_dir), "--out", str(out_pass1)],
        env_cls=_FakeHighResEnv,
    )
    assert rc1 == 0 and (ref_dir / "cloth_drape_4k_stiff_vbd_20x40.npz").is_file()
    assert (ref_dir / "grasp_cloth_4k_stiff_vbd_20x40.npz").is_file()

    # Overwriting existing --out must raise FileExistsError before any run!
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--out", str(out_pass1)],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected FileExistsError when overwriting --out")
    except FileExistsError:
        assert len(calls) == 0

    # Existing target NPZ on the SECOND scene in --scenes must raise FileExistsError upfront BEFORE scene 1 runs!
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_10k_stiff", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "20x40",
             "--repeats", "1", "--frames", "4", "--save-npz-dir", str(ref_dir), "--out", str(tmp_path / "dup_npz.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected FileExistsError upfront for existing NPZ target")
    except FileExistsError:
        assert len(calls) == 0

    # --ref-cell inside --cells sweep grid must raise ValueError upfront before any run!
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "20x40", "--repeats", "1", "--frames", "4",
             "--ref-npz-dir", str(ref_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "in_grid.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected ValueError when --ref-cell is in --cells")
    except ValueError:
        assert len(calls) == 0

    # Frame mismatch must raise ValueError BEFORE the first run!
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "6",
             "--ref-npz-dir", str(ref_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "bad_frames.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected ValueError on reference frame mismatch")
    except ValueError:
        assert len(calls) == 0

    # NaN reference must raise ValueError BEFORE the first run!
    bad_nan_dir = tmp_path / "bad_nan_refs"
    bad_nan_dir.mkdir()
    nan_pq = np.full((5, len(rest), 3), np.nan, dtype=np.float64)
    np.savez_compressed(
        bad_nan_dir / "cloth_drape_4k_stiff_vbd_20x40.npz",
        particle_q=nan_pq,
        rest_particles=rest,
        frame_dt=np.array([1.0 / 60.0], dtype=np.float32),
    )
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--ref-npz-dir", str(bad_nan_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "nan_ref.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected ValueError on NaN reference")
    except ValueError:
        assert len(calls) == 0

    # Mismatched frame_dt must raise ValueError BEFORE the first run!
    bad_dt_dir = tmp_path / "bad_dt_refs"
    bad_dt_dir.mkdir()
    np.savez_compressed(
        bad_dt_dir / "cloth_drape_4k_stiff_vbd_20x40.npz",
        particle_q=np.stack([rest] * 5, axis=0),
        rest_particles=rest,
        frame_dt=np.array([1.0 / 30.0], dtype=np.float32),
    )
    calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--ref-npz-dir", str(bad_dt_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "dt_ref.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected ValueError on frame_dt mismatch")
    except ValueError:
        assert len(calls) == 0

    # Other-geometry reference (rest_particles shifted by +10 mm) must raise ValueError BEFORE stepping!
    bad_geom_dir = tmp_path / "bad_geom_refs"
    bad_geom_dir.mkdir()
    shifted_rest = rest + np.array([0.0, 0.0, 0.01])
    np.savez_compressed(
        bad_geom_dir / "cloth_drape_4k_stiff_vbd_20x40.npz",
        particle_q=np.stack([shifted_rest] * 5, axis=0),
        rest_particles=shifted_rest,
        frame_dt=np.array([1.0 / 60.0], dtype=np.float32),
    )
    record_calls.clear()
    try:
        bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--ref-npz-dir", str(bad_geom_dir), "--ref-cell", "20x40", "--out", str(tmp_path / "geom_ref.json")],
            env_cls=_FakeHighResEnv,
        )
        raise AssertionError("Expected ValueError on mismatched rest_particles")
    except ValueError:
        assert len(record_calls) == 0

    # Compare four repeats (AB, BA, BA, AB) with the 20x40 reference on the drape and grasp scenes.
    calls.clear()
    out_pass2 = tmp_path / "pass2.json"
    rc2 = bench_main(
        ["--scenes", "cloth_drape_4k_stiff", "grasp_cloth_4k_stiff", "--solvers", "nedo", "vbd", "--cells", "2x5",
         "--repeats", "4", "--order", "abba", "--frames", "4", "--ref-npz-dir", str(ref_dir), "--ref-cell", "20x40",
         "--out", str(out_pass2)],
        env_cls=_FakeHighResEnv,
    )
    assert rc2 == 0
    # Check AB, BA, BA, AB in the first cell, with NeDO as A and VBD as B.
    assert [c[1] for c in calls[:8]] == ["nedo", "vbd", "vbd", "nedo", "vbd", "nedo", "nedo", "vbd"]
    # Both solvers received identical scene, iterations, sim_dt, cuda_graph within each scene.
    assert len({(c[0], c[2], c[3], c[4]) for c in calls[:8]}) == 1
    data = json.loads(out_pass2.read_text(encoding="utf-8"))
    assert len(data["rows"]) == 16
    assert data["meta"]["timing_label"] == "time to the target, not engineered"
    for sc in ("cloth_drape_4k_stiff", "grasp_cloth_4k_stiff"):
        rm = data["meta"]["references"][sc]
        assert len(rm["sha256"]) == 64
        assert rm["finite"] is True and rm["frames"] == 4 and rm["particles"] == len(rest)
        assert rm["rest_particles_verified"] is True and rm["rest_particles_max_diff_m"] == 0.0
        assert "finite_particle_q" in rm["checked"] and "rest_particles_atol_1e-5" in rm["checked"]
    for row in data["rows"]:
        assert row["ref_cell"] == "20x40" and len(row["ref_sha256"]) == 64
        assert row["ref_rmse_mm"] is not None and row["ref_traj_rmse_mm"] is not None
        assert "solver_class" in row["solver_info"]
        assert row["capture_frame_ms"] is not None and row["steady_unwarmed"] is False
        assert row["passed_equal_quality"] is True

    # Non-finite row must serialize to strict JSON (zero NaN/Infinity tokens; None metrics).
    emit_nan["flag"] = True
    out_nan = tmp_path / "nonfinite.json"
    try:
        rc_nan = bench_main(
            ["--scenes", "cloth_drape_4k_stiff", "--solvers", "vbd", "--cells", "2x5", "--repeats", "1", "--frames", "4",
             "--out", str(out_nan)],
            env_cls=_FakeHighResEnv,
        )
        assert rc_nan == 0
    finally:
        emit_nan["flag"] = False
    raw_json = out_nan.read_text(encoding="utf-8")
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    nan_data = json.loads(raw_json)
    assert nan_data["rows"][0]["finite"] is False
    assert nan_data["rows"][0]["max_penetration_mm"] is None
    assert nan_data["rows"][0]["passed_equal_quality"] is False


def test_highres_newton_models_build_on_cpu():
    _import_or_skip("newton")
    expected_verts = {
        "cloth_drape_4k_stiff": 65 * 65,
        "cloth_drape_10k_stiff": 101 * 101,
        "multilayer_cloth_5k": 2 * 49 * 49,
        "grasp_cloth_4k_stiff": 65 * 65,
        "soft_beam_4k_stiff": 25 * 13 * 13,
    }
    for scene in HIGHRES_SCENES:
        env_vbd = HighResNedoNewtonEnv(scene, solver="vbd", iterations=2, sim_dt=1.0 / 120.0, device="cpu")
        assert env_vbd.model.particle_count == expected_verts[scene], (scene, env_vbd.model.particle_count)
        assert env_vbd.solver_info()["solver_class"] == "SolverVBD"
        m_vbd = env_vbd.step()
        assert m_vbd.finite
        if scene == "soft_beam_4k_stiff":
            # Confirm the cantilever genuinely deflects downward toward the z=0.120 m anvil over 8 frames.
            z0 = float(env_vbd.model.particle_q.numpy()[:, 2].min())
            for _ in range(7):
                m_vbd = env_vbd.step()
            assert m_vbd.finite and m_vbd.soft_min_z is not None and m_vbd.soft_min_z < z0 - 0.005
        if HAVE_NEDO and scene == "cloth_drape_4k_stiff":
            env_nedo = HighResNedoNewtonEnv(scene, solver="nedo", iterations=2, sim_dt=1.0 / 120.0, device="cpu")
            assert env_nedo.model.particle_count == expected_verts[scene]
            assert env_nedo.solver_info()["solver_class"] == "SolverNeDO"
            m_nedo = env_nedo.step()
            assert m_nedo.finite


if __name__ == "__main__":
    test_full_trajectory_penetration_strain_multilayer_and_beam_gates()
    test_config_validation_cell_parser_and_summary()
    with tempfile.TemporaryDirectory() as td:
        test_fake_solver_end_to_end_abba_refs_and_overwrite_guard(Path(td))
    if HAVE_NEWTON:
        test_highres_newton_models_build_on_cpu()
    print(f"test_nedo_highres.py ALL PASS (HAVE_NEWTON={HAVE_NEWTON}, HAVE_NEDO={HAVE_NEDO})")
