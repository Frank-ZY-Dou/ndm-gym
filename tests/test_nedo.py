"""Unit tests for the NeDO interaction wrappers (CPU-safe, no GPU or external assets required)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ndm_gym.sim.nedo import (
    NEWTON_SCENES,
    NedoNewtonConfig,
    NedoNewtonEnv,
    NedoStandaloneConfig,
    NedoStandaloneRunner,
    NedoStepMetrics,
    StandaloneRollout,
    compact_surface_mesh,
    default_cloth_grasp_action,
    default_grasp_action,
    export_standalone_npz,
    extract_tet_surface_faces,
    make_randomized_grasp_policy,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_NEWTON_NEURAL_NEDO = importlib.util.find_spec("newton_neural") is not None


def test_config_validation_rejects_invalid_values() -> None:
    for scene in NEWTON_SCENES:
        cfg = NedoNewtonConfig(scene=scene, solver="nedo")
        assert cfg.scene == scene
    with pytest.raises(ValueError, match="scene must be one of"):
        NedoNewtonConfig(scene="bogus_scene")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="solver must be"):
        NedoNewtonConfig(solver="mujoco")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="iterations"):
        NedoNewtonConfig(iterations=0)
    # Non-integer frame_dt / sim_dt must fail loudly rather than silently rounding sim_dt.
    with pytest.raises(ValueError, match="integer multiple"):
        NedoNewtonConfig(frame_dt=1.0 / 60.0, sim_dt=0.004)


def test_extract_tet_surface_faces_and_compact_surface_mesh() -> None:
    # Single positively oriented tetrahedron -> exactly 4 outward boundary faces (vol = 1/6).
    verts_tet = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    faces_single = extract_tet_surface_faces(np.array([[0, 1, 2, 3]], dtype=np.int64))
    assert faces_single.shape == (4, 3)
    tv0, tv1, tv2 = verts_tet[faces_single[:, 0]], verts_tet[faces_single[:, 1]], verts_tet[faces_single[:, 2]]
    tet_vol = float(np.sum(np.einsum("ij,ij->i", tv0, np.cross(tv1, tv2))) / 6.0)
    assert abs(tet_vol - (1.0 / 6.0)) < 1e-5

    # Unit cube subdivided into 5 tetrahedra -> 12 boundary triangles, 0 interior faces, signed volume +1.0.
    cube_verts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float32,
    )
    cube_tets = np.array(
        [
            [0, 1, 2, 5],
            [0, 2, 3, 7],
            [0, 5, 7, 4],
            [2, 5, 6, 7],
            [0, 2, 5, 7],
        ],
        dtype=np.int64,
    )
    cube_faces = extract_tet_surface_faces(cube_tets)
    assert cube_faces.shape == (12, 3)
    v0, v1, v2 = cube_verts[cube_faces[:, 0]], cube_verts[cube_faces[:, 1]], cube_verts[cube_faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert abs(signed_vol - 1.0) < 1e-5

    # compact_surface_mesh strips unreferenced interior vertices and remaps face indices tightly.
    with_interior = np.vstack([cube_verts, np.array([[0.5, 0.5, 0.5]], dtype=np.float32)])
    used_ids, surf_verts, surf_faces = compact_surface_mesh(with_interior, cube_faces)
    assert len(used_ids) == len(cube_verts)
    assert surf_verts.shape == cube_verts.shape
    assert int(surf_faces.max()) == len(cube_verts) - 1


def test_grasp_action_profiles_and_scene_validation() -> None:
    a0 = default_grasp_action(0.0)
    a_close = default_grasp_action(1.6)
    a_lift = default_grasp_action(3.5)
    assert a0.shape == (3,)
    assert np.allclose(a0, [0.0, 0.0, 0.0])
    assert a_close[0] < -0.10 and a_close[1] > 0.04 and np.isclose(a_close[1], -a_close[2])
    assert a_lift[0] > 0.05

    c_close = default_cloth_grasp_action(1.5)
    assert c_close.shape == (3,) and c_close[1] > 0.06

    pol = make_randomized_grasp_policy(np.random.default_rng(0), scene="grasp_soft")
    a_rand = pol({}, 2.0)
    assert a_rand.shape == (3,) and np.isfinite(a_rand).all()

    with pytest.raises(ValueError, match="gripper scenes"):
        make_randomized_grasp_policy(np.random.default_rng(0), scene="box_on_soft")


def test_standalone_checkpoint_choice_and_export_layout(tmp_path: Path) -> None:
    root = tmp_path / "nedo"
    (root / "checkpoints").mkdir(parents=True)
    # Missing documented checkpoint must fail loudly even if another file exists (no silent fallback).
    (root / "checkpoints" / "2026-12-08.pt").write_bytes(b"other")
    with pytest.raises(FileNotFoundError, match="2026-12-05.pt"):
        NedoStandaloneConfig(nedo_root=root).resolved_weights()

    # When both exist, default selects upstream's documented 2026-12-05.pt.
    doc_ckpt = root / "checkpoints" / "2026-12-05.pt"
    doc_ckpt.write_bytes(b"doc")
    assert NedoStandaloneConfig(nedo_root=root).resolved_weights() == doc_ckpt

    # Export layout preserves true rest_particles (distinct from cloth_pos[0]) and exports frame_dt.
    rest = np.zeros((4, 3), dtype=np.float32)
    cloth_pos = np.ones((3, 4, 3), dtype=np.float32)
    rollout = StandaloneRollout(
        rest_particles=rest,
        cloth_pos=cloth_pos,
        cloth_vel=np.zeros_like(cloth_pos),
        cloth_faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
        body_pos=np.zeros((3, 3, 3), dtype=np.float32),
        body_faces=np.array([[0, 1, 2]], dtype=np.int64),
        frame_dt=1.0 / 30.0,
        step_ms=np.array([1.0, 2.0], dtype=np.float32),
        body_target_rms_mm=np.array([np.nan, np.nan], dtype=np.float32),
    )
    out_npz = export_standalone_npz(rollout, tmp_path / "standalone.npz")
    with np.load(out_npz) as d:
        assert np.allclose(d["rest_particles"], rest)
        assert np.allclose(d["particle_q"], cloth_pos)
        assert np.isclose(float(d["frame_dt"]), 1.0 / 30.0)


def test_standalone_runner_fails_loudly_on_missing_checkout_and_conflicting_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "nedo", raising=False)

    cfg = NedoStandaloneConfig(nedo_root=tmp_path / "missing_nedo")
    with pytest.raises(ImportError, match="scripts/install_nedo.sh"):
        NedoStandaloneRunner(cfg)

    # Stand-in checkout to verify conflicting examples_dir raises rather than being silently ignored.
    root = tmp_path / "src" / "nedo"
    (root / "nedo").mkdir(parents=True)
    (root / "nedo" / "__init__.py").write_text("", encoding="utf-8")
    (root / "checkpoints").mkdir(parents=True)
    (root / "checkpoints" / "2026-12-05.pt").write_bytes(b"ckpt")
    (root / "examples" / "configs").mkdir(parents=True)
    (root / "examples" / "configs" / "franka.yaml").write_text("sequence: ../../../nedo-examples/franka\n", encoding="utf-8")
    ex_a = tmp_path / "examples_a"
    ex_b = tmp_path / "examples_b"
    ex_a.mkdir()
    ex_b.mkdir()
    (root.parent / "nedo-examples").symlink_to(ex_a)

    runner = NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=root))
    with pytest.raises(ValueError, match="conflicting"):
        runner.run_example_yaml("franka", tmp_path / "out", examples_dir=ex_b)

    # Importing a different checkout when sys.modules["nedo"] points elsewhere must fail loudly.
    other = tmp_path / "other_nedo"
    (other / "nedo").mkdir(parents=True)
    (other / "nedo" / "__init__.py").write_text("", encoding="utf-8")
    (other / "checkpoints").mkdir(parents=True)
    (other / "checkpoints" / "2026-12-05.pt").write_bytes(b"ckpt")
    with pytest.raises(ImportError, match="expected checkout under"):
        NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=other))


def test_bench_pass_criteria_and_unknown_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from benchmarks.nedo_interaction.bench_nedo_vbd import evaluate_pass

    ok_grasp, _ = evaluate_pass(
        "grasp_soft", NedoStepMetrics(frame=240, sim_time=4.0, step_ms=10.0, finite=True, soft_lift_m=0.15)
    )
    assert ok_grasp
    ok_box, _ = evaluate_pass(
        "box_on_soft",
        NedoStepMetrics(frame=150, sim_time=2.5, step_ms=10.0, finite=True, body_heights_m=(0.12,), body_max_speed=0.02),
    )
    assert ok_box
    with pytest.raises(ValueError, match="Unknown scene"):
        evaluate_pass("bogus_scene", NedoStepMetrics(frame=1, sim_time=0.02, step_ms=1.0, finite=True))


@pytest.mark.skipif(shutil.which("bash") is None, reason="Requires bash")
def test_install_script_rejects_unknown_mode(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "install_nedo.sh"
    env = {**os.environ, "MODE": "unknown_mode", "NEDO_WS": str(tmp_path / "ws")}
    res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 2
    assert "unknown MODE" in res.stderr


def test_render_rollout_single_watermark_and_body_extents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    import matplotlib.pyplot as plt

    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from tools.render_nedo_rollout import render_rollout_webp

    # Build a tiny 4-frame synthetic rollout with explicit body_box_extents and a generic title.
    pts = np.zeros((4, 4, 3), dtype=np.float32)
    pts[:, 1, 0] = 0.1
    pts[:, 2, 1] = 0.1
    pts[:, 3, 2] = 0.1
    body_q = np.zeros((4, 1, 7), dtype=np.float32)
    body_q[:, 0, 2] = 0.2
    body_q[:, 0, 6] = 1.0
    npz = tmp_path / "roll.npz"
    np.savez_compressed(
        npz,
        particle_q=pts,
        surface_faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64),
        body_q=body_q,
        body_box_extents=np.array([[0.05, 0.05, 0.04]], dtype=np.float32),
    )

    seen_texts: list[int] = []
    orig_close = plt.close

    def _capture_close(fig=None):
        if fig is not None and hasattr(fig, "texts"):
            seen_texts.append(len(fig.texts))
        return orig_close(fig)

    monkeypatch.setattr(plt, "close", _capture_close)
    out = render_rollout_webp(npz, tmp_path / "out.webp", title="Generic Title", stride=1, fps=10)
    assert out.is_file() and out.stat().st_size > 0
    assert seen_texts == [1]


@pytest.mark.skipif(not HAS_NEWTON_NEURAL_NEDO, reason="Requires isolated SolverNeDO environment (scripts/install_nedo.sh)")
def test_live_newton_nedo_and_vbd_cpu_smoke() -> None:
    for solver in ("vbd", "nedo"):
        env = NedoNewtonEnv(NedoNewtonConfig(scene="grasp_soft", solver=solver, iterations=2, device="cpu"))  # type: ignore[arg-type]
        traj, metrics = env.record_episode(num_frames=3)
        assert len(metrics) == 3
        assert all(m.finite for m in metrics)
        assert traj["particle_q"].shape[0] == 4
        assert traj["surface_faces"].shape[1] == 3
        assert "joint_q" not in traj and "joint_qd" not in traj
        assert "body_box_extents" in traj
