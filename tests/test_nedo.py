"""Unit tests for the NeDO interaction wrappers (CPU-safe, no GPU or external assets required)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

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


def _clear_standin_nedo_modules() -> None:
    for mod_name in [k for k in sys.modules if k == "nedo" or k.startswith("nedo.")]:
        sys.modules.pop(mod_name, None)


def _install_fake_standalone_nedo(tmp_path: Path, name: str = "nedo") -> Path:
    """Create a self-contained stand-in ``zhojyu/nedo`` checkout under ``tmp_path`` for CPU unit tests."""
    root = tmp_path / "src" / name
    pkg = root / "nedo"
    (pkg / "collision").mkdir(parents=True)
    (root / "checkpoints").mkdir(parents=True)
    (root / "checkpoints" / "2026-12-05.pt").write_bytes(b"standin-ckpt-bytes")
    (root / "examples" / "configs").mkdir(parents=True)
    (root / "examples" / "configs" / "franka.yaml").write_text("sequence: ../../../nedo-examples/franka\n", encoding="utf-8")
    (root / "infer.py").write_text("print('ok')\n", encoding="utf-8")

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "config.py").write_text(
        """
from dataclasses import dataclass
import torch

@dataclass
class NetworkConfig:
    width: int = 8
    depth: int = 1
    initial_scale: float = 1e-4

@dataclass
class Material:
    pass

@dataclass
class PhysicsConfig:
    dt: float = 1.0 / 300.0

@dataclass
class SolverConfig:
    iterations: int = 30
    cuda_graph: bool = False
    reuse_contacts: bool = True
    dat: bool = True

def resolve_device():
    return torch.device("cpu")

def load_checkpoint(path):
    return {"config": {"network": {"width": 8, "depth": 1, "initial_scale": 1e-4}}, "network": {"w": torch.ones(1)}}
""",
        encoding="utf-8",
    )
    (pkg / "nn.py").write_text(
        """
import torch

class LearnedOptimizer(torch.nn.Module):
    def __init__(self, width=8, depth=1, initial_scale=1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.w = torch.nn.Parameter(torch.zeros(1))
""",
        encoding="utf-8",
    )
    (pkg / "state.py").write_text(
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class Control:
    body_current: object
    body_next: object
    pin_targets: object = None
    attachment_targets: object = None

@dataclass
class State:
    positions: object
    velocity: object
""",
        encoding="utf-8",
    )
    (pkg / "model.py").write_text(
        """
class Model:
    def __init__(self, rest, faces, pinned):
        self.rest = rest
        self.faces = faces
        self.pinned = pinned

class ModelBuilder:
    def __init__(self, rest, faces, pinned=None):
        self._rest = rest
        self._faces = faces
        self._pinned = pinned
    def build(self, material, phys_cfg):
        return Model(self._rest, self._faces, self._pinned)
""",
        encoding="utf-8",
    )
    (pkg / "collision" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "collision" / "joint.py").write_text(
        """
class JointBodyConfig:
    pass
""",
        encoding="utf-8",
    )
    (pkg / "solver.py").write_text(
        """
import torch

RECORDS = []

class Solver:
    def __init__(self, model, network, body_faces, *, config=None, prescribe_pins=False):
        self.model = model
        self.network = network
        self.body_faces = body_faces
        self.config = config
        self.prescribe_pins = prescribe_pins
        self.has_pins = model.pinned is not None and bool(model.pinned.any())
        self.pin_indices = model.pinned.nonzero().flatten() if self.has_pins else None

    def step(self, state, control, compute_energy=False):
        if self.has_pins:
            if control.pin_targets is None:
                raise TypeError("can't assign a NoneType to a torch.FloatTensor")
            next_pos = state.positions.clone()
            next_pos[:, 1] -= 0.01  # gravity along -Y
            next_pos[self.pin_indices] = control.pin_targets
            state.positions = next_pos
        else:
            state.positions = state.positions + torch.tensor([0.0, -0.01, 0.0], dtype=state.positions.dtype)
        RECORDS.append(
            {
                "mode": "solver",
                "prescribe_pins": self.prescribe_pins,
                "pin_targets": None if control.pin_targets is None else control.pin_targets.clone(),
            }
        )

class JointBody:
    def __init__(self, solver, body0, body_faces, cfg):
        self.solver = solver
        self.positions = body0.clone()
        self.metrics = {"body_target_rms_mm": 0.25}

    def step(self, state, control, compute_energy=False):
        self.positions = control.body_next.clone()
        state.positions = state.positions + torch.tensor([0.0, -0.005, 0.0], dtype=state.positions.dtype)
        RECORDS.append({"mode": "joint", "pin_targets": control.pin_targets})
""",
        encoding="utf-8",
    )
    return root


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
    with pytest.raises(ValueError, match="integer multiple"):
        NedoNewtonConfig(frame_dt=1.0 / 60.0, sim_dt=0.004)
    # Silently ignored settings must fail loudly.
    with pytest.raises(ValueError, match="precision and compile"):
        NedoNewtonConfig(solver="vbd", precision="fp32")
    with pytest.raises(ValueError, match="precision and compile"):
        NedoNewtonConfig(solver="vbd", compile=True)
    with pytest.raises(ValueError, match="use_cuda_graph=True requires a CUDA device"):
        NedoNewtonConfig(solver="nedo", device="cpu", use_cuda_graph=True)


def test_extract_tet_surface_faces_and_compact_surface_mesh() -> None:
    verts_tet = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    faces_single = extract_tet_surface_faces(np.array([[0, 1, 2, 3]], dtype=np.int64))
    assert faces_single.shape == (4, 3)
    tv0, tv1, tv2 = verts_tet[faces_single[:, 0]], verts_tet[faces_single[:, 1]], verts_tet[faces_single[:, 2]]
    tet_vol = float(np.sum(np.einsum("ij,ij->i", tv0, np.cross(tv1, tv2))) / 6.0)
    assert abs(tet_vol - (1.0 / 6.0)) < 1e-5

    cube_verts = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32,
    )
    cube_tets = np.array(
        [[0, 1, 2, 5], [0, 2, 3, 7], [0, 5, 7, 4], [2, 5, 6, 7], [0, 2, 5, 7]],
        dtype=np.int64,
    )
    cube_faces = extract_tet_surface_faces(cube_tets)
    assert cube_faces.shape == (12, 3)
    v0, v1, v2 = cube_verts[cube_faces[:, 0]], cube_verts[cube_faces[:, 1]], cube_verts[cube_faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    assert abs(signed_vol - 1.0) < 1e-5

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
    (root / "checkpoints" / "2026-12-08.pt").write_bytes(b"other")
    with pytest.raises(FileNotFoundError, match="2026-12-05.pt"):
        NedoStandaloneConfig(nedo_root=root).resolved_weights()

    doc_ckpt = root / "checkpoints" / "2026-12-05.pt"
    doc_ckpt.write_bytes(b"doc")
    assert NedoStandaloneConfig(nedo_root=root).resolved_weights() == doc_ckpt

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
        checkpoint="2026-12-05.pt",
        checkpoint_sha256="abc123",
    )
    # Path without .npz suffix must return the real .npz file written by NumPy.
    out_npz = export_standalone_npz(rollout, tmp_path / "standalone_no_ext")
    assert out_npz.suffix == ".npz" and out_npz.is_file()
    with np.load(out_npz) as d:
        assert np.allclose(d["rest_particles"], rest)
        assert np.allclose(d["particle_q"], cloth_pos)
        assert np.isclose(float(d["frame_dt"]), 1.0 / 30.0)
        assert str(d["up_axis"].item()) == "y"
        assert str(d["checkpoint"].item()) == "2026-12-05.pt"
        assert str(d["checkpoint_sha256"].item()) == "abc123"


def test_standalone_runner_cpu_standin_pins_joint_body_and_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU stand-in tests for load_network, pinned normal solver, JointBody guards, and run_example_yaml subprocess."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    _clear_standin_nedo_modules()
    try:
        with pytest.raises(ImportError, match="scripts/install_nedo.sh"):
            NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=tmp_path / "missing_nedo"))

        root = _install_fake_standalone_nedo(tmp_path)
        ex_a = tmp_path / "examples_a"
        ex_b = tmp_path / "examples_b"
        ex_a.mkdir()
        ex_b.mkdir()
        (root.parent / "nedo-examples").symlink_to(ex_a)

        runner = NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=root, substeps_per_frame=2))
        net = runner.load_network(torch.device("cpu"))
        assert float(net.w.item()) == 1.0 and not net.training

        rest = np.array([[0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1]], dtype=np.float32)
        c_faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
        b_seq = np.zeros((3, 3, 3), dtype=np.float32)
        b_seq[1] = 0.1
        b_seq[2] = 0.2
        b_faces = np.array([[0, 1, 2]], dtype=np.int64)
        pin_mask = np.array([True, False, True, False], dtype=bool)

        # 1. Default normal-solver path passes pin_targets on every substep and holds pinned vertices.
        roll_pin = runner.run_human_garment(rest, c_faces, b_seq, b_faces, pin_mask=pin_mask)
        assert roll_pin.up_axis == "y"
        assert roll_pin.checkpoint == "2026-12-05.pt" and len(roll_pin.checkpoint_sha256) == 64
        assert np.allclose(roll_pin.cloth_pos[-1, pin_mask], rest[pin_mask])
        assert roll_pin.cloth_pos[-1, 1, 1] < rest[1, 1]  # unpinned vertex fell under -Y gravity
        assert sys.modules["nedo.solver"].RECORDS[-1]["prescribe_pins"] is False

        # 1b. Moving per-frame pin_targets sets prescribe_pins=True and moves pinned vertices to target.
        moving_pins = np.stack([rest[pin_mask] + np.array([0.0, 0.1 * k, 0.0], dtype=np.float32) for k in range(3)], axis=0)
        roll_mov = runner.run_human_garment(rest, c_faces, b_seq, b_faces, pin_mask=pin_mask, pin_targets=moving_pins)
        assert np.allclose(roll_mov.cloth_pos[-1, pin_mask], moving_pins[-1])
        assert sys.modules["nedo.solver"].RECORDS[-1]["prescribe_pins"] is True

        # 2. JointBody path with pins must raise ValueError.
        with pytest.raises(ValueError, match="use_joint_body=True cannot enforce pinned"):
            runner.run_human_garment(rest, c_faces, b_seq, b_faces, pin_mask=pin_mask, use_joint_body=True)

        # 3. JointBody path without pins succeeds with default reuse_contacts=None.
        roll_jb = runner.run_human_garment(rest, c_faces, b_seq, b_faces, use_joint_body=True)
        assert np.allclose(roll_jb.body_target_rms_mm, [0.25, 0.25])

        # 4. JointBody path rejects silently ignored flags.
        for bad_kwargs, match in [
            ({"cuda_graph": True}, "cuda_graph=True"),
            ({"reuse_contacts": True}, "reuse_contacts=True"),
            ({"dat": False}, "dat=False"),
        ]:
            bad_runner = NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=root, substeps_per_frame=1, **bad_kwargs))
            with pytest.raises(ValueError, match=match):
                bad_runner.run_human_garment(rest, c_faces, b_seq, b_faces, use_joint_body=True)

        # 5. run_example_yaml rejects conflicting examples_dir and invokes infer.py on success.
        with pytest.raises(ValueError, match="conflicting"):
            runner.run_example_yaml("franka", tmp_path / "out", examples_dir=ex_b)

        seen_subproc: list[tuple[list[str], str]] = []

        def _fake_subproc_run(cmd, cwd=None, check=False):
            seen_subproc.append((list(cmd), str(cwd)))
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", _fake_subproc_run)
        out_dir = runner.run_example_yaml("franka", tmp_path / "yaml_out", examples_dir=ex_a)
        assert out_dir == (tmp_path / "yaml_out").resolve()
        assert len(seen_subproc) == 1
        cmd, cwd = seen_subproc[0]
        assert cwd == str(root.resolve())
        assert cmd[1].endswith("infer.py") and "--config" in cmd and "--weights" in cmd and "--output" in cmd

        # 6. Importing a different checkout when sys.modules["nedo"] points elsewhere fails loudly.
        other = _install_fake_standalone_nedo(tmp_path / "other", name="nedo")
        with pytest.raises(ImportError, match="expected checkout under"):
            NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=other))

        # 7. Namespace-package nedo (__file__ is None) fails loudly instead of crashing on Path(None).
        ns_mod = types.ModuleType("nedo")
        ns_mod.__file__ = None
        sys.modules["nedo"] = ns_mod
        with pytest.raises(ImportError, match="no __file__"):
            NedoStandaloneRunner(NedoStandaloneConfig(nedo_root=other))
    finally:
        _clear_standin_nedo_modules()


def test_bench_pass_criteria_known_fail_and_unknown_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from benchmarks.nedo_interaction.bench_nedo_vbd import evaluate_pass

    ok_grasp, _ = evaluate_pass(
        "grasp_soft", NedoStepMetrics(frame=240, sim_time=4.0, step_ms=10.0, finite=True, soft_lift_m=0.15)
    )
    assert ok_grasp
    fail_grasp, detail = evaluate_pass(
        "grasp_soft", NedoStepMetrics(frame=240, sim_time=4.0, step_ms=10.0, finite=True, soft_lift_m=0.02)
    )
    assert not fail_grasp and "0.020" in detail
    fail_nan, _ = evaluate_pass(
        "grasp_soft", NedoStepMetrics(frame=240, sim_time=4.0, step_ms=10.0, finite=False, soft_lift_m=0.20)
    )
    assert not fail_nan
    ok_box, _ = evaluate_pass(
        "box_on_soft",
        NedoStepMetrics(frame=150, sim_time=2.5, step_ms=10.0, finite=True, body_heights_m=(0.12,), body_max_speed=0.02),
    )
    assert ok_box
    with pytest.raises(ValueError, match="Unknown scene"):
        evaluate_pass("bogus_scene", NedoStepMetrics(frame=1, sim_time=0.02, step_ms=1.0, finite=True))


@pytest.mark.skipif(shutil.which("bash") is None, reason="Requires bash")
def test_scripts_syntax_and_unknown_mode(tmp_path: Path) -> None:
    install_sh = _REPO_ROOT / "scripts" / "install_nedo.sh"
    dl_sh = _REPO_ROOT / "tools" / "download_nedo_examples.sh"
    for sh in (install_sh, dl_sh):
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr

    env = {**os.environ, "MODE": "unknown_mode", "NEDO_WS": str(tmp_path / "ws")}
    res = subprocess.run(["bash", str(install_sh)], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 2
    assert "unknown MODE" in res.stderr

    # Standalone dependency version-floor check: 0.0.1 and trimesh 4.11.1 must fail (rc 1); exact floors pass (rc 0).
    ws_chk = tmp_path / "ws_chk"
    (ws_chk / "src" / "nedo" / ".git").mkdir(parents=True)
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"rev-parse HEAD"* ]]; then echo "50b39c715a5ccbe2599a58eaea6a425e58de780c"; fi\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake_git.chmod(0o755)

    mod_map = {"torch": "torch", "numpy": "numpy", "scipy": "scipy", "PyYAML": "yaml", "trimesh": "trimesh", "warp-lang": "warp"}

    def _run_floor_check(vers: dict[str, str], *, hide_packaging: bool = False) -> subprocess.CompletedProcess[str]:
        tag = ("nopkg_" if hide_packaging else "") + "_".join(f"{k}_{v}" for k, v in sorted(vers.items()))
        site = tmp_path / f"site_{tag}"
        site.mkdir(exist_ok=True)
        for pkg, ver in vers.items():
            (site / f"{mod_map[pkg]}.py").write_text(f"__version__ = {ver!r}\n", encoding="utf-8")
            dist = site / f"{pkg.replace('-', '_')}-{ver}.dist-info"
            dist.mkdir(exist_ok=True)
            (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {pkg}\nVersion: {ver}\n", encoding="utf-8")
        if hide_packaging:
            (site / "packaging.py").write_text("raise ImportError('hidden')\n", encoding="utf-8")
        chk_env = {
            "PATH": f"{fake_bin}:/usr/bin:/bin",
            "PYTHONPATH": str(site),
            "STANDALONE_PY": sys.executable,
            "MODE": "standalone",
            "NEDO_WS": str(ws_chk),
        }
        return subprocess.run(["bash", str(install_sh)], env=chk_env, capture_output=True, text=True, check=False)

    floors = {"torch": "2.5.0", "numpy": "2.0.0", "scipy": "1.14.0", "PyYAML": "6.0", "trimesh": "5.1.0", "warp-lang": "1.10.0"}
    r_bad_all = _run_floor_check({k: "0.0.1" for k in floors})
    assert r_bad_all.returncode == 1 and "< 5.1" in (r_bad_all.stdout + r_bad_all.stderr)
    r_bad_tri = _run_floor_check({**floors, "trimesh": "4.11.1"}, hide_packaging=True)
    assert r_bad_tri.returncode == 1 and "trimesh" in (r_bad_tri.stdout + r_bad_tri.stderr)
    r_ok = _run_floor_check(floors)
    assert r_ok.returncode == 0 and "[ok]" in r_ok.stdout
    r_ok_fb = _run_floor_check(floors, hide_packaging=True)
    assert r_ok_fb.returncode == 0 and "[ok]" in r_ok_fb.stdout


def test_render_geometry_helpers_without_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Geometry helpers in tools.render_nedo_rollout must remain importable without matplotlib or PIL."""
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    sys.modules.pop("tools.render_nedo_rollout", None)
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "PIL", None)  # type: ignore[arg-type]
    import tools.render_nedo_rollout as rmod

    pose = np.array([0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    quads = rmod._box_quads(pose, np.array([0.1, 0.1, 0.1], dtype=np.float32))
    assert quads.shape == (6, 4, 3)
    rgba = rmod._flat_shade(quads[:, :3, :], rmod._RIGID_RGB, view_dir=np.array([0.0, -1.0, 0.5], dtype=np.float32))
    assert rgba.shape == (6, 4) and np.all((rgba >= 0.0) & (rgba <= 1.0))
    # Standalone crease-normal and hex palette helpers are pure NumPy as well.
    rgb0 = rmod._hex_to_rgb(rmod._STANDALONE_PALETTE[0])
    assert rgb0.shape == (3,) and np.allclose(rgb0, rmod._DEFORMABLE_RGB, atol=1e-6)
    tri_v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    tri_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    cn = rmod._compute_crease_normals(tri_v, tri_f)
    assert cn.shape == (2, 3, 3) and np.allclose(np.linalg.norm(cn, axis=-1), 1.0, atol=1e-6)
    # Orthogonal faces (90 deg > 30 deg crease) keep distinct crisp normals at shared edge vertices.
    assert abs(float(np.dot(cn[0, 0], cn[1, 0]))) < 1e-6
    assert np.allclose(rmod._zup_to_yup(np.array([[1.0, 2.0, 3.0]])), [[1.0, 3.0, -2.0]])


def test_render_rollout_box_sizes_up_axis_and_single_watermark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")
    import matplotlib.pyplot as plt

    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from tools.render_nedo_rollout import _box_quads, _quat_to_z_up, _to_z_up, render_rollout_webp

    # 1. Exact box extents check on _box_quads.
    pose = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    half = np.array([0.05, 0.04, 0.03], dtype=np.float32)
    quads = _box_quads(pose, half)
    assert quads.shape == (6, 4, 3)
    box_pts = quads.reshape(-1, 3)
    assert np.allclose(box_pts.min(axis=0), pose[:3] - half, atol=1e-6)
    assert np.allclose(box_pts.max(axis=0), pose[:3] + half, atol=1e-6)

    # 2. Y-up -> Z-up transform maps +Y to +Z with det=+1 for both points and body_q orientations.
    y_up_pt = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    z_up_pt = _to_z_up(y_up_pt, "y")
    assert np.allclose(z_up_pt, [[1.0, -3.0, 2.0]])
    assert np.allclose(_to_z_up(y_up_pt, "z"), y_up_pt)
    # A box tall along +Y in Y-up must stand tall along +Z after quaternion rotation.
    y_pose = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    y_pose[:3] = _to_z_up(y_pose[:3], "y")
    y_pose[3:7] = _quat_to_z_up(y_pose[3:7], "y")
    z_box = _box_quads(y_pose, np.array([0.1, 0.5, 0.1], dtype=np.float32)).reshape(-1, 3)
    assert np.allclose(z_box.max(axis=0) - z_box.min(axis=0), [0.2, 0.2, 1.0], atol=1e-5)

    # 3. Missing up_axis must fail loudly unless explicitly supplied.
    npz_missing = tmp_path / "missing_up.npz"
    pts = np.zeros((4, 4, 3), dtype=np.float32)
    pts[:, 1, 0] = 0.1
    pts[:, 2, 1] = 0.2
    pts[:, 3, 2] = 0.1
    np.savez_compressed(
        npz_missing,
        particle_q=pts,
        surface_faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="up_axis"):
        render_rollout_webp(npz_missing, tmp_path / "should_not_exist.webp")

    # 4. Single watermark and Y-up standalone rendering without clipping.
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
        up_axis=np.array("z"),
    )
    npz_y = tmp_path / "roll_yup.npz"
    np.savez_compressed(
        npz_y,
        particle_q=pts,
        surface_faces=np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64),
        body_verts=pts + 0.05,
        body_faces=np.array([[0, 1, 2]], dtype=np.int64),
        up_axis=np.array("y"),
    )

    seen_texts: list[int] = []
    orig_close = plt.close

    def _capture_close(fig=None):
        if fig is not None and hasattr(fig, "texts"):
            seen_texts.append(len(fig.texts))
        return orig_close(fig)

    monkeypatch.setattr(plt, "close", _capture_close)
    out = render_rollout_webp(npz, tmp_path / "out.webp", title="Generic Title", stride=1, fps=10)
    out_y = render_rollout_webp(npz_y, tmp_path / "out_y.webp", title="Standalone Y-up", stride=1, fps=10)
    assert out.is_file() and out.stat().st_size > 0
    assert out_y.is_file() and out_y.stat().st_size > 0
    assert seen_texts == [0, 0]
    # Pure white background in default clean style; house PIL NDM Gym mark at bottom right.
    from PIL import Image

    arr = np.asarray(Image.open(out).convert("RGB"))
    assert np.all(arr[2, 2] == 255)
    assert (arr[-45:, -150:] < 245).any()
    # CLI --up-axis accepts uppercase Z/Y as well as lowercase.
    from tools.render_nedo_rollout import main as render_main

    out_cli = tmp_path / "out_cli.webp"
    assert render_main(["--npz", str(npz_missing), "--out", str(out_cli), "--up-axis", "Z", "--stride", "2"]) == 0
    assert out_cli.is_file() and out_cli.stat().st_size > 0


def test_render_standalone_webp_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure-CPU standalone NeDO renderer handles multi-component cloth, rigid body, plan.yaml, and error cases."""
    pytest.importorskip("PIL")
    pytest.importorskip("yaml")
    from PIL import Image

    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    from tools.render_nedo_rollout import main as render_main
    from tools.render_nedo_rollout import render_standalone_webp

    # Two-component cloth (gold on left, blue on right) + grey rigid triangle behind, 2 frames.
    cloth_0 = np.array(
        [
            [-0.4, -0.3, 0.1],
            [-0.05, -0.3, 0.1],
            [-0.22, 0.3, 0.1],
            [0.05, -0.3, 0.1],
            [0.4, -0.3, 0.1],
            [0.22, 0.3, 0.1],
        ],
        dtype=np.float32,
    )
    cloth = np.stack([cloth_0, cloth_0 + np.array([0.0, 0.05, 0.0], dtype=np.float32)], axis=0)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    face_comp = np.array([0, 1], dtype=np.int32)
    body_0 = np.array([[-0.3, -0.2, -0.2], [0.3, -0.2, -0.2], [0.0, 0.35, -0.2]], dtype=np.float32)
    body = np.stack([body_0, body_0], axis=0)
    body_faces = np.array([[0, 1, 2]], dtype=np.int64)

    npz = tmp_path / "rollout.npz"
    np.savez_compressed(
        npz,
        positions=cloth,
        faces=faces,
        face_component_id=face_comp,
        body_positions=body,
        body_faces=body_faces,
    )
    plan = tmp_path / "plan.yaml"
    plan.write_text("render:\n  center: [0.0, 0.0, 0.0]\n  direction: [0.0, 0.0, 3.0]\n  parallel_scale: 0.6\n", encoding="utf-8")

    # Missing explicit plan_yaml must fail loudly (no silent fallback).
    with pytest.raises(FileNotFoundError, match="plan_yaml not found"):
        render_standalone_webp(npz, tmp_path / "bad.webp", plan_yaml=tmp_path / "missing.yaml")

    out = render_standalone_webp(npz, tmp_path / "standalone.webp", plan_yaml=plan, stride=1, fps=10, width=96, height=72, ssaa=1)
    assert out.is_file() and out.stat().st_size > 0
    with Image.open(out) as im:
        assert im.size == (96, 72) and getattr(im, "n_frames", 1) == 2
        arr = np.asarray(im.convert("RGB"))
    # White corner background, non-white subject in center, and gold (R > B) vs blue (B > R) component colors.
    assert np.all(arr[1, 1] == 255)
    left_half = arr[:, :48]
    right_half = arr[:, 48:]
    assert ((left_half[:, :, 0].astype(int) - left_half[:, :, 2].astype(int)) > 40).any()
    assert ((right_half[:, :, 2].astype(int) - right_half[:, :, 0].astype(int)) > 40).any()

    # CLI --standalone entrypoint smoke check.
    out_cli = tmp_path / "standalone_cli.webp"
    assert render_main(["--standalone", "--npz", str(npz), "--out", str(out_cli), "--stride", "2", "--parallel-scale", "0.6"]) == 0
    assert out_cli.is_file() and out_cli.stat().st_size > 0


def test_newton_env_reset_offset_rebuild_bvh_and_record_episode_action_convention() -> None:
    """CPU stand-in test: reset preserves soft_offset_xy + calls rebuild_bvh; record_episode pins action[t+1] convention."""

    class _FakeArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr.copy()

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def numpy(self) -> np.ndarray:
            return self._arr

        def assign(self, val: np.ndarray) -> None:
            self._arr = np.asarray(val, dtype=np.float32).copy()

    class _FakeState:
        def __init__(self) -> None:
            self.particle_q = _FakeArr(np.zeros((2, 3), dtype=np.float32))
            self.particle_qd = _FakeArr(np.zeros((2, 3), dtype=np.float32))
            self.body_q = _FakeArr(np.zeros((1, 7), dtype=np.float32))
            self.body_qd = _FakeArr(np.zeros((1, 6), dtype=np.float32))

        def clear_forces(self) -> None:
            pass

        def assign(self, other: _FakeState) -> None:
            self.particle_q.assign(other.particle_q.numpy())
            self.particle_qd.assign(other.particle_qd.numpy())
            self.body_q.assign(other.body_q.numpy())
            self.body_qd.assign(other.body_qd.numpy())

    class _FakeControl:
        def __init__(self) -> None:
            self.joint_target_q = _FakeArr(np.zeros(3, dtype=np.float32))

    class _FakeDevice:
        is_cuda = False

    class _FakeModel:
        particle_count = 2
        body_count = 1
        device = _FakeDevice()
        particle_q = _FakeArr(np.zeros((2, 3), dtype=np.float32))
        tri_indices = _FakeArr(np.array([[0, 1, 0]], dtype=np.int64))

        def state(self) -> _FakeState:
            return _FakeState()

        def control(self) -> _FakeControl:
            return _FakeControl()

    class _FakeSolver:
        rigid_compliant_alm = False
        rigid_contact_history = False
        use_particle_tile_solve = False
        initialization = "inertia-adaptive"
        contact_penalty = "cubic"
        precision = "tf32"
        compiled = True

        def __init__(self) -> None:
            self.bvh_rebuilt_with: list[np.ndarray] = []

        def reset(self, state: _FakeState) -> None:
            state.particle_q.assign(np.zeros((2, 3), dtype=np.float32))

        def rebuild_bvh(self, state: _FakeState) -> None:
            self.bvh_rebuilt_with.append(state.particle_q.numpy().copy())

        def step(self, s0: _FakeState, s1: _FakeState, ctrl: _FakeControl, _contacts, _dt: float) -> None:
            # Toy accumulator: particle_q advances by joint_target_q on every step so action alignment is unambiguous.
            s1.assign(s0)
            s1.particle_q.assign(s0.particle_q.numpy() + ctrl.joint_target_q.numpy()[None, :])

    env = object.__new__(NedoNewtonEnv)
    env.cfg = NedoNewtonConfig(scene="grasp_soft", solver="nedo", device="cpu", use_cuda_graph=False, frame_dt=1.0 / 60.0, sim_dt=1.0 / 60.0)
    env.model = _FakeModel()
    env.solver = _FakeSolver()
    env.action_dim = 3
    env.default_frames = 4
    env.body_box_extents = None
    env.substeps = 1
    env.sim_dt = 1.0 / 60.0
    env._rest_particle_mean_z = 0.0
    env.cuda_graph_captured = False

    # 1. solver_info reads real Newton attributes without defaulting to None, and reset preserves soft_offset_xy + rebuilds BVH.
    sinfo = env.solver_info()
    assert sinfo["rigid_compliant_alm"] is False
    assert sinfo["rigid_contact_history"] is False
    assert sinfo["use_particle_tile_solve"] is False
    assert sinfo["initialization"] == "inertia-adaptive"
    assert sinfo["contact_penalty"] == "cubic"
    assert sinfo["precision"] == "tf32" and sinfo["compiled"] is True

    # Fake VBD solver has no NeDO-only attributes (precision/compiled/initialization/contact_penalty) and must succeed.
    class _FakeVbdSolver:
        rigid_compliant_alm = True
        rigid_contact_history = False
        use_particle_tile_solve = False

    vbd_env = object.__new__(NedoNewtonEnv)
    vbd_env.cfg = NedoNewtonConfig(scene="grasp_soft", solver="vbd", device="cpu", use_cuda_graph=False)
    vbd_env.solver = _FakeVbdSolver()
    vbd_env.cuda_graph_captured = False
    vinfo = vbd_env.solver_info()
    assert vinfo["rigid_compliant_alm"] is True and vinfo["use_particle_tile_solve"] is False
    assert vinfo["precision"] == "fp32" and vinfo["compiled"] is False
    assert vinfo["initialization"] is None and vinfo["contact_penalty"] is None

    snap = env.reset(soft_offset_xy=(0.05, -0.03))
    assert np.allclose(snap["particle_q"][:, 0], 0.05, atol=1e-6)
    assert np.allclose(snap["particle_q"][:, 1], -0.03, atol=1e-6)
    assert len(env.solver.bvh_rebuilt_with) == 1
    assert np.allclose(env.solver.bvh_rebuilt_with[0][:, 0], 0.05, atol=1e-6)
    env.reset()
    assert len(env.solver.bvh_rebuilt_with) == 2

    # 2. record_episode action-state convention with distinct non-zero actions:
    #    action[0] == 0, and action[t + 1] transitions state[t] -> state[t + 1].
    distinct_actions = [
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        np.array([4.0, 5.0, 6.0], dtype=np.float32),
        np.array([7.0, 8.0, 9.0], dtype=np.float32),
    ]
    step_i = {"k": 0}

    def _pol(_obs, _t):
        a = distinct_actions[step_i["k"]]
        step_i["k"] += 1
        return a

    traj, metrics = env.record_episode(num_frames=3, policy=_pol)
    assert len(metrics) == 3
    assert str(traj["up_axis"].item()) == "z"
    assert np.allclose(traj["action"][0], [0.0, 0.0, 0.0])
    for t in range(3):
        assert np.allclose(traj["action"][t + 1], distinct_actions[t])
        delta = traj["particle_q"][t + 1] - traj["particle_q"][t]
        assert np.allclose(delta[0], traj["action"][t + 1], atol=1e-6)

    with pytest.raises(ValueError, match="num_frames must be >= 1"):
        env.record_episode(num_frames=0)


def test_bench_abba_order_summarize_incremental_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    import benchmarks.nedo_interaction.bench_nedo_vbd as bench

    for cell_idx in (0, 1, 2, 3):
        seq = [bench.solver_order_for_repeat(["nedo", "vbd"], rep, "abba", cell_idx=cell_idx) for rep in range(4)]
        assert seq == [(["nedo", "vbd"], "AB"), (["vbd", "nedo"], "BA"), (["vbd", "nedo"], "BA"), (["nedo", "vbd"], "AB")]

    rows = [
        {
            "scene": "grasp_soft",
            "solver": "nedo",
            "substeps": 5,
            "iterations": 10,
            "order_tag": tag,
            "steady_median_ms": med,
            "steady_mean_ms": med + 0.5,
            "passed": (i != 2),
            "precision": "tf32",
            "compiled": True,
            "rigid_compliant_alm": False,
            "cuda_graph_used": True,
        }
        for i, (tag, med) in enumerate([("AB", 10.0), ("BA", 12.0), ("BA", 14.0), ("AB", 16.0)])
    ]
    summary = bench.summarize_rows(rows)
    assert len(summary) == 1
    s0 = summary[0]
    assert np.isclose(s0["steady_median_ms_median"], 13.0)
    assert np.isclose(s0["steady_median_ms_iqr"], 3.0)
    assert s0["pass_count"] == 3 and s0["all_passed"] is False

    out_json = tmp_path / "bench.json"
    for i in range(2):
        bench._write_incremental(out_json, rows[i], rows[: i + 1], {"test": True})
    assert len(out_json.with_suffix(".json.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2
    assert json.loads(out_json.read_text(encoding="utf-8"))["meta"]["completed_rows"] == 2

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        if "--query-gpu=name,uuid" in " ".join(cmd):
            return types.SimpleNamespace(returncode=0, stdout="NVIDIA A100-SXM4-40GB, GPU-0, 580.196, 1410, 35, 1024\n")
        return types.SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)
    orig_is_file = Path.is_file
    monkeypatch.setattr(bench.Path, "is_file", lambda self: True if str(self) == bench.SMI_BIN else orig_is_file(self))
    tel = bench.query_gpu_telemetry(0)
    assert tel is not None and all(["-i", "0"] == c[1:3] for c in seen_cmds)
    assert tel["exclusive_to_self"] is None and tel["compute_apps"] is None

    with pytest.raises(ValueError, match="--frames"):
        bench.main(["--scenes", "grasp_soft", "--solvers", "vbd", "--frames", "0"])
    with pytest.raises(ValueError, match="--cuda-graph"):
        bench.main(["--scenes", "grasp_soft", "--solvers", "vbd", "--device", "cpu", "--cuda-graph"])

    fake_fail = dict(rows[2])
    fake_fail.update(utc_end="2026-12-12T00:00:00Z", device="cpu", detail="lift=0.01 m", passed=False)
    monkeypatch.setattr(bench, "collect_auto_provenance", lambda **_k: {})
    monkeypatch.setattr(bench, "run_one", lambda *a, **k: dict(fake_fail))
    assert bench.main(["--scenes", "grasp_soft", "--solvers", "vbd", "--repeats", "1"]) == 1
    assert bench.main(["--scenes", "grasp_soft", "--solvers", "vbd", "--repeats", "1", "--allow-criteria-fail"]) == 0


def test_bench_provenance_no_silent_errors_no_key_collision_and_conflict_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance errors raise, SolverNeDO weight hashes never collide, named-path git diff avoids status walks."""
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    import benchmarks.nedo_interaction.bench_nedo_vbd as bench

    # 1. ImportError is tolerated only when require_newton_neural=False, and raised when True.
    monkeypatch.setitem(sys.modules, "newton_neural", None)  # type: ignore[arg-type]
    prov_vbd = bench.collect_auto_provenance(require_newton_neural=False)
    assert "solver_nedo_weights_sha256" not in prov_vbd
    with pytest.raises(ImportError):
        bench.collect_auto_provenance(require_newton_neural=True)

    # 1b. Missing __file__ or missing weights dir raises loudly when require_newton_neural=True.
    ns_nn = types.ModuleType("newton_neural")
    ns_nn.__file__ = None
    monkeypatch.setitem(sys.modules, "newton_neural", ns_nn)
    with pytest.raises(RuntimeError, match="no __file__"):
        bench.collect_auto_provenance(require_newton_neural=True)

    empty_nn_root = tmp_path / "empty_nn"
    (empty_nn_root / "newton_neural").mkdir(parents=True)
    empty_nn = types.ModuleType("newton_neural")
    empty_nn.__file__ = str(empty_nn_root / "newton_neural" / "__init__.py")
    monkeypatch.setitem(sys.modules, "newton_neural", empty_nn)
    with pytest.raises(FileNotFoundError, match="weights directory missing or empty"):
        bench.collect_auto_provenance(require_newton_neural=True)

    # 1c. Walk-free named-path git diff-index (no bare `git status` or auto-refresh `git diff`), GIT_OPTIONAL_LOCKS=0, rc=128 raises.
    fake_repo = tmp_path / "git_repo"
    (fake_repo / ".git").mkdir(parents=True)
    tracked_rel = bench._NDM_GYM_PROVENANCE_PATHS[0]
    (fake_repo / tracked_rel).parent.mkdir(parents=True, exist_ok=True)
    (fake_repo / tracked_rel).write_text("edited\n", encoding="utf-8")
    seen_git: list[tuple[list[str], dict[str, str]]] = []
    real_run = bench.subprocess.run

    def _spy_git(cmd, **kw):
        seen_git.append((list(cmd), dict(kw.get("env") or {})))
        if cmd[3] == "rev-parse" and cmd[4] == "HEAD":
            return types.SimpleNamespace(returncode=0, stdout="a" * 40 + "\n", stderr="")
        if cmd[3:6] == ["diff-index", "--quiet", "HEAD"]:
            return types.SimpleNamespace(returncode=1, stdout="", stderr="")
        if cmd[3:7] == ["diff-index", "--name-only", "-z", "HEAD"]:
            return types.SimpleNamespace(returncode=0, stdout=f"{tracked_rel}\0", stderr="")
        if cmd[3:6] == ["rev-parse", "--verify", "--quiet"]:
            return types.SimpleNamespace(returncode=0, stdout="1" * 40 + "\n", stderr="")
        if cmd[3] == "hash-object":
            return types.SimpleNamespace(returncode=0, stdout="2" * 40 + "\n", stderr="")
        raise AssertionError(f"Unexpected git subcommand: {cmd}")

    monkeypatch.setattr(bench.subprocess, "run", _spy_git)
    info = bench._git_info(fake_repo, bench._NDM_GYM_PROVENANCE_PATHS)
    assert info is not None and info[0] == "a" * 40 and info[1] is True
    assert info[2] == list(bench._NDM_GYM_PROVENANCE_PATHS)
    assert all("status" not in cmd and "diff" not in cmd for cmd, _ in seen_git)
    assert any(cmd[3:7] == ["diff-index", "--quiet", "HEAD", "--"] for cmd, _ in seen_git)
    assert any(cmd[3:8] == ["diff-index", "--name-only", "-z", "HEAD", "--"] for cmd, _ in seen_git)
    assert all(env.get("GIT_OPTIONAL_LOCKS") == "0" for _, env in seen_git)

    def _fail_git(cmd, **kw):
        if kw.get("check"):
            raise subprocess.CalledProcessError(128, cmd, stderr="fatal: bad git")
        return types.SimpleNamespace(returncode=128, stdout="", stderr="fatal: bad git")

    monkeypatch.setattr(bench.subprocess, "run", _fail_git)
    with pytest.raises(subprocess.CalledProcessError):
        bench._git_info(fake_repo, bench._NDM_GYM_PROVENANCE_PATHS)

    def _fail_diff_git(cmd, **kw):
        if cmd[3] == "rev-parse":
            return types.SimpleNamespace(returncode=0, stdout="a" * 40 + "\n", stderr="")
        return types.SimpleNamespace(returncode=128, stdout="", stderr="fatal: bad diff-index")

    monkeypatch.setattr(bench.subprocess, "run", _fail_diff_git)
    with pytest.raises(RuntimeError, match="git diff-index failed"):
        bench._git_info(fake_repo, bench._NDM_GYM_PROVENANCE_PATHS)
    monkeypatch.setattr(bench.subprocess, "run", real_run)

    # 1d. Real tiny git repo in tmp_path: stat-dirty (touched) file stays clean without rewriting .git/index; byte edit turns dirty.
    real_repo = tmp_path / "real_git_repo"
    real_repo.mkdir()
    git_cfg = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    assert real_run(["git", "-C", str(real_repo), "init", "-q"], check=False).returncode == 0
    (real_repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    (real_repo / "other.py").write_text("y = 1\n", encoding="utf-8")
    assert real_run(["git", "-C", str(real_repo), "add", "tracked.py", "other.py"], check=False).returncode == 0
    assert real_run(["git", "-C", str(real_repo), *git_cfg, "commit", "-q", "-m", "init"], check=False).returncode == 0
    idx_path = real_repo / ".git" / "index"
    idx_mtime_before = idx_path.stat().st_mtime_ns
    info_clean = bench._git_info(real_repo, ("tracked.py",))
    assert info_clean is not None and info_clean[1] is False
    # Shift mtime on tracked.py (stat-dirty, identical bytes): must stay clean AND must not rewrite .git/index.
    st_t = (real_repo / "tracked.py").stat()
    os.utime(real_repo / "tracked.py", ns=(st_t.st_atime_ns, st_t.st_mtime_ns + 5_000_000_000))
    info_touched = bench._git_info(real_repo, ("tracked.py",))
    assert info_touched is not None and info_touched[1] is False
    assert idx_path.stat().st_mtime_ns == idx_mtime_before
    # Editing an unrelated file keeps named path clean; editing tracked.py turns it dirty.
    (real_repo / "other.py").write_text("y = 2\n", encoding="utf-8")
    info_other = bench._git_info(real_repo, ("tracked.py",))
    assert info_other is not None and info_other[1] is False
    (real_repo / "tracked.py").write_text("x = 2\n", encoding="utf-8")
    info_dirty = bench._git_info(real_repo, ("tracked.py",))
    assert info_dirty is not None and info_dirty[1] is True

    # 2. A hashing PermissionError inside newton_neural/_src/nedo/weights must raise (never silently dropped).
    nn_root = tmp_path / "fake_nn"
    w_dir = nn_root / "newton_neural" / "_src" / "nedo" / "weights"
    w_dir.mkdir(parents=True)
    (w_dir / "nedo_deformable.pt").write_bytes(b"def-bytes")
    (w_dir / "nedo_rigid.pt").write_bytes(b"rig-bytes")
    fake_nn = types.ModuleType("newton_neural")
    fake_nn.__file__ = str(nn_root / "newton_neural" / "__init__.py")
    monkeypatch.setitem(sys.modules, "newton_neural", fake_nn)

    def _boom(_p: Path) -> str:
        raise PermissionError("unreadable weight file")

    monkeypatch.setattr(bench, "_sha256_file", _boom)
    with pytest.raises(PermissionError, match="unreadable weight file"):
        bench.collect_auto_provenance(require_newton_neural=True)
    monkeypatch.undo()

    # Re-apply sys.path + fake newton_neural with working sha256 for end-to-end bench.main checks.
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    monkeypatch.setitem(sys.modules, "newton_neural", fake_nn)
    detected = bench.collect_auto_provenance(require_newton_neural=True)
    assert set(detected["solver_nedo_weights_sha256"]) == {"nedo_deformable.pt", "nedo_rigid.pt"}
    assert "nedo_ckpt_sha256" not in detected

    # 3. Suite-style --provenance-json with standalone string nedo_ckpt_sha256 must NOT overwrite solver weights.
    meta_ok = tmp_path / "suite_meta.json"
    meta_ok.write_text(json.dumps({"nedo_ckpt_sha256": "2be06733" * 8}), encoding="utf-8")
    captured_provs: list[dict] = []

    def _fake_run_one(scene, solver, **kw):
        captured_provs.append(dict(kw["provenance"]))
        return {
            "utc_end": "2026-12-13T00:00:00Z",
            "scene": scene,
            "solver": solver,
            "substeps": kw["substeps"],
            "iterations": kw["iterations"],
            "order_tag": kw["order_tag"],
            "steady_median_ms": 5.0,
            "steady_mean_ms": 5.1,
            "passed": True,
            "precision": "fp32",
            "compiled": False,
            "rigid_compliant_alm": solver == "vbd",
            "cuda_graph_used": False,
            "device": "cpu",
            "detail": "ok",
            "solver_nedo_weights_sha256": kw["provenance"].get("solver_nedo_weights_sha256"),
            "nedo_ckpt_sha256": kw["provenance"].get("nedo_ckpt_sha256"),
        }

    monkeypatch.setattr(bench, "run_one", _fake_run_one)
    out_json = tmp_path / "out.json"
    rc = bench.main(
        ["--scenes", "grasp_soft", "--solvers", "nedo", "--repeats", "1", "--provenance-json", str(meta_ok), "--out", str(out_json)]
    )
    assert rc == 0 and len(captured_provs) == 1
    assert captured_provs[0]["nedo_ckpt_sha256"] == "2be06733" * 8
    assert set(captured_provs[0]["solver_nedo_weights_sha256"]) == {"nedo_deformable.pt", "nedo_rigid.pt"}

    # 4. Conflicting --provenance-json commit or weight hash must raise ValueError.
    meta_bad_weight = tmp_path / "bad_weight_meta.json"
    meta_bad_weight.write_text(
        json.dumps({"solver_nedo_weights_sha256": {"nedo_deformable.pt": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="conflicts with detected solver_nedo_weights_sha256"):
        bench.main(["--scenes", "grasp_soft", "--solvers", "nedo", "--repeats", "1", "--provenance-json", str(meta_bad_weight)])

    # Direct merge_provenance conflict checks (always execute even in git-less unpacked source archives).
    with pytest.raises(ValueError, match="conflicts with detected commits.ndm_gym"):
        bench.merge_provenance({"commits": {"ndm_gym": "a" * 40}}, {"commits": {"ndm_gym": "b" * 40}})
    merged_ok = bench.merge_provenance(
        {"commits": {"ndm_gym": "a" * 40}, "solver_nedo_weights_sha256": {"nedo_deformable.pt": "1" * 64}},
        {"commits": {"ndm_gym": "a" * 40, "nedo": "c" * 40}, "nedo_ckpt_sha256": "2be06733" * 8},
    )
    assert merged_ok["commits"] == {"ndm_gym": "a" * 40, "nedo": "c" * 40}
    assert merged_ok["nedo_ckpt_sha256"] == "2be06733" * 8
    assert merged_ok["solver_nedo_weights_sha256"] == {"nedo_deformable.pt": "1" * 64}

    if "commits" in detected and "ndm_gym" in detected["commits"]:
        meta_bad_commit = tmp_path / "bad_commit_meta.json"
        meta_bad_commit.write_text(json.dumps({"commits": {"ndm_gym": "deadbeef" * 5}}), encoding="utf-8")
        with pytest.raises(ValueError, match="conflicts with detected commits.ndm_gym"):
            bench.main(["--scenes", "grasp_soft", "--solvers", "nedo", "--repeats", "1", "--provenance-json", str(meta_bad_commit)])


def test_bench_non_git_provenance_notes_direct_url_ownership_and_row_jsonl_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-git installs record explicit notes, refuse unowned direct_url.json, and carry notes + ckpt hash into rows/JSONL."""
    monkeypatch.syspath_prepend(str(_REPO_ROOT))
    import benchmarks.nedo_interaction.bench_nedo_vbd as bench

    # 1. Non-git ndm_gym tree records ndm_gym_commit unavailable note; supplied commit marks it unverified.
    no_git_root = tmp_path / "archive_ndm"
    no_git_root.mkdir()
    monkeypatch.setattr(bench, "_REPO_ROOT", no_git_root)
    monkeypatch.setitem(sys.modules, "newton_neural", None)  # type: ignore[arg-type]
    det_arch = bench.collect_auto_provenance(require_newton_neural=False)
    assert "commits" not in det_arch
    assert det_arch["provenance_notes"]["ndm_gym_commit"] == "unavailable (not a .git checkout)"

    merged_arch = bench.merge_provenance(det_arch, {"commits": {"ndm_gym": "4" * 40, "nedo": "5" * 40}})
    assert merged_arch["commits"] == {"ndm_gym": "4" * 40, "nedo": "5" * 40}
    assert "could not be verified" in merged_arch["provenance_notes"]["ndm_gym_commit"]
    assert "not a .git checkout" in merged_arch["provenance_notes"]["ndm_gym_commit"]
    assert "could not be verified" in merged_arch["provenance_notes"]["nedo_commit"]

    # 2. Unrelated newton-neural dist-info with direct_url.json must be REFUSED when it does not own imported __file__.
    plain_dir = tmp_path / "plain_nn"
    w_plain = plain_dir / "newton_neural" / "_src" / "nedo" / "weights"
    w_plain.mkdir(parents=True)
    (plain_dir / "newton_neural" / "__init__.py").write_text("", encoding="utf-8")
    (w_plain / "nedo_deformable.pt").write_bytes(b"def")

    unrelated_site = tmp_path / "unrelated_site"
    unrel_dist = unrelated_site / "newton_neural-0.1.0.dist-info"
    unrel_dist.mkdir(parents=True)
    (unrel_dist / "METADATA").write_text("Metadata-Version: 2.1\nName: newton-neural\nVersion: 0.1.0\n", encoding="utf-8")
    (unrel_dist / "direct_url.json").write_text(
        json.dumps({"url": "https://example.invalid/nn.git", "vcs_info": {"vcs": "git", "commit_id": "f" * 40}}),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(unrelated_site))

    mod_plain = types.ModuleType("newton_neural")
    mod_plain.__file__ = str(plain_dir / "newton_neural" / "__init__.py")
    monkeypatch.setitem(sys.modules, "newton_neural", mod_plain)
    det_unowned = bench.collect_auto_provenance(require_newton_neural=True)
    assert "newton_neural" not in (det_unowned.get("commits") or {})
    assert "unavailable" in det_unowned["provenance_notes"]["newton_neural_commit"]

    # 3. Owning newton-neural dist-info (locate_file resolves to imported __file__) is ACCEPTED with source note.
    owned_site = tmp_path / "owned_site"
    w_owned = owned_site / "newton_neural" / "_src" / "nedo" / "weights"
    w_owned.mkdir(parents=True)
    owned_init = owned_site / "newton_neural" / "__init__.py"
    owned_init.write_text("", encoding="utf-8")
    (w_owned / "nedo_deformable.pt").write_bytes(b"def2")
    owned_dist = owned_site / "newton_neural-0.2.0.dist-info"
    owned_dist.mkdir(parents=True)
    (owned_dist / "METADATA").write_text("Metadata-Version: 2.1\nName: newton-neural\nVersion: 0.2.0\n", encoding="utf-8")
    (owned_dist / "direct_url.json").write_text(
        json.dumps({"url": "https://example.invalid/nn.git", "vcs_info": {"vcs": "git", "commit_id": "e" * 40}}),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(owned_site))

    mod_owned = types.ModuleType("newton_neural")
    mod_owned.__file__ = str(owned_init)
    monkeypatch.setitem(sys.modules, "newton_neural", mod_owned)
    det_owned = bench.collect_auto_provenance(require_newton_neural=True)
    assert det_owned["commits"]["newton_neural"] == "e" * 40
    nn_note = det_owned["provenance_notes"]["newton_neural_commit"]
    assert "direct_url.json of newton-neural at " in nn_note and str(owned_dist) in nn_note and "dirty state unknown" in nn_note

    # 4. Conflicting standalone checkpoint hash aliases must raise ValueError; matching alias maps to standalone_nedo_ckpt_sha256.
    with pytest.raises(ValueError, match="Conflicting standalone checkpoint hashes"):
        bench.merge_provenance({}, {"standalone_nedo_ckpt_sha256": "1" * 64, "nedo_ckpt_sha256": "2" * 64})

    # 5. Real run_one + _write_incremental carry provenance_notes and standalone_nedo_ckpt_sha256 into both rows and JSONL.
    class _FakeEnv:
        default_frames = 3

        def __init__(self, cfg):
            self.model = types.SimpleNamespace(device="cpu", particle_count=12, body_count=2)

        def record_episode(self, num_frames, save_path=None):
            ms = [
                bench.NedoStepMetrics(
                    frame=i,
                    sim_time=i / 60.0,
                    step_ms=2.0 + 0.1 * i,
                    finite=True,
                    soft_lift_m=0.18,
                    soft_min_z=0.14,
                    soft_max_z=0.22,
                    body_heights_m=(0.18,),
                )
                for i in range(num_frames)
            ]
            return {}, ms

        def solver_info(self):
            return {
                "solver_class": "SolverNeDO",
                "rigid_compliant_alm": False,
                "rigid_contact_history": False,
                "use_particle_tile_solve": False,
                "initialization": "inertia",
                "contact_penalty": "cubic",
                "precision": "fp32",
                "compiled": False,
                "cuda_graph_requested": False,
                "cuda_graph_used": False,
                "upstream_defaults_note": "note",
            }

    monkeypatch.setattr(bench, "NedoNewtonEnv", _FakeEnv)
    monkeypatch.setattr(bench, "query_gpu_telemetry", lambda _idx: None)
    suite_meta = tmp_path / "suite_meta.json"
    suite_meta.write_text(
        json.dumps({"commits": {"ndm_gym": "4" * 40, "nedo": "5" * 40}, "nedo_ckpt_sha256": "2be06733" * 8}),
        encoding="utf-8",
    )
    out_file = tmp_path / "bench_out.json"
    rc = bench.main(
        [
            "--scenes",
            "grasp_soft",
            "--solvers",
            "nedo",
            "--repeats",
            "1",
            "--frames",
            "3",
            "--provenance-json",
            str(suite_meta),
            "--out",
            str(out_file),
        ]
    )
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    jsonl_row = json.loads(out_file.with_suffix(".json.jsonl").read_text(encoding="utf-8").strip())
    for row in (payload["rows"][0], jsonl_row):
        assert row["standalone_nedo_ckpt_sha256"] == "2be06733" * 8
        assert "could not be verified" in row["provenance_notes"]["ndm_gym_commit"]
        assert "could not be verified" in row["provenance_notes"]["nedo_commit"]
        assert "direct_url.json of newton-neural at " in row["provenance_notes"]["newton_neural_commit"]


@pytest.mark.skipif(not HAS_NEWTON_NEURAL_NEDO, reason="Requires isolated SolverNeDO environment (scripts/install_nedo.sh)")
def test_live_newton_nedo_and_vbd_cpu_smoke() -> None:
    for solver in ("vbd", "nedo"):
        env = NedoNewtonEnv(NedoNewtonConfig(scene="grasp_soft", solver=solver, iterations=2, device="cpu"))  # type: ignore[arg-type]
        sinfo = env.solver_info()
        assert sinfo["use_particle_tile_solve"] is False
        assert sinfo["precision"] == "fp32" and sinfo["compiled"] is False
        assert sinfo["cuda_graph_requested"] is False and sinfo["cuda_graph_used"] is False
        if solver == "vbd":
            assert sinfo["rigid_compliant_alm"] is True
            assert sinfo["initialization"] is None and sinfo["contact_penalty"] is None
        else:
            assert sinfo["rigid_compliant_alm"] is False and sinfo["rigid_contact_history"] is False
            assert sinfo["initialization"] is not None and sinfo["contact_penalty"] is not None
        traj0, metrics = env.record_episode(num_frames=3)
        assert len(metrics) == 3
        assert all(m.finite for m in metrics)
        assert traj0["particle_q"].shape[0] == 4
        assert traj0["surface_faces"].shape[1] == 3
        assert "joint_q" not in traj0 and "joint_qd" not in traj0
        assert "body_box_extents" in traj0
        assert str(traj0["up_axis"].item()) == "z"
        traj_off, _ = env.record_episode(num_frames=1, soft_offset_xy=(0.03, -0.02))
        delta = traj_off["particle_q"][0] - traj0["particle_q"][0]
        assert np.allclose(delta[:, 0], 0.03, atol=1e-5)
        assert np.allclose(delta[:, 1], -0.02, atol=1e-5)
