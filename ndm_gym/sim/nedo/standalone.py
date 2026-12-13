"""Thin wrapper around unmodified standalone ``zhojyu/nedo`` for human-garment and Franka cloth interaction.

Requires CUDA for standalone inference (upstream ``zhojyu/nedo`` Warp kernels and ``resolve_device`` target CUDA)
and the optional ``ndm_gym[nedo-standalone]`` dependencies (``trimesh``, ``scipy``, ``PyYAML``, ``warp-lang``).

Supports two workflows without modifying upstream ``nedo`` code:
1. Running any official ``zhojyu/nedo`` example YAML (e.g. ``two-layers``, ``franka``, ``basketball``, ``squishy-ball``)
   via ``run_example_yaml`` (uses the authors' ``infer.py`` and YAML settings unmodified).
2. Driving arbitrary cloth/garment meshes with custom human or robot collider mesh trajectories through unmodified
   ``nedo.solver.Solver`` (default, ``use_joint_body=False``) or ``nedo.solver.JointBody`` (``use_joint_body=True``).
   Note that ``run_human_garment`` constructs ``SolverConfig`` from ``NedoStandaloneConfig`` rather than upstream
   per-scene ``config.yaml`` files, so timings from that path are not directly comparable to upstream ``infer.py``
   timings.
"""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CHECKPOINT = "checkpoints/2026-12-05.pt"  # documented checkpoint in zhojyu/nedo @ 50b39c71
STANDALONE_UP_AXIS = "y"  # upstream zhojyu/nedo gravity is along -Y (nedo/solver/solver.py)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class NedoStandaloneConfig:
    """Paths and solver settings for unmodified standalone ``zhojyu/nedo``.

    Each input trajectory frame spans ``frame_dt = dt * substeps_per_frame`` (default ``10 / 300 = 1/30 s``).
    When ``use_joint_body=True``, ``reuse_contacts=None`` defaults to ``False`` (upstream ``JointBody`` ignores
    ``cuda_graph`` and ``reuse_contacts`` and always builds its own joint DAT; passing incompatible explicit
    settings raises ``ValueError``).
    """

    nedo_root: Path
    weights: Path | None = None
    iterations: int = 30
    dat: bool = True
    cuda_graph: bool = False
    reuse_contacts: bool | None = None
    dt: float = 1.0 / 300.0
    substeps_per_frame: int = 10

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if self.dt <= 0.0 or self.substeps_per_frame < 1:
            raise ValueError(f"dt must be > 0 and substeps_per_frame >= 1, got {self.dt}, {self.substeps_per_frame}")

    @property
    def frame_dt(self) -> float:
        return float(self.dt * self.substeps_per_frame)

    def resolved_weights(self) -> Path:
        """Return the configured checkpoint path, defaulting to upstream's documented ``checkpoints/2026-12-05.pt``."""
        path = Path(self.weights) if self.weights is not None else Path(self.nedo_root) / DEFAULT_CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(
                f"Pretrained NeDO checkpoint not found at {path}. "
                "Install zhojyu/nedo via scripts/install_nedo.sh or pass weights= explicitly."
            )
        return path


@dataclass
class StandaloneRollout:
    """Standardized rollout exported from standalone ``zhojyu/nedo`` (``up_axis='y'``)."""

    rest_particles: np.ndarray
    cloth_pos: np.ndarray
    cloth_vel: np.ndarray
    cloth_faces: np.ndarray
    body_pos: np.ndarray
    body_faces: np.ndarray
    frame_dt: float
    step_ms: np.ndarray
    body_target_rms_mm: np.ndarray
    up_axis: str = STANDALONE_UP_AXIS
    checkpoint: str = ""
    checkpoint_sha256: str = ""


def _import_standalone_nedo(nedo_root: Path) -> Any:
    root = Path(nedo_root).resolve()
    if not (root / "nedo" / "__init__.py").is_file():
        raise ImportError(
            f"Standalone zhojyu/nedo checkout not found at {root}. "
            "Install it unmodified via: scripts/install_nedo.sh"
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    import nedo  # type: ignore[import-not-found]

    mod_file = getattr(nedo, "__file__", None)
    if not mod_file:
        raise ImportError(f"Imported nedo has no __file__ (namespace package?), expected checkout under {root}")
    mod_path = Path(mod_file).resolve()
    if not mod_path.is_relative_to(root):
        raise ImportError(f"Imported nedo from {mod_path}, expected checkout under {root}")
    return nedo


class NedoStandaloneRunner:
    """Runner wrapping unmodified ``zhojyu/nedo`` ``LearnedOptimizer``, ``Solver``, and ``JointBody``."""

    def __init__(self, cfg: NedoStandaloneConfig) -> None:
        self.cfg = cfg
        self._nedo = _import_standalone_nedo(cfg.nedo_root)
        self.weights_path = cfg.resolved_weights()
        self.weights_sha256 = _sha256_file(self.weights_path)

    def load_network(self, device: Any) -> Any:
        from nedo.config import NetworkConfig, load_checkpoint  # type: ignore[import-not-found]
        from nedo.nn import LearnedOptimizer  # type: ignore[import-not-found]

        ckpt = load_checkpoint(self.weights_path)
        net_cfg = NetworkConfig(**ckpt["config"]["network"])
        net = LearnedOptimizer(
            width=net_cfg.width,
            depth=net_cfg.depth,
            initial_scale=net_cfg.initial_scale,
        ).to(device)
        net.load_state_dict(ckpt["network"])
        net.eval()
        return net

    def run_human_garment(
        self,
        rest: np.ndarray,
        cloth_faces: np.ndarray,
        body_verts_seq: np.ndarray,
        body_faces: np.ndarray,
        *,
        init_positions: np.ndarray | None = None,
        init_velocity: np.ndarray | None = None,
        pin_mask: np.ndarray | None = None,
        pin_targets: np.ndarray | None = None,
        use_joint_body: bool = False,
    ) -> StandaloneRollout:
        """Simulate a cloth/garment interacting with an animated human or robot collider mesh sequence.

        Args:
            rest: ``(V_c, 3)`` rest garment vertices [m] in Y-up coordinates (upstream ``zhojyu/nedo`` gravity is ``-Y``).
            cloth_faces: ``(F_c, 3)`` triangle indices.
            body_verts_seq: ``(T, V_b, 3)`` collider vertex positions per frame (spacing ``cfg.frame_dt``).
            body_faces: ``(F_b, 3)`` collider triangle indices.
            pin_mask: optional ``(V_c,)`` boolean mask of pinned cloth vertices (normal solver only).
            pin_targets: optional ``(N_pinned, 3)`` constant or ``(T, N_pinned, 3)`` per-frame target positions for
                pinned vertices; defaults to their initial positions when ``pin_mask`` has any ``True``.
            use_joint_body: use upstream ``JointBody`` (only valid without pins, with ``dat=True``,
                ``cuda_graph=False``, and ``reuse_contacts`` unset or ``False``). Default ``False`` matches every
                upstream config except ``kick``.
        """
        import torch
        from nedo.collision.joint import JointBodyConfig  # type: ignore[import-not-found]
        from nedo.config import Material, PhysicsConfig, SolverConfig, resolve_device  # type: ignore[import-not-found]
        from nedo.model import ModelBuilder  # type: ignore[import-not-found]
        from nedo.solver import JointBody, Solver  # type: ignore[import-not-found]
        from nedo.state import Control, State  # type: ignore[import-not-found]

        has_pins = pin_mask is not None and bool(np.asarray(pin_mask, dtype=bool).any())
        if use_joint_body:
            if has_pins:
                raise ValueError(
                    "use_joint_body=True cannot enforce pinned vertices because upstream JointBody never calls "
                    "Solver.constrain; pass use_joint_body=False for pinned garments."
                )
            if self.cfg.cuda_graph:
                raise ValueError("cuda_graph=True has no effect when use_joint_body=True; set cuda_graph=False.")
            if self.cfg.reuse_contacts is True:
                raise ValueError(
                    "reuse_contacts=True has no effect when use_joint_body=True; leave reuse_contacts=None or False."
                )
            if not self.cfg.dat:
                raise ValueError(
                    "dat=False cannot disable the joint DAT when use_joint_body=True (upstream builds it unconditionally)."
                )
        reuse_contacts = False if use_joint_body else (True if self.cfg.reuse_contacts is None else bool(self.cfg.reuse_contacts))

        device = resolve_device()
        network = self.load_network(device)

        rest_arr = np.ascontiguousarray(rest, dtype=np.float32)
        rest_t = torch.as_tensor(rest_arr, dtype=torch.float32, device=device)
        faces_t = torch.as_tensor(np.ascontiguousarray(cloth_faces), dtype=torch.long, device=device)
        body_seq_t = torch.as_tensor(np.ascontiguousarray(body_verts_seq), dtype=torch.float32, device=device)
        body_faces_t = torch.as_tensor(np.ascontiguousarray(body_faces), dtype=torch.long, device=device)
        pinned_t = None if pin_mask is None else torch.as_tensor(np.asarray(pin_mask, dtype=bool), dtype=torch.bool, device=device)

        pos0 = rest_t.clone() if init_positions is None else torch.as_tensor(init_positions, dtype=torch.float32, device=device)
        vel0 = torch.zeros_like(pos0) if init_velocity is None else torch.as_tensor(init_velocity, dtype=torch.float32, device=device)
        state = State(positions=pos0, velocity=vel0)

        pin_targets_const: Any = None
        pin_targets_seq: Any = None
        if has_pins:
            assert pinned_t is not None
            n_pinned = int(pinned_t.sum().item())
            if pin_targets is None:
                pin_targets_const = pos0[pinned_t].detach().clone()
            else:
                pt = torch.as_tensor(np.ascontiguousarray(pin_targets), dtype=torch.float32, device=device)
                if pt.ndim == 2 and pt.shape == (n_pinned, 3):
                    pin_targets_const = pt
                elif pt.ndim == 3 and pt.shape == (body_seq_t.shape[0], n_pinned, 3):
                    pin_targets_seq = pt
                else:
                    raise ValueError(
                        f"pin_targets must have shape ({n_pinned}, 3) or ({body_seq_t.shape[0]}, {n_pinned}, 3), got {tuple(pt.shape)}"
                    )
        elif pin_targets is not None:
            raise ValueError("pin_targets was provided without any True entries in pin_mask")

        phys_cfg = PhysicsConfig(dt=self.cfg.dt)
        solver_cfg = SolverConfig(
            iterations=self.cfg.iterations,
            cuda_graph=self.cfg.cuda_graph,
            reuse_contacts=reuse_contacts,
            dat=self.cfg.dat,
        )
        model = ModelBuilder(rest_t, faces_t, pinned=pinned_t).build(Material(), phys_cfg)
        # Follow upstream's convention: prescribe_pins=True for moving per-frame targets (e.g. twist), False for static pins.
        solver = Solver(model, network, body_faces_t, config=solver_cfg, prescribe_pins=(pin_targets_seq is not None))

        joint = JointBody(solver, body_seq_t[0], body_faces_t, JointBodyConfig()) if use_joint_body else None

        cloth_pos_hist = [state.positions.detach().cpu().numpy().copy()]
        cloth_vel_hist = [state.velocity.detach().cpu().numpy().copy()]
        body_pos_hist = [body_seq_t[0].detach().cpu().numpy().copy()]
        step_ms_list: list[float] = []
        rms_mm_list: list[float] = []

        n_steps = body_seq_t.shape[0] - 1
        sub = self.cfg.substeps_per_frame
        for t in range(n_steps):
            b0, b1 = body_seq_t[t], body_seq_t[t + 1]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            last_rms = float("nan")
            for s in range(1, sub + 1):
                alpha = s / sub
                b_next = torch.lerp(b0, b1, alpha)
                if pin_targets_seq is not None:
                    p_target = torch.lerp(pin_targets_seq[t], pin_targets_seq[t + 1], alpha)
                else:
                    p_target = pin_targets_const
                ctrl = Control(
                    body_current=b0 if s == 1 else torch.lerp(b0, b1, (s - 1) / sub),
                    body_next=b_next,
                    pin_targets=p_target,
                )
                if joint is not None:
                    joint.step(state, ctrl, compute_energy=(s == sub))
                    if s == sub:
                        last_rms = float(joint.metrics["body_target_rms_mm"])
                else:
                    solver.step(state, ctrl, compute_energy=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_ms_list.append((time.perf_counter() - t0) * 1000.0)
            rms_mm_list.append(last_rms)
            cloth_pos_hist.append(state.positions.detach().cpu().numpy().copy())
            cloth_vel_hist.append(state.velocity.detach().cpu().numpy().copy())
            body_pos_hist.append(
                joint.positions.detach().cpu().numpy().copy() if joint is not None else b1.detach().cpu().numpy().copy()
            )

        return StandaloneRollout(
            rest_particles=rest_arr.copy(),
            cloth_pos=np.stack(cloth_pos_hist, axis=0),
            cloth_vel=np.stack(cloth_vel_hist, axis=0),
            cloth_faces=np.ascontiguousarray(cloth_faces, dtype=np.int64),
            body_pos=np.stack(body_pos_hist, axis=0),
            body_faces=np.ascontiguousarray(body_faces, dtype=np.int64),
            frame_dt=self.cfg.frame_dt,
            step_ms=np.asarray(step_ms_list, dtype=np.float32),
            body_target_rms_mm=np.asarray(rms_mm_list, dtype=np.float32),
            up_axis=STANDALONE_UP_AXIS,
            checkpoint=self.weights_path.name,
            checkpoint_sha256=self.weights_sha256,
        )

    def run_example_yaml(
        self,
        config_name: str,
        output_dir: str | Path,
        *,
        examples_dir: str | Path | None = None,
    ) -> Path:
        """Run an unmodified official ``zhojyu/nedo`` scene YAML (e.g. ``franka``, ``two-layers``) via ``infer.py``.

        Returns the output directory containing upstream ``rollout.npz`` and ``metrics.jsonl``.
        """
        import subprocess

        root = Path(self.cfg.nedo_root).resolve()
        cfg_path = root / "examples" / "configs" / f"{config_name}.yaml"
        if not cfg_path.is_file():
            avail = sorted(p.stem for p in (root / "examples" / "configs").glob("*.yaml"))
            raise FileNotFoundError(f"Unknown NeDO example config {config_name!r}; available: {avail}")

        link = root.parent / "nedo-examples"
        if examples_dir is not None:
            want = Path(examples_dir).resolve()
            if not want.is_dir():
                raise FileNotFoundError(f"examples_dir does not exist: {want}")
            if link.exists() or link.is_symlink():
                if link.resolve() != want:
                    raise ValueError(
                        f"{link} already points to {link.resolve()}, conflicting with requested examples_dir={want}"
                    )
            else:
                link.symlink_to(want)
        elif not link.exists():
            raise FileNotFoundError(
                f"Expected NeDO examples next to {root} ({link}). "
                "Download them via: tools/download_nedo_examples.sh"
            )

        out = Path(output_dir).resolve()
        cmd = [
            sys.executable,
            str(root / "infer.py"),
            "--config",
            str(cfg_path),
            "--weights",
            str(self.weights_path.resolve()),
            "--output",
            str(out),
        ]
        subprocess.run(cmd, cwd=str(root), check=True)
        return out


def export_standalone_npz(rollout: StandaloneRollout, path: str | Path) -> Path:
    """Save a :class:`StandaloneRollout` to compressed ``.npz`` and return the actual written path."""
    out = Path(path)
    if out.suffix != ".npz":
        out = Path(f"{out}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        rest_particles=rollout.rest_particles,
        particle_q=rollout.cloth_pos,
        particle_qd=rollout.cloth_vel,
        surface_faces=rollout.cloth_faces,
        body_verts=rollout.body_pos,
        body_faces=rollout.body_faces,
        frame_dt=np.array(rollout.frame_dt, dtype=np.float32),
        step_ms=rollout.step_ms,
        body_target_rms_mm=rollout.body_target_rms_mm,
        up_axis=np.array(rollout.up_axis),
        checkpoint=np.array(rollout.checkpoint),
        checkpoint_sha256=np.array(rollout.checkpoint_sha256),
    )
    return out
