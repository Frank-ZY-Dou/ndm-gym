# Adapted in part from newton-neural (Copyright (c) 2026 The Newton Developers, Apache-2.0,
# https://github.com/newton-physics/newton-neural/pull/8 @ 64911417bcb9b3fcd5105087c52ba47da4ac3733,
# examples/nedo_scene.py, example_nedo_grasp.py, example_nedo_box_on_soft.py, example_nedo_cloth_on_boxes.py)
# and zhojyu/nedo (Apache-2.0, https://github.com/zhojyu/nedo @ 50b39c715a5ccbe2599a58eaea6a425e58de780c,
# nedo/model.py boundary-face extraction).
# Changed: unified into a solver-selectable gym-style wrapper supporting both Newton SolverVBD and unmodified
# SolverNeDO, added grasp_cloth, caller-supplied reset offsets, randomized grasp policy, body_box_extents export,
# and pure-NumPy tet surface compaction.

"""Newton ``SolverNeDO`` and ``SolverVBD`` interaction environments for robot-soft-body and cloth-rigid coupling.

Wraps the unmodified ``newton_neural.nedo.SolverNeDO`` solver (Apache-2.0) and Newton's classical ``SolverVBD`` on
identically constructed procedural Newton models so both can be timed on the same scenes and used to record interaction
trajectories for world-model fitting.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

SceneName = Literal["grasp_soft", "grasp_cloth", "box_on_soft", "cloth_on_boxes"]
SolverKind = Literal["nedo", "vbd"]

NEWTON_SCENES: tuple[SceneName, ...] = ("grasp_soft", "grasp_cloth", "box_on_soft", "cloth_on_boxes")
GRASP_SCENES: tuple[SceneName, ...] = ("grasp_soft", "grasp_cloth")
FRAME_DT = 1.0 / 60.0
DEFAULT_SIM_DT = 1.0 / 300.0
SHAPE_MARGIN = 0.0025
CLOTH_MATERIAL = {"tri_ke": 10.0, "tri_ka": 20.0, "tri_kd": 0.0, "edge_ke": 1.0e-3, "edge_kd": 0.0}
CLOTH_DENSITY = 0.2


@dataclass(frozen=True)
class NedoNewtonConfig:
    """Configuration for a Newton ``SolverNeDO`` or ``SolverVBD`` interaction scene."""

    scene: SceneName = "grasp_soft"
    solver: SolverKind = "nedo"
    iterations: int = 10
    sim_dt: float = DEFAULT_SIM_DT
    frame_dt: float = FRAME_DT
    device: str | None = None
    precision: str | None = None
    compile: bool | None = None
    use_cuda_graph: bool = False
    soft_contact_gap: float = 0.01

    def __post_init__(self) -> None:
        if self.scene not in NEWTON_SCENES:
            raise ValueError(f"scene must be one of {NEWTON_SCENES}, got {self.scene!r}")
        if self.solver not in ("nedo", "vbd"):
            raise ValueError(f"solver must be 'nedo' or 'vbd', got {self.solver!r}")
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if self.sim_dt <= 0.0 or self.frame_dt <= 0.0:
            raise ValueError(f"sim_dt and frame_dt must be positive, got {self.sim_dt}, {self.frame_dt}")
        if self.solver == "vbd" and (self.precision is not None or self.compile is not None):
            raise ValueError("precision and compile apply only to solver='nedo', not solver='vbd'")
        if self.use_cuda_graph and self.device is not None and not str(self.device).startswith("cuda"):
            raise ValueError(f"use_cuda_graph=True requires a CUDA device, got device={self.device!r}")
        ratio = self.frame_dt / self.sim_dt
        nearest = round(ratio)
        if nearest < 1 or abs(ratio - nearest) > 1e-6 * nearest:
            raise ValueError(
                f"frame_dt ({self.frame_dt}) must be an integer multiple of sim_dt ({self.sim_dt}), got ratio {ratio:.6f}"
            )


@dataclass(frozen=True)
class NedoStepMetrics:
    """Per-frame diagnostics returned by :meth:`NedoNewtonEnv.step`."""

    frame: int
    sim_time: float
    step_ms: float
    finite: bool
    soft_mean_z: float | None = None
    soft_min_z: float | None = None
    soft_max_z: float | None = None
    soft_lift_m: float | None = None
    body_heights_m: tuple[float, ...] = ()
    body_max_speed: float | None = None  # max absolute linear velocity component [m/s], matching upstream test_final


def extract_tet_surface_faces(tet_indices: np.ndarray) -> np.ndarray:
    """Extract outward-oriented boundary triangles ``(F, 3)`` from a tetrahedral mesh ``(T, 4)``.

    Works purely in NumPy so both volumetric soft bodies and thin cloth shells export a uniform triangle surface mesh.
    """
    tets = np.asarray(tet_indices, dtype=np.int64).reshape(-1, 4)
    if tets.shape[0] == 0:
        return np.empty((0, 3), dtype=np.int64)
    # Four outward faces per positively oriented tetrahedron (matching zhojyu/nedo TetModelBuilder winding).
    faces = np.concatenate(
        [
            tets[:, [0, 2, 1]],
            tets[:, [0, 3, 2]],
            tets[:, [0, 1, 3]],
            tets[:, [1, 2, 3]],
        ],
        axis=0,
    )
    keys = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return np.ascontiguousarray(faces[counts[inverse] == 1], dtype=np.int64)


def compact_surface_mesh(
    vertices: np.ndarray, surface_faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact ``surface_faces`` onto only referenced surface vertices (strips interior tet vertices).

    Returns ``(surface_vertex_ids, surface_vertices, remapped_faces)`` for surface-only mesh processing.
    """
    faces = np.asarray(surface_faces, dtype=np.int64).reshape(-1, 3)
    used, inv = np.unique(faces, return_inverse=True)
    remapped = np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64)
    return used, np.ascontiguousarray(vertices[used]), remapped


def _import_newton_deps(need_nedo: bool) -> tuple[Any, Any, Any | None]:
    try:
        import newton
        import warp as wp
    except ImportError as exc:
        raise ImportError(
            "Newton and Warp are required for NedoNewtonEnv. Install the isolated SolverNeDO environment via:\n"
            "  scripts/install_nedo.sh"
        ) from exc

    solver_nedo_cls = None
    if need_nedo:
        try:
            from newton_neural.nedo import SolverNeDO
        except ImportError as exc:
            raise ImportError(
                "newton_neural.nedo.SolverNeDO is not installed in this Python environment. "
                "Install the isolated SolverNeDO environment via:\n"
                "  scripts/install_nedo.sh\n"
                "and run using $NEDO_WS/venv_newton/bin/python."
            ) from exc
        solver_nedo_cls = SolverNeDO
    return newton, wp, solver_nedo_cls


def _shape_cfg(newton: Any, ke: float = 3.0e4, kd: float = 0.0, mu: float = 0.6) -> Any:
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.margin = ke, kd, mu, SHAPE_MARGIN
    return cfg


def _xform(wp: Any, x: float, y: float, z: float, rot: Any = None) -> Any:
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity() if rot is None else rot)


def _finish_model(builder: Any, *, device: str | None, soft_ke: float, soft_mu: float) -> Any:
    builder.color()
    model = builder.finalize(device=device) if device is not None else builder.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = soft_ke, 0.0, soft_mu
    return model


def build_newton_scene_model(scene: SceneName, *, device: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Build one of the procedural Newton interaction models (zero external asset dependencies).

    Returns ``(model, scene_meta)`` where ``scene_meta`` carries ``solver_options``, ``action_dim``,
    ``default_frames``, and ``body_box_extents`` (when all rigid bodies are boxes).
    """
    newton, wp, _ = _import_newton_deps(need_nedo=False)
    builder = newton.ModelBuilder()

    if scene == "grasp_soft":
        # Three-DoF driven gripper lowering, closing on a soft volumetric tet cube, and lifting it.
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=1.0e4))
        n, cell, young, nu = 5, 0.02, 1.5e5, 0.3
        builder.add_soft_grid(
            pos=wp.vec3(-0.05, -0.05, 0.008),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            dim_z=n,
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=300.0,
            k_mu=young / (2.0 * (1.0 + nu)),
            k_lambda=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
            k_damp=0.0,
            particle_radius=0.004,
        )
        palm = builder.add_link(xform=_xform(wp, 0.0, 0.0, 0.30))
        builder.add_shape_box(palm, hx=0.13, hy=0.03, hz=0.015, cfg=_shape_cfg(newton, ke=1.0e4))
        lift = builder.add_joint_prismatic(
            parent=-1,
            child=palm,
            axis=wp.vec3(0.0, 0.0, 1.0),
            parent_xform=_xform(wp, 0.0, 0.0, 0.30),
            child_xform=_xform(wp, 0.0, 0.0, 0.0),
            target_pos=0.0,
            target_ke=4.0e3,
            target_kd=40.0,
            limit_lower=-0.3,
            limit_upper=0.5,
        )
        joints = [lift]
        for side in (-1.0, 1.0):
            finger = builder.add_link(xform=_xform(wp, side * 0.10, 0.0, 0.20))
            builder.add_shape_box(finger, hx=0.012, hy=0.03, hz=0.085, cfg=_shape_cfg(newton, ke=1.0e4, mu=1.0))
            joints.append(
                builder.add_joint_prismatic(
                    parent=palm,
                    child=finger,
                    axis=wp.vec3(1.0, 0.0, 0.0),
                    parent_xform=_xform(wp, side * 0.10, 0.0, -0.10),
                    child_xform=_xform(wp, 0.0, 0.0, 0.0),
                    target_pos=0.0,
                    target_ke=3.0e3,
                    target_kd=30.0,
                    limit_lower=-0.09,
                    limit_upper=0.09,
                )
            )
        builder.add_articulation(joints)
        model = _finish_model(builder, device=device, soft_ke=1.0e4, soft_mu=1.0)
        extents = np.array([[0.13, 0.03, 0.015], [0.012, 0.03, 0.085], [0.012, 0.03, 0.085]], dtype=np.float32)
        return model, {"solver_options": {}, "action_dim": 3, "default_frames": 240, "body_box_extents": extents}

    if scene == "grasp_cloth":
        # Three-DoF driven gripper lowering, pinching a 20x20 cloth sheet on the ground, and lifting it.
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=1.0e4))
        n, cell = 20, 0.015
        half = 0.5 * n * cell
        builder.add_cloth_grid(
            pos=wp.vec3(-half, -half, 0.012),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            cell_x=cell,
            cell_y=cell,
            mass=CLOTH_DENSITY * cell * cell,
            particle_radius=0.003,
            **CLOTH_MATERIAL,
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
            "particle_self_contact_margin": 0.005,
            "particle_self_contact_gap": 0.005,
        }
        extents = np.array([[0.13, 0.03, 0.015], [0.012, 0.03, 0.085], [0.012, 0.03, 0.085]], dtype=np.float32)
        return model, {"solver_options": solver_opts, "action_dim": 3, "default_frames": 240, "body_box_extents": extents}

    if scene == "box_on_soft":
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=1.0e4))
        n, cell, young, nu = 10, 0.02, 5.0e4, 0.3
        builder.add_soft_grid(
            pos=wp.vec3(-0.1, -0.1, 0.008),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            dim_z=4,
            cell_x=cell,
            cell_y=cell,
            cell_z=cell,
            density=400.0,
            k_mu=young / (2.0 * (1.0 + nu)),
            k_lambda=young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
            k_damp=0.0,
            particle_radius=0.004,
        )
        turn = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4)
        body = builder.add_body(xform=_xform(wp, 0.015, -0.01, 0.20, turn))
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.04, cfg=_shape_cfg(newton, ke=1.0e4))
        model = _finish_model(builder, device=device, soft_ke=1.0e4, soft_mu=0.6)
        extents = np.array([[0.05, 0.05, 0.04]], dtype=np.float32)
        return model, {"solver_options": {}, "action_dim": 0, "default_frames": 150, "body_box_extents": extents}

    if scene == "cloth_on_boxes":
        builder.add_ground_plane(cfg=_shape_cfg(newton, ke=1.0e4))
        for x, y, h in ((-0.12, -0.05, 0.06), (0.12, 0.06, 0.09)):
            body = builder.add_body(xform=_xform(wp, x, y, h + 0.005))
            builder.add_shape_box(body, hx=0.07, hy=0.07, hz=h, cfg=_shape_cfg(newton, ke=1.0e4))
        ball = builder.add_body(xform=_xform(wp, 0.0, 0.0, 0.26))
        builder.add_shape_sphere(ball, radius=0.05, cfg=_shape_cfg(newton, ke=1.0e4))
        n, cell = 44, 0.0125
        half = 0.5 * n * cell
        builder.add_cloth_grid(
            pos=wp.vec3(-half, -half, 0.42),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=n,
            dim_y=n,
            cell_x=cell,
            cell_y=cell,
            mass=CLOTH_DENSITY * cell * cell,
            particle_radius=0.003,
            **CLOTH_MATERIAL,
        )
        model = _finish_model(builder, device=device, soft_ke=1.0e3, soft_mu=0.5)
        solver_opts = {
            "particle_enable_self_contact": True,
            "particle_self_contact_margin": 0.005,
            "particle_self_contact_gap": 0.005,
        }
        return model, {"solver_options": solver_opts, "action_dim": 0, "default_frames": 180, "body_box_extents": None}

    raise ValueError(f"Unsupported scene: {scene!r}")


def default_grasp_action(sim_time: float) -> np.ndarray:
    """Reference open-loop gripper target trajectory ``[lift, left_finger, right_finger]`` for ``grasp_soft``."""
    down = -0.135 * min(sim_time / 0.8, 1.0)
    close = 0.042 * min(max((sim_time - 0.9) / 0.7, 0.0), 1.0)
    up = 0.22 * min(max((sim_time - 1.9) / 1.4, 0.0), 1.0)
    return np.array([down + up, close, -close], dtype=np.float32)


def default_cloth_grasp_action(sim_time: float) -> np.ndarray:
    """Reference pinch-and-lift gripper target trajectory for ``grasp_cloth``."""
    down = -0.135 * min(sim_time / 0.7, 1.0)
    close = 0.072 * min(max((sim_time - 0.75) / 0.65, 0.0), 1.0)
    up = 0.22 * min(max((sim_time - 1.6) / 1.4, 0.0), 1.0)
    return np.array([down + up, close, -close], dtype=np.float32)


def make_randomized_grasp_policy(
    rng: np.random.Generator,
    *,
    scene: SceneName = "grasp_soft",
) -> Callable[[dict[str, np.ndarray], float], np.ndarray]:
    """Build a smooth randomized grasp/push/lift gripper trajectory for dataset collection."""
    if scene not in GRASP_SCENES:
        raise ValueError(f"make_randomized_grasp_policy supports gripper scenes {GRASP_SCENES}, got {scene!r}")
    base_close = 0.042 if scene == "grasp_soft" else 0.072
    down_amp = float(rng.uniform(0.11, 0.15))
    down_dur = float(rng.uniform(0.55, 1.0))
    close_start = down_dur + float(rng.uniform(0.05, 0.25))
    close_dur = float(rng.uniform(0.45, 0.85))
    close_l = float(base_close * rng.uniform(0.65, 1.15))
    close_r = float(base_close * rng.uniform(0.65, 1.15))
    up_start = close_start + close_dur + float(rng.uniform(0.10, 0.35))
    up_dur = float(rng.uniform(0.9, 1.6))
    up_amp = float(rng.uniform(0.06, 0.26))
    osc_amp = float(rng.uniform(0.0, 0.015))
    osc_freq = float(rng.uniform(1.5, 4.0))

    def _policy(_obs: dict[str, np.ndarray], sim_time: float) -> np.ndarray:
        down = -down_amp * min(sim_time / down_dur, 1.0)
        c_frac = min(max((sim_time - close_start) / close_dur, 0.0), 1.0)
        up = up_amp * min(max((sim_time - up_start) / up_dur, 0.0), 1.0)
        wiggle = osc_amp * np.sin(2.0 * np.pi * osc_freq * sim_time)
        return np.array([down + up + wiggle, close_l * c_frac, -close_r * c_frac], dtype=np.float32)

    return _policy


class NedoNewtonEnv:
    """Gym-style interaction environment backed by unmodified ``SolverNeDO`` or ``SolverVBD``."""

    def __init__(self, cfg: NedoNewtonConfig) -> None:
        self.cfg = cfg
        self._newton, self._wp, solver_nedo_cls = _import_newton_deps(need_nedo=(cfg.solver == "nedo"))
        self.model, meta = build_newton_scene_model(cfg.scene, device=cfg.device)
        if cfg.use_cuda_graph and not bool(self.model.device.is_cuda):
            raise ValueError(f"use_cuda_graph=True requires a CUDA device, got model device {self.model.device!s}")
        self.action_dim: int = int(meta["action_dim"])
        self.default_frames: int = int(meta["default_frames"])
        self.body_box_extents: np.ndarray | None = meta["body_box_extents"]
        self.substeps = round(cfg.frame_dt / cfg.sim_dt)
        self.sim_dt = cfg.sim_dt
        self._solver_opts = dict(meta["solver_options"])

        self.pipeline = self._newton.CollisionPipeline(self.model, soft_contact_gap=cfg.soft_contact_gap)
        if cfg.solver == "nedo":
            assert solver_nedo_cls is not None
            self.solver = solver_nedo_cls(
                self.model,
                iterations=cfg.iterations,
                collision_pipeline=self.pipeline,
                precision=cfg.precision,
                compile=cfg.compile,
                **self._solver_opts,
            )
        else:
            self.solver = self._newton.solvers.SolverVBD(
                self.model,
                iterations=cfg.iterations,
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

    def solver_info(self) -> dict[str, Any]:
        """Return solver formulation, precision, compile, and CUDA-graph telemetry for provenance."""
        is_nedo = self.cfg.solver == "nedo"
        if is_nedo:
            raw_prec = self.solver.precision
            prec = str(getattr(raw_prec, "value", raw_prec))
            compiled = bool(self.solver.compiled)
            init_mode: str | None = str(self.solver.initialization)
            penalty: str | None = str(self.solver.contact_penalty)
        else:
            prec = "fp32"
            compiled = False
            init_mode = None
            penalty = None
        return {
            "solver_class": type(self.solver).__name__,
            "rigid_compliant_alm": bool(self.solver.rigid_compliant_alm),
            "rigid_contact_history": bool(self.solver.rigid_contact_history),
            "use_particle_tile_solve": bool(self.solver.use_particle_tile_solve),
            "initialization": init_mode,
            "contact_penalty": penalty,
            "precision": prec,
            "compiled": compiled,
            "cuda_graph_requested": bool(self.cfg.use_cuda_graph),
            "cuda_graph_used": bool(self.cuda_graph_captured),
            "upstream_defaults_note": (
                "each solver with its upstream defaults beyond the shared scene options "
                "(SolverVBD: compliant-ALM rigid model, fp32; "
                "SolverNeDO: rigid_compliant_alm=False, rigid_contact_history=False, "
                "use_particle_tile_solve=False, inertia-adaptive init, cubic contact penalties, "
                "TF32 networks with torch.compile on CUDA / FP32 without compile on CPU)"
            ),
        }

    def reset(self, *, soft_offset_xy: tuple[float, float] = (0.0, 0.0)) -> dict[str, np.ndarray]:
        """Reset solver state and clocks, optionally shifting initial soft-body particles in ``(x, y)``.

        Calls ``solver.reset(state_0)`` first (Newton's ``SolverVBD.reset`` / ``SolverNeDO.reset`` restores
        ``model.particle_q``/``particle_qd`` into ``state_0``), applies ``soft_offset_xy`` when non-zero, and
        calls ``solver.rebuild_bvh(state_0)`` when present so self-collision BVHs match the reset pose.
        """
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.solver.reset(self.state_0)
        if (soft_offset_xy[0] != 0.0 or soft_offset_xy[1] != 0.0) and self.model.particle_count > 0:
            pq = self.state_0.particle_q.numpy().copy()
            pq[:, 0] += float(soft_offset_xy[0])
            pq[:, 1] += float(soft_offset_xy[1])
            self.state_0.particle_q.assign(pq)
            self.state_1.particle_q.assign(pq)
        if self.model.particle_count > 0:
            self.solver.rebuild_bvh(self.state_0)
        self.sim_time = 0.0
        self.frame = 0
        self._graph = None
        self.cuda_graph_captured = False
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        return self.snapshot()

    def default_action(self, sim_time: float | None = None) -> np.ndarray | None:
        t = self.sim_time if sim_time is None else sim_time
        if self.cfg.scene == "grasp_soft":
            return default_grasp_action(t)
        if self.cfg.scene == "grasp_cloth":
            return default_cloth_grasp_action(t)
        return None

    def _simulate_frame(self) -> None:
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        if self.substeps % 2:
            self.state_1.assign(self.state_0)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self, action: np.ndarray | None = None) -> NedoStepMetrics:
        """Advance one control/rendered frame (``cfg.frame_dt``) and return timing + physical metrics."""
        if action is None and self.action_dim > 0:
            action = self.default_action()
        if action is not None:
            arr = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
            self.control.joint_target_q.assign(arr)
            self._last_action = arr

        is_cuda = bool(self.model.device.is_cuda)
        if is_cuda:
            self._wp.synchronize_device(self.model.device)
        t0 = time.perf_counter()

        if is_cuda and self.cfg.use_cuda_graph and self.frame >= 1:
            if self._graph is None:
                with self._wp.ScopedCapture(device=self.model.device) as cap:
                    self._simulate_frame()
                self._graph = cap.graph
                self.cuda_graph_captured = True
            self._wp.capture_launch(self._graph)
        else:
            self._simulate_frame()

        if is_cuda:
            self._wp.synchronize_device(self.model.device)
        step_ms = (time.perf_counter() - t0) * 1000.0

        self.sim_time += self.cfg.frame_dt
        self.frame += 1
        return self._compute_metrics(step_ms)

    def _compute_metrics(self, step_ms: float) -> NedoStepMetrics:
        finite = True
        for name in ("body_q", "body_qd", "particle_q", "particle_qd"):
            arr = getattr(self.state_0, name, None)
            if arr is not None and arr.shape[0] and not np.isfinite(arr.numpy()).all():
                finite = False

        soft_mean_z = soft_min_z = soft_max_z = soft_lift_m = None
        if self.model.particle_count > 0:
            pz = self.state_0.particle_q.numpy()[:, 2]
            soft_mean_z = float(pz.mean())
            soft_min_z = float(pz.min())
            soft_max_z = float(pz.max())
            if self._rest_particle_mean_z is not None:
                soft_lift_m = soft_mean_z - self._rest_particle_mean_z

        body_heights: tuple[float, ...] = ()
        body_max_speed = None
        if self.model.body_count > 0:
            bq = self.state_0.body_q.numpy()
            bqd = self.state_0.body_qd.numpy()
            body_heights = tuple(float(z) for z in bq[:, 2])
            body_max_speed = float(np.abs(bqd[:, :3]).max())

        return NedoStepMetrics(
            frame=self.frame,
            sim_time=self.sim_time,
            step_ms=step_ms,
            finite=finite,
            soft_mean_z=soft_mean_z,
            soft_min_z=soft_min_z,
            soft_max_z=soft_max_z,
            soft_lift_m=soft_lift_m,
            body_heights_m=body_heights,
            body_max_speed=body_max_speed,
        )

    def surface_faces(self) -> np.ndarray:
        """Return deformable surface triangle indices ``(F, 3)`` for cloth or tetrahedral soft bodies."""
        if getattr(self.model, "tri_indices", None) is not None and self.model.tri_indices.shape[0] > 0:
            return np.ascontiguousarray(self.model.tri_indices.numpy(), dtype=np.int64)
        if getattr(self.model, "tet_indices", None) is not None and self.model.tet_indices.shape[0] > 0:
            return extract_tet_surface_faces(self.model.tet_indices.numpy())
        return np.empty((0, 3), dtype=np.int64)

    def snapshot(self) -> dict[str, np.ndarray]:
        """Return current rigid-body and deformable particle state arrays on CPU.

        Note: ``SolverVBD`` and ``SolverNeDO`` integrate maximal coordinates (``body_q``, ``body_qd``) directly and do
        not write generalized coordinates (``joint_q``, ``joint_qd``), so only live maximal/particle states are exported.
        """
        out: dict[str, np.ndarray] = {"action": self._last_action.copy()}
        for name in ("body_q", "body_qd", "particle_q", "particle_qd"):
            arr = getattr(self.state_0, name, None)
            if arr is not None and arr.shape[0] > 0:
                out[name] = np.array(arr.numpy(), copy=True)
        return out

    def record_episode(
        self,
        num_frames: int | None = None,
        policy: Callable[[dict[str, np.ndarray], float], np.ndarray | None] | None = None,
        save_path: str | Path | None = None,
        *,
        soft_offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[dict[str, np.ndarray], list[NedoStepMetrics]]:
        """Roll out ``num_frames`` and return ``(trajectory_dict, metrics_list)`` for world-model fitting.

        Indexing convention (length ``T + 1`` for state keys and ``action``):
        - ``traj[state_key][0]`` is the initial post-reset state; ``traj["action"][0]`` is zeros (no prior action).
        - For each step ``t = 0 .. T - 1``, ``traj["action"][t + 1]`` is the action applied to transition
          ``state[t] -> state[t + 1]``. Consumers forming ``(s_t, a_t, s_{t+1})`` tuples pair
          ``state[t]`` with ``action[t + 1]`` and ``state[t + 1]``.
        - Coordinates are Z-up (recorded as ``up_axis='z'``).
        """
        n_frames = self.default_frames if num_frames is None else int(num_frames)
        if n_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {n_frames}")
        obs = self.reset(soft_offset_xy=soft_offset_xy)
        snaps: list[dict[str, np.ndarray]] = [obs]
        metrics: list[NedoStepMetrics] = []
        for _ in range(n_frames):
            action = self.default_action() if policy is None else policy(obs, self.sim_time)
            m = self.step(action)
            metrics.append(m)
            obs = self.snapshot()
            snaps.append(obs)

        traj: dict[str, np.ndarray] = {
            "surface_faces": self.surface_faces(),
            "step_ms": np.array([m.step_ms for m in metrics], dtype=np.float32),
            "frame_dt": np.array(self.cfg.frame_dt, dtype=np.float32),
            "up_axis": np.array("z"),
        }
        if self.model.particle_count > 0:
            traj["rest_particles"] = np.array(self.model.particle_q.numpy(), copy=True)
        if self.body_box_extents is not None:
            traj["body_box_extents"] = self.body_box_extents.copy()
        for key in snaps[0]:
            traj[key] = np.stack([s[key] for s in snaps], axis=0)
        if save_path is not None:
            out_path = Path(save_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, **traj)
        return traj, metrics
