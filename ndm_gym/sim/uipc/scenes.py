"""Headless ``libuipc`` scene builders and state-recording helpers (see ``docs/libuipc.md``).

Adapted from ``spiriMirror/libuipc-samples`` (Apache-2.0, commit ``6f53ba0``),
``examples/forward/{8,11,23,48,52,53}/main.py``. ``uipc`` is imported lazily via :func:`require_uipc` so
``ndm_gym`` remains importable in environments without ``pyuipc``. Every builder fails loudly on missing ``pyuipc``,
missing ``libuipc-samples`` assets, unsupported backends, unknown override keys, or solver failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from .. import SimulatorNotInstalled
from .specs import (
    UIPC_SCENES,
    UipcSceneSpec,
    check_state_finite,
    make_icosphere_tetmesh,
    make_rod_line_meshes,
    make_unit_grid,
    pack_affine_transforms,
)

VALID_BACKENDS = ("cuda", "none")

ALLOWED_OVERRIDES: dict[str, frozenset[str]] = {
    "kirchhoff_rod_bending": frozenset({"num_rods", "num_verts", "stiffness_scale", "stretch_stiffness", "bending_stiffnesses", "initial_pitch_rad"}),
    "anisotropic_cloth": frozenset({"resolution", "soft_young", "soft_poisson", "stiff_young", "stiff_poisson", "traction"}),
    "bunny_cloth": frozenset({"stretch_young", "bending_young", "cloth_offset"}),
    "screw_and_nut": frozenset({"motor_rot_vel"}),
    "abd_fem_cube_stack": frozenset({"count", "count_y", "fem_young", "friction", "drop_height_offset", "cube_jitter_xyz"}),
    "robot_hand_grasp_apple": frozenset({"hand_friction", "apple_offset", "hand_root_offset", "apple_radii_scale", "apple_density"}),
}


def require_single_cuda_device(feature: str = "libuipc CUDA run") -> str:
    """Require ``CUDA_VISIBLE_DEVICES`` to name exactly one GPU card; raise ``RuntimeError`` otherwise."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 1:
        raise RuntimeError(
            f"{feature} requires CUDA_VISIBLE_DEVICES to name exactly one assigned GPU card; got {raw!r}."
        )
    return parts[0]

# Coordinate basis from 52_robot_hand_grasp_apple: p_native (Y-up) = HAND_BASIS @ p_blender (Z-up).
HAND_BASIS = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
APPLE_RADII = np.array([0.0395, 0.036, 0.0395], dtype=np.float64)
APPLE_START = np.array([0.0, APPLE_RADII[1] + 0.001, 0.0], dtype=np.float64)
APPLE_DESTINATION = np.array([0.45, APPLE_RADII[1] + 0.001, 0.0], dtype=np.float64)


def require_uipc(feature: str = "ndm_gym.sim.uipc") -> Any:
    """Import and return ``uipc``, raising :class:`SimulatorNotInstalled` if ``pyuipc`` is not installed."""
    if importlib.util.find_spec("uipc") is None:
        raise SimulatorNotInstalled(
            f"{feature} needs pyuipc (libuipc >= 0.0.30, installed in an isolated environment; "
            "see docs/libuipc.md). Not installed: uipc",
            name="uipc",
        )
    import uipc

    return uipc


def default_samples_root(samples_root: str | Path | None = None) -> Path:
    """Resolve and validate the ``spiriMirror/libuipc-samples`` checkout path."""
    raw = samples_root if samples_root is not None else os.environ.get("UIPC_SAMPLES_DIR")
    if not raw:
        raise FileNotFoundError(
            "This libuipc scene needs spiriMirror/libuipc-samples assets: pass samples_root=... or set UIPC_SAMPLES_DIR."
        )
    root = Path(raw).expanduser().resolve()
    assets = root / "assets" / "sim_data"
    if not assets.is_dir():
        raise FileNotFoundError(f"Expected libuipc-samples assets directory at {assets}, but it does not exist.")
    return root


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis XYZ (URDF RPY) rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


@dataclass
class UipcSceneHandle:
    """Initialized headless ``libuipc`` scene with ordered geometry handles for state extraction."""

    spec: UipcSceneSpec
    backend: str
    workspace: Path
    engine: Any
    world: Any
    scene: Any
    abd_slots: dict[str, Any] = field(default_factory=dict)
    vertex_slots: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def snapshot(self) -> dict[str, np.ndarray]:
        """Extract current ABD transforms (``(N_abd, 4, 4)`` & ``(N_abd, 12)``) and deformable vertex positions."""
        out: dict[str, np.ndarray] = {}
        if self.abd_slots:
            mats = []
            for slot in self.abd_slots.values():
                t_arr = np.asarray(slot.geometry().transforms().view(), dtype=np.float64).reshape(-1, 4, 4)
                mats.append(t_arr)
            transforms = np.concatenate(mats, axis=0)
            out["abd_transforms"] = transforms
            out["abd_q12"] = pack_affine_transforms(transforms)
        if self.vertex_slots:
            verts = []
            for slot in self.vertex_slots.values():
                pos = np.asarray(slot.geometry().positions().view(), dtype=np.float64).reshape(-1, 3)
                verts.append(pos)
            out["vertex_positions"] = np.concatenate(verts, axis=0)
        return out

    def step(self, substeps: int | None = None) -> float:
        """Advance the simulation by ``substeps`` (default ``spec.substeps_per_frame``) and return elapsed ms."""
        n_sub = self.spec.substeps_per_frame if substeps is None else int(substeps)
        if n_sub < 1:
            raise ValueError(f"substeps must be >= 1, got {n_sub}")
        t0 = time.perf_counter()
        for _ in range(n_sub):
            self.world.advance()
        self.world.retrieve()
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        if not self.world.is_valid():
            raise RuntimeError(f"libuipc simulation became invalid on scene {self.spec.name!r} at frame {self.world.frame()}")
        return elapsed_ms


def _init_world(uipc: Any, scene: Any, backend: str, workspace: Path) -> tuple[Any, Any]:
    workspace.mkdir(parents=True, exist_ok=True)
    engine = uipc.core.Engine(backend, str(workspace))
    world = uipc.core.World(engine)
    world.init(scene)
    if backend != "none" and not world.is_valid():
        raise RuntimeError(f"libuipc World.init failed on backend={backend!r}")
    if backend != "none":
        world.retrieve()
    return engine, world


def _build_kirchhoff_rod_bending(uipc: Any, workspace: Path, backend: str, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import builtin, view
    from uipc.constitution import HookeanSpring, KirchhoffRodBending
    from uipc.core import Scene
    from uipc.geometry import ground, label_surface, linemesh

    spec = UIPC_SCENES["kirchhoff_rod_bending"]
    num_rods = int(overrides.get("num_rods", 6))
    num_verts = int(overrides.get("num_verts", 8))
    stiffness_scale = float(overrides.get("stiffness_scale", 1.0))
    stretch_stiffness = float(overrides.get("stretch_stiffness", 40.0e3))
    custom_stiff = overrides.get("bending_stiffnesses")
    initial_pitch_rad = overrides.get("initial_pitch_rad")
    if custom_stiff is not None and len(custom_stiff) != num_rods:
        raise ValueError(f"bending_stiffnesses must have length {num_rods}, got {len(custom_stiff)}")
    if initial_pitch_rad is not None and len(initial_pitch_rad) != num_rods:
        raise ValueError(f"initial_pitch_rad must have length {num_rods}, got {len(initial_pitch_rad)}")

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["newton"]["velocity_tol"] = 0.01
    scene = Scene(config)
    scene.contact_tabular().default_model(0.05, 1e9)
    default_contact = scene.contact_tabular().default_element()

    hs = HookeanSpring()
    krb = KirchhoffRodBending()
    rods_pts, edges = make_rod_line_meshes(num_rods=num_rods, num_verts=num_verts)
    rod_obj = scene.objects().create("rods")
    vertex_slots: dict[str, Any] = {}
    bending_stiffnesses = []
    for idx, pts in enumerate(rods_pts):
        pts_use = pts.copy()
        if initial_pitch_rad is not None and float(initial_pitch_rad[idx]) != 0.0:
            th = float(initial_pitch_rad[idx])
            c, s = np.cos(th), np.sin(th)
            origin = pts_use[0].copy()
            rel = pts_use - origin
            # Rotate rod in the YZ plane around its pinned root vertex.
            ry = rel[:, 1] * c - rel[:, 2] * s
            rz = rel[:, 1] * s + rel[:, 2] * c
            pts_use[:, 1] = origin[1] + ry
            pts_use[:, 2] = origin[2] + rz
        mesh = linemesh(pts_use.astype(np.float32), edges)
        label_surface(mesh)
        hs.apply_to(mesh, stretch_stiffness)
        k_bend = float(custom_stiff[idx]) if custom_stiff is not None else (idx + 1) * 1e5 * stiffness_scale
        krb.apply_to(mesh, k_bend)
        default_contact.apply_to(mesh)
        is_fixed = mesh.vertices().find(builtin.is_fixed)
        is_fixed_view = view(is_fixed)
        is_fixed_view[0] = 1
        is_fixed_view[1] = 1
        slot, _ = rod_obj.geometries().create(mesh)
        vertex_slots[f"rod_{idx}"] = slot
        bending_stiffnesses.append(k_bend)

    ground_obj = scene.objects().create("ground")
    ground_obj.geometries().create(ground(-0.1))

    engine, world = _init_world(uipc, scene, backend, workspace)
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        vertex_slots=vertex_slots,
        metadata={"num_rods": num_rods, "num_verts_per_rod": num_verts, "bending_stiffnesses": bending_stiffnesses},
    )


def _build_anisotropic_cloth(uipc: Any, workspace: Path, backend: str, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import builtin, view
    from uipc.constitution import (
        DiscreteShellBending,
        ElasticModuli2D,
        FiniteElementExternalForce,
        StrainLimitingBaraffWitkinShell,
    )
    from uipc.core import Scene
    from uipc.geometry import label_surface, trimesh

    spec = UIPC_SCENES["anisotropic_cloth"]
    if "stretch_a_moduli" not in (StrainLimitingBaraffWitkinShell.apply_to.__doc__ or ""):
        raise RuntimeError("Installed pyuipc lacks directional StrainLimitingBaraffWitkinShell(stretch_a_moduli=...) support.")

    resolution = int(overrides.get("resolution", 16))
    soft_young = float(overrides.get("soft_young", 2e3))
    soft_poisson = float(overrides.get("soft_poisson", 0.25))
    stiff_young = float(overrides.get("stiff_young", 2e5))
    stiff_poisson = float(overrides.get("stiff_poisson", 0.3))
    traction = float(overrides.get("traction", 10.0))

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["gravity"] = [[0.0], [0.0], [0.0]]
    config["contact"]["enable"] = False
    config["newton"]["velocity_tol"] = 1e-5
    scene = Scene(config)

    shell = StrainLimitingBaraffWitkinShell()
    bending = DiscreteShellBending()
    loading = FiniteElementExternalForce()
    soft = ElasticModuli2D.youngs_poisson(soft_young, soft_poisson)
    stiff = ElasticModuli2D.youngs_poisson(stiff_young, stiff_poisson)
    shear = ElasticModuli2D.youngs_poisson(10.0, 0.25)

    local, triangles = make_unit_grid(resolution)
    fixed = np.isclose(local[:, 0], 0.0) | np.isclose(local[:, 1], 0.0)
    right = np.isclose(local[:, 0], 1.0)
    top = np.isclose(local[:, 1], 1.0)
    forces = np.zeros_like(local)
    forces[right, 0] = traction / resolution
    forces[top, 1] = traction / resolution
    forces[right & (np.isclose(local[:, 1], 0.0) | top), 0] *= 0.5
    forces[top & (np.isclose(local[:, 0], 0.0) | right), 1] *= 0.5
    forces[fixed] = 0.0

    vertex_slots: dict[str, Any] = {}
    rest_by_case: dict[str, np.ndarray] = {}
    for index, name in enumerate(("shared", "a_stiff", "b_stiff")):
        vertices = local + np.array([1.6 * index, 0.0, 0.0], dtype=np.float64)
        mesh = trimesh(vertices, triangles)
        if name == "shared":
            shell.apply_to(mesh, stretch_moduli=soft, shear_moduli=shear, thickness=0.001, mass_density=200, strain_rate=100)
        else:
            shell.apply_to(
                mesh,
                stretch_a_moduli=stiff if name == "a_stiff" else soft,
                stretch_b_moduli=stiff if name == "b_stiff" else soft,
                shear_moduli=shear,
                thickness=0.001,
                mass_density=200,
                strain_rate=100,
            )
        bending.apply_to(mesh, 3e4, 0.3)
        view(mesh.vertices().find(builtin.is_fixed)).reshape(-1)[fixed] = 1
        loading.apply_to(mesh, np.zeros(3))
        view(mesh.vertices().find("external_force")).reshape(-1, 3)[:] = forces
        label_surface(mesh)
        obj = scene.objects().create(name)
        slot, _ = obj.geometries().create(mesh)
        vertex_slots[name] = slot
        rest_by_case[name] = vertices.copy()

    engine, world = _init_world(uipc, scene, backend, workspace)
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        vertex_slots=vertex_slots,
        metadata={"resolution": resolution, "fixed_mask": fixed, "rest_by_case": rest_by_case},
    )


def _build_bunny_cloth(uipc: Any, workspace: Path, backend: str, samples_root: Path, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import Transform, Vector3, builtin, view
    from uipc.constitution import (
        AffineBodyConstitution,
        DiscreteShellBending,
        ElasticModuli2D,
        StrainLimitingBaraffWitkinShell,
    )
    from uipc.core import Scene
    from uipc.geometry import SimplicialComplexIO, flip_inward_triangles, label_surface, label_triangle_orient
    from uipc.unit import MPa

    spec = UIPC_SCENES["bunny_cloth"]
    stretch_young = float(overrides.get("stretch_young", 1e4))
    bending_young = float(overrides.get("bending_young", 1e4))
    cloth_offset = np.asarray(overrides.get("cloth_offset", [1.0, 1.0, 1.0]), dtype=np.float64).reshape(3)

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["contact"]["d_hat"] = 0.001
    scene = Scene(config)

    trimesh_dir = samples_root / "assets" / "sim_data" / "trimesh"
    tetmesh_dir = samples_root / "assets" / "sim_data" / "tetmesh"

    cloth = scene.objects().create("cloth")
    t_cloth = Transform.Identity()
    t_cloth.scale(2.0)
    cloth_mesh = SimplicialComplexIO(t_cloth).read(str(trimesh_dir / "grid20x20.obj"))
    label_surface(cloth_mesh)
    slbws = StrainLimitingBaraffWitkinShell()
    dsb = DiscreteShellBending()
    slbws.apply_to(
        cloth_mesh,
        stretch_moduli=ElasticModuli2D.youngs_poisson(stretch_young, 0.49),
        shear_moduli=ElasticModuli2D.youngs_poisson(1e1, 0.49),
        mass_density=200,
        thickness=0.001,
        strain_rate=100,
    )
    dsb.apply_to(cloth_mesh, bending_young, 0.49)
    view(cloth_mesh.positions()).reshape(-1, 3)[:] += cloth_offset
    cloth_rest = np.asarray(cloth_mesh.positions().view(), dtype=np.float64).reshape(-1, 3).copy()
    cloth_faces = np.asarray(cloth_mesh.triangles().topo().view(), dtype=np.int32).reshape(-1, 3).copy()
    cloth_slot, _ = cloth.geometries().create(cloth_mesh)

    bunny = scene.objects().create("bunny")
    t_bunny = Transform.Identity()
    t_bunny.translate(Vector3.UnitX() + Vector3.UnitZ())
    bunny_mesh = SimplicialComplexIO(t_bunny).read(str(tetmesh_dir / "bunny0.msh"))
    label_surface(bunny_mesh)
    label_triangle_orient(bunny_mesh)
    bunny_mesh = flip_inward_triangles(bunny_mesh)
    bunny_all_verts = np.asarray(bunny_mesh.positions().view(), dtype=np.float64).reshape(-1, 3).copy()
    is_surf_attr = bunny_mesh.vertices().find(builtin.is_surf)
    if is_surf_attr is not None:
        surf_mask = np.asarray(is_surf_attr.view()).reshape(-1) != 0
        bunny_surface_verts = bunny_all_verts[surf_mask]
    else:
        bunny_surface_verts = bunny_all_verts
    AffineBodyConstitution().apply_to(bunny_mesh, 100 * MPa)
    view(bunny_mesh.instances().find(builtin.is_fixed))[:] = 1
    bunny_slot, _ = bunny.geometries().create(bunny_mesh)

    engine, world = _init_world(uipc, scene, backend, workspace)
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        abd_slots={"bunny": bunny_slot},
        vertex_slots={"cloth": cloth_slot},
        metadata={
            "stretch_young": stretch_young,
            "bending_young": bending_young,
            "cloth_offset": cloth_offset.tolist(),
            "cloth_rest": cloth_rest,
            "cloth_faces": cloth_faces,
            "bunny_surface_verts": bunny_surface_verts,
        },
    )


def _build_screw_and_nut(uipc: Any, workspace: Path, backend: str, samples_root: Path, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import Animation, Vector3, builtin, view
    from uipc.constitution import AffineBodyConstitution, RotatingMotor
    from uipc.core import Scene
    from uipc.geometry import SimplicialComplexIO, label_surface
    from uipc.unit import MPa

    spec = UIPC_SCENES["screw_and_nut"]
    motor_rot_vel = float(overrides.get("motor_rot_vel", -np.pi))

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["contact"]["d_hat"] = 0.02
    config["contact"]["friction"]["enable"] = False
    config["gravity"] = [[0.0], [0.0], [0.0]]
    scene = Scene(config)
    scene.contact_tabular().default_model(0.0, 1e9)

    mesh_dir = samples_root / "assets" / "sim_data" / "trimesh" / "screw-and-nut"
    io = SimplicialComplexIO()
    abd = AffineBodyConstitution()
    rm = RotatingMotor()

    screw_obj = scene.objects().create("screw")
    screw_mesh = io.read(str(mesh_dir / "screw-big-2.obj"))
    label_surface(screw_mesh)
    abd.apply_to(screw_mesh, 100 * MPa)
    rm.apply_to(screw_mesh, 100.0, motor_axis=Vector3.UnitY(), motor_rot_vel=motor_rot_vel)
    screw_slot, _ = screw_obj.geometries().create(screw_mesh)

    def screw_animation(info: Animation.UpdateInfo) -> None:
        geo = info.geo_slots()[0].geometry()
        view(geo.instances().find(builtin.is_constrained))[0] = 1
        RotatingMotor.animate(geo, info.dt())

    scene.animator().insert(screw_obj, screw_animation)

    nut_obj = scene.objects().create("nut")
    nut_mesh = io.read(str(mesh_dir / "nut-big-2.obj"))
    label_surface(nut_mesh)
    abd.apply_to(nut_mesh, 100 * MPa)
    view(nut_mesh.instances().find(builtin.is_fixed))[:] = 1
    nut_slot, _ = nut_obj.geometries().create(nut_mesh)

    engine, world = _init_world(uipc, scene, backend, workspace)
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        abd_slots={"screw": screw_slot, "nut": nut_slot},
        metadata={"motor_rot_vel": motor_rot_vel},
    )


def _build_abd_fem_cube_stack(uipc: Any, workspace: Path, backend: str, samples_root: Path, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import Transform, Vector3
    from uipc.constitution import AffineBodyConstitution, ElasticModuli, StableNeoHookean
    from uipc.core import Scene
    from uipc.geometry import SimplicialComplexIO, flip_inward_triangles, ground, label_surface, label_triangle_orient
    from uipc.unit import MPa

    spec = UIPC_SCENES["abd_fem_cube_stack"]
    count = int(overrides.get("count", 4))
    count_y = int(overrides.get("count_y", 4))
    fem_young = float(overrides.get("fem_young", 1e4))
    friction = float(overrides.get("friction", 0.2))
    drop_height_offset = float(overrides.get("drop_height_offset", 0.0))
    cube_jitter = overrides.get("cube_jitter_xyz")
    n_total_cubes = 2 * count_y * count * count
    if cube_jitter is not None:
        cube_jitter = np.asarray(cube_jitter, dtype=np.float64).reshape(n_total_cubes, 3)
    dist = 0.2
    scale = 0.4
    fem_top = 0.8 + drop_height_offset
    abd_top = 0.6 + drop_height_offset

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["gravity"] = [[0.0], [-9.8], [0.0]]
    config["contact"]["d_hat_relative"] = 1e-3
    config["newton"]["velocity_tol_relative"] = 1e-2
    config["contact"]["eps_velocity_relative"] = 1e-2
    config["linear_system"]["tol_rate"] = 1e-4
    config["newton"]["transrate_tol"] = 10
    config["newton"]["semi_implicit"]["enable"] = 1
    config["newton"]["semi_implicit"]["beta_tol"] = 1e-2
    config["newton"]["semi_implicit"]["K_min"] = 6
    scene = Scene(config)
    scene.contact_tabular().default_model(friction, 1e8)
    default_contact = scene.contact_tabular().default_element()

    abd = AffineBodyConstitution()
    snh = StableNeoHookean()
    cube_path = str(samples_root / "assets" / "sim_data" / "tetmesh" / "stiff_cube.msh")

    abd_slots: dict[str, Any] = {}
    vertex_slots: dict[str, Any] = {}
    abd_rest_centroids: list[list[float]] = []
    idx_fem = 0
    idx_abd = 0
    cube_idx = 0
    for k in range(count_y):
        for i in range(count):
            for j in range(count):
                x0 = i * dist - dist * (count - 1) / 2.0
                z0 = j * dist - dist * (count - 1) / 2.0
                for kind, y0 in (("fem", fem_top - 2 * dist * k), ("abd", abd_top - 2 * dist * k)):
                    dx, dy, dz = (0.0, 0.0, 0.0) if cube_jitter is None else cube_jitter[cube_idx].tolist()
                    cube_idx += 1
                    t = Transform.Identity()
                    t.translate(Vector3.Values([x0 + dx, y0 + dy, z0 + dz]))
                    t.scale(scale)
                    mesh = SimplicialComplexIO(t).read(cube_path)
                    label_surface(mesh)
                    label_triangle_orient(mesh)
                    mesh = flip_inward_triangles(mesh)
                    if kind == "abd":
                        abd.apply_to(mesh, 100 * MPa, 1e3)
                        rest_c = np.asarray(mesh.positions().view(), dtype=np.float64).reshape(-1, 3).mean(axis=0)
                        abd_rest_centroids.append(rest_c.tolist())
                    else:
                        snh.apply_to(mesh, ElasticModuli.youngs_poisson(fem_young, 0.49), 1e3)
                    default_contact.apply_to(mesh)
                    obj = scene.objects().create(f"{kind}_cube_{k}_{i}_{j}")
                    slot, _ = obj.geometries().create(mesh)
                    if kind == "abd":
                        abd_slots[f"abd_{idx_abd}"] = slot
                        idx_abd += 1
                    else:
                        vertex_slots[f"fem_{idx_fem}"] = slot
                        idx_fem += 1

    ground_obj = scene.objects().create("ground")
    ground_obj.geometries().create(ground(-1.0))

    engine, world = _init_world(uipc, scene, backend, workspace)
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        abd_slots=abd_slots,
        vertex_slots=vertex_slots,
        metadata={
            "count": count,
            "count_y": count_y,
            "num_fem_cubes": idx_fem,
            "num_abd_cubes": idx_abd,
            "fem_young": fem_young,
            "friction": friction,
            "drop_height_offset": drop_height_offset,
            "abd_rest_centroids": abd_rest_centroids,
        },
    )


def _apply_hand_abd(controller: Any, urdf_file: Path) -> dict[str, Any]:
    from uipc.constitution import AffineBodyConstitution
    from uipc.geometry import affine_body
    from uipc.unit import MPa

    robot = ET.parse(urdf_file).getroot()
    abd = AffineBodyConstitution()
    stiffness, density = 100 * MPa, 5e3
    links: dict[str, Any] = {}
    for slot in controller.links():
        geo = slot.geometry()
        name = geo.meta().find("urdf/name").view()[0]
        links[name] = slot
        if name not in ("thumb_dip", "thumb_fingertip"):
            abd.apply_to(geo, stiffness, mass_density=density)
            continue
        inertial = robot.find(f"link[@name='{name}']/inertial")
        if inertial is None:
            raise ValueError(f"Missing inertial element for link {name!r} in {urdf_file}")
        mass = float(inertial.find("mass").attrib["value"])
        origin = inertial.find("origin").attrib
        center = np.fromstring(origin["xyz"], sep=" ")
        rpy = np.fromstring(origin["rpy"], sep=" ")
        rotation = _rpy_matrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        tensor = inertial.find("inertia").attrib
        inertia = np.array(
            [[float(tensor[k]) for k in row] for row in (("ixx", "ixy", "ixz"), ("ixy", "iyy", "iyz"), ("ixz", "iyz", "izz"))],
            dtype=np.float64,
        )
        matrix = affine_body.from_rigid_body(mass, center, rotation @ inertia @ rotation.T)
        abd.apply_to(geo, stiffness, mass=matrix, volume=mass / density)
    return links


def _build_robot_hand_grasp_apple(uipc: Any, workspace: Path, backend: str, samples_root: Path, overrides: dict[str, Any]) -> UipcSceneHandle:
    from uipc import Animation, Transform, Vector3, builtin, view
    from uipc.constitution import AffineBodyConstitution, SoftTransformConstraint
    from uipc.core import Scene
    from uipc.geometry import UrdfIO, flip_inward_triangles, ground, label_surface, label_triangle_orient, tetmesh
    from uipc.unit import MPa

    spec = UIPC_SCENES["robot_hand_grasp_apple"]
    hand_friction = float(overrides.get("hand_friction", 0.8))
    apple_radii_scale = float(overrides.get("apple_radii_scale", 1.0))
    apple_density = float(overrides.get("apple_density", 820.0))
    apple_radii = APPLE_RADII * apple_radii_scale
    apple_base = np.array([0.0, apple_radii[1] + 0.001, 0.0], dtype=np.float64)
    apple_dest_base = np.array([0.45, apple_radii[1] + 0.001, 0.0], dtype=np.float64)
    apple_offset = np.asarray(overrides.get("apple_offset", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    hand_root_offset = np.asarray(overrides.get("hand_root_offset", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    apple_start = apple_base + apple_offset
    apple_dest = apple_dest_base + apple_offset

    config = Scene.default_config()
    config["dt"] = spec.dt
    config["gravity"] = [[0.0], [-9.81], [0.0]]
    config["contact"]["constitution"] = "ipc"
    config["contact"]["d_hat"] = 1e-3
    config["sanity_check"]["enable"] = 0
    config["extras"]["strict_mode"]["enable"] = 1
    config["newton"]["velocity_tol"] = 1e-2
    config["newton"]["velocity_tol_relative"] = 0.0
    config["linear_system"]["tol_rate"] = 1e-6
    config["line_search"]["max_iter"] = 32
    scene = Scene(config)

    tabular = scene.contact_tabular()
    tabular.default_model(0.45, 1e9)
    default_contact = tabular.default_element()
    hand_contact = tabular.create("robot_hand")
    tabular.insert(hand_contact, hand_contact, 0.0, 0.0, False)
    tabular.insert(hand_contact, default_contact, hand_friction, 1e9, True)

    urdf_file = samples_root / "assets" / "sim_data" / "urdf" / "robot_hand" / "robot_hand.urdf"
    plan_file = samples_root / "examples" / "forward" / "52_robot_hand_grasp_apple" / "grasp_plan.json"
    if not urdf_file.is_file() or not plan_file.is_file():
        raise FileNotFoundError(f"Missing robot hand URDF ({urdf_file}) or grasp_plan.json ({plan_file})")

    hand = scene.objects().create("robot_hand")
    urdf_cfg = UrdfIO.default_config()
    urdf_cfg["load_visual_mesh"] = False
    controller = UrdfIO(urdf_cfg).read(hand, str(urdf_file))
    links = _apply_hand_abd(controller, urdf_file)
    drive = SoftTransformConstraint()
    for slot in links.values():
        geo = slot.geometry()
        view(geo.instances().find(builtin.is_dynamic))[:] = 0
        drive.apply_to(geo, np.array([1e4, 1e4]))
        view(geo.instances().find(builtin.is_constrained))[:] = 1
        hand_contact.apply_to(geo)

    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    open_q = {k: float(v) for k, v in plan["open"].items()}
    closed_q = {k: float(v) for k, v in plan["closed"].items()}
    grasp_blender = np.asarray(plan["grasp_center_blender"], dtype=np.float64)
    contact_root = HAND_BASIS.T @ apple_start - grasp_blender + hand_root_offset
    dest_root = HAND_BASIS.T @ apple_dest - grasp_blender + hand_root_offset
    stages = (
        (1, contact_root + [0.0, 0.25, 0.28], open_q),
        (50, contact_root + [0.0, 0.25, 0.28], open_q),
        (110, contact_root + [0.0, 0.0, 0.13], open_q),
        (150, contact_root, open_q),
        (195, contact_root, closed_q),
        (250, contact_root + [0.0, 0.0, 0.22], closed_q),
        (325, dest_root + [0.0, 0.0, 0.22], closed_q),
        (380, dest_root, closed_q),
        (420, dest_root, open_q),
        (465, dest_root + [0.0, 0.0, 0.22], open_q),
        (500, dest_root + [0.0, 0.20, 0.25], open_q),
    )

    def sample_stage(frame: float) -> tuple[np.ndarray, dict[str, float]]:
        if frame <= stages[0][0]:
            return stages[0][1], stages[0][2]
        for left, right in zip(stages, stages[1:], strict=False):
            if frame <= right[0]:
                t = float(np.clip((frame - left[0]) / (right[0] - left[0]), 0.0, 1.0))
                t = t * t * (3.0 - 2.0 * t)
                root = (1.0 - t) * left[1] + t * right[1]
                angles = {k: (1.0 - t) * left[2][k] + t * right[2][k] for k in open_q}
                return root, angles
        return stages[-1][1], stages[-1][2]

    def apply_target(frame: float, attr: Any) -> None:
        root, angles = sample_stage(frame)
        controller.move_root(root, np.zeros(3))
        for jname, angle in angles.items():
            controller.rotate_to(jname, angle)
        controller.apply_to(attr=attr)

    def animate(info: Animation.UpdateInfo) -> None:
        apply_target(1.0 + info.frame() / spec.substeps_per_frame, builtin.aim_transform)

    apply_target(1.0, builtin.transform)
    apply_target(1.0, builtin.aim_transform)
    scene.animator().insert(hand, animate)

    positions, cells = make_icosphere_tetmesh(radii=apple_radii, subdivisions=2)
    apple_mesh = tetmesh(positions, cells)
    label_surface(apple_mesh)
    label_triangle_orient(apple_mesh)
    apple_mesh = flip_inward_triangles(apple_mesh)
    AffineBodyConstitution().apply_to(apple_mesh, 100 * MPa, mass_density=apple_density)
    default_contact.apply_to(apple_mesh)
    t_apple = Transform.Identity()
    t_apple.translate(Vector3.Values(apple_start.tolist()))
    view(apple_mesh.transforms())[0] = t_apple.matrix()
    apple_obj = scene.objects().create("apple")
    apple_slot, _ = apple_obj.geometries().create(apple_mesh)

    table = scene.objects().create("table")
    table_mesh = ground(0.0)
    default_contact.apply_to(table_mesh)
    table.geometries().create(table_mesh)

    engine, world = _init_world(uipc, scene, backend, workspace)
    abd_slots = {name: links[name] for name in sorted(links)}
    abd_slots["apple"] = apple_slot
    return UipcSceneHandle(
        spec=spec,
        backend=backend,
        workspace=workspace,
        engine=engine,
        world=world,
        scene=scene,
        abd_slots=abd_slots,
        metadata={
            "link_names": sorted(links),
            "hand_friction": hand_friction,
            "apple_radii_scale": apple_radii_scale,
            "apple_density": apple_density,
            "apple_radii": apple_radii.tolist(),
            "apple_start": apple_start.tolist(),
            "apple_destination": apple_dest.tolist(),
        },
    )


def build_uipc_scene(
    name: str,
    *,
    workspace: str | Path,
    backend: str = "cuda",
    samples_root: str | Path | None = None,
    **overrides: Any,
) -> UipcSceneHandle:
    """Build and initialize one of :data:`UIPC_SCENES` headlessly."""
    if name not in UIPC_SCENES:
        raise ValueError(f"Unknown libuipc scene {name!r}; expected one of {sorted(UIPC_SCENES)}")
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported libuipc backend {backend!r}; expected one of {VALID_BACKENDS}")
    unknown_keys = set(overrides) - ALLOWED_OVERRIDES[name]
    if unknown_keys:
        raise ValueError(
            f"Unknown override keys for scene {name!r}: {sorted(unknown_keys)}; allowed: {sorted(ALLOWED_OVERRIDES[name])}"
        )
    if backend == "cuda":
        require_single_cuda_device(f"build_uipc_scene({name!r}, backend='cuda')")

    uipc = require_uipc(f"ndm_gym.sim.uipc.build_uipc_scene({name!r})")
    uipc.Logger.set_level(uipc.Logger.Level.Warn)
    ws = Path(workspace).expanduser().resolve()
    spec = UIPC_SCENES[name]

    if not spec.requires_samples_assets:
        if name == "kirchhoff_rod_bending":
            return _build_kirchhoff_rod_bending(uipc, ws, backend, overrides)
        if name == "anisotropic_cloth":
            return _build_anisotropic_cloth(uipc, ws, backend, overrides)
        raise AssertionError(f"Unhandled procedural scene {name!r}")

    root = default_samples_root(samples_root)
    if name == "bunny_cloth":
        return _build_bunny_cloth(uipc, ws, backend, root, overrides)
    if name == "screw_and_nut":
        return _build_screw_and_nut(uipc, ws, backend, root, overrides)
    if name == "abd_fem_cube_stack":
        return _build_abd_fem_cube_stack(uipc, ws, backend, root, overrides)
    if name == "robot_hand_grasp_apple":
        return _build_robot_hand_grasp_apple(uipc, ws, backend, root, overrides)
    raise AssertionError(f"Unhandled asset-backed scene {name!r}")


def step_and_record(handle: UipcSceneHandle, frames: int | None = None) -> dict[str, Any]:
    """Run ``frames`` headless frames, verify finite states, and return trajectory arrays plus per-frame wall times."""
    n_frames = handle.spec.default_frames if frames is None else int(frames)
    if n_frames < 1:
        raise ValueError(f"frames must be >= 1, got {n_frames}")

    snaps: list[dict[str, np.ndarray]] = []
    frame_ms: list[float] = []
    init_snap = handle.snapshot()
    check_state_finite(init_snap)
    snaps.append(init_snap)

    for _ in range(n_frames):
        dt_ms = handle.step()
        snap = handle.snapshot()
        check_state_finite(snap)
        snaps.append(snap)
        frame_ms.append(dt_ms)

    result: dict[str, Any] = {
        "scene": handle.spec.name,
        "sample_id": handle.spec.sample_id,
        "backend": handle.backend,
        "frames": n_frames,
        "dt": handle.spec.dt,
        "substeps_per_frame": handle.spec.substeps_per_frame,
        "frame_ms": np.asarray(frame_ms, dtype=np.float64),
        "metadata": handle.metadata,
    }
    for key in init_snap:
        result[key] = np.stack([s[key] for s in snaps], axis=0)
    return result
