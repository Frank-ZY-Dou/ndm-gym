"""Thin wrappers around unmodified upstream NeDO backends for human-garment and robot-soft-body interaction.

Two Apache-2.0 upstream backends are supported without modifying their solver math:
- ``newton_env``: ``newton_neural.nedo.SolverNeDO`` (two-way rigid/robot <-> soft-body and cloth coupling in Newton),
  paired side-by-side with Newton's classical ``SolverVBD`` on identically constructed models.
- ``standalone``: ``zhojyu/nedo`` (multi-layer human-garment ``JointBody`` + DAT, Franka T-shirt folding, volumetric tets).

Heavy simulator imports happen lazily inside constructors so importing this package never requires CUDA, Newton, or
``newton_neural`` on CPU-only test runners.
"""

from .highres_scenes import (
    HIGHRES_SCENES,
    HighResNedoConfig,
    HighResNedoNewtonEnv,
    HighResQualityMetrics,
    StaticCollider,
    build_highres_newton_scene_model,
    compute_multilayer_inversion,
    evaluate_highres_quality,
)
from .newton_env import (
    NEWTON_SCENES,
    NedoNewtonConfig,
    NedoNewtonEnv,
    NedoStepMetrics,
    compact_surface_mesh,
    default_cloth_grasp_action,
    default_grasp_action,
    extract_tet_surface_faces,
    make_randomized_grasp_policy,
)
from .standalone import NedoStandaloneConfig, NedoStandaloneRunner, StandaloneRollout, export_standalone_npz

__all__ = [
    "HIGHRES_SCENES",
    "NEWTON_SCENES",
    "HighResNedoConfig",
    "HighResNedoNewtonEnv",
    "HighResQualityMetrics",
    "NedoNewtonConfig",
    "NedoNewtonEnv",
    "NedoStandaloneConfig",
    "NedoStandaloneRunner",
    "NedoStepMetrics",
    "StandaloneRollout",
    "StaticCollider",
    "build_highres_newton_scene_model",
    "compact_surface_mesh",
    "compute_multilayer_inversion",
    "default_cloth_grasp_action",
    "default_grasp_action",
    "evaluate_highres_quality",
    "export_standalone_npz",
    "extract_tet_surface_faces",
    "make_randomized_grasp_policy",
]
