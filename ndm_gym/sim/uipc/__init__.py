"""libuipc (``pyuipc``) incremental-potential-contact simulator adapters (see ``docs/libuipc.md``).

``specs`` is pure Python + NumPy (scene catalog, procedural geometry builders, affine-body 12-DOF packing, and metric
helpers) and imports cleanly without ``pyuipc``. ``scenes`` imports ``uipc`` lazily inside its builders via
:func:`require_uipc`, failing loudly with :class:`~ndm_gym.sim.SimulatorNotInstalled` when ``pyuipc`` is absent so that
``ndm_gym`` stays importable without the external IPC runtime.
"""

from .scenes import UipcSceneHandle, build_uipc_scene, default_samples_root, require_single_cuda_device, require_uipc, step_and_record
from .specs import (
    UIPC_SCENES,
    UipcSceneSpec,
    check_state_finite,
    make_icosphere_tetmesh,
    make_rod_line_meshes,
    make_unit_grid,
    pack_affine_transforms,
    unpack_affine_transforms,
)

__all__ = [
    "UIPC_SCENES",
    "UipcSceneHandle",
    "UipcSceneSpec",
    "build_uipc_scene",
    "check_state_finite",
    "default_samples_root",
    "make_icosphere_tetmesh",
    "make_rod_line_meshes",
    "make_unit_grid",
    "pack_affine_transforms",
    "require_single_cuda_device",
    "require_uipc",
    "step_and_record",
    "unpack_affine_transforms",
]
