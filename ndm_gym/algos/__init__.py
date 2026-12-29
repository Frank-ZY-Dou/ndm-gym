"""Learning algorithms on the shared pipeline, selected by ``--algo``."""

from .supermimic import SuperMimic
from .supertrack import SuperTrack
from .wuji_reorientation_algos import ALGO as WUJI_ALGO, LEGACY_HORIZONS, WUJI_REORIENTATION_ALGOS
from ..tasks.wuji_reorientation import TASK as WUJI_REORIENTATION_TASK

ALGOS = {"supermimic": SuperMimic, "supertrack": SuperTrack}


def world_model_from_args(a: dict):
    """The (untrained) world model a run with training arguments ``a`` (a checkpoint's ``args``) builds."""
    algo = a["algo"]
    if algo in LEGACY_HORIZONS:
        algo = WUJI_ALGO
    if algo in WUJI_REORIENTATION_ALGOS:
        if a.get("task") != WUJI_REORIENTATION_TASK:
            raise ValueError(f"{algo} requires task {WUJI_REORIENTATION_TASK}")
        return WUJI_REORIENTATION_ALGOS[algo].world_model_cls(a)
    return ALGOS[algo].world_model_cls(a)

# Native articulated Door has its own state/task contract, like HAND_ALGOS.
from .door import DoorResidual  # noqa: E402

from .door_supertrack import DoorSuperTrack  # noqa: E402
from .door_supermimic import DoorSuperMimic  # noqa: E402

DOOR_ALGOS = {"residual": DoorResidual, "supertrack": DoorSuperTrack, "supermimic": DoorSuperMimic}
