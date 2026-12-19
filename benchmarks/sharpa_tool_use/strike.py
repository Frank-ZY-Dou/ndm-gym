"""The hammer's strikes on the nail, measured in MuJoCo.

A control step's impulse is the time integral of the normal contact force between the tool and the nail over the step's
physics substeps. A strike starts at the first control step with impulse after a step without; its impulse is the sum
over its first ``STRIKE_WINDOW`` control steps (33 ms at 60 Hz), which covers a rigid impact and leaves out the weight of
a head left resting on the nail. A strike goal counts as struck when a strike between the goals before and after it
delivered at least ``J_min``.
"""

from __future__ import annotations

import mujoco
import numpy as np

STRIKE_WINDOW = 2  # control steps
J_MIN_SPEED = 1.0  # m/s: J_min is the tool's mass times this speed


def tool_geoms(model: mujoco.MjModel) -> np.ndarray:
    return np.flatnonzero(model.geom_bodyid == model.body("tool").id)


def nail_force(model: mujoco.MjModel, data: mujoco.MjData, tool: np.ndarray, nail: int) -> float:
    """The normal force between the tool and the nail (N), summed over their contacts."""
    total, f = 0.0, np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 == nail and c.geom2 in tool) or (c.geom2 == nail and c.geom1 in tool):
            mujoco.mj_contactForce(model, data, i, f)
            total += f[0]
    return total


class Strikes:
    """Strikes from the impulse of each control step, in the order they happen."""

    def __init__(self, window: int = STRIKE_WINDOW):
        self.window = window
        self.strikes: list[dict] = []  # {"step", "impulse"}
        self._steps_in_contact = 0

    def update(self, step: int, impulse: float) -> None:
        if impulse <= 0.0:
            self._steps_in_contact = 0
            return
        if self._steps_in_contact == 0:
            self.strikes.append({"step": step, "impulse": 0.0})
        if self._steps_in_contact < self.window:
            self.strikes[-1]["impulse"] += impulse
        self._steps_in_contact += 1

    def largest_between(self, start: int, end: int) -> float:
        """The largest strike impulse among strikes that start in [start, end]."""
        return max((s["impulse"] for s in self.strikes if start <= s["step"] <= end), default=0.0)
