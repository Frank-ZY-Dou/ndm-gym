"""The hammer's strikes on the nail, measured in MuJoCo.

A control step's impulse is the time integral of the normal contact force between the tool and the nail over the step's
physics substeps. A strike starts at the first control step with impulse after a step without. Its impulse is the sum
over its first ``STRIKE_WINDOW`` control steps (33 ms at 60 Hz), and its speed is the downward speed of the tool's
striking point at the start of that first step. A strike counts when its speed is at least ``V_MIN`` and its impulse at
least ``J_min``, the tool's mass times ``J_MIN_SPEED``. The speed is the tool's own motion, so an arm pushing a slow head
into the nail does not make a strike, however large the impulse it presses through the grasp. A strike goal is struck
when a counting strike starts between the goals before and after it.
"""

from __future__ import annotations

import mujoco
import numpy as np

STRIKE_WINDOW = 2  # control steps
J_MIN_SPEED = 1.0  # m/s: J_min is the tool's mass times this speed
V_MIN = 1.0  # m/s: the striking point's least downward speed when it meets the nail


def tool_geoms(model: mujoco.MjModel) -> np.ndarray:
    return np.flatnonzero(model.geom_bodyid == model.body("tool").id)


def j_min(model: mujoco.MjModel) -> float:
    return float(model.body_mass[model.body("tool").id]) * J_MIN_SPEED


def nail_force(model: mujoco.MjModel, data: mujoco.MjData, tool: np.ndarray, nail: int) -> float:
    """The normal force between the tool and the nail (N), summed over their contacts."""
    total, f = 0.0, np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 == nail and c.geom2 in tool) or (c.geom2 == nail and c.geom1 in tool):
            mujoco.mj_contactForce(model, data, i, f)
            total += f[0]
    return total


def striking_point(model: mujoco.MjModel, goal_poses: list[np.ndarray]) -> np.ndarray:
    """The tool's point nearest the nail over the given poses (x, y, z, qw, qx, qy, qz), in the tool's frame."""
    data = mujoco.MjData(model)
    q, body, nail = model.joint("tool_free").qposadr[0], model.body("tool").id, model.geom("nail").id
    best, point = np.inf, None
    for pose in goal_poses:
        data.qpos[q : q + 7] = pose
        mujoco.mj_forward(model, data)
        for g in tool_geoms(model):
            fromto = np.zeros(6)
            d = mujoco.mj_geomDistance(model, data, int(g), nail, 1.0, fromto)
            if d < best:
                best, point = d, data.xmat[body].reshape(3, 3).T @ (fromto[:3] - data.xpos[body])
    return point


def speed_down(model: mujoco.MjModel, data: mujoco.MjData, point_local: np.ndarray) -> float:
    """The downward speed of a point fixed in the tool (m/s), from the tool's motion."""
    body = model.body("tool").id
    vel = np.zeros(6)  # angular, then linear, at the body's origin, in the world frame
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
    r = data.xmat[body].reshape(3, 3) @ point_local
    return float(-(vel[3:] + np.cross(vel[:3], r))[2])


class Strikes:
    """Strikes from the impulse of each control step and the speed before it, in the order they happen."""

    def __init__(self, window: int = STRIKE_WINDOW):
        self.window = window
        self.strikes: list[dict] = []  # {"step", "impulse", "speed"}
        self._steps_in_contact = 0

    def update(self, step: int, impulse: float, speed: float = 0.0) -> None:
        """``speed``: the striking point's downward speed at the start of the step."""
        if impulse <= 0.0:
            self._steps_in_contact = 0
            return
        if self._steps_in_contact == 0:
            self.strikes.append({"step": step, "impulse": 0.0, "speed": float(speed)})
        if self._steps_in_contact < self.window:
            self.strikes[-1]["impulse"] += float(impulse)
        self._steps_in_contact += 1

    def largest_between(self, start: int, end: int) -> float:
        """The largest strike impulse among strikes that start in [start, end], whatever their speed."""
        return max((s["impulse"] for s in self.strikes if start <= s["step"] <= end), default=0.0)

    def struck_between(self, start: int, end: int, j_min: float, v_min: float = V_MIN) -> bool:
        """Whether a strike that starts in [start, end] is at least v_min fast and j_min strong."""
        return any(start <= s["step"] <= end and s["speed"] >= v_min and s["impulse"] >= j_min for s in self.strikes)
