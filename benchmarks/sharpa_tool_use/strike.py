"""The hammer's strikes on the nail, measured in MuJoCo.

A control step's impulse is the time integral of the normal contact force between the tool and the nail over the step's
physics substeps. A strike starts at the first control step with impulse after a step without. Its impulse is the sum
over its first ``STRIKE_WINDOW`` control steps (33 ms at 60 Hz), and its speed is the downward speed of the tool's
striking point at the start of that first step. A strike counts when its speed is at least ``V_MIN`` and its impulse at
least ``J_min``, the tool's mass times ``J_MIN_SPEED``. The speed is the tool's own motion, so an arm pushing a slow head
into the nail does not make a strike, however large the impulse it presses through the grasp. A strike goal is struck
when a counting strike starts between the goals before and after it. With strikes required, the goal after a strike goal
waits for its strike: an episode's goals count up to the first strike goal it reached without striking
(``episode_strikes``, which the policy checks and ``ndm_gym.evaluate_sharpa`` both report).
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
    """The downward speed of a point fixed in the tool (m/s), from the tool's free joint: its position and velocity as they
    are now, right after mj_step too, where the body's derived quantities (xmat, cvel) are still those of the step
    before."""
    j = model.joint("tool_free").id
    q, d = model.jnt_qposadr[j], model.jnt_dofadr[j]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, data.qpos[q + 3 : q + 7])
    v, w = data.qvel[d : d + 3], data.qvel[d + 3 : d + 6]  # the frame origin's linear velocity (world), the angular (local)
    return float(-(v + R.reshape(3, 3) @ np.cross(w, point_local))[2])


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


def check_strike_goals(strike_goals) -> None:
    """Two strike goals next to each other would share their spans, and one strike could strike both: refused."""
    g = sorted(strike_goals)
    if any(b - a < 2 for a, b in zip(g, g[1:])):
        raise ValueError(f"strike goals must be at least two goals apart, got {g}")


def strike_goal_spans(goal_steps: list[int], steps: int, strike_goals) -> dict[int, tuple[int, int]]:
    """For each strike goal that became current, the control steps while it or the goal after it is current: from the
    step after the one that reached the goal before it, to the one that reached the goal after it (or the episode's last
    step). The head may meet the nail just before or just after the strike goal's pose. A step belongs to the goal current
    at its start, as in training (``ndm_gym.tasks.sharpa_tool``). ``goal_steps``: the control step at which each goal was
    reached, counting steps from 1."""
    check_strike_goals(strike_goals)
    return {
        g: (goal_steps[g - 1] + 1 if 0 < g <= len(goal_steps) else 0, goal_steps[g + 1] if g + 1 < len(goal_steps) else steps)
        for g in strike_goals
        if g <= len(goal_steps)
    }


def goals_with_strikes(goals_reached: int, struck: dict[int, bool], strike_goals) -> int:
    """The goals reached when the goal after each strike goal waits for its strike: those up to and including the first
    strike goal reached without being struck."""
    for g in sorted(strike_goals):
        if g < goals_reached and not struck.get(g, False):
            return g + 1
    return goals_reached


def episode_strikes(strikes: Strikes, goal_steps: list[int], steps: int, goals: int, strike_goals, j_min: float,
                    v_min: float = V_MIN) -> dict:  # fmt: skip
    """An episode's strike measures, from its strikes and the steps at which it reached its goals: every strike (step,
    N s, m/s); for each strike goal, the largest strike impulse in its span (whatever the speed) and whether a strike there
    was both v_min fast and j_min strong (``Strikes.struck_between``); the strike goals struck; and the goals reached
    with each strike required, beside DexToolBench's goals reached (``len(goal_steps)``)."""
    spans = strike_goal_spans(goal_steps, steps, strike_goals)
    struck = {g: strikes.struck_between(*span, j_min, v_min) for g, span in spans.items()}
    with_strikes = goals_with_strikes(len(goal_steps), struck, strike_goals)
    return {
        "strikes": [[s["step"], s["impulse"], s["speed"]] for s in strikes.strikes],
        "strike_goal_impulse_Ns": {str(g): strikes.largest_between(*span) for g, span in spans.items()},
        "strike_goal_struck": {str(g): x for g, x in struck.items()},
        "strike_goals_struck": sum(struck.values()),
        "goals_reached_with_strikes": with_strikes,
        "goal_pct_with_strikes": 100.0 * with_strikes / goals,
    }
