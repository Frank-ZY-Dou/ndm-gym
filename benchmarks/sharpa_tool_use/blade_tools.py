"""Saw and Cut's tools, workpieces and goal sequences (README, "Saw and Cut").

    python benchmarks/sharpa_tool_use/blade_tools.py --out data/sharpa_tool_use/trajectories

Grasp to Act (arXiv:2602.20466) releases no tool models, so the two tools are built here from boxes, to the sizes and
masses the paper gives:

- the saw: a 26 cm blade and a closed loop handle that the fingers go through, 365 g;
- the knife: an 8-inch (20.3 cm) blade and a plastic handle, 155 g.

Each tool's frame has x along the blade toward its tip, y from the edge to the spine (the edge is on the -y side) and z
across the blade. The origin is at the blade's centre, so the keypoints that the goals compare follow the blade. Each
part's mass is set, and MuJoCo computes the inertia from the parts. The blade's edge is a capsule of radius EDGE_R below
the blade's box, for its contacts: the edge sinks up to about 2 mm into the workpiece under a 10 N press (MuJoCo's soft
contacts), and an edge thinner than that is resolved through the nearest face of the workpiece, which near the panel's
end is its end face, pushing the saw along the stroke; on the round cucumber a thin box goes through. The edge is thicker
than the blade (1.5 mm and 2 mm) for this.

The workpieces are fixed geometry on SimToolReal's table without the nail. The material is not simulated (README): the
blade presses on the workpiece's surface, and the cut depth will be a task variable.

- Saw: a panel standing on edge, 4 cm thick (PANEL_THICK), 22 cm long and 10 cm tall. Its top edge is the cut line.
  Grasp to Act saws 12.7 mm drywall; the panel is thicker so that the blade has room on its top edge.
- Cut: a cucumber, a capsule 4 cm across and 20 cm long, lying on a cutting board. The cut is 5 cm from its end.

The workpieces' friction is a first choice (0.3), and their geom priority makes it the contact's. The resistance to the
stroke is to be the task's force (README, "What the task does to the tool").

The goals. The tool starts lying flat on the table beside the workpiece, with its handle toward the robot. It is lifted,
turned upright with the edge down, brought above the cut line, and lowered until the edge is on it. It then strokes
forward (away from the robot) and back along the cut line: 12 strokes for the saw, 16 for the knife, as in Grasp to Act.
Goals are spaced at most GOAL_STEP apart in position and GOAL_TURN in rotation. The file has DexToolBench's format
(``start_pose`` and ``goals``, each x, y, z, qx, qy, qz, qw), plus ``contact_goals``: the goals with the edge on the cut
line.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TABLE_POS, TABLE_TOP = (0.0, 0.0, 0.38), (0.2375, 0.2, 0.15)  # build_scene's: the table's centre and its top's half sizes
TABLE_Z = TABLE_POS[2] + TABLE_TOP[2]  # the table's top (m)
GOAL_STEP, GOAL_TURN = 0.035, 20.0  # the largest step between goals (m, degrees)
LIFT, ABOVE = 0.10, 0.06  # the lift from the table, and the height above the cut line before lowering (m)
TOOL_RGBA, WORK_RGBA = (0.95, 0.55, 0.1, 1.0), (0.85, 0.85, 0.8, 1.0)
WORK_FRICTION = (0.3, 0.005, 0.0001)

# lying: x along world -y (the handle toward the robot), y along world +x, z up; upright: turned 90 degrees about x, the edge down
LYING = Rotation.from_matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
UPRIGHT = LYING * Rotation.from_euler("x", 90, degrees=True)


@dataclass(frozen=True)
class Part:
    name: str
    pos: tuple[float, float, float]  # the part's centre in the tool's frame (m)
    half: tuple[float, float, float]  # its half sizes (m); a capsule along x: (half length, radius, radius)
    mass: float  # kg
    capsule: bool = False


def blade(half_length: float, y_lo: float, y_hi: float, half_thick: float, mass: float) -> tuple[Part, Part]:
    """A blade from its edge at ``y_lo`` to its spine at ``y_hi``: the edge's capsule (5% of the mass) and the box from
    the capsule's top, which only the capsule's contact reaches."""
    r = EDGE_R
    return (
        Part("edge", (0.0, y_lo + r, 0.0), (half_length, r, r), 0.05 * mass, capsule=True),
        Part("blade", (0.0, (y_lo + 2 * r + y_hi) / 2, 0.0), (half_length, (y_hi - y_lo - 2 * r) / 2, half_thick), 0.95 * mass),
    )


@dataclass(frozen=True)
class WorkGeom:
    name: str
    type: str  # "box" or "capsule"
    pos: tuple[float, float, float]  # in the world (m)
    size: tuple[float, ...]  # box: half sizes; capsule: radius and half length
    rgba: tuple[float, float, float, float]
    axis: str = "x"  # a capsule's axis in the world


@dataclass(frozen=True)
class BladeTool:
    task: str
    parts: tuple[Part, ...]
    work: tuple[WorkGeom, ...]
    start_xy: tuple[float, float]  # the origin's position, lying on the table
    cut: tuple[float, float, float]  # the cut line's centre (x, y) and the workpiece's top there (z)
    stroke: float  # half the stroke's length along world y (m)
    strokes: int

    @property
    def mass(self) -> float:
        return sum(p.mass for p in self.parts)

    @property
    def edge(self) -> float:
        """The edge's y in the tool's frame: the lowest point of the blade."""
        return min(p.pos[1] - p.half[1] for p in self.parts)

    @property
    def thickness(self) -> float:
        """Half the tool's largest thickness (z): the origin's height above the table, lying."""
        return max(p.half[2] for p in self.parts)


BAR = 0.009  # half the width of the saw handle's bars
EDGE_R = 0.002  # the radius of the blades' edge capsules (m)
PANEL_THICK = 0.04  # the saw's panel (m)
SAW = BladeTool(
    task="saw",
    parts=(
        *blade(0.13, -0.0375, 0.0375, 0.00075, 0.160),
        # the loop from the blade's mid-height up, so that its lower bar clears the panel at the forward stroke's end
        Part("handle_front", (-0.139, 0.0575, 0.0), (BAR, 0.0575, 0.012), 0.05125),
        Part("handle_grip", (-0.236, 0.0575, 0.0), (BAR, 0.0575, 0.012), 0.05125),
        Part("handle_top", (-0.1875, 0.106, 0.0), (0.0575, BAR, 0.012), 0.05125),
        Part("handle_bottom", (-0.1875, 0.009, 0.0), (0.0575, BAR, 0.012), 0.05125),
    ),
    work=(WorkGeom("workpiece", "box", (-0.10, 0.0, TABLE_Z + 0.05), (PANEL_THICK / 2, 0.11, 0.05), WORK_RGBA),),
    start_xy=(0.10, -0.06),
    cut=(-0.10, 0.0, TABLE_Z + 0.10),
    stroke=0.07,
    strokes=12,
)
KNIFE = BladeTool(
    task="cut",
    parts=(
        *blade(0.1015, -0.02, 0.02, 0.001, 0.085),
        Part("handle", (-0.1615, 0.006, 0.0), (0.06, 0.012, 0.01), 0.070),
    ),
    work=(
        WorkGeom("board", "box", (-0.12, 0.0, TABLE_Z + 0.0075), (0.11, 0.08, 0.0075), (0.55, 0.38, 0.22, 1.0)),
        WorkGeom("workpiece", "capsule", (-0.12, 0.0, TABLE_Z + 0.035), (0.02, 0.08), (0.25, 0.55, 0.2, 1.0)),
    ),
    start_xy=(0.11, -0.04),
    cut=(-0.07, 0.0, TABLE_Z + 0.055),
    stroke=0.05,
    strokes=16,
)
BLADE_TOOLS = {"saw": SAW, "knife": KNIFE}


def add_tool(scene: mujoco.MjSpec, tool: BladeTool) -> mujoco.MjsBody:
    """The tool's body ``tool``, with its free joint ``tool_free`` and its parts' geoms ``tool_<part>``."""
    body = scene.worldbody.add_body(name="tool")
    body.add_freejoint(name="tool_free")
    for p in tool.parts:
        if p.capsule:
            g = body.add_geom(name=f"tool_{p.name}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=list(p.pos), size=[p.half[1], p.half[0], 0])
            g.quat = [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]  # its axis along the tool's x
        else:
            g = body.add_geom(name=f"tool_{p.name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(p.pos), size=list(p.half))
        g.mass, g.rgba = p.mass, list(TOOL_RGBA)
    return body


def add_work(table_body: mujoco.MjsBody, tool: BladeTool) -> None:
    """The workpiece's geoms, fixed to the table's body; and the cut line, as the custom numeric ``cut_line`` (x, y, z
    of its centre, half its length along world y)."""
    for w in tool.work:
        pos = [w.pos[i] - TABLE_POS[i] for i in range(3)]
        if w.type == "box":
            g = table_body.add_geom(name=w.name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=list(w.size))
        else:  # a capsule along world x or y
            g = table_body.add_geom(name=w.name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, pos=pos, size=[w.size[0], w.size[1], 0])
            g.quat = [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0] if w.axis == "x" else [np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0]
        g.rgba, g.friction, g.priority = list(w.rgba), list(WORK_FRICTION), 1


def pose(p, r: Rotation) -> list[float]:
    """x, y, z, qx, qy, qz, qw: DexToolBench's goal format."""
    return [float(x) for x in (*p, *r.as_quat())]


def goals(tool: BladeTool) -> dict:
    """The start pose, the goals and the contact goals (the module's docstring)."""
    x0, y0 = tool.start_xy
    start = (np.array([x0, y0, TABLE_Z + tool.thickness]), LYING)
    cx, cy, ctop = tool.cut
    on = ctop - tool.edge  # the origin's height with the edge on the cut line
    back, fwd = cy + tool.stroke, cy - tool.stroke  # the stroke's ends: toward the robot, and away from it
    lifted = (start[0] + [0.0, 0.0, LIFT], LYING * Rotation.from_euler("x", 30, degrees=True))
    above = (np.array([cx, back, on + ABOVE]), UPRIGHT)
    waypoints, contact = [lifted, above, (np.array([cx, back, on]), UPRIGHT)], []
    for _ in range(tool.strokes):
        waypoints += [(np.array([cx, fwd, on]), UPRIGHT), (np.array([cx, back, on]), UPRIGHT)]
    out, prev = [], start
    for i, (p, r) in enumerate(waypoints):
        turn = np.degrees((prev[1].inv() * r).magnitude())
        n = max(1, int(np.ceil(max(np.linalg.norm(p - prev[0]) / GOAL_STEP, turn / GOAL_TURN) - 1e-9)))
        slerp = Slerp([0, 1], Rotation.concatenate([prev[1], r]))
        for k in range(1, n + 1):
            out.append(pose(prev[0] + (p - prev[0]) * k / n, slerp(k / n)))
            if i > 2 or (i == 2 and k == n):  # from the lowering's end: the edge on the cut line
                contact.append(len(out) - 1)
        prev = (p, r)
    return {"start_pose": pose(*start), "goals": out, "contact_goals": contact, "strokes": tool.strokes,
            "stroke_m": 2 * tool.stroke, "tool_mass_kg": tool.mass}  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="writes <out>/<tool>/<task>.json")
    a = p.parse_args()
    for name, tool in BLADE_TOOLS.items():
        g = goals(tool)
        path = os.path.join(a.out, name, f"{tool.task}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(g, f, indent=1)
        print(f"{path}: {len(g['goals'])} goals, {len(g['contact_goals'])} on the cut line, {tool.mass * 1000:.0f} g")


if __name__ == "__main__":
    main()
