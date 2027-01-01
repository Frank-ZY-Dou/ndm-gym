"""Saw's and Cut's tools, workpieces and goals (benchmarks/sharpa_tool_use/blade_tools.py), on CPU."""

import importlib.util
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_PATH = Path(__file__).resolve().parents[1] / "benchmarks/sharpa_tool_use/blade_tools.py"
_spec = importlib.util.spec_from_file_location("blade_tools", _PATH)
bt = sys.modules["blade_tools"] = importlib.util.module_from_spec(_spec)  # registered first: its dataclasses look it up
_spec.loader.exec_module(bt)

TOOLS = sorted(bt.BLADE_TOOLS)


def scene(name: str) -> mujoco.MjModel:
    """The tool and its workpiece on a bare table, without the robot."""
    tool = bt.BLADE_TOOLS[name]
    s = mujoco.MjSpec()
    table = s.worldbody.add_body(name="table_body", pos=list(bt.TABLE_POS))
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(bt.TABLE_TOP))
    bt.add_tool(s, tool)
    bt.add_work(table, tool)
    return s.compile()


@pytest.mark.parametrize("name,mass,strokes", [("saw", 0.365, 12), ("knife", 0.155, 16)])
def test_tools_take_grasp_to_acts_masses_and_strokes(name, mass, strokes):
    tool = bt.BLADE_TOOLS[name]
    assert tool.mass == pytest.approx(mass)
    assert tool.strokes == strokes
    m = scene(name)
    assert m.body_mass[m.body("tool").id] == pytest.approx(mass)


@pytest.mark.parametrize("name", TOOLS)
def test_goals_step_lie_and_stroke_on_the_cut_line(name):
    tool = bt.BLADE_TOOLS[name]
    g = bt.goals(tool)
    poses = np.array([g["start_pose"], *g["goals"]])
    steps = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1)
    turns = [np.degrees((Rotation.from_quat(a).inv() * Rotation.from_quat(b)).magnitude()) for a, b in zip(poses[:-1, 3:], poses[1:, 3:])]
    assert steps.max() <= bt.GOAL_STEP + 1e-9 and max(turns) <= bt.GOAL_TURN + 1e-9
    assert g["start_pose"][2] == pytest.approx(bt.TABLE_Z + tool.thickness)
    contact = g["contact_goals"]
    per = (len(contact) - 1) // (2 * tool.strokes)
    assert len(contact) == 1 + 2 * tool.strokes * per and contact == list(range(contact[0], contact[0] + len(contact)))
    assert contact[-1] == len(g["goals"]) - 1
    cx, cy, ctop = tool.cut
    ys = []
    for n in contact:
        x, y, z = g["goals"][n][:3]
        R = Rotation.from_quat(g["goals"][n][3:]).as_matrix()
        assert R[:, 1] == pytest.approx([0, 0, 1], abs=1e-9)  # upright, the edge down
        assert x == pytest.approx(cx) and z + tool.edge == pytest.approx(ctop)
        ys.append(y)
    assert max(ys) == pytest.approx(cy + tool.stroke) and min(ys) == pytest.approx(cy - tool.stroke)
    # forward and back: the stroke's ends alternate, strokes times
    ends = [y for y in ys if abs(abs(y - cy) - tool.stroke) < 1e-9]
    assert len(ends) == 2 * tool.strokes + 1 and all(np.sign(a - cy) != np.sign(b - cy) for a, b in zip(ends, ends[1:]))


@pytest.mark.parametrize("name", TOOLS)
def test_the_edge_touches_the_workpiece_on_the_cut_line_and_the_tool_lies_clear_of_it(name):
    tool = bt.BLADE_TOOLS[name]
    g = bt.goals(tool)
    m = scene(name)
    d = mujoco.MjData(m)
    q = m.joint("tool_free").qposadr[0]
    geoms = np.flatnonzero(m.geom_bodyid == m.body("tool").id)
    work, table = m.geom("workpiece").id, m.geom("table").id

    def gap(pose, other):
        x, y, z, qx, qy, qz, qw = pose
        d.qpos[q : q + 7] = [x, y, z, qw, qx, qy, qz]
        mujoco.mj_forward(m, d)
        return min(mujoco.mj_geomDistance(m, d, int(t), other, 0.5, None) for t in geoms)

    assert gap(g["goals"][g["contact_goals"][0]], work) == pytest.approx(0.0, abs=1e-6)
    assert gap(g["start_pose"], table) == pytest.approx(0.0, abs=1e-6)
    assert gap(g["start_pose"], work) > 0.02
    # only the edge's capsule reaches the cut line
    x, y, z, qx, qy, qz, qw = g["goals"][g["contact_goals"][0]]
    d.qpos[q : q + 7] = [x, y, z, qw, qx, qy, qz]
    mujoco.mj_forward(m, d)
    lowest = min(geoms, key=lambda t: mujoco.mj_geomDistance(m, d, int(t), work, 0.5, None))
    assert m.geom(lowest).name == "tool_edge"
