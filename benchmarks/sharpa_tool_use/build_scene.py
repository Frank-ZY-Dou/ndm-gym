"""Build the MuJoCo scene of the Sharpa tool-use study from a SimToolReal checkout pinned at SIMTOOLREAL_COMMIT.

    python benchmarks/sharpa_tool_use/build_scene.py --simtoolreal <checkout> --tool claw_hammer --out data/sharpa_tool_use

The scene is SimToolReal's (tylerlum/simtoolreal, MIT): the KUKA iiwa14 with the left Sharpa HA4 hand
(``iiwa14_left_sharpa_adjusted_restricted.urdf``, 29 revolute joints), its table with the nail block
(``table_narrow_nail.urdf``; ``--table plain`` gives ``table_narrow.urdf``, the same table without the nail, on which
DexToolBench's evaluations run; ``--table strike`` gives that table with the nail moved under the tool's strikes, below)
and a DexToolBench tool with its CoACD convex decomposition (``<tool>_decomposed.urdf``),
placed as SimToolReal's Isaac Gym environment places them: the robot's base at (0, 0.8, 0), the table's centre at
(0, 0, 0.38). The 29 position servos take SimToolReal's stiffnesses, dampings and efforts
(``isaacgymenvs/tasks/simtoolreal/utils.py``, ``populate_dof_properties``); the hand's joints also take its armatures and
frictions, the arm's none, as there. The robot is gravity-compensated and its adjacent links do not collide, as
SimToolReal's robot has gravity disabled and filters those pairs. Visual meshes are dropped: some exceed MuJoCo's STL face limit, and they do not
affect the physics. Control is at 60 Hz, as SimToolReal's; the physics step (``--timestep``) is MuJoCo's own choice here,
not a copy of PhysX's two substeps.

The strike nail. In ``swing_down``, the demonstration strikes several times at one spot, which is not where
SimToolReal's nail stands. ``--table strike`` places the same 3 x 3 cm nail block there, for each tool: with the tool at
each goal pose, its lowest point is found; the strikes are the goals where that point dips (a local minimum) to within
1.5 cm (the goal tolerance) of its deepest; the nail's centre is under the strikes' mean position, and its top is at the
deepest point, so that the head touches the nail at the deepest goal. The scene records the strike goals as the custom
numeric ``strike_goals``.

Saw and Cut (``--tool saw`` or ``knife``, ``--table work``): the tool is built from boxes and stands on the table without
the nail beside its workpiece (``blade_tools.py``). The workpiece's geom is ``workpiece``; the custom numeric ``cut_line``
holds the cut line's centre and half its length.

Names the study's code reads: the joints in SimToolReal's order, the actuators ``act_<joint>``, the tool's body ``tool``
with its free joint ``tool_free``, the nail's geom ``nail`` (on the nail table), the table's geom ``table``, and the sites ``palm`` and
``<finger>_tip`` (thumb, index, middle, ring, pinky) at the bodies SimToolReal's observation reads.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess

import mujoco
import numpy as np
from blade_tools import BLADE_TOOLS, add_tool, add_work

SIMTOOLREAL_COMMIT = "313d5aea1f507c6cfe097b672b62945d7b0bbff5"
ROBOT_URDF = "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
ADJACENT_LINKS = "isaacgymenvs/tasks/simtoolreal/adjacent_links.py"  # LEFT_SHARPA_KUKA_LINK_TO_ADJACENT_LINKS, a literal
# the bodies Isaac Gym merges into iiwa14_link_7 (collapse_fixed_joints), which its collision filter names as that link
LINK_7_FUSED = ("iiwa14_link_7", "iiwa14_link_ee", "sharpa_mount", "left_hand_C_MC")
TABLE_URDFS = {
    "nail": "assets/urdf/table_narrow_nail.urdf",
    "plain": "assets/urdf/table_narrow.urdf",
    "strike": "assets/urdf/table_narrow.urdf",  # with the nail added under the strikes
    "work": "assets/urdf/table_narrow.urdf",  # with Saw's or Cut's workpiece (blade_tools.py)
}
TABLE_TOP, NAIL = (0.2375, 0.2, 0.15), (0.015, 0.015, 0.03)  # the boxes' half sizes (m)
STRIKE_TASK, STRIKE_BAND = "swing_down", 0.015  # the task whose strikes place the nail; the dips counted as strikes (m)
TOOLS = {"claw_hammer": "hammer", "mallet_hammer": "hammer"}  # the tool -> its DexToolBench category

ROBOT_POS = (0.0, 0.8, 0.0)
TABLE_POS = (0.0, 0.0, 0.38)  # SimToolReal's tableResetZ, the table at the robot's y - 0.8
CONTROL_DT = 1 / 60

# SimToolReal's populate_dof_properties, in its joint order (7 arm joints, then the hand's 22)
ARM_KP = [600, 600, 500, 400, 200, 200, 200]
ARM_KD = [27.027026473513512, 27.027026473513512, 24.672186769721083, 22.067474708266914, 9.752538131173853,
          9.147747263670984, 9.147747263670984]  # fmt: skip
ARM_EFFORT = [300] * 7
HAND_KP = [6.95, 13.2, 4.76, 6.62, 0.9, 4.76, 6.62, 0.9, 0.9, 4.76, 6.62, 0.9, 0.9, 4.76, 6.62, 0.9, 0.9, 1.38, 4.76, 6.62,
           0.9, 0.9]  # fmt: skip
HAND_KD = [0.28676845, 0.40845109, 0.20394083, 0.24044435, 0.04190723, 0.20859232, 0.24595532, 0.04243185, 0.03504461,
           0.2085923, 0.24595532, 0.04243185, 0.03504461, 0.20859226, 0.24595528, 0.04243183, 0.0350446, 0.02782345,
           0.20859229, 0.24595528, 0.04243183, 0.0350446]  # fmt: skip
HAND_ARMATURE = [0.0032, 0.0032, 0.00265, 0.00265, 0.0006, 0.00265, 0.00265, 0.0006, 0.00042, 0.00265, 0.00265, 0.0006,
                 0.00042, 0.00265, 0.00265, 0.0006, 0.00042, 0.00012, 0.00265, 0.00265, 0.0006, 0.00042]  # fmt: skip
HAND_FRICTION = [0.132, 0.132, 0.07456, 0.07456, 0.01276, 0.07456, 0.07456, 0.01276, 0.00378738, 0.07456, 0.07456, 0.01276,
                 0.00378738, 0.07456, 0.07456, 0.01276, 0.00378738, 0.012, 0.07456, 0.07456, 0.01276, 0.00378738]  # fmt: skip
# SimToolReal's default arm pose with the Sharpa mount (env.py, desired_kuka_pos), the hand open
ARM_HOME = [-1.571, 1.571, -0.000, 1.376, -0.000, 1.485, 1.308]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def checkout_commit(path: str) -> str:
    return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def adjacent_pairs(path: str) -> list[tuple[str, str]]:
    """SimToolReal's LEFT_SHARPA_KUKA_LINK_TO_ADJACENT_LINKS, read as a literal (the file is not run), as sorted pairs."""
    with open(path) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "LEFT_SHARPA_KUKA_LINK_TO_ADJACENT_LINKS":
            table = ast.literal_eval(node.value)
            return sorted({tuple(sorted((k, v))) for k, vs in table.items() for v in vs})
    raise ValueError(f"{path} has no LEFT_SHARPA_KUKA_LINK_TO_ADJACENT_LINKS")


def urdf_spec(path: str) -> mujoco.MjSpec:
    """A URDF as an MjSpec, its meshes resolved beside it, without visual geometry."""
    with open(path) as f:
        text = f.read()
    compiler = (f'<mujoco><compiler meshdir="{os.path.dirname(path)}" balanceinertia="true" discardvisual="true" '
                'fusestatic="false" strippath="false"/></mujoco>')  # fmt: skip
    spec = mujoco.MjSpec.from_string(re.sub(r"(<robot[^>]*>)", r"\1" + compiler, text, count=1))
    for mesh in spec.meshes:  # absolute, so that the written scene does not depend on a mesh directory
        mesh.file = os.path.abspath(os.path.join(os.path.dirname(path), mesh.file))
    return spec


def build(simtoolreal: str, tool: str, timestep: float, table: str = "nail") -> mujoco.MjSpec:
    commit = checkout_commit(simtoolreal)
    if commit != SIMTOOLREAL_COMMIT:
        raise ValueError(f"{simtoolreal} is at {commit}; the study pins SimToolReal at {SIMTOOLREAL_COMMIT}")
    if tool not in TOOLS and tool not in BLADE_TOOLS:
        raise ValueError(f"--tool must be one of {sorted(TOOLS) + sorted(BLADE_TOOLS)}")
    if table not in TABLE_URDFS or (table == "work") != (tool in BLADE_TOOLS):
        raise ValueError(f"--table must be one of {sorted(TABLE_URDFS)}, and work for the saw and the knife only")
    if not 0 < timestep <= CONTROL_DT or abs(CONTROL_DT / timestep - round(CONTROL_DT / timestep)) > 1e-9:
        raise ValueError(f"--timestep must divide the 60 Hz control step, got {timestep}")

    scene = mujoco.MjSpec()
    scene.modelname = f"sharpa_tool_use_{tool}"
    scene.option.timestep = timestep
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    scene.option.impratio = 10
    scene.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05])

    robot = urdf_spec(os.path.join(simtoolreal, ROBOT_URDF))
    joints = [j.name for j in robot.joints]
    if len(joints) != 29:
        raise ValueError(f"expected the KUKA's 7 joints and the hand's 22, got {len(joints)}")
    scene.worldbody.add_frame(pos=list(ROBOT_POS)).attach_body(robot.worldbody.first_body(), "", "")
    for i, name in enumerate(joints):
        j = scene.joint(name)
        kp, kd, effort = (ARM_KP[i], ARM_KD[i], ARM_EFFORT[i]) if i < 7 else (HAND_KP[i - 7], HAND_KD[i - 7], None)
        j.damping = [0.0, 0.0, 0.0]  # the servo's damping is the drive's, as in Isaac Gym's position mode
        if i >= 7:
            j.armature, j.frictionloss = HAND_ARMATURE[i - 7], HAND_FRICTION[i - 7]
        a = scene.add_actuator(name=f"act_{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[:3] = [0.0, -kp, -kd]
        a.ctrllimited, a.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, list(j.range)
        if effort is not None:
            a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-effort, effort]

    # SimToolReal's robot has gravity disabled (env.py, the robot's asset options): gravity compensation does the same here
    for b in robot.bodies:
        if b.name and b.name != "world":
            scene.body(b.name).gravcomp = 1.0
    # its self-collision filter: no contact between adjacent links, iiwa14_link_7 standing for the bodies merged into it
    for link, other in adjacent_pairs(os.path.join(simtoolreal, ADJACENT_LINKS)):
        for a in LINK_7_FUSED if link == "iiwa14_link_7" else (link,):
            for b in LINK_7_FUSED if other == "iiwa14_link_7" else (other,):
                if a != b:
                    scene.add_exclude(bodyname1=a, bodyname2=b)

    # sites the observation reads: SimToolReal's palm and fingertip bodies
    scene.body("left_hand_C_MC").add_site(name="palm", size=[0.005] * 3)
    for f in FINGERS:
        scene.body(f"left_{f}_fingertip").add_site(name=f"{f}_tip", size=[0.004] * 3)

    table_spec = urdf_spec(os.path.join(simtoolreal, TABLE_URDFS[table]))
    table_body = scene.worldbody.add_frame(pos=list(TABLE_POS)).attach_body(table_spec.worldbody.first_body(), "table_", "")
    geoms = list(table_body.geoms)
    sizes = [tuple(np.round(g.size[:3], 4)) for g in geoms]
    if sorted(sizes) != sorted([TABLE_TOP, NAIL] if table == "nail" else [TABLE_TOP]):  # the strike nail comes later
        raise ValueError(f"unexpected table geometry {sizes}")
    for g in geoms:
        g.name = "nail" if g.size[0] < 0.1 else "table"

    if tool in BLADE_TOOLS:
        add_tool(scene, BLADE_TOOLS[tool])
        add_work(table_body, BLADE_TOOLS[tool])
        x, y, z = BLADE_TOOLS[tool].cut
        scene.add_numeric(name="cut_line", data=[x, y, z, BLADE_TOOLS[tool].stroke], size=4)
    else:
        category = TOOLS[tool]
        tool_spec = urdf_spec(os.path.join(simtoolreal, f"assets/urdf/dextoolbench/{category}/{tool}/{tool}_decomposed.urdf"))
        body = scene.worldbody.add_frame().attach_body(tool_spec.worldbody.first_body(), "tool_", "")
        body.name = "tool"
        body.add_freejoint(name="tool_free")

    if table == "strike":
        place_strike_nail(scene, table_body, simtoolreal, tool)

    key = scene.add_key(name="home")
    model = scene.compile()
    qpos = np.zeros(model.nq)
    qpos[:7] = ARM_HOME
    qpos[29:32] = (0.0, 0.0, 1.0)  # placed by the task at its start pose
    qpos[32] = 1.0
    key.qpos, key.ctrl = qpos.tolist(), qpos[:29].tolist()
    return scene


def strike_points(model: mujoco.MjModel, goals: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """The tool's lowest point at each goal pose (x, y, z, qx, qy, qz, qw), and its height above the table."""
    data = mujoco.MjData(model)
    q, table = model.joint("tool_free").qposadr[0], model.geom("table").id
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == model.body("tool").id]
    points = []
    for x, y, z, qx, qy, qz, qw in goals:
        data.qpos[q : q + 7] = [x, y, z, qw, qx, qy, qz]
        mujoco.mj_forward(model, data)
        best, point = np.inf, None
        for g in geoms:
            fromto = np.zeros(6)
            d = mujoco.mj_geomDistance(model, data, g, table, 1.0, fromto)
            if d < best:
                best, point = d, fromto[:3].copy()
        points.append(point)
    points = np.array(points)
    return points, points[:, 2] - (TABLE_POS[2] + TABLE_TOP[2])


def place_strike_nail(scene: mujoco.MjSpec, table_body, simtoolreal: str, tool: str) -> None:
    """Add the nail block under the tool's strikes in STRIKE_TASK, and record the strike goals."""
    with open(os.path.join(simtoolreal, f"dextoolbench/trajectories/{TOOLS[tool]}/{tool}/{STRIKE_TASK}.json")) as f:
        goals = json.load(f)["goals"]
    points, height = strike_points(scene.compile(), goals)
    dips = [n for n in range(1, len(goals) - 1) if height[n] < height[n - 1] and height[n] <= height[n + 1]]
    strikes = [n for n in dips if height[n] <= height.min() + STRIKE_BAND]
    x, y = points[strikes, :2].mean(axis=0)
    half_h = height.min() / 2
    nail = table_body.add_geom(name="nail", type=mujoco.mjtGeom.mjGEOM_BOX, size=[NAIL[0], NAIL[1], half_h])
    nail.pos = [x - TABLE_POS[0], y - TABLE_POS[1], TABLE_TOP[2] + half_h]
    scene.add_numeric(name="strike_goals", data=[float(n) for n in strikes], size=len(strikes))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--simtoolreal", required=True, help=f"a SimToolReal checkout at {SIMTOOLREAL_COMMIT}")
    p.add_argument("--tool", required=True, choices=sorted(TOOLS) + sorted(BLADE_TOOLS))
    p.add_argument("--timestep", type=float, default=1 / 240, help="the physics step (s); must divide the 60 Hz control step")
    p.add_argument(
        "--table",
        default="nail",
        choices=sorted(TABLE_URDFS),
        help="SimToolReal's nail table, the table without the nail, the nail under the tool's strikes, or Saw's and Cut's workpiece",
    )
    p.add_argument("--out", required=True, help="the directory to write <tool>.xml (<tool>_<table>_table.xml) into")
    a = p.parse_args()
    scene = build(a.simtoolreal, a.tool, a.timestep, a.table)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.tool}.xml" if a.table == "nail" else f"{a.tool}_{a.table}_table.xml")
    # the robot's default class, attached without a prefix, is written unnamed and empty: it holds nothing
    xml = re.sub(r"\n\s*<default/>", "", scene.to_xml(), count=1)
    # to_xml rounds the timestep to 6 digits, so that its substeps no longer add up to the control step: write it exactly
    xml, n = re.subn(r'timestep="[^"]*"', f'timestep="{a.timestep!r}"', xml, count=1)
    if n != 1:
        raise ValueError("the written scene has no timestep to set")
    with open(path, "w") as f:
        f.write(xml)
    m = mujoco.MjModel.from_xml_path(path)
    print(f"{path}: nq {m.nq}, nu {m.nu}, {m.ngeom} geoms, timestep {m.opt.timestep:.6f} s")
    if a.table == "strike":
        n = m.geom("nail").id
        top = m.geom_pos[n][2] + m.geom_size[n][2] + TABLE_POS[2]
        print(
            f"  nail at x {m.geom_pos[n][0]:.3f}, y {m.geom_pos[n][1]:.3f}, top {top:.3f} m; strike goals "
            f"{m.numeric('strike_goals').data.astype(int).tolist()}"
        )


if __name__ == "__main__":
    main()
