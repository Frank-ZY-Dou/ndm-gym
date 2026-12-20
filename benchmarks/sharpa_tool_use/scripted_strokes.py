"""Stage 4's first check of Saw and Cut: their scenes and goals, and scripted strokes of the tool alone.

    python benchmarks/sharpa_tool_use/scripted_strokes.py --tool saw --press 5 --out strokes_saw.json --record saw.npz

Three checks of a scene from ``build_scene.py --table work`` and its goals from ``blade_tools.py``:

- the start: the tool, dropped from its start pose raised by ``--z_offset`` beside the robot at its home pose, settles
  on the table (its drift and turn from the start pose are reported), and the robot does not touch the workpiece;
- the goals: at every goal on the cut line the edge is within 2 mm of the workpiece, and at no goal does the tool go more
  than 2 mm into the workpiece or the table;
- scripted strokes: the tool, with the robot made non-colliding, is driven through the goals by a wrench on its centre of
  mass, ``m (w^2 e - 2 w v_err)`` with its gravity compensated, and its rotational counterpart with its inertia, at
  ``--speed`` along the path and at most ``--turn_speed``. On the cut line it is also pressed down with ``--press`` (N),
  above the cut line's centre, as a hand pressing over the cut would: pressed at its centre of mass instead, the tool
  turns about a single contact (the cucumber's).
  Each stroke's mean normal force on the workpiece, its mean friction force along the stroke, the blade's mean speed,
  and how far the edge goes below the cut line (``sink``) are reported. The resistance and the cut depth are not in the scene yet: this measures what the contact alone
  does, with the workpiece's friction (blade_tools.WORK_FRICTION).

``--record`` saves each control step's qpos, the forces and the current goal, for ``render_blade.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from blade_tools import BLADE_TOOLS
from scipy.spatial.transform import Rotation, Slerp

CONTROL_DT = 1 / 60
OMEGA, OMEGA_TURN = 2 * np.pi * 5.0, 2 * np.pi * 10.0  # the scripted wrench's natural frequencies (rad/s), critically damped
SETTLE = 0.5  # s before the drive starts
GAP = 0.002  # the goal check's tolerance (m)


def tool_and_work(model: mujoco.MjModel) -> tuple[np.ndarray, int, int]:
    tool = np.flatnonzero(model.geom_bodyid == model.body("tool").id)
    return tool, model.geom("workpiece").id, model.geom("table").id


def work_force(model: mujoco.MjModel, data: mujoco.MjData, tool: np.ndarray, work: int) -> np.ndarray:
    """The force of the workpiece on the tool (N, world frame), summed over their contacts."""
    total, f = np.zeros(3), np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 == work and c.geom2 in tool) or (c.geom2 == work and c.geom1 in tool):
            mujoco.mj_contactForce(model, data, i, f)
            world = c.frame.reshape(3, 3).T @ f[:3]  # the force of geom1 on geom2, in the world frame
            total += world if c.geom2 in tool else -world
    return total


def set_pose(model, data, q: int, pose) -> None:
    x, y, z, qx, qy, qz, qw = pose
    data.qpos[q : q + 7] = [x, y, z, qw, qx, qy, qz]


def check_start(model: mujoco.MjModel, traj: dict, z_offset: float) -> dict:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    q = model.joint("tool_free").qposadr[0]
    start = np.array(traj["start_pose"])
    set_pose(model, data, q, start + [0, 0, z_offset, 0, 0, 0, 0])
    tool, work, _ = tool_and_work(model)
    robot = (model.geom_bodyid != model.body("tool").id) & (model.geom_bodyid != model.geom_bodyid[work]) & (model.geom_bodyid != 0)
    robot_touches = False
    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        for i in range(data.ncon):
            c = data.contact[i]
            robot_touches |= bool((c.geom1 == work and robot[c.geom2]) or (c.geom2 == work and robot[c.geom1]))
    p, quat = data.qpos[q : q + 3], data.qpos[q + 3 : q + 7]
    turn = Rotation.from_quat([*quat[1:], quat[0]]) * Rotation.from_quat(start[3:]).inv()
    return {"settled_drift_m": float(np.linalg.norm(p - start[:3])), "settled_turn_deg": float(np.degrees(turn.magnitude())),
            "settled_speed_m_s": float(np.linalg.norm(data.qvel[model.joint("tool_free").dofadr[0] :][:3])),
            "robot_touches_workpiece": robot_touches}  # fmt: skip


def check_goals(model: mujoco.MjModel, traj: dict) -> dict:
    data = mujoco.MjData(model)
    q = model.joint("tool_free").qposadr[0]
    tool, work, table = tool_and_work(model)
    contact, edge_gap, deepest = set(traj["contact_goals"]), [], np.inf
    for n, g in enumerate(traj["goals"]):
        set_pose(model, data, q, g)
        mujoco.mj_forward(model, data)
        d_work = min(mujoco.mj_geomDistance(model, data, int(t), work, 0.5, None) for t in tool)
        d_table = min(mujoco.mj_geomDistance(model, data, int(t), table, 0.5, None) for t in tool)
        deepest = min(deepest, d_work, d_table)
        if n in contact:
            edge_gap.append(d_work)
    edge_gap = np.array(edge_gap)
    return {"contact_goals": len(contact), "edge_gap_max_m": float(np.abs(edge_gap).max()), "deepest_m": float(deepest),
            "goals_ok": bool(np.abs(edge_gap).max() <= GAP and deepest >= -GAP)}  # fmt: skip


def path(traj: dict, speed: float, turn_speed: float) -> tuple[np.ndarray, list]:
    """The scripted path: the time at each pose (the start, then the goals) and the poses (position, rotation)."""
    poses = [(np.array(g[:3]), Rotation.from_quat(g[3:])) for g in [traj["start_pose"], *traj["goals"]]]
    t = [0.0]
    for (p0, r0), (p1, r1) in zip(poses, poses[1:]):
        t.append(t[-1] + max(np.linalg.norm(p1 - p0) / speed, (r0.inv() * r1).magnitude() / turn_speed, CONTROL_DT))
    return np.array(t), poses


def target(times: np.ndarray, poses: list, t: float) -> tuple[np.ndarray, Rotation, np.ndarray, np.ndarray, int]:
    """The path's pose, velocity and angular velocity at time ``t``, and the goal being approached."""
    k = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2))
    (p0, r0), (p1, r1), dt = poses[k], poses[k + 1], times[k + 1] - times[k]
    s = float(np.clip((t - times[k]) / dt, 0.0, 1.0))
    moving = 0.0 <= t - times[k] < dt
    v = (p1 - p0) / dt if moving else np.zeros(3)
    w = (r1 * r0.inv()).as_rotvec() / dt if moving else np.zeros(3)
    return p0 + s * (p1 - p0), Slerp([0, 1], Rotation.concatenate([r0, r1]))(s), v, w, min(k, len(poses) - 2)


def strokes(model: mujoco.MjModel, traj: dict, press: float, speed: float, turn_speed: float, record: bool) -> dict:
    model = mujoco.MjModel.from_xml_path(model) if isinstance(model, str) else model
    tool_body, (tool, work, _) = model.body("tool").id, tool_and_work(model)
    robot = (model.geom_bodyid != tool_body) & (model.geom_bodyid != model.geom_bodyid[work]) & (model.geom_bodyid != 0)
    model.geom_contype[robot] = model.geom_conaffinity[robot] = 0
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    q, dof = model.joint("tool_free").qposadr[0], model.joint("tool_free").dofadr[0]
    set_pose(model, data, q, traj["start_pose"])
    mujoco.mj_forward(model, data)
    mass, g = float(model.body_mass[tool_body]), -model.opt.gravity
    times, poses = path(traj, speed, turn_speed)
    contact_goals, along = set(traj["contact_goals"]), np.array([0.0, 1.0, 0.0])  # the strokes run along world y
    substeps = round(CONTROL_DT / model.opt.timestep)
    steps = round((times[-1] + SETTLE + 0.3) / CONTROL_DT)
    rec = {k: [] for k in ("qpos", "normal_N", "friction_N", "goal", "speed_m_s", "pressing", "sink_m")}
    z_on = traj["goals"][min(contact_goals)][2]  # the origin's height with the edge on the cut line
    cut = np.array(model.numeric("cut_line").data[:3])
    for step in range(steps):
        t = step * CONTROL_DT - SETTLE
        normal = friction = 0.0
        for _ in range(substeps):
            p_t, r_t, v_t, w_t, k = target(times, poses, max(t, 0.0))
            # the goal being approached is goal k (pose k + 1); pressing while it and the goal before it are on the cut line
            pressing = t >= 0 and k in contact_goals and (k - 1) in contact_goals
            com, R = data.xipos[tool_body], data.xmat[tool_body].reshape(3, 3)
            quat = data.qpos[q + 3 : q + 7]
            r = Rotation.from_quat([*quat[1:], quat[0]])
            w = R @ data.qvel[dof + 3 : dof + 6]  # the free joint's angular velocity is in the body's frame
            v = data.qvel[dof : dof + 3] + np.cross(w, com - data.xpos[tool_body])  # the centre of mass's
            com_t = p_t + r_t.apply(model.body_ipos[tool_body])
            force = mass * (OMEGA**2 * (com_t - com) + 2 * OMEGA * (v_t - v) + g)
            press_torque = np.zeros(3)
            if pressing:
                force[2] -= press
                press_torque = np.cross(cut - com, [0.0, 0.0, -press])
            Ri = data.ximat[tool_body].reshape(3, 3)  # the principal axes
            inertia = Ri @ np.diag(model.body_inertia[tool_body]) @ Ri.T
            torque = inertia @ (OMEGA_TURN**2 * (r_t * r.inv()).as_rotvec() + 2 * OMEGA_TURN * (w_t - w)) + press_torque
            data.xfrc_applied[tool_body] = [*force, *torque]  # at the centre of mass
            mujoco.mj_step(model, data)
            f = work_force(model, data, tool, work)
            normal += f[2] / substeps
            friction += f @ along / substeps
        if record:
            rec["qpos"].append(data.qpos.copy())
        rec["normal_N"].append(normal)
        rec["friction_N"].append(friction)
        rec["goal"].append(max(0, min(k, len(poses) - 2)) if t >= 0 else -1)
        rec["speed_m_s"].append(float(abs(data.qvel[dof : dof + 3] @ along)))
        rec["pressing"].append(pressing)
        rec["sink_m"].append(z_on - float(data.qpos[q + 2]))
    goal, normal, friction = np.array(rec["goal"]), np.array(rec["normal_N"]), np.array(rec["friction_N"])
    spd, pressing, sink = np.array(rec["speed_m_s"]), np.array(rec["pressing"]), np.array(rec["sink_m"])
    per = (len(contact_goals) - 1) // (2 * int(traj["strokes"]))  # goals per half stroke
    first = min(contact_goals) + 1  # the first stroke's first goal
    rows = []
    for s in range(int(traj["strokes"])):
        on = pressing & (goal >= first + 2 * s * per) & (goal < first + 2 * (s + 1) * per)
        if on.any():
            rows.append({"stroke": s + 1, "normal_N": float(normal[on].mean()), "normal_min_N": float(normal[on].min()),
                         "friction_N": float(np.abs(friction[on]).mean()), "speed_m_s": float(spd[on].mean()),
                         "in_contact": float((normal[on] > 0).mean()), "sink_max_mm": 1000 * float(sink[on].max())})  # fmt: skip
    out = {"press_N": press, "weight_N": mass * float(np.linalg.norm(g)), "speed_m_s": speed, "path_s": float(times[-1]), "strokes": rows}
    if record:
        out["_record"] = {k: np.array(v) for k, v in rec.items()}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tool", required=True, choices=sorted(BLADE_TOOLS))
    p.add_argument("--scene", default=None, help="default data/sharpa_tool_use/<tool>_work_table.xml")
    p.add_argument("--goals", default=None, help="default data/sharpa_tool_use/trajectories/<tool>/<task>.json")
    p.add_argument("--press", type=float, nargs="+", default=[0.0, 2.0, 5.0, 10.0], help="pressing forces (N); the first is recorded")
    p.add_argument("--speed", type=float, default=0.25, help="m/s along the path")
    p.add_argument("--turn_speed", type=float, default=np.pi / 2, help="rad/s")
    p.add_argument("--z_offset", type=float, default=0.03)
    p.add_argument("--out", default=None)
    p.add_argument("--record", default=None, help="an npz of the first --press's run, for render_blade.py")
    a = p.parse_args()
    tool = BLADE_TOOLS[a.tool]
    scene = a.scene or f"data/sharpa_tool_use/{a.tool}_work_table.xml"
    with open(a.goals or f"data/sharpa_tool_use/trajectories/{a.tool}/{tool.task}.json") as f:
        traj = json.load(f)
    model = mujoco.MjModel.from_xml_path(scene)
    result = {"tool": a.tool, "task": tool.task, "scene": scene, "mass_kg": float(model.body_mass[model.body("tool").id]),
              "goals": len(traj["goals"]), "start": check_start(model, traj, a.z_offset), "goal_check": check_goals(model, traj)}  # fmt: skip
    print(json.dumps(result), flush=True)
    result["runs"] = []
    for i, press in enumerate(a.press):
        r = strokes(scene, traj, press, a.speed, a.turn_speed, record=bool(a.record) and i == 0)
        rec = r.pop("_record", None)
        if rec is not None:
            Path(a.record).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.record, **rec, timestep=CONTROL_DT, scene=scene, goals_path=a.goals or "",
                                goals=np.array(traj["goals"]), contact_goals=np.array(traj["contact_goals"]), press=press, task=tool.task)  # fmt: skip
        s = r["strokes"]
        print(f"press {press:5.1f} N: normal {np.mean([x['normal_N'] for x in s]):6.2f} N (min {min(x['normal_min_N'] for x in s):6.2f}), "
              f"friction {np.mean([x['friction_N'] for x in s]):5.2f} N, speed {np.mean([x['speed_m_s'] for x in s]):.3f} m/s, "
              f"in contact {np.mean([x['in_contact'] for x in s]):.2f}, sink at most {max(x['sink_max_mm'] for x in s):.1f} mm, weight {r['weight_N']:.2f} N", flush=True)  # fmt: skip
        result["runs"].append(r)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
