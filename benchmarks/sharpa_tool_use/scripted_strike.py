"""Stage 2's check of the strike measure: scripted strikes of the tool alone on the nail, at two physics steps.

    python benchmarks/sharpa_tool_use/scripted_strike.py --scenes data/sharpa_tool_use/claw_hammer_strike_table.xml \
        data/sharpa_tool_use/dt480/claw_hammer_strike_table.xml --out strikes.json

The tool is placed at its deepest strike goal, 5 mm above the nail, and sent straight down at each speed, without
rotation. Gravity is off and the robot does not collide, so the impulse comes from the impact alone. A free tool struck
off its centre of mass turns as it stops, so it delivers less than its momentum ``m v``. The check reports the strike's
impulse (``strike.py``'s window) beside the whole contact's and as a fraction of ``m v``, at each physics step, and the
speed at which the free tool reaches ``J_min``. A tool held by the hand delivers more at the same speed, since the hand and
the arm move with it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from strike import J_MIN_SPEED, STRIKE_WINDOW, Strikes, nail_force, tool_geoms

CONTROL_DT = 1 / 60
CLEARANCE = 0.005
SPEEDS = (0.25, 0.5, 1.0, 2.0)
MAX_STEPS = 30  # control steps (0.5 s)


def strike(model: mujoco.MjModel, pose: np.ndarray, speed: float) -> dict:
    data = mujoco.MjData(model)
    tool, nail, body = tool_geoms(model), model.geom("nail").id, model.body("tool").id
    q, v = model.joint("tool_free").qposadr[0], model.joint("tool_free").dofadr[0]
    data.qpos[q : q + 7] = pose
    data.qpos[q + 2] += CLEARANCE
    data.qvel[v : v + 3] = [0.0, 0.0, -speed]
    substeps = round(CONTROL_DT / model.opt.timestep)
    strikes, total = Strikes(), 0.0
    for step in range(MAX_STEPS):
        impulse = 0.0
        for _ in range(substeps):
            mujoco.mj_step(model, data)
            impulse += nail_force(model, data, tool, nail) * model.opt.timestep
        strikes.update(step, impulse)
        total += impulse
    first = strikes.strikes[0]["impulse"] if strikes.strikes else 0.0
    momentum = float(model.body_mass[body]) * speed
    return {
        "speed_m_s": speed, "strike_impulse_Ns": float(first), "contact_impulse_Ns": float(total),
        "strikes": len(strikes.strikes), "strike_over_mv": float(first) / momentum,
    }  # fmt: skip


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenes", nargs="+", required=True, help="strike-table scenes (build_scene.py --table strike)")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    rows = []
    for path in a.scenes:
        model = mujoco.MjModel.from_xml_path(path)
        model.opt.gravity[:] = 0.0
        tool_body, table_body = model.body("tool").id, model.geom_bodyid[model.geom("nail").id]
        robot = (model.geom_bodyid != tool_body) & (model.geom_bodyid != table_body) & (model.geom_bodyid != 0)
        model.geom_contype[robot] = model.geom_conaffinity[robot] = 0
        mass = float(model.body_mass[tool_body])
        traj_tool = Path(path).name.split("_strike_table")[0]
        traj = f"data/simtoolreal/dextoolbench/trajectories/hammer/{traj_tool}/swing_down.json"
        with open(traj) as f:
            goals = json.load(f)["goals"]
        deepest = int(model.numeric("strike_goals").data[0])
        data, best = mujoco.MjData(model), np.inf
        for n in model.numeric("strike_goals").data.astype(int):  # the strike goal nearest the nail
            x, y, z, qx, qy, qz, qw = goals[n]
            data.qpos[model.joint("tool_free").qposadr[0] :][:7] = [x, y, z, qw, qx, qy, qz]
            mujoco.mj_forward(model, data)
            gap = min(mujoco.mj_geomDistance(model, data, g, model.geom("nail").id, 1.0, None) for g in tool_geoms(model))
            if gap < best:
                best, deepest = gap, int(n)
        x, y, z, qx, qy, qz, qw = goals[deepest]
        pose = np.array([x, y, z, qw, qx, qy, qz])
        for speed in SPEEDS:
            r = strike(model, pose, speed)
            r.update({"scene": path, "timestep": model.opt.timestep, "tool": traj_tool, "mass_kg": mass, "goal": deepest})
            rows.append(r)
            print(json.dumps(r), flush=True)
        mine = [r for r in rows if r["scene"] == path]
        speeds, impulses = [r["speed_m_s"] for r in mine], [r["strike_impulse_Ns"] for r in mine]
        j_min = mass * J_MIN_SPEED
        # the speed at J_min: interpolated, or extrapolated at the fastest strike's impulse per speed
        reach = np.interp(j_min, impulses, speeds) if j_min <= impulses[-1] else j_min * speeds[-1] / impulses[-1]
        print(f"{traj_tool} at {model.opt.timestep:.6f} s: J_min = {j_min:.4f} N s (mass x {J_MIN_SPEED} m/s); the free "
              f"tool reaches it at about {reach:.2f} m/s; window {STRIKE_WINDOW} control steps", flush=True)  # fmt: skip
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
