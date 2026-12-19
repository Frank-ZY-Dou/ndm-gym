"""Stage 2's check of the strike requirement with the tool in the hand, under two limits on the arm's speed.

    cd <SimToolReal checkout> && python <repo>/benchmarks/sharpa_tool_use/simtoolreal/held_strike.py \
        --policy <dir with config.yaml and model.pth> --scene <repo>/data/sharpa_tool_use/claw_hammer_strike_table.xml \
        --tool claw_hammer --out held.json

SimToolReal's released policy grasps the tool and follows ``swing_down`` from the task's start, as in
``mujoco_policy_check.py``, until it reaches the goal three before the first strike goal. From there a script drives the
arm and the policy keeps driving the fingers, so the grasp is the policy's own. The script optionally raises the head for
a wind-up, then drives it at the nail: each control step, the arm's joint velocity that moves the head's striking point
toward a point 2 cm below the nail's top centre, through the hand's Jacobian at that point (least squares), scaled up
until one joint reaches the action's limit. The first strike's impulse and speed (``strike.py``), whether it counts, and
whether the hand still holds the tool 0.5 s later are recorded. ``--record DIR`` also saves each run's state at every
physics step, for ``render_strike.py``.

The arm's targets go through SimToolReal's action pipeline (``compute_joint_pos_targets``): a target moves by at most
``dofSpeedScale * dt`` per step (1.5 rad/s), and a moving average follows. SimToolReal's ``armMovingAverage`` is 0.1, so
a target moves at most 0.15 rad/s; the study sets it to 1.0, so 1.5 rad/s. ``--arm_moving_averages`` sets it for the
scripted arm; the policy's carry keeps 0.1, as it was trained with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))  # SimToolReal's checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # strike.py
sys.path.insert(0, str(Path(__file__).resolve().parent))  # mujoco_policy_check.py

from deployment.rl_player import RlPlayer
from dextoolbench.objects import NAME_TO_OBJECT
from isaacgymenvs.utils.observation_action_utils_sharpa import (
    JOINT_NAMES_ISAACGYM,
    compute_joint_pos_targets,
    compute_observation,
    create_urdf_object,
)
from mujoco_policy_check import CONTROL_DT, FINGERTIPS, KEYPOINT_SCALE, N_ACT, N_OBS, SUCCESS_TOLERANCE, keypoints, xyzw
from strike import V_MIN, Strikes, j_min, nail_force, speed_down, striking_point, tool_geoms

HAND_BODY = "iiwa14_link_7"  # the arm's last link, which the hand is fixed to
AIM_BELOW = 0.02  # m below the nail's top centre
LEAD_GOALS = 3  # the script takes over at this many goals before the first strike goal
DOWN_STEPS, AFTER_STEPS = 120, 30  # control steps: the longest drive at the nail, and the hold after the strike
HOLD_DIST = 0.1  # m: a fingertip within this of the tool's centre means the hand still holds it


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policy", required=True)
    p.add_argument("--scene", required=True, help="a strike scene (build_scene.py --table strike)")
    p.add_argument("--tool", required=True, choices=sorted(NAME_TO_OBJECT))
    p.add_argument("--windups", type=int, nargs="+", default=[0, 15, 30], help="control steps of raising before the drive")
    p.add_argument("--arm_moving_averages", type=float, nargs="+", default=[0.1, 1.0], help="the scripted arm's")
    p.add_argument("--out", default=None)
    p.add_argument("--record", default=None, help="a directory for each run's states (npz), for render_strike.py")
    a = p.parse_args()

    with open(f"dextoolbench/trajectories/hammer/{a.tool}/swing_down.json") as f:
        traj = json.load(f)
    goals = [xyzw(g) for g in traj["goals"]]
    model = mujoco.MjModel.from_xml_path(a.scene)
    data = mujoco.MjData(model)
    substeps = round(CONTROL_DT / model.opt.timestep)
    strike_goals = model.numeric("strike_goals").data.astype(int).tolist()
    take_over = strike_goals[0] - LEAD_GOALS
    nail, tool_g, tool = model.geom("nail").id, tool_geoms(model), model.body("tool").id
    hand = model.body(HAND_BODY).id
    joints = [model.joint(n) for n in JOINT_NAMES_ISAACGYM]
    qadr = np.array([j.qposadr[0] for j in joints])
    vadr = np.array([j.dofadr[0] for j in joints])
    act = np.array([model.actuator(f"act_{n}").id for n in JOINT_NAMES_ISAACGYM])
    tips = [model.body(f"left_{f}_DP").id for f in FINGERTIPS]
    tool_q = model.joint("tool_free").qposadr[0]
    head_local = striking_point(model, [np.concatenate(goals[g]) for g in strike_goals])
    mujoco.mj_forward(model, data)
    nail_top = data.geom_xpos[nail] + np.array([0.0, 0.0, model.geom_size[nail][2]])
    aim = nail_top - np.array([0.0, 0.0, AIM_BELOW])

    player = RlPlayer(N_OBS, N_ACT, str(Path(a.policy) / "config.yaml"), str(Path(a.policy) / "model.pth"), device="cpu")
    env_cfg = player.cfg["task"]["env"]
    urdf = create_urdf_object(robot_name="iiwa14_left_sharpa_adjusted_restricted")
    scales = np.array(NAME_TO_OBJECT[a.tool].scale)
    speed_cap = env_cfg["dofSpeedScale"]  # rad/s of the arm's target, before the moving average

    def run(windup: int, arm_moving_average: float) -> dict:
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        q0 = data.qpos[qadr].copy()
        q0[1] -= np.radians(10.0)
        q0[3] += np.radians(10.0)
        q0[7:] = 0.0
        data.qpos[qadr] = q0
        pos, quat = xyzw(traj["start_pose"])
        pos[2] += 0.03
        data.qpos[tool_q : tool_q + 7] = [*pos, *quat]
        mujoco.mj_forward(model, data)
        targets = q0.copy()
        player.player.init_rnn()
        strikes = Strikes()
        step = 0
        qpos, force, take_over_step = [], [], -1

        def head() -> tuple[np.ndarray, np.ndarray]:
            """The striking point in the world, and its Jacobian through the arm (3 x 7)."""
            point = data.xpos[tool] + data.xmat[tool].reshape(3, 3) @ head_local
            jacp = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jacp, None, point, hand)
            return point, jacp[:, vadr[:7]]

        def policy_action(goal) -> np.ndarray:
            obj = np.concatenate([data.xpos[tool], data.xquat[tool][[1, 2, 3, 0]]])
            g = np.concatenate([goal[0], goal[1][[1, 2, 3, 0]]])
            o = compute_observation(
                q=data.qpos[qadr][None], qd=data.qvel[vadr][None], prev_action_targets=targets[None],
                object_pose=obj[None], goal_object_pose=g[None], object_scales=scales[None], urdf=urdf,
                obs_list=env_cfg["obsList"],
            )  # fmt: skip
            return player.get_normalized_action(torch.from_numpy(o).float(), deterministic_actions=True)[0].numpy()

        def control_step(action: np.ndarray, scripted: bool = False) -> float:
            """One control step; the scripted arm's moving average applies to the scripted steps only."""
            nonlocal targets, step
            arm_ma = arm_moving_average if scripted else env_cfg["armMovingAverage"]
            speed = speed_down(model, data, head_local)
            targets = compute_joint_pos_targets(
                actions=action[None], prev_targets=targets[None], hand_moving_average=env_cfg["handMovingAverage"],
                arm_moving_average=arm_ma, hand_dof_speed_scale=speed_cap, dt=CONTROL_DT,
            )[0]  # fmt: skip
            data.ctrl[act] = targets
            impulse = 0.0
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                f = nail_force(model, data, tool_g, nail)
                impulse += f * model.opt.timestep
                if a.record:
                    qpos.append(data.qpos.copy())
                    force.append(f)
            step += 1
            strikes.update(step, impulse, speed)
            return impulse

        # the policy grasps and carries the tool to the take-over goal
        control_step(np.zeros(N_ACT))
        reached = 0
        while reached <= take_over and step < 600 * (take_over + 1):
            control_step(policy_action(goals[reached]))
            d = np.linalg.norm(keypoints(data.xpos[tool], data.xquat[tool]) - keypoints(*goals[reached]), axis=-1).max()
            if d <= SUCCESS_TOLERANCE * KEYPOINT_SCALE:
                reached += 1
        if reached <= take_over:
            return {"windup": windup, "arm_moving_average": arm_moving_average, "reached_take_over": False}
        start_height = float(head()[0][2] - nail_top[2])
        take_over_step = step

        # the scripted arm: a wind-up, then the drive at the nail; the policy keeps the fingers
        peak_speed, phase_steps = 0.0, 0
        for k in range(windup + DOWN_STEPS):
            point, jac = head()
            direction = np.array([0.0, 0.0, 1.0]) if k < windup else (aim - point) / np.linalg.norm(aim - point)
            qd = np.linalg.lstsq(jac, direction, rcond=None)[0]
            arm = qd / np.abs(qd).max()  # the largest joint at the action's limit
            action = policy_action(goals[strike_goals[0]])
            action[:7] = arm
            if k >= windup:
                peak_speed = max(peak_speed, speed_down(model, data, head_local))
            control_step(action, scripted=True)
            if strikes.strikes and k >= windup:
                phase_steps += 1
                if phase_steps > 2:
                    break
        for _ in range(AFTER_STEPS):  # hold still, the fingers still the policy's
            action = policy_action(goals[strike_goals[0]])
            action[:7] = 0.0
            control_step(action)
        held = min(np.linalg.norm(data.xpos[t] - data.xpos[tool]) for t in tips) < HOLD_DIST
        first = strikes.strikes[0] if strikes.strikes else {"impulse": 0.0, "speed": 0.0}
        if a.record:
            Path(a.record).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                Path(a.record) / f"held_{a.tool}_dt{round(1 / model.opt.timestep)}_ma{arm_moving_average}_w{windup}.npz",
                qpos=np.array(qpos), nail_force=np.array(force), timestep=model.opt.timestep, scene=a.scene,
                take_over_step=take_over_step, strike_step=first.get("step", -1), strike_impulse=first["impulse"],
                strike_speed=first["speed"], j_min=j_min(model), arm_moving_average=arm_moving_average, windup=windup,
            )  # fmt: skip
        return {
            "windup": windup, "arm_moving_average": arm_moving_average, "reached_take_over": True,
            "start_height_above_nail_m": start_height, "strike_impulse_Ns": first["impulse"],
            "strike_speed_m_s": first["speed"], "j_min_Ns": j_min(model), "v_min_m_s": V_MIN,
            "counts": bool(first["impulse"] >= j_min(model) and first["speed"] >= V_MIN),
            "peak_head_speed_down_m_s": peak_speed, "held_after": bool(held),
            "strikes": [[s["step"], s["impulse"], s["speed"]] for s in strikes.strikes],
        }  # fmt: skip

    rows = []
    for arm_ma in a.arm_moving_averages:
        for windup in a.windups:
            r = run(windup, arm_ma)
            r.update({"tool": a.tool, "scene": a.scene, "timestep": model.opt.timestep})
            rows.append(r)
            print("run " + json.dumps(r), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
