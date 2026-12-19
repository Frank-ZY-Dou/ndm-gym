"""Stage 1's check: SimToolReal's released policy on a DexToolBench task in the study's MuJoCo scene.

    cd <SimToolReal checkout> && python <repo>/benchmarks/sharpa_tool_use/simtoolreal/mujoco_policy_check.py \
        --policy <dir with config.yaml and model.pth> --scene <repo>/data/sharpa_tool_use/claw_hammer_plain_table.xml \
        --tool claw_hammer --task swing_down --out result.json

It runs in SimToolReal's own environment, from its checkout's root, because it uses SimToolReal's code for everything the
policy sees and does: its player (``deployment/rl_player.py``), its observation and its joint targets
(``isaacgymenvs/utils/observation_action_utils_sharpa.py``), and its tool scales (``dextoolbench/objects.py``). Only the
physics is the study's: the scene from ``build_scene.py``, stepped by MuJoCo on the CPU.

The episode follows DexToolBench's Isaac Sim evaluation (``dextoolbench/eval_isaacsim.py``):

- the table without the nail (``build_scene.py --table plain``), as both of DexToolBench's evaluations use
  (``force_table_urdf``);
- no randomization or delays; the arm starts at its home pose with joint 2 raised by 10 degrees and joint 4 lowered by
  10 degrees (``start_arm_higher``); the hand starts open; the tool starts at the task's start pose raised by 0.03 m
  (``z_offset``), from which it drops onto the table;
- one control step with a zero action before the policy's first action;
- a goal is reached when the largest distance between the tool's and the goal's four keypoints is at most
  0.01 m x 1.5 for one control step; the next goal follows;
- the episode ends when every goal is reached, when the tool falls below 0.1 m, when a fingertip is farther than 1.5 m
  from the tool, or after 600 control steps (10 s) without reaching the current goal.

The score is the fraction of the task's goals reached. The policy and the physics are deterministic, so one episode from
the task's start pose is the policy's score in this scene. ``--episodes`` with ``--start_noise`` adds episodes whose tool
starts shifted in x and y, which shows whether that score is robust or hangs on one contact.

On a strike scene (``build_scene.py --table strike``), the strikes on the nail are measured as ``strike.py`` defines
them, and each episode records every strike's impulse and speed and, for each strike goal, the largest strike between
the goals before and after it and whether a strike there reached both ``V_MIN`` and ``J_min``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))  # SimToolReal's checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # strike.py

from deployment.rl_player import RlPlayer
from dextoolbench.objects import NAME_TO_OBJECT
from isaacgymenvs.utils.observation_action_utils_sharpa import (
    JOINT_NAMES_ISAACGYM,
    compute_joint_pos_targets,
    compute_observation,
    create_urdf_object,
)
from strike import V_MIN, Strikes, j_min, nail_force, speed_down, striking_point, tool_geoms

CONTROL_DT = 1 / 60
N_OBS, N_ACT = 140, 29
SUCCESS_TOLERANCE, KEYPOINT_SCALE = 0.01, 1.5
FIXED_SIZE = np.array([0.141, 0.03025, 0.0271])
KEYPOINT_CORNERS = np.array([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=float)
GOAL_TIMEOUT = 600  # control steps per goal
FALL_Z, HAND_FAR = 0.1, 1.5
FINGERTIPS = ("thumb", "index", "middle", "ring", "pinky")


def keypoints(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, quat_wxyz)
    return pos + (KEYPOINT_CORNERS * (0.5 * KEYPOINT_SCALE * FIXED_SIZE)) @ rot.reshape(3, 3).T


def xyzw(pose: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """A DexToolBench pose (x, y, z, qx, qy, qz, qw) as a position and a w-first quaternion."""
    x, y, z, qx, qy, qz, qw = pose
    return np.array([x, y, z]), np.array([qw, qx, qy, qz])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policy", required=True, help="the directory of the released config.yaml and model.pth")
    p.add_argument("--scene", required=True)
    p.add_argument("--tool", required=True, choices=sorted(NAME_TO_OBJECT))
    p.add_argument("--task", required=True, help="a DexToolBench task of the tool, e.g. swing_down")
    p.add_argument("--episodes", type=int, default=1, help="the first starts at the task's start pose")
    p.add_argument("--start_noise", type=float, default=0.0, help="the other episodes' tool start, uniform in x and y (m)")
    p.add_argument("--z_offset", type=float, default=0.03, help="raises the tool's start (m), as DexToolBench's evaluations do")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--record", default=None, help="an npz of the first episode's states, for render_strike.py")
    a = p.parse_args()

    with open(f"dextoolbench/trajectories/hammer/{a.tool}/{a.task}.json") as f:
        traj = json.load(f)
    goals = [xyzw(g) for g in traj["goals"]]
    model = mujoco.MjModel.from_xml_path(a.scene)
    substeps = round(CONTROL_DT / model.opt.timestep)
    if abs(substeps * model.opt.timestep - CONTROL_DT) > 1e-9:
        raise ValueError(f"the physics step {model.opt.timestep} does not divide the 60 Hz control step")
    data = mujoco.MjData(model)

    joints = [model.joint(n) for n in JOINT_NAMES_ISAACGYM]
    qadr = np.array([j.qposadr[0] for j in joints])
    vadr = np.array([j.dofadr[0] for j in joints])
    act = np.array([model.actuator(f"act_{n}").id for n in JOINT_NAMES_ISAACGYM])
    tool = model.body("tool").id
    tips = [model.body(f"left_{f}_DP").id for f in FINGERTIPS]
    tool_q = model.joint("tool_free").qposadr[0]
    try:
        strike_goals = model.numeric("strike_goals").data.astype(int).tolist()
        nail, tool_g = model.geom("nail").id, tool_geoms(model)
        head = striking_point(model, [np.concatenate(goals[g]) for g in strike_goals])
    except KeyError:
        strike_goals = []

    cfg_path, ckpt = Path(a.policy) / "config.yaml", Path(a.policy) / "model.pth"
    player = RlPlayer(N_OBS, N_ACT, str(cfg_path), str(ckpt), device="cpu")
    env_cfg = player.cfg["task"]["env"]
    obs_list = env_cfg["obsList"]
    urdf = create_urdf_object(robot_name="iiwa14_left_sharpa_adjusted_restricted")
    scales = np.array(NAME_TO_OBJECT[a.tool].scale)

    def episode(offset_xy: np.ndarray) -> dict:
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        q0 = data.qpos[qadr].copy()
        q0[1] -= np.radians(10.0)  # start_arm_higher
        q0[3] += np.radians(10.0)
        q0[7:] = 0.0
        data.qpos[qadr] = q0
        pos, quat = xyzw(traj["start_pose"])
        pos[:2] += offset_xy
        pos[2] += a.z_offset
        data.qpos[tool_q : tool_q + 7] = [*pos, *quat]
        mujoco.mj_forward(model, data)
        targets = q0.copy()
        player.player.init_rnn()
        strikes = Strikes()
        qpos, force = [], []

        def control_step(action: np.ndarray) -> float:
            """Step the physics one control step; return its impulse on the nail (N s), on a strike scene."""
            nonlocal targets
            targets = compute_joint_pos_targets(
                actions=action[None], prev_targets=targets[None], hand_moving_average=env_cfg["handMovingAverage"],
                arm_moving_average=env_cfg["armMovingAverage"], hand_dof_speed_scale=env_cfg["dofSpeedScale"],
                dt=CONTROL_DT,
            )[0]  # fmt: skip
            data.ctrl[act] = targets
            impulse = 0.0
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                f = nail_force(model, data, tool_g, nail) if strike_goals else 0.0
                impulse += f * model.opt.timestep
                if a.record and not offset_xy.any():
                    qpos.append(data.qpos.copy())
                    force.append(f)
            return impulse

        def observation(goal: tuple[np.ndarray, np.ndarray]) -> torch.Tensor:
            obj = np.concatenate([data.xpos[tool], data.xquat[tool][[1, 2, 3, 0]]])
            g = np.concatenate([goal[0], goal[1][[1, 2, 3, 0]]])
            o = compute_observation(
                q=data.qpos[qadr][None], qd=data.qvel[vadr][None], prev_action_targets=targets[None],
                object_pose=obj[None], goal_object_pose=g[None], object_scales=scales[None], urdf=urdf,
                obs_list=obs_list,
            )  # fmt: skip
            return torch.from_numpy(o).float()

        control_step(np.zeros(N_ACT))
        reached, since_goal, steps, reason, goal_steps, min_dist = 0, 0, 0, "", [], np.inf
        while True:
            goal = goals[reached]
            action = player.get_normalized_action(observation(goal), deterministic_actions=True)[0].numpy()
            speed = speed_down(model, data, head) if strike_goals else 0.0
            impulse = control_step(action)
            steps, since_goal = steps + 1, since_goal + 1
            strikes.update(steps, impulse, speed)
            dist = np.linalg.norm(keypoints(data.xpos[tool], data.xquat[tool]) - keypoints(*goal), axis=-1).max()
            min_dist = min(min_dist, dist)
            if not np.isfinite(data.qpos).all():
                reason = "nonfinite"
                break
            if dist <= SUCCESS_TOLERANCE * KEYPOINT_SCALE:
                reached, since_goal, min_dist = reached + 1, 0, np.inf
                goal_steps.append(steps)
                if reached == len(goals):
                    reason = "all_goals"
                    break
            if data.xpos[tool][2] < FALL_Z:
                reason = "fall"
                break
            if max(np.linalg.norm(data.xpos[t] - data.xpos[tool]) for t in tips) > HAND_FAR:
                reason = "hand_far"
                break
            if since_goal >= GOAL_TIMEOUT:
                reason = "timeout"
                break
        result = {
            "start_offset_xy_m": offset_xy.tolist(), "goals_reached": reached, "goal_pct": 100.0 * reached / len(goals),
            "end": reason, "control_steps": steps, "steps_at_goals": goal_steps,
            "closest_to_next_goal_m": float(min_dist) if np.isfinite(min_dist) else None,
        }  # fmt: skip
        if strike_goals:
            result["strikes"] = [[s["step"], s["impulse"], s["speed"]] for s in strikes.strikes]  # step, N s, m/s
            # for each strike goal, the strikes from the previous goal's step to the next goal's (or the episode's
            # end), as the head may meet the nail just before or just after the strike goal's pose: the largest
            # impulse, whatever the speed, and whether one strike reached both V_MIN and J_min
            spans = {
                g: (goal_steps[g - 1] if 0 < g <= len(goal_steps) else 0,
                    goal_steps[g + 1] if g + 1 < len(goal_steps) else steps)
                for g in strike_goals if g <= len(goal_steps)
            }  # fmt: skip
            result["strike_goal_impulse_Ns"] = {str(g): strikes.largest_between(*span) for g, span in spans.items()}
            result["strike_goal_struck"] = {str(g): strikes.struck_between(*span, j_min(model), V_MIN) for g, span in spans.items()}
        if qpos:
            Path(a.record).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                a.record, qpos=np.array(qpos), nail_force=np.array(force), timestep=model.opt.timestep, scene=a.scene,
                goals_reached=reached, goals=len(goals), strikes=len(strikes.strikes),
            )  # fmt: skip
        return result

    rng = np.random.default_rng(a.seed)
    offsets = [np.zeros(2)] + [rng.uniform(-a.start_noise, a.start_noise, 2) for _ in range(a.episodes - 1)]
    t0 = time.perf_counter()
    episodes = []
    for i, off in enumerate(offsets):
        episodes.append(episode(off))
        print(f"episode {i}: {json.dumps(episodes[-1])}", flush=True)
    row = {
        "tool": a.tool, "task": a.task, "scene": a.scene, "timestep": model.opt.timestep, "substeps": substeps,
        "goals": len(goals), "strike_goals": strike_goals, "j_min_Ns": j_min(model) if strike_goals else None,
        "v_min_m_s": V_MIN if strike_goals else None, "start_noise_m": a.start_noise, "z_offset_m": a.z_offset,
        "seed": a.seed,
        "mean_goal_pct": float(np.mean([e["goal_pct"] for e in episodes])), "episodes": episodes,
        "wall_s": time.perf_counter() - t0,
    }  # fmt: skip
    print("result " + json.dumps(row), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(row, f, indent=2)


if __name__ == "__main__":
    main()
