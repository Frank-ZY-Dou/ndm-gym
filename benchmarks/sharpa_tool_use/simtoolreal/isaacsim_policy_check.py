"""Stage 1's reference: SimToolReal's released policy on a DexToolBench task in SimToolReal's own Isaac Sim environment.

    cd <SimToolReal checkout> && OMNI_KIT_ACCEPT_EULA=YES python <repo>/benchmarks/sharpa_tool_use/simtoolreal/isaacsim_policy_check.py \
        --policy <dir with config.yaml and model.pth> --tool claw_hammer --task swing_down --episodes 10 --start_noise 0.01 \
        --out result.json

It runs in SimToolReal's Isaac Sim environment (``docs/isaacsim_installation.md``), from its checkout's root. The
environment, its settings and the episode loop are DexToolBench's Isaac Sim evaluation (``dextoolbench/eval_isaacsim.py``)
unchanged: the table without the nail, the start raised by 0.03 m, no randomization, delays or pushes, the arm started
higher, one zero-action step, a goal reached within 0.01 m x 1.5 for one step, and the episode ended by the
environment's own done signal. One thing is added: episodes after the first start with the tool shifted in x and y, drawn
as ``mujoco_policy_check.py`` draws them from the same seed, so that both simulators are scored from the same starts. The
shift is written into the environment's fixed start pose before each reset, which reads it at every reset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path.cwd()))  # SimToolReal's checkout

CONTROL_HZ = 60.0
Z_OFFSET = 0.03  # eval_isaacsim.py's default
TABLE_URDF = "assets/urdf/table_narrow.urdf"  # eval_isaacsim.py's, with force_table_urdf at its default


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policy", required=True, help="the directory of the released config.yaml and model.pth")
    p.add_argument("--tool", required=True)
    p.add_argument("--task", required=True, help="a DexToolBench task of the tool, e.g. swing_down")
    p.add_argument("--episodes", type=int, default=1, help="the first starts at the task's start pose")
    p.add_argument("--start_noise", type=float, default=0.0, help="the other episodes' tool start, uniform in x and y (m)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--arm_moving_average", type=float, default=None, help="overrides the default 0.1, for a policy trained with another")
    AppLauncher.add_app_launcher_args(p)
    a = p.parse_args()
    a.headless = True
    return a, AppLauncher(a).app


ARGS, APP = parse()


def main() -> None:
    a = ARGS
    import gymnasium as gym
    import isaacsimenvs  # noqa: F401  registers the environment
    import numpy as np
    import torch
    from deployment.rl_player import RlPlayer
    from dextoolbench.objects import NAME_TO_OBJECT
    from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg

    obj = NAME_TO_OBJECT[a.tool]
    with open(f"dextoolbench/trajectories/hammer/{a.tool}/{a.task}.json") as f:
        traj = json.load(f)
    traj["start_pose"][2] += Z_OFFSET
    n_goals = len(traj["goals"])
    traj_file = Path(tempfile.mkdtemp(prefix="dextoolbench_eval_")) / "trajectory_isaac_format.json"
    with open(traj_file, "w") as f:  # eval_isaacsim.py's _write_isaac_trajectory
        json.dump({"pos": [[g[:3] for g in traj["goals"]]], "quat_wxyz": [[[g[6], g[3], g[4], g[5]] for g in traj["goals"]]]}, f)

    # eval_isaacsim.py's settings
    cfg = SimToolRealEnvCfg()
    cfg.scene.num_envs = 1
    cfg.assets.object_urdf = str(obj.decomposed_urdf_path)
    cfg.assets.object_scale = tuple(obj.scale)
    cfg.assets.table_urdf = TABLE_URDF
    if a.arm_moving_average is not None:
        cfg.action.arm_moving_average = a.arm_moving_average
    rs = cfg.reset
    rs.reset_position_noise_x = rs.reset_position_noise_y = rs.reset_position_noise_z = 0.0
    rs.reset_dof_pos_random_interval_arm = rs.reset_dof_pos_random_interval_fingers = rs.reset_dof_vel_random_interval = 0.0
    rs.table_reset_z, rs.table_reset_z_range = 0.38, 0.0
    rs.start_arm_higher = True
    sp = traj["start_pose"]
    rs.fixed_start_pose = (sp[0], sp[1], sp[2], sp[6], sp[3], sp[4], sp[5])
    rs.fixed_trajectory_file = str(traj_file)
    dr = cfg.domain_randomization
    dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = False
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = 0.0
    dr.force_scale = dr.torque_scale = 0.0
    dr.force_prob_range = dr.torque_prob_range = (0.0001, 0.0001)
    term = cfg.termination
    term.eval_success_tolerance, term.success_steps, term.max_consecutive_successes = 0.01, 1, n_goals

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped
    inner._replay_target_lab_order = None
    n_act = cfg.action_space
    player = RlPlayer(
        num_observations=inner.cfg.observation_space, num_actions=n_act, config_path=str(Path(a.policy) / "config.yaml"),
        checkpoint_path=str(Path(a.policy) / "model.pth"), device="cuda", num_envs=1,
    )  # fmt: skip

    rng = np.random.default_rng(a.seed)  # mujoco_policy_check.py's draws
    offsets = [np.zeros(2)] + [rng.uniform(-a.start_noise, a.start_noise, 2) for _ in range(a.episodes - 1)]
    t0 = time.perf_counter()
    episodes = []
    for i, off in enumerate(offsets):
        inner.cfg.reset.fixed_start_pose = (sp[0] + off[0], sp[1] + off[1], *rs.fixed_start_pose[2:])
        player.player.init_rnn()
        obs, _ = env.reset()
        obs, _, _, _, _ = env.step(torch.zeros((1, n_act), device=inner.device))
        start = inner.object.data.root_pos_w[0] - inner.scene.env_origins[0]
        steps, done, reached = 0, False, 0
        while not done:
            action = player.get_normalized_action(obs["policy"].to("cuda"), deterministic_actions=True)
            obs, _, terminated, truncated, _ = env.step(action.to(inner.device))
            done = bool(terminated[0].item() or truncated[0].item())
            count = inner._prev_episode_successes if done else inner._successes
            reached = max(reached, int(count[0].item()))
            steps += 1
        episodes.append({
            "start_offset_xy_m": off.tolist(), "tool_after_first_step_m": start.tolist(), "goals_reached": reached,
            "goal_pct": 100.0 * reached / n_goals, "end": "all_goals" if reached == n_goals else "terminated",
            "control_steps": steps,
        })  # fmt: skip
        print(f"episode {i}: {json.dumps(episodes[-1])}", flush=True)

    row = {
        "simulator": "isaacsim", "tool": a.tool, "task": a.task, "physics_dt": cfg.sim.dt, "decimation": cfg.decimation,
        "goals": n_goals, "arm_moving_average": cfg.action.arm_moving_average, "start_noise_m": a.start_noise, "z_offset_m": Z_OFFSET, "seed": a.seed,
        "mean_goal_pct": float(np.mean([e["goal_pct"] for e in episodes])), "episodes": episodes,
        "wall_s": time.perf_counter() - t0,
    }  # fmt: skip
    print("result " + json.dumps(row), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(row, f, indent=2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # Kit's teardown hangs (eval_isaacsim.py does the same)


if __name__ == "__main__":
    main()
