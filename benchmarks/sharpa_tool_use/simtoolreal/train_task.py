"""SimToolReal's training on one DexToolBench task: its Isaac Sim path (``isaacsimenvs/train.py``, SAPG, unmodified), with
its environment given the task's tool and goal sequence in place of its procedural shapes and random goals
(benchmarks/sharpa_tool_use/README.md, "Conditions").

The environment is SimToolReal's configuration (``SimToolRealEnvCfg`` with its ``cfg/task/SimToolReal.yaml`` overlay) with
what its DexToolBench evaluation (``dextoolbench/eval_isaacsim.py``) sets for a task, and nothing else:

- the tool's URDF and scale (``dextoolbench.objects.NAME_TO_OBJECT``) and the table its evaluation uses by default
  (``--use_default_table``: ``table_narrow.urdf``, without the nail; this study's ``plain`` table);
- the task's goals as a fixed trajectory, the episode ending after the last (``max_consecutive_successes``);
- the task's start pose (``fixed_start_pose``, which in its code turns off the tool's start position noise) and the arm's
  higher start (``start_arm_higher``);
- and this study's one change for every condition: the arm's moving average at 1.0 (README, "The arm's speed").

Its domain randomization, delays, pushes, joint noise, reward, curriculum and PPO settings stay its own. The settings
that the Isaac Sim path takes as Hydra overrides could not set the tool's scale or the start pose (their defaults are None,
which Isaac Lab's configuration does not let an override replace), so this script registers a copy of SimToolReal's task,
``Sharpa-SimToolReal-Task-Direct-v0``, whose configuration is built here, then runs ``train.py`` with the arguments after
``--`` (its own options and Hydra overrides).

Run from the SimToolReal checkout (``data/simtoolreal``)::

    python <repo>/benchmarks/sharpa_tool_use/simtoolreal/train_task.py --tool mallet_hammer --task swing_side --out DIR \
        -- --headless env.scene.num_envs=24576 agent.params.config.expl_coef_block_size=4096
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

TASK_ID = "Sharpa-SimToolReal-Task-Direct-v0"
TABLE_URDF = "assets/urdf/table_narrow.urdf"  # eval_isaacsim's TABLE_URDF (importing it would launch its own app)
ENV_VAR = "SHARPA_SIMTOOLREAL_TASK"
ARM_MOVING_AVERAGE = 1.0  # README, "The arm's speed"


def task_cfg():
    """SimToolReal's environment configuration for the task in ``$SHARPA_SIMTOOLREAL_TASK`` (gym's env_cfg_entry_point)."""
    import yaml
    from dextoolbench.objects import NAME_TO_OBJECT
    from isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg import SimToolRealEnvCfg

    spec = json.loads(os.environ[ENV_VAR])
    cfg = SimToolRealEnvCfg()
    with open(spec["yaml"]) as f:
        cfg.from_dict(yaml.safe_load(f) or {})
    obj = NAME_TO_OBJECT[spec["tool"]]
    cfg.assets.object_urdf = str(obj.decomposed_urdf_path)
    cfg.assets.object_scale = tuple(obj.scale)
    cfg.assets.table_urdf = TABLE_URDF
    cfg.action.arm_moving_average = ARM_MOVING_AVERAGE
    cfg.reset.start_arm_higher = True
    cfg.reset.fixed_start_pose = tuple(spec["start_wxyz"])
    cfg.reset.fixed_trajectory_file = spec["trajectory"]
    cfg.termination.max_consecutive_successes = spec["goals"]
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tool", required=True, help="a DexToolBench tool, e.g. mallet_hammer")
    p.add_argument("--task", required=True, help="its task, e.g. swing_side")
    p.add_argument("--category", default="hammer")
    p.add_argument("--out", required=True, help="the run's folder (Hydra's run dir: rl_games' checkpoints and summaries)")
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1 :] if "--" in argv else []
    a = p.parse_args(argv[: argv.index("--")] if "--" in argv else argv)

    root = Path.cwd()  # the SimToolReal checkout
    with open(root / "dextoolbench" / "trajectories" / a.category / a.tool / f"{a.task}.json") as f:
        d = json.load(f)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    traj = out / "trajectory_isaac_format.json"  # as eval_isaacsim's _write_isaac_trajectory: pos (1, K, 3), quat wxyz (1, K, 4)
    with open(traj, "w") as f:
        json.dump({"pos": [[g[:3] for g in d["goals"]]], "quat_wxyz": [[[g[6], g[3], g[4], g[5]] for g in d["goals"]]]}, f)
    x, y, z, qx, qy, qz, qw = d["start_pose"]
    os.environ[ENV_VAR] = json.dumps({"tool": a.tool, "goals": len(d["goals"]), "trajectory": str(traj),
                                      "start_wxyz": [x, y, z, qw, qx, qy, qz],
                                      "yaml": str(root / "isaacsimenvs" / "cfg" / "task" / "SimToolReal.yaml")})  # fmt: skip

    import gymnasium as gym

    cfg_dir = root / "isaacsimenvs" / "cfg"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    gym.register(
        id=TASK_ID,
        entry_point="isaacsimenvs.tasks.simtoolreal.simtoolreal_env:SimToolRealEnv",
        order_enforce=False,
        disable_env_checker=True,
        kwargs={  # SimToolReal's registration's, the configuration built here in place of its class and YAML overlay
            "env_cfg_entry_point": "train_task:task_cfg",
            "rl_games_cfg_entry_point": str(cfg_dir / "train" / "SimToolRealPPO.yaml"),
            "rl_games_sapg_cfg_entry_point": str(cfg_dir / "train" / "SimToolRealSAPG.yaml"),
        },
    )
    sys.argv = [str(root / "isaacsimenvs" / "train.py"), "--task", TASK_ID, "--agent", "rl_games_sapg_cfg_entry_point", *rest,
                f"hydra.run.dir={out}"]  # fmt: skip
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
