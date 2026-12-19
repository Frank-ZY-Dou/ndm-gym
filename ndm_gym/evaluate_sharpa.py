"""Evaluate a Sharpa tool-use policy (ndm_gym.train_sharpa) as DexToolBench evaluates SimToolReal's
(``dextoolbench/eval_isaacsim.py``; benchmarks/sharpa_tool_use/README.md, "Measures"):

- the table without the nail (``--table plain``, build_scene.py's ``<tool>_plain_table.xml``); ``--table strike`` evaluates on
  the study's strike table, with the nail's impulse;
- the tool at the task's start pose raised by 0.03 m, the arm at its DexToolBench start, the hand open, no other noise; the
  first episode from the start pose itself, the others with the tool's start shifted uniformly by up to ``--start_noise``
  (0.01 m) in x and y (seed ``--seed``), as the study's stage-1 checks of SimToolReal's policy;
- the policy's mean action, no exploration noise;
- a goal is reached when the keypoints' largest distance to it is at most 0.01 m x 1.5, for one control step;
- an episode ends when every goal is reached, at a termination (the tool below 0.1 m, a fingertip 1.5 m from it), or after
  600 control steps without reaching a goal.

The score is the fraction of the task's goals reached. Writes one JSON with every episode's goals, end and nail impulse
(``--out``, or printed).

Run: ``python -m ndm_gym.evaluate_sharpa --ckpt logs/<run>/last.pt --episodes 10``
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch


def main():
    from ndm_gym.policies.robomimic_policy import RobomimicPolicy
    from ndm_gym.sim.rigid.sharpa_sim import SharpaSim
    from ndm_gym.tasks.sharpa_tool import unflatten_state
    from ndm_gym.train_sharpa import REPO, build, default_goals

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--table", default="plain", choices=["plain", "strike"])
    p.add_argument("--scene", default=None, help="in place of --table's scene")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--start_noise", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    dev = "cuda:0"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    args = argparse.Namespace(**ck["args"])
    scene = a.scene or os.path.join(REPO, "data", "sharpa_tool_use", f"{args.tool}_{a.table}_table.xml")
    model, task, start = build(scene, args.goals or default_goals(args.tool, args.task), dev, args.arm_moving_average, tolerance=0.01,
                               success_steps=1)  # fmt: skip
    pi = RobomimicPolicy(task.obs_dim, task.goal_frame_dim * args.goal_frames, task.nu).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    n = a.episodes
    sim = SharpaSim(model, task, start, n, dev, nconmax=args.nconmax, njmax=args.njmax, goal_timeout=600, z_offset=0.03)
    rng = np.random.default_rng(a.seed)
    xy = np.zeros((n, 2))
    xy[1:] = rng.uniform(-a.start_noise, a.start_noise, (n - 1, 2))
    sim.reset(torch.ones(n, dtype=torch.bool, device=dev), noise=False, xy=torch.tensor(xy, dtype=torch.float32, device=dev))
    ended = torch.zeros(n, dtype=torch.bool, device=dev)
    goals = torch.zeros(n, dtype=torch.long, device=dev)
    steps = torch.zeros(n, dtype=torch.long, device=dev)
    reason = ["running"] * n
    impulse, peak_j = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    with torch.no_grad():
        while not bool(ended.all()):
            S, ts = unflatten_state(sim.state(), task.nq), sim.ts
            fk = task.fk(S[0])
            u = task.targets(pi(task.obs(S, fk, ts), task.goal(S, fk, ts, args.goal_frames)), ts.u)
            _, _, term, done, _, j, m = sim.step(u, reset=False)
            live = ~ended
            goals = torch.where(live, m["g"], goals)
            steps = torch.where(live, m["t"], steps)
            impulse += torch.where(live, j, 0.0)
            peak_j = torch.maximum(peak_j, torch.where(live, j, 0.0))
            for i in torch.nonzero(done & live).flatten().tolist():
                reason[i] = "all_goals" if int(m["g"][i]) >= task.num_goals else "terminated" if bool(term[i]) else "timeout"
            ended |= done
    G = task.num_goals
    eps = [{"start_offset_xy_m": xy[i].tolist(), "goals_reached": int(goals[i]), "goal_pct": 100.0 * int(goals[i]) / G, "end": reason[i],
            "control_steps": int(steps[i]), "nail_impulse_Ns": float(impulse[i]), "largest_step_impulse_Ns": float(peak_j[i])}
           for i in range(n)]  # fmt: skip
    row = {"ckpt": a.ckpt, "iteration": ck.get("iteration"), "tool": args.tool, "task": args.task, "algo": args.algo, "scene": scene,
           "goals": G, "train_tolerance": ck.get("tol"), "mean_goal_pct": float(np.mean([e["goal_pct"] for e in eps])), "episodes": eps}  # fmt: skip
    print(json.dumps(row, indent=1) if a.out is None else f"mean_goal_pct {row['mean_goal_pct']:.1f}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(row, f, indent=2)


if __name__ == "__main__":
    main()
