"""Evaluate a Sharpa tool-use policy (ndm_gym.train_sharpa) as DexToolBench evaluates SimToolReal's
(``dextoolbench/eval_isaacsim.py``; benchmarks/sharpa_tool_use/README.md, "Measures"):

- the table without the nail (``--table plain``, build_scene.py's ``<tool>_plain_table.xml``); ``--table strike`` evaluates on
  the study's strike table, with the nail's impulse and the strike's measures (below);
- the tool at the task's start pose raised by 0.03 m, the arm at its DexToolBench start, the hand open, no other noise; the
  first episode from the start pose itself, the others with the tool's start shifted uniformly by up to ``--start_noise``
  (0.01 m) in x and y (seed ``--seed``), as the study's stage-1 checks of SimToolReal's policy;
- the policy's mean action, no exploration noise;
- a goal is reached when the keypoints' largest distance to it is at most 0.01 m x 1.5, for one control step;
- an episode ends when every goal is reached, at a termination (the tool below 0.1 m, a fingertip 1.5 m from it), or after
  600 control steps without reaching a goal.

The score is the fraction of the task's goals reached. On the strike table, the strikes are also measured as the study's
stage-2 checks measure them (benchmarks/sharpa_tool_use/strike.py, ``Strikes`` and ``episode_strikes``), whatever the
policy: each control step's impulse on the nail and the striking point's downward speed at its start make the strikes;
a strike goal is struck by a strike at least v_min (1 m/s) fast and J_min (the tool's mass times 1 m/s) strong
(``Strikes.struck_between``) between the goals before and after it. Each episode reports DexToolBench's goal fraction,
the goal fraction with each strike required (its goals up to the first strike goal reached without a strike; the
README's force success), and the strike goals struck. The goals advance as DexToolBench's, without the gate, and all
three come from these episodes for every policy, so that they compare alike. A policy trained with ``--strike`` sees the
strike in its observation (the strike table's geometry) and swings again when the gate holds the next goal back, so its
episodes are also run with the gate on (``gated_episodes``); their two strike measures are reported apart
(``gated_mean_goal_pct_with_strikes``, ``gated_strike_goals_struck``), still decided by strike.py. Writes one JSON with every episode's
goals, end, nail impulse and strike measures (``--out``, or printed).

Run: ``python -m ndm_gym.evaluate_sharpa --ckpt logs/<run>/last.pt --episodes 10``
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

import numpy as np
import torch


def load_strike():
    """benchmarks/sharpa_tool_use/strike.py, the study's strike measure (it also runs in SimToolReal's environment, so it
    is a file of its own, not part of the package)."""
    from ndm_gym.train_sharpa import REPO

    spec = importlib.util.spec_from_file_location("sharpa_strike", os.path.join(REPO, "benchmarks", "sharpa_tool_use", "strike.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    from ndm_gym.policies.robomimic_policy import RobomimicPolicy
    from ndm_gym.sim.rigid.sharpa_sim import SharpaSim
    from ndm_gym.tasks.sharpa_tool import CONTROL_DT, unflatten_state
    from ndm_gym.train_sharpa import REPO, build, default_goals, default_scene

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--table", default="plain", choices=["plain", "strike"])
    p.add_argument("--scene", default=None, help="in place of --table's scene")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--start_noise", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="the goal tolerance (m, times 1.5 for the keypoints): DexToolBench's 0.01; another value is a diagnostic, "
        "e.g. the checkpoint's training tolerance (its 'train_tolerance'), not DexToolBench's score",
    )
    p.add_argument("--untouched", action="store_true",
                   help="no policy: the robot holds its start targets, so the score is what a tool nobody touches reaches "
                        "(the checkpoint gives the task only)")  # fmt: skip
    p.add_argument("--out", default=None)
    p.add_argument("--record", default=None,
                   help="save the first episode (the start without shift) as an .npz for "
                        "benchmarks/sharpa_tool_use/render_strike.py; with gated episodes, also <record>_gated.npz")  # fmt: skip
    a = p.parse_args()

    dev = "cuda:0"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    args = argparse.Namespace(**ck["args"])
    scene = a.scene or os.path.join(REPO, "data", "sharpa_tool_use", f"{args.tool}_{a.table}_table.xml")
    goals_path = args.goals or default_goals(args.tool, args.task)
    trained_strike = bool(getattr(args, "strike", False))
    strike_scene = args.scene or default_scene(args.tool, args.task)  # the training's, which has the nail
    meas, strike = None, None  # on the strike table: the strike's geometry (the striking point's speed), and strike.py
    if a.table == "strike":
        _, meas, _ = build(scene, goals_path, dev, args.arm_moving_average, tolerance=a.tolerance, success_steps=1, strike=True)
        strike = load_strike()
    n = a.episodes
    rng = np.random.default_rng(a.seed)
    xy = np.zeros((n, 2))
    xy[1:] = rng.uniform(-a.start_noise, a.start_noise, (n - 1, 2))
    pi, G = None, None

    def rollout(gate: bool, record: str | None = None) -> list[dict]:
        """The episodes from the evaluation's starts, with the policy's task gating the goal after each strike goal or
        not; on the strike table, each episode's strikes measured by strike.py."""
        nonlocal pi, G
        model, task, start = build(scene, goals_path, dev, args.arm_moving_average, tolerance=a.tolerance, success_steps=1,
                                   strike=trained_strike, strike_scene=strike_scene, strike_gate=gate)  # fmt: skip
        if pi is None:
            pi = RobomimicPolicy(task.obs_dim, task.goal_frame_dim * args.goal_frames, task.nu).to(dev)
            pi.load_state_dict(ck["pi"])
            pi.eval()
        sim = SharpaSim(model, task, start, n, dev, nconmax=args.nconmax, njmax=args.njmax, goal_timeout=600, z_offset=0.03)
        sim.reset(torch.ones(n, dtype=torch.bool, device=dev), noise=False, xy=torch.tensor(xy, dtype=torch.float32, device=dev))
        ended = torch.zeros(n, dtype=torch.bool, device=dev)
        goals = torch.zeros(n, dtype=torch.long, device=dev)
        steps = torch.zeros(n, dtype=torch.long, device=dev)
        reason = ["running"] * n
        impulse, peak_j = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        strikes = [strike.Strikes() for _ in range(n)] if strike is not None else None
        goal_steps = [[] for _ in range(n)]  # the control step (from 1) at which each goal was reached
        k = 0
        rec = {"qpos": [sim.qpos[0].cpu().numpy()], "nail_force": [0.0], "goal": [0]}  # the first episode, per control step
        with torch.no_grad():
            while not bool(ended.all()):
                S, ts = unflatten_state(sim.state(), task.nq), sim.ts
                fk = task.fk(S[0])
                u = ts.u if a.untouched else task.targets(pi(task.obs(S, fk, ts), task.goal(S, fk, ts, args.goal_frames)), ts.u)
                speed = meas.striking(S)[1] if meas is not None else None  # at the step's start
                g_before = ts.g.clone()
                s1, _, term, done, _, j, m = sim.step(u, reset=False)
                k += 1
                live = ~ended
                for i in torch.nonzero(live).flatten().tolist():
                    goal_steps[i] += [k] * (int(m["g"][i]) - int(g_before[i]))
                if strikes is not None:
                    for i, (ji, vi, li) in enumerate(zip(j.tolist(), speed.tolist(), live.tolist(), strict=True)):
                        if li:
                            strikes[i].update(k, ji, vi)
                if record and bool(live[0]):
                    rec["qpos"].append(sim.qpos[0].cpu().numpy())
                    rec["nail_force"].append(float(j[0]) / CONTROL_DT)  # the step's mean force
                    rec["goal"].append(int(m["g"][0]))
                goals = torch.where(live, m["g"], goals)
                steps = torch.where(live, m["t"], steps)
                impulse += torch.where(live, j, 0.0)
                peak_j = torch.maximum(peak_j, torch.where(live, j, 0.0))
                for i in torch.nonzero(done & live).flatten().tolist():
                    reason[i] = "all_goals" if int(m["g"][i]) >= task.num_goals else "terminated" if bool(term[i]) else "timeout"
                ended |= done
        G = task.num_goals
        eps = [{"start_offset_xy_m": xy[i].tolist(), "goals_reached": int(goals[i]), "goal_pct": 100.0 * int(goals[i]) / G,
                "end": reason[i], "control_steps": int(steps[i]), "steps_at_goals": goal_steps[i],
                "nail_impulse_Ns": float(impulse[i]), "largest_step_impulse_Ns": float(peak_j[i])}
               for i in range(n)]  # fmt: skip
        if strikes is not None:
            for i, e in enumerate(eps):
                assert len(goal_steps[i]) == e["goals_reached"]
                e |= strike.episode_strikes(strikes[i], goal_steps[i], e["control_steps"], G, meas.strike.goals, meas.j_min, strike.V_MIN)
        if record:
            e = eps[0]
            os.makedirs(os.path.dirname(os.path.abspath(record)), exist_ok=True)
            extra = {}
            if strike is not None:
                verdict = f"goals {e['goals_reached']}/{G}; with strikes required {e['goals_reached_with_strikes']}/{G}; strikes: " + (
                    ", ".join(f"{v:.2f} m/s {j:.2f} N s ({'counts' if v >= strike.V_MIN and j >= meas.j_min else 'no'})"
                              for _, j, v in e["strikes"][:3]) or "none")  # fmt: skip
                extra = {"j_min": meas.j_min, "verdict": verdict}
            else:
                extra = {"verdict": f"goals {e['goals_reached']}/{G}, {e['end']}"}
            np.savez_compressed(record, qpos=np.array(rec["qpos"]), nail_force=np.array(rec["nail_force"]), goal=np.array(rec["goal"]),
                                goals=G, timestep=CONTROL_DT, scene=scene, **extra)  # fmt: skip
        return eps

    eps = rollout(gate=False, record=a.record)  # DexToolBench's goal advance: its goal fraction
    # with strikes required, the comparison for every policy comes from these ungated episodes: the first strike goal reached
    # without a strike ends the count. A policy trained with --strike sees the gate and can swing again when it holds the
    # next goal back, so its episodes are also run with the gate on, reported apart (gated_*); strike.py's measure still
    # decides what counts. Other policies do not see the gate (its observation comes with --strike).
    gated = rollout(gate=True, record=a.record and a.record.replace(".npz", "_gated.npz")) if strike is not None and trained_strike else None
    row = {"ckpt": a.ckpt, "iteration": ck.get("iteration"), "sim_steps": ck.get("sim_steps"), "tool": args.tool, "task": args.task, "algo": args.algo, "scene": scene,
           "goals": G, "tolerance": a.tolerance, "untouched": a.untouched, "train_tolerance": ck.get("tol"), "trained_with_strike": trained_strike,
           "mean_goal_pct": float(np.mean([e["goal_pct"] for e in eps]))}  # fmt: skip
    if strike is not None:
        row |= {"strike_goals": list(meas.strike.goals), "j_min_Ns": meas.j_min, "v_min_m_s": strike.V_MIN,
                "mean_goal_pct_with_strikes": float(np.mean([e["goal_pct_with_strikes"] for e in eps])),
                "strike_goals_struck": int(sum(e["strike_goals_struck"] for e in eps)), "strike_goals_total": len(meas.strike.goals) * n}  # fmt: skip
        if gated is not None:  # the gate on: not comparable with the policies that cannot see it
            row |= {"gated_mean_goal_pct_with_strikes": float(np.mean([e["goal_pct_with_strikes"] for e in gated])),
                    "gated_strike_goals_struck": int(sum(e["strike_goals_struck"] for e in gated))}  # fmt: skip
    row["episodes"] = eps
    if gated is not None:
        row["gated_episodes"] = gated
    summary = f"mean_goal_pct {row['mean_goal_pct']:.1f}"
    if strike is not None:
        summary += f" with_strikes {row['mean_goal_pct_with_strikes']:.1f} struck {row['strike_goals_struck']}/{row['strike_goals_total']}"
        if gated is not None:
            summary += f" gated: with_strikes {row['gated_mean_goal_pct_with_strikes']:.1f} struck {row['gated_strike_goals_struck']}"
    print(json.dumps(row, indent=1) if a.out is None else summary, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(row, f, indent=2)


if __name__ == "__main__":
    main()
