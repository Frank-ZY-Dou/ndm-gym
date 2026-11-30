"""Evaluate a hand-object tracking policy (train_hand's last.pt) on its clip, in the simulator.

    python -m ndm_gym.evaluate_hand --ckpt logs/<name>/last.pt --out logs/<name>/evaluation

One rollout from the unperturbed first frame to the last, without resets, is saved as ``rollout.npz`` (the scene's qpos at every
control step, for tools/render_hand.py) with its errors in ``metrics.json``, beside the same rollout with the reference pose as
the position targets in the policy's place (``reference_targets_qpos``); with ``--save_targets`` also both rollouts' position
targets and the policy's actions (for tools/hand_motion_check.py). ``--num_envs`` rollouts from perturbed starts (training's
reset noise) give the success rate and the errors, and as many with the reference pose as the targets, from the same starts (the
same draws, ``random_state``), those to compare with. A rollout succeeds if it never terminates (the object and the palm stay
within the task's distances of the reference) and the object ends within ``--success_pos`` of its last reference position.
"""

from __future__ import annotations

import argparse
import json
import os


def random_state(dev: str):
    """The random state the simulator's reset draws its perturbed starts from on ``dev``: its CUDA generator's, or the CPU's."""
    import torch

    return torch.cuda.get_rng_state(dev) if torch.device(dev).type == "cuda" else torch.get_rng_state()


def set_random_state(dev: str, state) -> None:
    """``random_state``'s state put back, so that a reset draws what an earlier one drew."""
    import torch

    if torch.device(dev).type == "cuda":
        torch.cuda.set_rng_state(state, dev)
    else:
        torch.set_rng_state(state)


def restart(sim, dev: str, state, qpos) -> None:
    """Every world of ``sim`` back at the perturbed starts it began from: its reset draws them again from ``state``
    (``random_state`` before its first reset, which HandSim makes before drawing anything else), checked against their ``qpos``."""
    import torch

    set_random_state(dev, state)
    sim.reset(torch.ones(sim.N, dtype=torch.bool, device=sim.device))
    if not torch.equal(sim.qpos, qpos):
        raise RuntimeError("the rows with the reference pose as the targets would start elsewhere than the policy's: the simulator's "
                           "reset did not draw the starts of its first")  # fmt: skip


def rollout(sim, algo, task, policy: bool = True, record: dict | None = None):
    """Every world from its current start to the reference's last frame, under the policy or, without it, under the
    reference pose as the position targets. Returns the states (T, N, state_dim), the scene's qpos (T, N, nq) and
    whether each world terminated. ``record`` (a dict): its lists ``actions`` and ``targets`` get each step's action and
    position targets (N, num_joints); the rollout is the same with it or without it."""
    import torch

    from ndm_gym.tasks.hand_tracking import unflatten_state

    a_prev = torch.zeros(sim.N, task.kin.num_joints, device=sim.device)
    failed = torch.zeros(sim.N, dtype=torch.bool, device=sim.device)
    states, qpos = [sim.state()], [sim.qpos.clone()]
    for _ in range(task.ref.frames - 1):
        f = sim.f.clone()
        a = algo.act(unflatten_state(states[-1]), a_prev, f) if policy else a_prev
        target = task.setpoint(a, f)
        if record is not None:
            record.setdefault("actions", []).append(a.clone())
            record.setdefault("targets", []).append(target.clone())
        s1, term, _ = sim.step(target, reset=False)
        failed |= term
        a_prev = a
        states.append(s1), qpos.append(sim.qpos.clone())
    return torch.stack(states), torch.stack(qpos), failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num_envs", type=int, default=256, help="rollouts from perturbed starts")
    parser.add_argument("--success_pos", type=float, default=0.05, help="the object's largest final distance from its reference (m)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0", help="the device of the policy and the simulator")
    parser.add_argument("--save_targets", action="store_true",
                        help="rollout.npz also holds the unperturbed rollouts' actions and position targets at every control step "
                        "(actions, targets; reference_targets), for tools/hand_motion_check.py; the evaluation is the same")  # fmt: skip
    args = parser.parse_args()

    import numpy as np
    import torch

    from ndm_gym.algos.hand_algos import HAND_ALGOS
    from ndm_gym.sim.rigid.hand_sim import HandSim
    from ndm_gym.state import CONTROL_DT
    from ndm_gym.tasks.hand_tracking import unflatten_state
    from ndm_gym.train_hand import build

    torch.manual_seed(args.seed)
    dev = args.device
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    targs = argparse.Namespace(**ck["args"])
    model, kin, task = build(targs.clip, dev)
    algo = HAND_ALGOS[targs.algo](targs, kin, task, dev)
    algo.load_state_dict(ck)
    ref, frames = task.ref, torch.arange(task.ref.frames, device=dev)
    # the palms' and the fingertips' keypoints; with one hand the plain slices
    palms, tips = (0, slice(1, None)) if kin.num_hands == 1 else (kin.palm_keypoints, kin.fingertip_keypoints)

    def summarize(states: torch.Tensor, failed: torch.Tensor) -> dict:
        S = unflatten_state(states)
        e = task.errors(S, kin.forward(S[0]), frames.unsqueeze(-1))
        final = e["object_pos"][-1]
        ok = ~failed & (final < args.success_pos)
        mm = lambda x: float(x.mean() * 1000)  # noqa: E731
        return {"success_rate": float(ok.float().mean()), "terminated": float(failed.float().mean()),
                "object_pos_mm": mm(e["object_pos"]), "object_pos_final_mm": mm(final), "object_pos_max_mm": float(e["object_pos"].max() * 1000),
                "object_ori_rad": float(e["object_ori_sq"].sqrt().mean()), "fingertip_mm": mm(e["keypoint"][..., tips]),
                "palm_mm": mm(e["keypoint"][..., palms]), "palm_ori_rad": float(e["palm_ori_sq"].sqrt().mean()),
                "object_lift_m": float((S[2][-1, :, 2] - S[2][0, :, 2]).mean())}  # fmt: skip

    sim = HandSim(model, task, 1, dev, joint_noise=0.0, object_noise=0.0)
    rec, rec_ref = ({}, {}) if args.save_targets else (None, None)
    states, qpos, failed = rollout(sim, algo, task, record=rec)
    metrics = {"clip": targs.clip, "iteration": ck["iteration"], "frames": ref.frames, "control_dt": CONTROL_DT,
               "reference_lift_m": float(ref.p[-1, 2] - ref.p[0, 2]), "nominal": summarize(states, failed)}  # fmt: skip
    sim.reset(torch.ones(1, dtype=torch.bool, device=dev))
    reference_targets_qpos = rollout(sim, algo, task, policy=False, record=rec_ref)[1]
    os.makedirs(args.out, exist_ok=True)
    first = lambda xs: torch.stack(xs)[:, 0].cpu().numpy()  # noqa: E731
    extra = {}
    if rec is not None:
        extra = {"actions": first(rec["actions"]), "targets": first(rec["targets"]), "reference_targets": first(rec_ref["targets"])}
    np.savez(os.path.join(args.out, "rollout.npz"), qpos=qpos[:, 0].cpu().numpy(), reference_targets_qpos=reference_targets_qpos[:, 0].cpu().numpy(),
             reference_q=ref.q.cpu().numpy(), reference_p=ref.p.cpu().numpy(), reference_R=ref.R.cpu().numpy(), control_dt=CONTROL_DT,
             **extra)  # fmt: skip
    starts = random_state(dev)  # before HandSim's first reset: the rows with the reference pose as the targets draw its starts again
    sim = HandSim(model, task, args.num_envs, dev)
    start_qpos = sim.qpos.clone()
    states, _, failed = rollout(sim, algo, task)
    metrics["perturbed"] = {"num_envs": args.num_envs, **summarize(states, failed)}
    restart(sim, dev, starts, start_qpos)
    metrics["reference_targets"] = {"num_envs": args.num_envs, **summarize(*rollout(sim, algo, task, policy=False)[::2])}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
