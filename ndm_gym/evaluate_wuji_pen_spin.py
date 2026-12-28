"""Evaluate the final PenSpin actor on 48 fixed Wuji starts and save replayable pose traces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .algos.wuji_pen_spin_algos import actor
from .algos.wuji_pen_spin_checkpoint import load_weights, read_config
from .sim.wuji_pen_spin import add_scene_args, create_env
from .tasks.wuji_pen_spin import axis, motion_tables, reference_commands, residual
from .tasks.wuji_pen_spin_score import completed_two, completion_summary, evaluate_clip, poses


def trial(reference, trace, hold):
    result = evaluate_clip(poses(reference[hold:]), poses(trace), hold)
    if result["status"] == "truncated":
        raise ValueError("Recording truncated before a failure or clip end")
    return result


@torch.no_grad()
def record(env, policy, meta, path, device, scene="wuji", pose_fn=None):
    native = hasattr(env, "motion")
    if native:

        def pose_fn(sim):
            return sim.state()[0][:, :7]
    elif pose_fn is None:
        from wuji_mjlab.tasks.pen_spin.mdp.observations import object_pose_wrist_local as pose_fn

    seed = 40703
    obs, _ = env.reset(seed=seed)
    motion = env.motion if native else env.command_manager.get_term("motion")
    action = None if native else env.action_manager.get_term("joint_pos")
    lookahead = meta.get("lookahead", 0)
    table, poses_table = (motion.commands, motion.poses) if native else motion_tables(motion)
    initial = obs["policy"].clone()
    ids = motion.trajectory_ids.clone()
    holds = -motion.time_steps.clone()
    steps = motion.trajectory_lengths + holds
    if set(ids.tolist()) != set(range(9)) or not (holds == 49).all():
        raise ValueError("Expected all nine clips and 49 hold steps")
    # The complete reference defines the scoring plane even when a pen falls early.
    time = torch.arange(int(steps.max()), device=device)[:, None]
    frame = motion.trajectory_starts + (time - holds).clamp_min(0)
    reference = poses_table[frame.minimum(motion.trajectory_ends - 1)]
    traces = [pose_fn(env)]
    live = torch.ones_like(ids, dtype=torch.bool)
    errors = []
    ema = torch.zeros_like(initial[:, :20])
    for t, ref in enumerate(reference):
        errors.append((ref - motion.object_pose).abs().masked_fill(~live[:, None], 0).amax())
        x = obs["policy"]
        if lookahead:
            cmd = reference_commands(table, motion.trajectory_starts, motion.trajectory_ends, motion.time_steps, lookahead)
            errors.append((cmd[:, :89] - x[:, :89]).abs().amax())
            x = torch.cat((x, cmd[:, 89:]), -1)
        raw = policy.from_input(x)
        ema = residual(ema, raw)
        target = motion.joint_pos + ema
        obs, _, term, timeout, _ = env.step(raw)
        errors.append((target - (env.ctrl if native else action._targets)).abs().amax())
        pose = pose_fn(env)
        traces.append(pose)
        failed = ((pose[:, :3] - ref[:, :3]).norm(dim=-1) > 0.05) | ((axis(pose) * axis(ref)).sum(-1) < 0.5)
        live &= ~failed & (steps > t + 1)
        done = (term | timeout).nonzero().flatten()
        if len(done):
            if live[done].any():
                raise ValueError("Unexpected early termination")
            obs, _ = env.reset(env_ids=done)
            ema[done] = 0
        if t >= 50 and not live.any():
            break
    if native:
        env.check_capacity()
    error = float(torch.stack(errors).amax())
    if not error < 1e-5:
        raise ValueError(f"Reference or target mismatch: {error}")
    refs, actual = reference.cpu().numpy(), torch.stack(traces).cpu().numpy()
    trials = []
    for i, n in enumerate(steps.tolist()):
        check = trial(refs[:n, i], actual[: n + 1, i], 49)
        check["completed_two"] = completed_two(poses(refs[49:n, i]), poses(actual[49 : n + 1, i]), check["status"])
        trials.append(dict(world=i, clip=int(ids[i]) + 1, frames=n - 49, **check))
    summary = completion_summary(trials)
    report = dict(
        summary=summary,
        source_sha256=meta.get("checkpoint_sha256"),
        policy=meta.get("variant", "") + ("-" if meta.get("variant") else "") + f"{meta['initialization']}-{meta['algorithm']}-{meta['seed']}",
        scene=scene,
        backend="warp" if native else "mjlab",
        scene_sha256=getattr(env, "scene_sha256", None),
        seed=seed,
        hold_steps=49,
        max_target_error=error,
        gpu=torch.cuda.get_device_name(),
        trials=trials,
    )
    path.mkdir(parents=True)
    np.savez_compressed(
        path / "traces.npz",
        reference=refs,
        actual=actual,
        ids=ids.cpu().numpy(),
        hold=holds.cpu().numpy(),
        steps=steps.cpu().numpy(),
        initial=initial.cpu().numpy(),
    )
    (path / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["policy"], summary, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_scene_args(parser)
    parser.add_argument("--run", type=Path, required=True, help="Completed PenSpin training directory")
    parser.add_argument("--out", type=Path, required=True, help="New recording directory")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated CUDA device")
    meta = read_config(args.run)
    device = "cuda:0"
    env = create_env(args, 48, device, False)
    try:
        if args.assets is None and meta.get("scene_sha256", env.scene_sha256) != env.scene_sha256:
            raise ValueError("Evaluation scene does not match the training scene")
        policy = actor(meta.get("lookahead", 0)).to(device).eval()
        meta["checkpoint_sha256"] = load_weights(args.run, meta, policy)
        record(env, policy, meta, args.out, device)
    finally:
        env.close()


if __name__ == "__main__":
    main()
