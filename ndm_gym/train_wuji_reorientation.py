"""Train goal-conditioned Wuji Hand 2 cube reorientation in NDM Gym from an exported MuJoCo scene."""

import argparse
import json
from pathlib import Path
import time

import torch

from .algos import WUJI_REORIENTATION_ALGOS
from .algos.wuji_reorientation_algos import ALGO, NATIVE_FORMAT, load_checkpoint
from .algos.wuji_reorientation_learner import Learner, TrainingConfig, collection_steps, replay_buffer
from .sim.wuji_reorientation import CubeCollector, verify_scene
from .tasks.wuji_reorientation import TASK
from .tasks.wuji_reorientation_reference import REVISION, digest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.set_defaults(task=TASK)
    p.add_argument("--algo", choices=sorted(WUJI_REORIENTATION_ALGOS), default=ALGO)
    p.add_argument("--horizon", type=int, default=32, help="imagined control steps per policy update")
    p.add_argument("--scene", type=Path, default=Path("data/wuji_reorientation/scene"), help="exported Hand 2 scene")
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--iterations", type=int, default=8000, help="total iterations, including WM warmup")
    p.add_argument("--wm-only-iters", type=int, default=500, help="iterations before the first actor update")
    p.add_argument("--save-interval", type=int, default=500, help="iterations between checkpoints, final always saved")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                   help="compile model and policy operations (may change numerical results)")
    args = p.parse_args(argv)
    if not 0 <= args.seed < 2**32 or args.num_envs < 2 or args.save_interval < 1:
        p.error("expected a uint32 seed, at least two environments and a positive save interval")
    if args.horizon < 1:
        p.error("--horizon must be positive")
    if not 0 <= args.wm_only_iters < args.iterations:
        p.error("require 0 <= --wm-only-iters < --iterations to train the actor")
    return args


@torch.no_grad()
def collect(env, learner: Learner, replay, steps):
    for _ in range(steps):
        raw = learner.actor(env.obs)
        noisy = (raw + learner.cfg.action_noise * torch.randn_like(raw)).clamp(-1, 1)
        tr = env.step(noisy)
        learner.observe(tr)
        replay.add(tr)


def train(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    verify_scene(args.scene)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Wuji training requires exactly one visible CUDA GPU")
    torch.manual_seed(args.seed)
    cfg = TrainingConfig(seed=args.seed, num_envs=args.num_envs, horizon=args.horizon, compile=args.compile)
    env = CubeCollector(args.scene, cfg.num_envs)
    algorithm = WUJI_REORIENTATION_ALGOS[args.algo]
    learner = algorithm.learner(env.task, cfg, env.device)
    replay = replay_buffer(1000, cfg.num_envs, env.device)
    args.out.mkdir(parents=True, exist_ok=False)
    run = dict(task=TASK, algo=args.algo, format_version=NATIVE_FORMAT, seed=args.seed, num_envs=cfg.num_envs,
               scene_sha256=digest(args.scene / "scene.json"), wuji_revision=REVISION,
               horizon=cfg.horizon, wm_only_iters=args.wm_only_iters, iterations=args.iterations, save_interval=args.save_interval)
    (args.out / "config.json").write_text(json.dumps(run, indent=2) + "\n")
    started = time.perf_counter()
    collect(env, learner, replay, 64)
    steps = 64 * cfg.num_envs
    final = args.out / "model_final.pt"
    with (args.out / "metrics.jsonl").open("w", buffering=1) as log:
        for i in range(1, args.iterations + 1):
            n = collection_steps(i)
            collect(env, learner, replay, n)
            steps += n * cfg.num_envs
            stats = learner.update(replay, policy=i > args.wm_only_iters)
            save = i % args.save_interval == 0 or i == args.iterations
            if save or i in (1, args.wm_only_iters + 1) or i % 50 == 0:
                env.check()
                success, drop, timeout = env.counts.tolist()
                row = dict(iteration=i, sim_steps=steps, successes=success, drops=drop, timeouts=timeout,
                           wall_seconds=time.perf_counter() - started, **{k: v.item() for k, v in stats.items()})
                line = json.dumps(row, allow_nan=False)
                print(line, flush=True)
                print(line, file=log)
            if save:
                state = learner.checkpoint(i, steps, row["wall_seconds"])
                state["config"].update(run)
                path = args.out / f"model_{i}.pt"
                torch.save(state, path)
                if i == args.iterations:
                    final.hardlink_to(path)
    # Publish a completed run only after independently loading both exported networks.
    state = load_checkpoint(final)
    algorithm.actor_from_checkpoint(state)
    algorithm.world_model_from_checkpoint(state)
    run.update(iteration=args.iterations, sim_steps=steps, checkpoint=final.name, sha256=digest(final))
    (args.out / "ndm_run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run))


def main():
    torch.set_num_threads(1)
    train(parse_args())


if __name__ == "__main__":
    main()
