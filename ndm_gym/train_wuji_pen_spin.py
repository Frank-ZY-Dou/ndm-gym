"""Train a Wuji Hand 2 pen tracker in the exported MuJoCo Warp scene."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .algos import WUJI_PEN_SPIN_ALGOS
from .algos.wuji_pen_spin_checkpoint import CONTRACT, save_checkpoint, write_json
from .algos.wuji_pen_spin_learner import FutureMimic, FutureTrack, learn
from .sim.wuji_pen_spin import add_scene_args, create_env, fixed_layout


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=WUJI_PEN_SPIN_ALGOS, default="hand-supermimic")
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    add_scene_args(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--wm-only-iters", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--lookahead", type=int, choices=(0, 5), default=5, help="Future frames (default 5)")
    parser.add_argument("--no-graphs", action="store_true", help="Use eager world model updates")
    args = parser.parse_args(argv)
    plan = FutureMimic() if args.algo == "hand-supermimic" else FutureTrack()
    if args.lookahead == 0:
        plan = replace(plan, lookahead=0, variant="current")
    overrides = dict(worlds=args.num_envs, rounds=args.iterations, wm_only=args.wm_only_iters, horizon=args.horizon)
    plan = replace(plan, **{k: v for k, v in overrides.items() if v is not None})
    if plan.worlds < 2 or plan.horizon < 1 or plan.rounds < 2 or not 0 <= plan.wm_only < plan.rounds:
        parser.error("Need >=2 worlds, a positive horizon, >=2 iterations and 0 <= wm-only-iters < iterations")
    if not 0 <= args.seed < 2**32 or args.save_interval < 1:
        parser.error("Need a uint32 seed and positive save interval")
    return args, plan


def main(argv=None):
    args, plan = parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated CUDA device")
    device = "cuda:0"
    env = create_env(args, plan.worlds, device, True)
    try:
        torch.manual_seed(args.seed)
        rng = torch.Generator(device=device).manual_seed(args.seed + 2)
        agent = WUJI_PEN_SPIN_ALGOS[args.algo](fixed_layout(env), device, plan, rng)
        config = dict(
            **CONTRACT,
            **asdict(plan),
            algo=args.algo,
            algorithm=args.algo.removeprefix("hand-"),
            wm=agent.kind,
            seed=args.seed,
            initialization="scratch",
            gpu=torch.cuda.get_device_name(),
            backend="mjlab" if args.assets else "warp",
            graphs=not args.no_graphs,
            save_interval=args.save_interval,
        )
        if args.assets is None:
            config["scene_sha256"] = env.scene_sha256
        config["wm_hidden"] = list(plan.wm_hidden)
        args.out.mkdir(parents=True)
        write_json(args.out / "config.json", config)

        def save(k, agent, row):
            if args.assets is None:
                env.check_capacity()
            save_checkpoint(args.out, config, k, agent, row)

        with (args.out / "metrics.jsonl").open("x") as stream:
            learn(env, agent, args.seed, stream, None, save, args.save_interval, graphs=not args.no_graphs)
    finally:
        env.close()


if __name__ == "__main__":
    main()
