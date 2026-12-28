"""Record one Wuji-MJLab command, or compare a standalone Warp step to that recording."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ndm_gym.sim.wuji_pen_spin import make_env, physical_state, verify_assets
from ndm_gym.sim.wuji_pen_spin_warp import PenCollector


@torch.no_grad()
def snapshot(env, raw):
    native = isinstance(env, PenCollector)
    motion = env.motion if native else env.command_manager.get_term("motion")
    obs, _ = env.reset(seed=40703)

    def state(key):
        return (getattr(env, key) if native else getattr(env.sim.data, key)).clone()

    data = dict(
        ids=motion.trajectory_ids.clone(), step=motion.time_steps.clone(), obs=obs["policy"].clone(), qpos=state("qpos"), qvel=state("qvel"), raw=raw
    )
    obs, _, term, timeout, _ = env.step(raw)
    q, v = physical_state(env)
    targets = env.ctrl if native else env.action_manager.get_term("joint_pos")._targets
    data.update(target=targets, obs1=obs["policy"], q1=q, v1=v, term=term, timeout=timeout)
    return {k: v.cpu().numpy() for k, v in data.items()}


def compare(actual, expected):
    for k in ("ids", "step", "term", "timeout"):
        np.testing.assert_array_equal(actual[k], expected[k], err_msg=k)
    for k, tol in dict(qpos=2e-6, qvel=5e-5, obs=2e-6, target=2e-6).items():
        np.testing.assert_allclose(actual[k], expected[k], atol=tol, rtol=0, err_msg=k)
    # Contacts are sensitive to solver version and GPU reduction order.
    # Report successor differences separately from the reset and action checks.
    for k in ("qpos", "qvel", "obs", "target", "q1", "v1", "obs1"):
        delta = np.abs(actual[k] - expected[k])
        if not np.isfinite(delta).all():
            raise ValueError(f"Non-finite {k}")
        print(f"{k}  max={delta.max():.7g}  mean={delta.mean():.7g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--assets", type=Path, help="Record from the pinned Wuji environment")
    source.add_argument("--scene", type=Path, help="Check the exported scene against the recording")
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda:0"
    if args.assets:
        recipe = verify_assets(args.assets)
        args.fixtures.mkdir(parents=True, exist_ok=False)
    for training in (False, True):
        path = args.fixtures / ("train.npz" if training else "eval.npz")
        if args.assets:
            raw = torch.linspace(-0.04, 0.04, 960, device=device).view(48, 20)
            env = make_env(recipe, 48, device, training, replay=True)
        else:
            with np.load(path, allow_pickle=False) as archive:
                expected = dict(archive)
            raw = torch.as_tensor(expected["raw"], device=device)
            env = PenCollector(args.scene, 48, device, training)
        try:
            actual = snapshot(env, raw)
            if args.assets:
                np.savez(path, **actual)
            else:
                print(path.name)
                compare(actual, expected)
        finally:
            env.close()


if __name__ == "__main__":
    main()
