"""Replay a saved drawer policy in MuJoCo without regenerating the demonstration."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from ndm_gym.worldmodels.mjcf import MjcfLayout
from .drawer import Drawer
from .fixture import START
from .train_drawer import DrawerTask, build, evaluate


def restore(env, checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = state["task_identity"]
    states = torch.cat((identity["q"], identity["v"]), -1).to(device)
    task = DrawerTask(states, env.dt, states.new_tensor([*START, 0.0]))
    algo = build(replace(MjcfLayout.from_model(env.model), dt=env.dt), state["method"], task, device)
    algo.load_state_dict(state)
    if torch.count_nonzero(algo.reference_actions):
        raise ValueError("Drawer deployment requires a zero action prior")
    return algo


def report(env, directory, final_only=False, device="cpu"):
    algo = restore(env, directory / "final.pt", device)

    def runs():
        return [evaluate(env, algo, f) for f in (1.0, 0.5, 2.0)]

    result = {"final": runs()}
    if final_only:
        return result
    algo.pi.load_state_dict(torch.load(directory / "imitation.pt", map_location="cpu", weights_only=True))
    result["imitation"] = runs()
    with torch.no_grad():
        algo.pi.net[-1].weight.zero_()
        algo.pi.net[-1].bias.zero_()
    result["initial"] = evaluate(env, algo, 1.0)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Policy inference device. Physics always runs on CPU.")
    parser.add_argument("--final-only", action="store_true", help="Evaluate just final.pt without loading imitation.pt")
    args = parser.parse_args()
    print(json.dumps(report(Drawer(), args.directory, args.final_only, args.device), indent=2, allow_nan=False))
