"""Retrain both pilots on CPU and write one traceable CSV from reloaded checkpoints."""

import argparse
import csv
import itertools
from pathlib import Path

import mujoco
import numpy as np
import torch

from . import eval_drawer, train_drawer, train_trifold
from .drawer import Drawer, pull
from .measure import ControlSamples
from .trifold import Trifold, cycle


def reference(env, door):
    env.reset()
    samples = ControlSamples()
    for t, _, _, _ in cycle(env) if door else pull(env):
        samples.sample(env)
        if door and t >= 4:
            break
    return samples.summary()


def run_fixture(name, path):
    door = name == "trifold"
    env = Trifold() if door else Drawer()
    runner = train_trifold if door else train_drawer
    task = train_trifold.TrifoldTask if door else train_drawer.DrawerTask
    data = runner.prepare(env)
    settings = (2.0, 1.0, 4.0) if door else (1.0, 0.5, 2.0)
    script = reference(env, door)
    yield dict(
        fixture=name, method="script", seed="", stage="reference", setting=settings[0], **script, success="", seconds="", opening_cm="", rmse_cm=""
    )
    for seed, method in itertools.product(range(3), train_drawer.METHODS):
        dest = path / name / f"{method}-{seed}"
        dest.mkdir(parents=True)
        algo, _, _, imitation = train_drawer.train(data, method, seed, "cpu", 300, 1600, 100, task_cls=task)
        saved = algo.state_dict()
        if door:
            saved["widths"] = list(map(float, data["widths"]))
        torch.save(saved, dest / "final.pt")
        torch.save(imitation, dest / "imitation.pt")
        if door:
            policy, widths = train_trifold.restore(env, dest / "final.pt")
        else:
            policy = eval_drawer.restore(env, dest / "final.pt")
        for stage in ("final", "imitation"):
            if stage == "imitation":
                policy.pi.load_state_dict(torch.load(dest / "imitation.pt", map_location="cpu", weights_only=True))
            for setting in settings:
                record = [] if stage == "final" and setting == settings[0] else None
                args = (widths, setting) if door else (setting,)
                metrics = runner.evaluate(env, policy, *args, record=record)
                if record is not None:
                    np.save(dest / "trajectory.npy", np.asarray(record))
                metrics.pop("damping" if door else "friction_N")
                metrics["opening_cm"] = metrics.pop("gap_cm" if door else "travel_cm")
                yield dict(fixture=name, method=method, seed=seed, stage=stage, setting=setting, **metrics)
        print(name, method, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if mujoco.__version__ != "3.15.0":
        parser.error("Install mujoco==3.15.0 for the CPU tables")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "episodes.csv").open("x", newline="") as stream:
        rows = itertools.chain.from_iterable(run_fixture(name, args.output) for name in ("drawer", "trifold"))
        first = next(rows)
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
