"""The online comparison on CPU: eight tuning runs on seed 3, 24 runs on seeds 0-2, then one evaluation on the test conditions.

``run`` keeps finished runs when it is started again. An unfinished one is set aside and begins anew.
``test`` waits until all 24 runs of a set have ended and evaluates their final checkpoints once.
Each definition of the recorded velocity is a set of its own with all 32 runs. The pilot's definition is the main one.
With ``--end-on-failure`` a training episode ends 15 cm from the reference. Such a set has the 8 tuning runs and the 12 runs without
imitation: with it the policies are at the target before the first training episode.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
import csv
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys

FIXTURES, METHODS = ("drawer", "trifold"), ("supertrack", "supermimic")
RATES = (1e-5, 3e-5)  # the actor's: trial A is the pilot's setting, trial B changes nothing else
TUNING_SEED, SEEDS = 3, (0, 1, 2)
TUNING_CAP, CAP = 20_000, 100_000
NOISE = 0.01
VELOCITIES = ("end", "mean")  # at the end of the control step, as in the pilot, or the step's change of position over its length


@dataclass(frozen=True)
class Job:
    fixture: str
    method: str
    seed: int
    imitation: bool
    actor_lr: float
    cap: int
    velocity: str
    end_on_failure: bool = False

    @property
    def path(self):
        root = set_folder(self.velocity, self.end_on_failure)
        if self.seed == TUNING_SEED:
            return root / "tuning" / f"{self.fixture}-{self.method}-{self.actor_lr:g}"
        arm = "imitation" if self.imitation else "no_imitation"
        return root / "runs" / f"{self.fixture}-{self.method}-{arm}-{self.seed}"

    def options(self):
        names = ("fixture", "method", "seed", "actor_lr", "velocity", "cap")
        return {name: getattr(self, name) for name in names} | {"noise": NOISE}

    def command(self, root):
        words = [word for key, value in self.options().items() for word in ("--" + key.replace("_", "-"), str(value))]
        flags = ["--imitation" if self.imitation else "--no-imitation", *(["--end-on-failure"] if self.end_on_failure else [])]
        return [sys.executable, "-m", "benchmarks.folding_doors.online", *words, *flags, "--output", str(root / self.path)]


def set_folder(velocity, end_on_failure=False):
    """A set's folder."""
    return Path(f"{velocity}-end_on_failure" if end_on_failure else velocity)


def tuning(velocity, fixtures=FIXTURES, end_on_failure=False):
    """Without imitation. With it both trials can reach the target before the first transition, and nothing would tell them apart."""
    return [Job(f, m, TUNING_SEED, False, rate, TUNING_CAP, velocity, end_on_failure) for f, m, rate in product(fixtures, METHODS, RATES)]


def counted(velocity, rates, end_on_failure=False):
    """Each tuned rate is used with and without imitation, or without it only if training episodes end on failure."""
    arms = (False,) if end_on_failure else (False, True)
    return [Job(f, m, seed, arm, rates[f][m], CAP, velocity, end_on_failure) for f, arm, m, seed in product(rates, arms, METHODS, SEEDS)]


def read(folder):
    """A finished run: its summary and the rows of its last validation."""
    done = json.loads((folder / "done.json").read_text())
    with (folder / "validation.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["transitions"]) == done["transitions"]]
    return done, rows


def score(folder):
    """Fewest transitions to the target, then most validation successes, then lowest mean tracking error.

    A trial that misses the target ends at the cap with fewer successes, so it never comes before one that reaches it.
    """
    done, rows = read(folder)
    return done["transitions"], -done["opened"], sum(float(row["rmse_cm"]) for row in rows) / len(rows)


def select(root, velocity, fixtures=FIXTURES, end_on_failure=False):
    """The better trial of each method on each fixture. A complete tie keeps trial A."""
    trials = {(job.fixture, job.method, job.actor_lr): score(root / job.path) for job in tuning(velocity, fixtures, end_on_failure)}
    return {f: {m: min(RATES, key=lambda rate: trials[f, m, rate]) for m in METHODS} for f in fixtures}


def finished(root, job):
    """Whether the run is complete. A complete run of another configuration or on other validation conditions is an error."""
    from . import conditions

    folder = root / job.path
    if not (folder / "done.json").exists():
        return False
    config = json.loads((folder / "config.json").read_text())
    config["cap"] = config["budget"]["cap"]
    items = json.dumps(conditions.load(job.fixture, "validation"))
    expected = job.options() | {"imitation": job.imitation, "conditions": hashlib.sha256(items.encode()).hexdigest()}
    wrong = {key: config[key] for key, value in expected.items() if config[key] != value}
    if config.get("end_on_failure", False) != job.end_on_failure:  # runs from before the option have no such entry
        wrong["end_on_failure"] = not job.end_on_failure
    if wrong:
        raise ValueError(f"{folder} was run with another configuration: {wrong}")
    return True


def execute(root, jobs, cpus):
    """Run what is missing, one run on each CPU. The study does not go on after a failed run."""
    free = Queue()
    for cpu in cpus:
        free.put(cpu)

    def one(job):
        folder = root / job.path
        if finished(root, job):
            return True
        if folder.exists():
            aside = next(p for k in range(1, 1000) if not (p := folder.with_name(f"{folder.name}.interrupted{k}")).exists())
            folder.rename(aside)
        folder.parent.mkdir(parents=True, exist_ok=True)
        cpu = free.get()
        try:
            with folder.with_name(folder.name + ".log").open("a") as log:
                command = ["taskset", "-c", str(cpu), *job.command(root)]
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}).returncode
        finally:
            free.put(cpu)
        return code == 0 and finished(root, job)

    with ThreadPoolExecutor(len(cpus)) as pool:
        failed = [str(job.path) for job, ok in zip(jobs, pool.map(one, jobs)) if not ok]
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")


def summary(rows, split):
    """One run's episodes on one split. Rows from a file hold text."""
    samples, contacts = (sum(int(row[key]) for row in rows) for key in ("samples", "contact_samples"))
    return {
        f"{split}_opened": sum(str(row["success"]) == "True" for row in rows),
        f"{split}_lost_contact": sum(str(row["lost_grasp"]) == "True" for row in rows),
        f"{split}_contact_fraction": contacts / samples,
        f"{split}_rmse_cm": sum(float(row["rmse_cm"]) for row in rows) / len(rows),
    }


def motion(rows):
    """One run's test episodes: the highest joint speed as a share of the limit, and the episodes with other contacts on the fixture."""
    touched = {part: sum(row[f"{part}_samples"] > 0 for row in rows) for part in ("link", "finger")}
    return {"test_joint_speed": max(row["joint_speed"] for row in rows)} | {f"test_{part}_episodes": n for part, n in touched.items()}


def examine(root, job, env):
    """The last checkpoint of a finished run on the test conditions: its episodes and one line for the run."""
    from . import conditions, eval_drawer, train_trifold
    from .online import assess

    (done, last), config = read(root / job.path), json.loads((root / job.path / "config.json").read_text())
    checkpoint = root / job.path / f"{done['transitions']:06d}.pt"
    restored = train_trifold.restore(env, checkpoint) if job.fixture == "trifold" else (eval_drawer.restore(env, checkpoint), None)
    rows = assess(job.fixture, env, *restored, conditions.load(job.fixture, "test"), motion=True)
    ident = dict(velocity=job.velocity, end_on_failure=job.end_on_failure, fixture=job.fixture, imitation=job.imitation)
    ident |= dict(method=job.method, seed=job.seed)
    line = ident | dict(actor_lr=job.actor_lr) | {key: done[key] for key in ("transitions", "reached", "zero_step")}
    line |= summary(last, "validation") | summary(rows, "test") | motion(rows)
    line |= dict(demo_transitions=config["demo_transitions"], validation_transitions=done["validation_transitions"])
    line["test_transitions"] = sum(row["samples"] for row in rows)
    return [ident | row for row in rows], line | {f"{key}_s": round(value, 1) for key, value in done["seconds"].items()}


def test(root, velocity, end_on_failure=False):
    """Evaluate every final checkpoint of a set once."""
    from .conditions import ENVS
    from .online import Table

    trials = [str(job.path) for job in tuning(velocity, end_on_failure=end_on_failure) if not finished(root, job)]
    jobs = [] if trials else counted(velocity, select(root, velocity, end_on_failure=end_on_failure), end_on_failure)
    missing = trials + [str(job.path) for job in jobs if not finished(root, job)]
    if missing or len(jobs) != (12 if end_on_failure else 24):
        raise SystemExit(f"The test waits for all runs. Missing: {', '.join(missing)}")
    episodes, runs = (Table(root / set_folder(velocity, end_on_failure) / f"online_{name}.csv") for name in ("test", "runs"))
    envs = {name: make() for name, make in ENVS.items()}
    for job in jobs:
        rows, line = examine(root, job, envs[job.fixture])
        episodes.add(*rows)
        runs.add(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "test"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Runs at a time. Each takes one CPU and about 1 GB")
    parser.add_argument("--fixtures", nargs="+", choices=FIXTURES, default=list(FIXTURES), help="Only these, to share the runs between machines")
    parser.add_argument("--velocity", nargs="+", choices=VELOCITIES, default=["end"], help="The sets, in this order")
    parser.add_argument("--end-on-failure", action="store_true", help="The sets whose training episodes end 15 cm from the reference")
    args = parser.parse_args()
    ending = args.end_on_failure
    if args.stage == "test":
        import torch

        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for velocity in args.velocity:
            test(args.output, velocity, ending)
        return
    cpus = sorted(os.sched_getaffinity(0))[: args.workers]
    if not 1 <= args.workers <= len(cpus):
        parser.error("One CPU is needed for each worker")
    args.output.mkdir(parents=True, exist_ok=True)
    execute(args.output, [job for velocity in args.velocity for job in tuning(velocity, args.fixtures, ending)], cpus)
    rates = {velocity: select(args.output, velocity, args.fixtures, ending) for velocity in args.velocity}
    execute(args.output, [job for velocity in args.velocity for job in counted(velocity, rates[velocity], ending)], cpus)


if __name__ == "__main__":
    main()
