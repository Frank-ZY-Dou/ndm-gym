"""benchmarks/xhand_tracking/settings.json: every algorithm's default and every hand's arguments for a task parse with
train_hand's parser, select that algorithm, and name a hand and a task of the task lists; run.sh's own reading of them (a hand's
arguments that name their --config replace the algorithm's default)."""

import glob
import json
import os
import subprocess
import sys

import pytest

from ndm_gym import train_hand

BENCHMARK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "xhand_tracking")
with open(os.path.join(BENCHMARK, "settings.json")) as f:
    SETTINGS = json.load(f)
CASES = [(algo, None, None) for algo in SETTINGS]
CASES += [(algo, robot, task) for algo, entry in SETTINGS.items() for robot, tasks in entry.items() if robot != "default" for task in tasks]


def listed() -> set[tuple[str, str]]:
    pairs = set()
    for path in glob.glob(os.path.join(BENCHMARK, "*tasks.json")):
        with open(path) as f:
            suite = json.load(f)
        pairs |= {(robot, task["id"]) for robot in suite["robots"] for task in suite["tasks"]}
    return pairs


@pytest.mark.parametrize("algo, robot, task", CASES)
def test_the_arguments_parse_and_name_a_listed_hand_and_task(algo, robot, task):
    arguments = SETTINGS[algo]["default"]
    if robot is not None:
        assert (robot, task) in listed()
        own = SETTINGS[algo][robot][task]
        arguments = own if own.split()[:1] == ["--config"] else f"{arguments} {own}"  # as run.sh reads them
    assert train_hand.parse_args(["--clip", "clip", *arguments.split()]).algo == algo


def test_run_sh_reads_the_settings():
    """run.sh's own reading (its embedded Python, run as it runs it): the algorithm's default and the hand's arguments for the task; the
    hand's arguments alone when they name their --config (the Inspire hand's SuperMimic time configuration, its accurate preset)."""
    with open(os.path.join(BENCHMARK, "run.sh")) as f:
        text = f.read()
    blocks = [x.split("\nPYEOF\n")[0] for x in text.split("<<'PYEOF'\n")[1:]]  # its embedded Pythons; the one that reads the settings
    (code,) = [x for x in blocks if "settings = json.load" in x]
    path = os.path.join(BENCHMARK, "settings.json")

    def read(algo, robot, task):
        return subprocess.run([sys.executable, "-", algo, robot, task, path], input=code, capture_output=True, text=True, check=True).stdout.strip()

    assert read("supertrack", "xhand", "apple") == "--config hand-supertrack-fast --target_rate_w 4 --st_cost_mean"
    # no arguments of its own (the Allegro hand has no tool-use entry): the default alone
    assert read("supermimic", "allegro", "pour_tube") == "--config hand-supermimic-fast"
    assert read("supermimic", "inspire", "apple") == SETTINGS["supermimic"]["inspire"]["apple"]
    assert read("supermimic", "inspire", "apple").count("--config") == 1 and "hand-supermimic-accurate" in read("supermimic", "inspire", "can")
    args = train_hand.parse_args(["--clip", "clip", *read("supermimic", "inspire", "oakink_a01002").split()])
    assert (args.algo, args.iterations, args.ckpt_every, args.bptt_decay, args.target_rate_w) == ("supermimic", 6000, 200, 0.95, 12.5)
