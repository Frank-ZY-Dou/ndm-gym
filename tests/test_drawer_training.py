"""Exercise the actual Door algorithms, including the critic's terminal goal."""

import csv
import itertools
import re
import sys
from dataclasses import replace
from operator import itemgetter
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

if sys.platform == "win32":
    pytest.skip("NDM algorithms require POSIX signals", allow_module_level=True)

from benchmarks.folding_doors import panda
from benchmarks.folding_doors.drawer import Drawer
from benchmarks.folding_doors.eval_drawer import report
from benchmarks.folding_doors.measure import ControlSamples
from benchmarks.folding_doors.train_drawer import DrawerTask, build, evaluate, prepare, train
from ndm_gym.worldmodels.mjcf import MjcfLayout


def test_control_samples():
    env = SimpleNamespace(data=SimpleNamespace(ctrl=np.zeros(8)), grasped=iter([True, False, True]).__next__)
    samples = ControlSamples()
    for value in (0, 1, -1):
        env.data.ctrl[0] = 0.007 * value
        env.data.ctrl[7] = 2 * abs(value)
        samples.sample(env)
    result = samples.summary()
    assert result["lost_grasp"]
    assert result["contact_fraction"] == 2 / 3
    assert result["arm_mrad"] == pytest.approx(1.5)
    assert result["gripper_delta"] == 1


def test_cpu_pilot_coverage():
    with Path(panda.__file__).with_name("episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for fixture, settings in (("drawer", [1, 0.5, 2]), ("trifold", [2, 1, 4])):
        expected = set(itertools.product(["supertrack", "supermimic"], "012", ["final", "imitation"], settings))
        expected.add(("script", "", "reference", settings[0]))
        for row in rows:
            if row["fixture"] == fixture:
                expected.remove((row["method"], row["seed"], row["stage"], float(row["setting"])))
                fraction = int(row["contact_samples"]) / int(row["samples"])
                assert fraction == float(row["contact_fraction"])
                assert (fraction < 1) == (row["lost_grasp"] == "True")
        assert not expected


@pytest.mark.parametrize(
    ("page", "fixture", "settings", "nominal"),
    [("drawer_pilot.md", "drawer", ["0.5", "1.0", "2.0"], "1.0"), ("trifold_pilot.md", "trifold", ["1.0", "2.0", "4.0"], "2.0")],
)
def test_pilot_pages_match_episodes(page, fixture, settings, nominal):
    """Recompute every table cell of the pilot pages from episodes.csv, in the pages' own format."""
    folder = Path(panda.__file__).parent
    with (folder / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    rows = [row for row in episodes if row["fixture"] == fixture]
    text = (folder / page).read_text(encoding="utf-8")
    blocks = [block.splitlines() for block in re.findall(r"(?:^\|.*\|\n)+", text + "\n", re.M)]
    # The first table states the goal. Drop each separator row.
    _, measures, by_seed, actions = ([[cell.strip() for cell in line.strip("|").split("|")] for line in block[:1] + block[2:]] for block in blocks)

    def pick(method, stage):
        return [row for row in rows if (row["method"], row["stage"]) == (method, stage)]

    def span(group, key, digits):
        values = [float(row[key]) for row in group]
        return f"{np.mean(values):.{digits}f} ({min(values):.{digits}f}–{max(values):.{digits}f})"

    def lost(group):
        total = sum(int(row["samples"]) for row in group)
        missing = total - sum(int(row["contact_samples"]) for row in group)
        return f"{missing} of {total:,} ({100 * missing / total:.2f}%)"

    def episode(row):
        contact = 100 * int(row["contact_samples"]) / int(row["samples"])
        dagger = " †" if row["contact_samples"] != row["samples"] else ""
        return f"{float(row['seconds']):.2f} / {float(row['opening_cm']):.2f} / {float(row['rmse_cm']):.3f} / {contact:.1f}%{dagger}"

    def action(group):
        counts = sorted({int(row["samples"]) for row in group})
        samples = f"{counts[0]}–{counts[-1]}" if len(counts) > 1 else str(counts[0])
        return [samples, *(f"{np.mean([float(row[key]) for row in group]):.2f}" for key in ("arm_mrad", "gripper_delta"))]

    groups = [pick("supertrack", "final"), pick("supermimic", "final"), pick("supertrack", "imitation")]
    assert [len(group) for group in groups] == [9, 9, 9]
    assert [row | {"method": ""} for row in groups[2]] == [row | {"method": ""} for row in pick("supermimic", "imitation")]

    for header in (measures[0][1:], by_seed[0][2:]):
        assert header[:2] == ["SuperTrack", "SuperMimic"] and header[2].startswith("Imitation") and len(header) == 3
    assert [row[1:] for row in measures[1:]] == [
        [f"{sum(row['success'] == 'True' for row in group)}/{len(group)}" for group in groups],
        [f"{sum(row['contact_samples'] == row['samples'] for row in group)}/{len(group)}" for group in groups],
        [lost(group) for group in groups],
        [span(group, "rmse_cm", 3) for group in groups],
        [span(group, "seconds", 2) for group in groups],
    ]

    assert by_seed[1:] == [
        [seed, f"{float(setting):g}", *(episode(row) for group in groups for row in group if (row["seed"], row["setting"]) == (seed, setting))]
        for seed, setting in itertools.product("012", settings)
    ]

    at_nominal = [pick("script", "reference")] + [[row for row in group if row["setting"] == nominal] for group in groups]
    names = ["Script", "SuperTrack", "SuperMimic", "Imitation"]
    assert actions[1:] == [[name, *action(group)] for name, group in zip(names, at_nominal, strict=True)]

    run = itemgetter("fixture", "method", "seed", "setting")
    start = {run(row): float(row["rmse_cm"]) for row in episodes if row["stage"] == "imitation"}
    above = [row["fixture"] for row in episodes if row["stage"] == "final" and float(row["rmse_cm"]) > start[run(row)]]
    words = " ".join(text.split())
    assert f" {above.count(fixture)} of 18 episodes" in words and f" {len(above)} of 36 " in words


@pytest.mark.parametrize("method", ["supertrack", "supermimic"])
def test_drawer_policy_update_without_assets(method):
    joints = "".join(f'<body><joint name="j{i}"/><geom size=".02"/></body>' for i in range(10))
    ctrl = "".join(f'<position joint="j{i}"/>' for i in range(8))
    model = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{joints}</worldbody><actuator>{ctrl}</actuator></mujoco>")
    task = DrawerTask(torch.linspace(0, 0.2, 6)[:, None].expand(-1, 20), 0.02, torch.zeros(8))
    algo = build(replace(MjcfLayout.from_model(model), dt=task.dt), method, task, "cpu")
    assert torch.count_nonzero(algo.reference_actions) == 0
    frame = torch.tensor([0, 1])
    state = task.q[frame], task.v[frame]
    assert torch.equal(task.goal(state, frame + 4), task.q[[5, 5]])
    ix = frame + torch.arange(5)[:, None]
    controls = task.setpoint(algo.reference_actions[ix[:-1]])
    algo.opt_wm.zero_grad()
    algo.wm_loss(task.q[ix], task.v[ix], controls).backward()
    algo.opt_wm.step()
    before = algo.pi.net[-1].weight.detach().clone()
    loss, grad = algo.policy_update(state, frame, algo.reference_actions[frame])
    assert torch.isfinite(loss) and grad > 0
    assert not torch.equal(before, algo.pi.net[-1].weight)
    if method == "supermimic":
        assert torch.isfinite(algo.last_value_loss)


@pytest.mark.parametrize("method", ["supertrack", "supermimic"])
def test_drawer_checkpoint(tmp_path, method):
    if not (panda.CACHE / "panda.xml").exists():
        pytest.skip("Fetch Panda assets for physical replay")
    env = Drawer()
    algo, _, trace, imitation = train(prepare(env), method, 0, "cpu", 2, 2, 2)
    assert len(trace) == 6
    expected = evaluate(env, algo, 1.0)
    checkpoint = tmp_path / "final.pt"
    torch.save(algo.state_dict(), checkpoint)
    torch.save(imitation, tmp_path / "imitation.pt")
    metrics = report(env, tmp_path)
    assert metrics["final"][0] == expected
    assert not metrics["initial"]["success"]
    assert env.model.dof_frictionloss[env.model.joint("slide").dofadr[0]] == 1.0
