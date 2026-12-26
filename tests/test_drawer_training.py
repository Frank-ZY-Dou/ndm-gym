"""Exercise the actual Door algorithms, including the critic's terminal goal."""

import csv
import itertools
import sys
from dataclasses import replace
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
