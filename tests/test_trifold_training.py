"""Geometry, contact and checkpoint checks for training on the guided door."""

import sys

import numpy as np
import pytest
import torch

if sys.platform == "win32":
    pytest.skip("NDM algorithms require POSIX signals", allow_module_level=True)

from benchmarks.folding_doors import panda
from benchmarks.folding_doors.trifold import CLOSED, FRAME, LENGTH, MAX_GAP, OPEN, Trifold
from benchmarks.folding_doors.clearance import Panel
from benchmarks.folding_doors.train_trifold import TrifoldTask, clearance, evaluate, prepare, restore, train


def test_ideal_width_from_rail():
    angles = np.linspace(CLOSED, OPEN, 51)
    travel = torch.tensor(FRAME.width - LENGTH * np.cos(angles), requires_grad=True)
    gaps = clearance(travel)
    for theta, width in zip(angles, gaps.detach()):
        dx, dy = 0.12 * np.cos(theta), 0.12 * np.sin(theta)
        points = [(0, 0), (dx, dy), (3 * dx, -dy), (4 * dx, 0)]
        panels = [Panel(a, b, 0.006) for a, b in zip(points, points[1:])]
        assert width.item() == pytest.approx(FRAME.widest(panels), abs=1e-7)
    assert gaps[-1].item() == pytest.approx(MAX_GAP)
    gaps.sum().backward()
    assert torch.isfinite(travel.grad).all()


@pytest.mark.parametrize("method", ["supertrack", "supermimic"])
def test_trifold_fit_and_physical_replay(tmp_path, method):
    if not (panda.CACHE / "panda.xml").exists():
        pytest.skip("Fetch Panda assets to run training checks")
    env = Trifold()
    data = prepare(env)
    assert data["states"].shape == (201, 20)
    assert env.model.nq == 13 and data["layout"]["nq"] == 10
    assert data["reduction_error_mm"] < 1.0
    algo, _, _, _ = train(data, method, 0, "cpu", 2, 2, 2, task_cls=TrifoldTask)
    path = tmp_path / "final.pt"
    torch.save({**algo.state_dict(), "widths": list(map(float, data["widths"]))}, path)
    replay, widths = restore(env, path)
    result = evaluate(env, replay, widths, 4.0)
    assert not result["success"]
    assert result["seconds"] == 10.0
    assert env.model.dof_damping[env.model.joint("rail").dofadr[0]] == 2.0
    assert result == evaluate(env, algo, widths, 4.0)
