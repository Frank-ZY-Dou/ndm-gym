"""Offline fixture and passage checks plus a contact rollout with the pinned Panda assets."""

from math import sqrt
from pathlib import Path

import mujoco
import numpy as np
import pytest

from benchmarks.folding_doors import drawer, panda
from benchmarks.folding_doors.clearance import Aperture, Panel


def test_passive_drawer():
    model = mujoco.MjModel.from_xml_path(str(Path(drawer.__file__).with_name("drawer.xml")))
    data = mujoco.MjData(model)
    assert (model.nq, model.nu, model.neq) == (1, 0, 0)
    np.testing.assert_allclose(model.joint("slide").range, [0, 0.20])
    mujoco.mj_step(model, data, nstep=250)
    assert data.qpos[0] == pytest.approx(0.0)
    # External force on the fixture for a rail unit test only.
    body = model.body("drawer").id
    data.xfrc_applied[body, 0] = -5
    mujoco.mj_step(model, data, nstep=500)
    assert 0.199 < data.qpos[0] < 0.202
    data.xfrc_applied[body, 0] = 5
    mujoco.mj_step(model, data, nstep=500)
    assert -0.002 < data.qpos[0] < 0.001


@pytest.fixture
def panda_drawer():
    if not (panda.CACHE / "panda.xml").exists():
        pytest.skip("Run python -m benchmarks.folding_doors.panda for the Panda contact rollout")
    return drawer.Drawer()


def test_panda_contact_pull(panda_drawer):
    env = panda_drawer
    assert env.model.nu == 8
    assert env.grasped() and abs(env.travel) < 0.001
    with pytest.raises(ValueError):
        env.step(np.full(8, np.nan))
    run = list(drawer.pull(env))
    assert all(row[2] for row in run)
    assert run[-1][3] and 0.18 <= env.travel <= 0.201
    assert all(row[1] >= 0.9 for row in run[-25:])
    assert 0.5 <= run[-1][0] <= 10
    with pytest.raises(RuntimeError):
        env.step(np.zeros(8))
    env.reset()
    released = list(drawer.pull(env, grip=255))
    assert not released[-1][2] and not released[-1][3]
    assert released[-1][0] == pytest.approx(10.0)
    assert max(row[1] for row in released) < 0.01


@pytest.mark.parametrize("held_before_step, expected", [(248, False), (249, True)])
def test_hold_then_slip(panda_drawer, monkeypatch, held_before_step, expected):
    env = panda_drawer
    assert env.model.opt.timestep == pytest.approx(0.002)
    env.held = held_before_step
    # The first physics step still clears the threshold. The remaining nine fall short.
    travel = iter([0.19] + [0.17] * (drawer.SUBSTEPS - 1))

    def slip(model, data):
        data.joint("slide").qpos[0] = next(travel)

    monkeypatch.setattr(mujoco, "mj_step", slip)
    _, progress, done, success = env.step(env.data.ctrl.copy())
    assert progress == pytest.approx(0.85)
    assert done == success == expected


def test_corrupt_panda_input_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(panda, "CACHE", tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/finger_0.obj").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        panda.panda_path()


def test_closed_and_calibrated_open():
    frame = Aperture(0.9, -0.1, 0.1, 0.005)
    closed = [Panel((i * 0.3, 0), ((i + 1) * 0.3, 0), 0.012) for i in range(3)]
    # A stack with an outer edge at 6 cm leaves 84 cm before side margins.
    stack = [Panel((x, 0), (x, 0.3), 0.012) for x in (0.006, 0.030, 0.054)]
    maximum = frame.widest(stack)
    assert maximum == pytest.approx(0.83)
    assert frame.measure(closed, maximum) == pytest.approx((0, 0))
    assert frame.measure(stack, maximum) == pytest.approx((83, 1))
    with pytest.raises(ValueError):
        frame.measure(stack, 0.80)


def test_identical_handle_position_different_passage():
    frame = Aperture(0.9, -0.1, 0.1, 0.005)
    # Intersect two circles of radius 30 cm to find both possible first hinges.
    x, y = 0.49, 0.24
    k = sqrt(0.30**2 / (x * x + y * y) - 0.25)

    def fold(sign):
        hinge = (x / 2 - sign * y * k, y / 2 + sign * x * k)
        points = [(0.0, 0.0), hinge, (x, y), (0.67, 0.0)]
        return [Panel(a, b, 0.012) for a, b in zip(points, points[1:])]

    blocked, clear = fold(-1), fold(1)
    assert blocked[-1] == clear[-1]
    assert frame.widest(blocked) == pytest.approx(0.2152)
    assert frame.widest(clear) == pytest.approx(0.487829915)
    assert frame.widest(blocked) < 0.25 < frame.widest(clear)
    assert frame.widest(blocked[::2]) > 0.25  # Ignoring the middle panel would give a false pass.


def test_depth_clipping_overlap_and_frame_edges():
    frame = Aperture(1, -0.1, 0.1)
    diagonal = Panel((0, 0), (0.8, 0.8), 0.02)
    assert frame.widest([diagonal]) == pytest.approx(0.9 - 0.01 * sqrt(2))
    spans = [Panel((x, 0), (y, 0), 0.01) for x, y in ((0.7, 1.2), (-0.4, 0.1), (0.05, 0.2), (0.25, 0.3))]
    assert frame.widest(spans) == pytest.approx(0.4)
    assert frame.widest([Panel((0, 0.2), (1, 0.2), 0.01)]) == 1
    with pytest.raises(ValueError):
        frame.widest([Panel((0, 0), (0, 0), 0.01)])
