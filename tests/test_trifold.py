"""Checks for the guided three-panel fixture, independent of the drawer tests."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from benchmarks.folding_doors import panda, trifold


def test_passive_guide_and_fold_direction():
    xml = Path(trifold.__file__).with_suffix(".xml")
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    assert model.nu == 0
    mujoco.mj_forward(model, data)
    first, middle, last = trifold.panels(data)
    assert first.end[1] > 0 > middle.end[1]
    assert last.end == pytest.approx((trifold.FRAME.width, 0), abs=1e-7)
    assert trifold.FRAME.widest([first, middle, last]) == 0
    # Bench check without the Panda. Apply only a horizontal load on the carriage.
    carriage = model.body("carriage").id
    for force, expected in ((-1.0, trifold.STROKE), (1.0, 0.0)):
        data.xfrc_applied[carriage, 0] = force
        mujoco.mj_step(model, data, nstep=850)
        mujoco.mj_forward(model, data)
        assert data.joint("rail").qpos[0] == pytest.approx(expected, abs=0.003)
        assert data.joint("fold1").qpos[0] == pytest.approx(-data.joint("fold2").qpos[0], abs=0.002)
        assert trifold.FRAME.widest(trifold.panels(data)) == pytest.approx(trifold.MAX_GAP if force < 0 else 0, abs=0.003)


def test_panda_handle_only_round_trip():
    if not (panda.CACHE / "panda.xml").exists():
        pytest.skip("Run python -m benchmarks.folding_doors.panda for the contact rollout")
    env = trifold.Trifold()
    handle = env.model.geom("handle").id
    assert env.model.nu == 8
    assert trifold.FRAME.widest(trifold.panels(env.data)) == 0
    for t, cm, fraction, grasped in trifold.cycle(env):
        assert grasped
        assert all(handle in contact.geom for contact in env.data.contact)
        assert np.linalg.norm(env.data.site("tip").xpos - env.data.site("pin").xpos) < 0.0001
        first, middle, _ = trifold.panels(env.data)
        assert first.end[1] > 0 > middle.end[1]
        assert 0 <= fraction <= 1
        if 3.5 <= t <= 4:
            assert cm == pytest.approx(100 * trifold.MAX_GAP, abs=0.1)
            assert env.travel == pytest.approx(trifold.STROKE, abs=0.001)
        if t >= 7.8:
            assert cm == 0
            assert abs(env.travel) < 0.001
    assert env.data.time == pytest.approx(8)
    env.reset()
    for _, cm, _, _ in trifold.cycle(env, grip=255):
        assert cm == 0
        assert abs(env.travel) < 0.001
