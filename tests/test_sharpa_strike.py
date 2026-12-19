"""The Sharpa tool-use study's strike measure (benchmarks/sharpa_tool_use/strike.py), on the CPU."""

import importlib.util
import os

import mujoco
import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("strike", os.path.join(REPO, "benchmarks", "sharpa_tool_use", "strike.py"))
strike = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strike)

SCENE = """
<mujoco>
  <option timestep="{dt}" gravity="0 0 0"/>
  <worldbody>
    <geom name="nail" type="box" size="0.015 0.015 0.03" pos="0 0 0.03"/>
    <body name="tool" pos="0 0 0.08">
      <freejoint name="tool_free"/>
      <geom name="head" type="box" size="0.02 0.02 0.02" mass="0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_strikes_window_and_separation():
    s = strike.Strikes(window=2)
    for step, j in enumerate([0.0, 0.5, 0.25, 0.1, 0.0, 0.0, 0.2, 0.0, 0.3, 0.3, 0.3]):
        s.update(step, j)
    # three strikes; each sums its first two steps of contact only (the third step of a contact is not counted)
    assert [x["step"] for x in s.strikes] == [1, 6, 8]
    assert [x["impulse"] for x in s.strikes] == pytest.approx([0.75, 0.2, 0.6])
    assert s.largest_between(0, 7) == pytest.approx(0.75)
    assert s.largest_between(5, 10) == pytest.approx(0.6)
    assert s.largest_between(2, 5) == 0.0


def test_a_strike_needs_speed_and_impulse():
    s = strike.Strikes(window=2)
    for step, j, v in [(0, 0.0, 0.0), (1, 0.4, 0.2), (2, 0.4, 0.0), (3, 0.0, 0.0), (4, 0.05, 1.5), (5, 0.0, 0.0),
                       (6, 0.3, 1.2), (7, 0.0, 0.0)]:  # fmt: skip
        s.update(step, j, v)
    assert [x["speed"] for x in s.strikes] == pytest.approx([0.2, 1.5, 1.2])  # the speed before the strike's first step
    # a slow push with a large impulse, and a fast touch with a small one, do not count; a fast, strong strike does
    assert not s.struck_between(0, 5, j_min=0.1, v_min=1.0)
    assert s.struck_between(0, 7, j_min=0.1, v_min=1.0)
    assert s.struck_between(0, 3, j_min=0.1, v_min=0.1)


def drop(dt: float, speed: float) -> float:
    """A box sent straight down onto the nail: its strike's impulse (N s)."""
    model = mujoco.MjModel.from_xml_string(SCENE.format(dt=dt))
    data = mujoco.MjData(model)
    data.qvel[2] = -speed
    tool, nail, substeps = strike.tool_geoms(model), model.geom("nail").id, round((1 / 60) / dt)
    s = strike.Strikes()
    for step in range(30):
        impulse = 0.0
        for _ in range(substeps):
            mujoco.mj_step(model, data)
            impulse += strike.nail_force(model, data, tool, nail) * dt
        s.update(step, impulse)
    assert len(s.strikes) == 1
    return s.strikes[0]["impulse"]


def test_impulse_matches_momentum_and_physics_step():
    # struck through its centre of mass, the box stops without turning: the impulse is its momentum, or more with a bounce
    mass, speed = 0.3, 1.0
    coarse, fine = drop(1 / 240, speed), drop(1 / 480, speed)
    assert 0.9 * mass * speed < coarse < 2.0 * mass * speed
    assert fine == pytest.approx(coarse, rel=0.05)
    assert drop(1 / 240, 2 * speed) == pytest.approx(2 * coarse, rel=0.1)


def test_resting_weight_is_not_a_strike():
    # with gravity, a head resting on the nail presses with its weight; over the window that is m g * 33 ms, far below m v
    model = mujoco.MjModel.from_xml_string(SCENE.format(dt=1 / 240).replace('gravity="0 0 0"', 'gravity="0 0 -9.81"'))
    data = mujoco.MjData(model)
    data.qpos[2] = 0.08 + 1e-4
    tool, nail = strike.tool_geoms(model), model.geom("nail").id
    s = strike.Strikes()
    for step in range(60):
        impulse = 0.0
        for _ in range(4):
            mujoco.mj_step(model, data)
            impulse += strike.nail_force(model, data, tool, nail) / 240
        s.update(step, impulse)
    assert len(s.strikes) == 1
    assert s.strikes[0]["impulse"] < 0.3 * 9.81 * (2 / 60) * 1.5
    assert np.isfinite(s.strikes[0]["impulse"])
