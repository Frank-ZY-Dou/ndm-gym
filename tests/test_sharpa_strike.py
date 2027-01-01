"""The Sharpa tool-use study's strike measure (benchmarks/sharpa_tool_use/strike.py), on the CPU."""

import importlib.util
import json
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


RELEASED = os.path.join(REPO, "tests", "data", "sharpa_tool", "claw_swing_down_released_policy.json")


def replay(ep: dict, extra: tuple = ()) -> "strike.Strikes":
    """An episode's recorded strikes (step, N s, m/s), with ``extra`` strikes, each one control step long."""
    s = strike.Strikes()
    for step, j, v in sorted([*ep["strikes"], *extra]):
        s.update(step, j, v)
        s.update(step + 1, 0.0)
    return s


def test_goals_with_strikes():
    # strike goals 2 and 5 of 8; a strike goal's span runs while it or the goal after it is current: from the step after the
    # one that reached the goal before it, as training assigns a step to the goal current at its start
    assert strike.strike_goal_spans([10, 20, 30, 40, 50, 60], 70, (2, 5)) == {2: (21, 40), 5: (51, 70)}
    assert strike.strike_goal_spans([10, 20], 25, (2, 5)) == {2: (21, 25)}  # goal 2 current, goal 5 never
    with pytest.raises(ValueError, match="two goals apart"):  # adjacent strike goals would share their spans
        strike.strike_goal_spans([10, 20, 30, 40], 50, (2, 3))
    assert strike.goals_with_strikes(8, {2: True, 5: True}, (2, 5)) == 8
    assert strike.goals_with_strikes(8, {2: True, 5: False}, (2, 5)) == 6  # goals 0-5: goal 6 waits for goal 5's strike
    assert strike.goals_with_strikes(8, {2: False, 5: True}, (2, 5)) == 3
    assert strike.goals_with_strikes(2, {2: False}, (2, 5)) == 2  # goal 2 not reached: nothing to wait for


def test_released_policy_reaches_every_goal_and_misses_every_strike():
    """Regression: SimToolReal's released policy reaches all 37 goals of the claw hammer's swing_down in all 10 episodes
    and never strikes the nail, so with the strikes required its episodes stop at the first strike goal, 22."""
    r = json.load(open(RELEASED))
    G, goals, j_min, v_min = r["goals"], r["strike_goals"], r["j_min_Ns"], r["v_min_m_s"]
    assert (G, goals, len(r["episodes"])) == (37, [22, 27, 33], 10)
    m = [strike.episode_strikes(replay(ep), ep["steps_at_goals"], ep["control_steps"], G, goals, j_min, v_min) for ep in r["episodes"]]
    assert all(ep["goals_reached"] == G for ep in r["episodes"])  # DexToolBench's goal fraction: 100%
    assert sum(x["strike_goals_struck"] for x in m) == 0  # 0 of 30
    assert [x["goals_reached_with_strikes"] for x in m] == [23] * 10
    assert [x["strike_goal_struck"] for x in m] == [ep["strike_goal_struck"] for ep in r["episodes"]]  # as recorded


def test_a_slow_push_past_j_min_still_fails():
    """In the released policy's first episode, a slow push at goal 22 with ten times J_min does not strike; a fast strike
    of J_min does, and the episode's goals with strikes then run to the next strike goal, 27."""
    r = json.load(open(RELEASED))
    G, goals, j_min, v_min = r["goals"], r["strike_goals"], r["j_min_Ns"], r["v_min_m_s"]
    ep = r["episodes"][0]
    at_22 = ep["steps_at_goals"][22]

    def measure(*extra):
        return strike.episode_strikes(replay(ep, extra), ep["steps_at_goals"], ep["control_steps"], G, goals, j_min, v_min)

    push = measure((at_22, 10 * j_min, 0.3 * v_min))
    assert push["strike_goal_impulse_Ns"]["22"] == pytest.approx(10 * j_min)
    assert not push["strike_goal_struck"]["22"] and push["goals_reached_with_strikes"] == 23
    assert not measure((at_22, 0.5 * j_min, 2 * v_min))["strike_goal_struck"]["22"]  # fast but weak
    hit = measure((at_22, j_min, v_min))
    assert hit["strike_goal_struck"] == {"22": True, "27": False, "33": False}
    assert hit["strike_goals_struck"] == 1 and hit["goals_reached_with_strikes"] == 28
    # outside goal 22's span (before goal 21 is reached), the same strike does not count for it
    assert measure((ep["steps_at_goals"][21] - 1, j_min, v_min))["goals_reached_with_strikes"] == 23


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


def test_speed_down_is_the_points_velocity():
    """speed_down is the downward velocity of the point itself (mj_jac there), for a tool whose centre of mass is off its
    body's origin and that turns: the centre of mass's velocity plus the turn about the origin would be off by
    omega x (R ipos); and right after mj_step, the point's velocity now, not the step before's."""
    xml = SCENE.format(dt=1 / 240).replace(
        '<geom name="head" type="box" size="0.02 0.02 0.02" mass="0.3"/>',
        '<geom name="head" type="box" size="0.02 0.02 0.02" pos="0.07 0 0" mass="0.3"/>'
        '<geom name="handle" type="box" size="0.1 0.01 0.01" pos="-0.05 0 0" mass="0.05"/>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    assert np.linalg.norm(model.body_ipos[model.body("tool").id]) > 0.03
    rng = np.random.default_rng(0)
    q = rng.standard_normal(4)
    data.qpos[3:7] = q / np.linalg.norm(q)
    data.qvel[:3] = (0.2, -0.1, -0.5)
    data.qvel[3:6] = (1.0, 10.0, -2.0)  # turning fast about y, as a swung hammer does
    mujoco.mj_forward(model, data)
    body = model.body("tool").id
    for _ in range(3):  # right after mj_step, as the scripts take it: xmat and cvel are still the step before's
        mujoco.mj_step(model, data)
        now = mujoco.MjData(model)
        now.qpos[:], now.qvel[:] = data.qpos, data.qvel
        mujoco.mj_forward(model, now)
        for point in (np.array([0.09, 0.0, -0.02]), np.array([-0.15, 0.01, 0.0])):
            world = now.xpos[body] + now.xmat[body].reshape(3, 3) @ point
            jacp = np.zeros((3, model.nv))
            mujoco.mj_jac(model, now, jacp, None, world, body)
            assert strike.speed_down(model, data, point) == pytest.approx(-(jacp @ now.qvel)[2], abs=1e-9)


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
