"""Tool use with the KUKA arm and the Sharpa hand (tasks.sharpa_tool, algos.sharpa_algos, train_sharpa): the task's
kinematics, action, reward and goal advance against MuJoCo and against SimToolReal's reward written out, both algorithms'
updates on a small replay, the trainer's options; on a GPU, the simulator against MuJoCo on the CPU.

The scene is a small one built here with the names of benchmarks/sharpa_tool_use/build_scene.py's: a seven-joint arm, a
hand of 22 joints whose fingers end in ``left_<finger>_DP``, a free tool, a table with a nail, the strike goals."""

from __future__ import annotations

import importlib.util

import mujoco
import numpy as np
import pytest
import torch

from ndm_gym.algos.sharpa_algos import SHARPA_ALGOS, START_KEYS, WINDOW_KEYS, replay_fields
from ndm_gym.buffer import ReplayBuffer
from ndm_gym.robots.sharpa_scene import FINGERS, SharpaScene, keypoint_offsets, start_arm_higher
from ndm_gym.tasks.sharpa_tool import CONTROL_DT, StrikeSpec, ToolCfg, ToolKinematics, ToolState, ToolTask, unflatten_state
from ndm_gym.train_sharpa import parse_args
from ndm_gym.worldmodels.mjcf import MjcfLayout

FINGER_JOINTS = {"thumb": 5, "index": 4, "middle": 4, "ring": 4, "pinky": 5}  # 22, as the Sharpa hand's
ARM_HOME = (-1.571, 1.2, 0.0, 1.4, 0.0, 1.2, 0.0)
SUBSTEPS = 4


def scene_xml() -> str:
    arm_open, arm_close = "", ""
    for i in range(1, 8):
        axis = "0 0 1" if i % 2 else "0 1 0"
        arm_open += (f'<body name="iiwa14_link_{i}" pos="0 0 {0.15 if i > 1 else 0.1}"><joint name="iiwa14_joint_{i}" axis="{axis}" '
                     f'range="-2.9 2.9" damping="20" armature="0.1"/><geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.03" mass="1" contype="0" conaffinity="0"/>')  # fmt: skip
        arm_close += "</body>"
    hand = ""
    for k, f in enumerate(FINGERS):
        n = FINGER_JOINTS[f]
        chain, close = "", ""
        for j in range(n):
            name = f"left_{f}_DP" if j == n - 1 else f"left_{f}_{j}"
            chain += (f'<body name="{name}" pos="{0.02 if j else 0.03 * (k - 2)} 0 {0.03 if j else 0.12}"><joint name="left_{f}_j{j}" '
                      f'axis="1 0 0" range="-0.3 1.5" damping="0.2" armature="0.01"/><geom type="capsule" fromto="0 0 0 0 0 0.025" size="0.008" '
                      f'mass="0.01" contype="0" conaffinity="0"/>')  # fmt: skip
            close += "</body>"
        hand += chain + close
    acts = [f"iiwa14_joint_{i}" for i in range(1, 8)] + [f"left_{f}_j{j}" for f in FINGERS for j in range(FINGER_JOINTS[f])]
    ctrl = "".join(f'<position name="act_{j}" joint="{j}" kp="{500 if j.startswith("iiwa") else 5}" ctrlrange="{"-2.9 2.9" if j.startswith("iiwa") else "-0.3 1.5"}"/>'
                   for j in acts)  # fmt: skip
    home = " ".join(str(x) for x in (*ARM_HOME, *([0.0] * 22), 0.0, 0.55, 0.56, 1, 0, 0, 0))
    return f"""<mujoco><option timestep="{CONTROL_DT / SUBSTEPS}" integrator="implicitfast" cone="elliptic"/>
<custom><numeric name="strike_goals" data="1 2"/></custom>
<worldbody><geom name="floor" type="plane" size="2 2 0.1"/>
<body name="table_box" pos="0 0.55 0.38"><geom name="table" type="box" size="0.24 0.2 0.15"/>
<geom name="nail" type="box" pos="0.1 0 0.18" size="0.015 0.015 0.03"/></body>
<body name="iiwa14_link_0">{arm_open}{hand}{arm_close}</body>
<body name="tool" pos="0 0.55 0.56"><freejoint name="tool_free"/><geom type="box" size="0.08 0.015 0.012" mass="0.05"/>
<geom type="box" pos="0.08 0 0" size="0.015 0.03 0.015" mass="0.03"/></body></worldbody>
<actuator>{ctrl}</actuator><keyframe><key name="home" qpos="{home}"/></keyframe></mujoco>"""


GOALS = np.array([[0.0, 0.55, 0.68, 1, 0, 0, 0], [0.05, 0.55, 0.62, 1, 0, 0, 0], [0.1, 0.55, 0.6, 1, 0, 0, 0], [0.0, 0.5, 0.7, 1, 0, 0, 0]])


@pytest.fixture(scope="module")
def setup():
    model = mujoco.MjModel.from_xml_string(scene_xml())
    scene = SharpaScene.from_model(model)
    kin = ToolKinematics(MjcfLayout.from_model(model), (scene.palm_body, *scene.tip_bodies))
    task = ToolTask(scene, kin, GOALS, ToolCfg(success_steps=2), tolerance=0.02)
    return model, scene, task


def random_state(model, scene, rng, tool_z=0.6):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    d.qpos[list(scene.act_q)] += 0.2 * rng.standard_normal(29)
    d.qpos[scene.tool_q + 2] = tool_z
    q = rng.standard_normal(4)
    d.qpos[scene.tool_q + 3 : scene.tool_q + 7] = q / np.linalg.norm(q)
    d.qvel[:] = 0.5 * rng.standard_normal(model.nv)
    mujoco.mj_forward(model, d)
    return d


def as_state(d):
    return torch.tensor(d.qpos, dtype=torch.float32)[None], torch.tensor(d.qvel, dtype=torch.float32)[None]


def test_scene(setup):
    model, scene, _ = setup
    assert (scene.nq, scene.nv, scene.nu) == (36, 35, 29) and scene.strike_goals == (1, 2) and scene.nail_geom == model.geom("nail").id
    assert scene.tool_geoms == tuple(i for i in range(model.ngeom) if model.geom_bodyid[i] == model.body("tool").id)
    assert scene.tool_mass == pytest.approx(0.08) and scene.act_q == tuple(range(29)) and scene.palm_body == model.body("iiwa14_link_7").id
    q = start_arm_higher(np.array(scene.home))
    assert q[1] == pytest.approx(ARM_HOME[1] - np.radians(10)) and q[3] == pytest.approx(ARM_HOME[3] + np.radians(10)) and not q[7:].any()


def test_kinematics_and_tool(setup):
    """The palm's and the fingertips' poses are MuJoCo's, the tool's world angular velocity is mj_objectVelocity's, and
    the keypoints are the fixed box's corners."""
    model, scene, task = setup
    d = random_state(model, scene, np.random.default_rng(0))
    S = as_state(d)
    P, R = task.fk(S[0])
    bodies = (scene.palm_body, *scene.tip_bodies)
    np.testing.assert_allclose(P[0].numpy(), d.xpos[list(bodies)], atol=1e-5)
    np.testing.assert_allclose(R[0].numpy(), d.xmat[list(bodies)].reshape(-1, 3, 3), atol=1e-5)
    p, Rt, v, w = task.tool(S)
    v6 = np.zeros(6)
    mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, scene.tool_body, v6, 0)
    np.testing.assert_allclose(w[0].numpy(), v6[:3], atol=1e-4)
    np.testing.assert_allclose(v[0].numpy(), d.qvel[scene.tool_d : scene.tool_d + 3], atol=1e-6)
    kp = task.keypoints(p, Rt)[0].numpy()
    np.testing.assert_allclose(kp, d.xpos[scene.tool_body] + keypoint_offsets() @ d.xmat[scene.tool_body].reshape(3, 3).T, atol=1e-5)
    np.testing.assert_allclose(np.abs(keypoint_offsets()), 0.75 * np.array([0.141, 0.03025, 0.0271]) * np.ones((4, 3)))


def test_targets(setup):
    """SimToolReal's action: the arm's targets move by at most 1.5 rad/s times dt, then the moving average; the hand's are
    absolute over the joints' ranges, averaged with the previous targets at 0.1; both clamped to the ranges."""
    _, scene, task = setup
    lo, hi = np.array(scene.lo), np.array(scene.hi)
    u_prev = torch.tensor(np.clip(start_arm_higher(np.array(scene.home)), lo, hi), dtype=torch.float32)[None]
    a = torch.linspace(-1, 1, 29)[None]
    u = task.targets(a, u_prev)[0].numpy()
    up, an = u_prev[0].numpy(), a[0].numpy()
    np.testing.assert_allclose(u[:7], np.clip(up[:7] + 1.5 * CONTROL_DT * an[:7], lo[:7], hi[:7]), atol=1e-6)  # moving average 1.0
    hand = lo[7:] + 0.5 * (an[7:] + 1) * (hi[7:] - lo[7:])
    np.testing.assert_allclose(u[7:], np.clip(0.1 * hand + 0.9 * up[7:], lo[7:], hi[7:]), atol=1e-6)
    slow = ToolTask(scene, task.kin, GOALS, ToolCfg(arm_moving_average=0.1))
    np.testing.assert_allclose(slow.targets(a, u_prev)[0, :7].numpy(), 0.1 * u[:7] + 0.9 * up[:7], atol=1e-6)


def reference_reward(c: ToolCfg, z, z0, lifted, best_ft, ft, best_kp, kp, near, near_goal, qd_arm, qd_hand):
    """SimToolReal's compute_rewards (isaacsimenvs/tasks/simtoolreal/utils/reward_utils.py), written out for one world."""
    z_lift = 0.05 + z - z0
    lift_rew = np.clip(z_lift, 0.0, 0.5)
    lifted1 = (z_lift > c.lifting_bonus_threshold) or lifted
    lift_bonus = c.lifting_bonus * float(lifted1 and not lifted)
    lift_rew = lift_rew * float(not lifted1) * c.lifting_rew_scale
    ft_rew = np.clip(best_ft - ft, 0.0, 10.0).sum() * float(not lifted1) * c.distance_delta_rew_scale
    kp_rew = np.clip(best_kp - kp, 0.0, 100.0) * float(lifted1) * c.keypoint_rew_scale
    pen = -c.kuka_actions_penalty_scale * np.abs(qd_arm).sum() - c.hand_actions_penalty_scale * np.abs(qd_hand).sum()
    bonus = float(near_goal) * c.reach_goal_bonus / c.success_steps
    return lift_rew + lift_bonus + ft_rew + kp_rew + pen + bonus, lifted1


@pytest.mark.parametrize("lifted", [False, True])
def test_reward_is_simtoolreals(setup, lifted):
    model, scene, task = setup
    rng = np.random.default_rng(1)
    for _ in range(5):
        d = random_state(model, scene, rng, tool_z=rng.uniform(0.55, 0.75))
        S = as_state(d)
        fk = task.fk(S[0])
        m = task.measures(S, fk, torch.zeros(1, dtype=torch.long))
        ts = ToolState(torch.zeros(1, 29), torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), m["kp_dist"] + 0.01,
                       m["ft_dist"] + torch.tensor([0.0, 0.01, -0.02, 0.03, 0.0]), torch.tensor([lifted]), torch.tensor([0.57]),
                           torch.zeros(1), torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.zeros(1), torch.tensor([False]))  # fmt: skip
        r, ts1, reached, m1 = task.transition(S, fk, ts, torch.ones(1, 29))
        near_goal = float(m["kp_dist"]) <= 0.02 * 1.5
        ref, lifted1 = reference_reward(task.cfg, d.qpos[scene.tool_q + 2], 0.57, lifted, ts.best_ft[0].numpy(), m["ft_dist"][0].numpy(),
                                        float(ts.best_kp), float(m["kp_dist"]), 0, near_goal, d.qvel[:7], d.qvel[7:29])  # fmt: skip
        assert float(r) == pytest.approx(ref * task.cfg.reward_scale, rel=1e-4, abs=1e-6)
        assert bool(ts1.lifted) == lifted1 and torch.equal(ts1.u, torch.ones(1, 29))
        np.testing.assert_allclose(ts1.best_ft[0].numpy(), np.minimum(ts.best_ft[0].numpy(), m["ft_dist"][0].numpy()), atol=1e-6)


def tool_at(model, scene, pose):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    d.qpos[scene.tool_q : scene.tool_q + 7] = pose
    mujoco.mj_forward(model, d)
    return as_state(d)


def test_goal_advance(setup):
    """A goal is reached after success_steps steps near it (not consecutive); the goal index then advances, the steps near
    restart, and the keypoints' best-so-far value is the distance to the next goal; past the last goal it stays there."""
    model, scene, task = setup
    S_at0, S_away = tool_at(model, scene, GOALS[0]), tool_at(model, scene, GOALS[0] + np.array([0, 0, 0.1, 0, 0, 0, 0]))
    S0 = tool_at(model, scene, GOALS[0] + np.array([0, 0, -0.12, 0, 0, 0, 0]))
    ts = task.start_state(S0, task.fk(S0[0]), torch.zeros(1, 29))
    _, ts, reached, m = task.transition(S_at0, task.fk(S_at0[0]), ts, ts.u)
    assert bool(m["near_goal"]) and not bool(reached) and int(ts.near) == 1 and int(ts.g) == 0
    _, ts, reached, _ = task.transition(S_away, task.fk(S_away[0]), ts, ts.u)
    assert not bool(reached) and int(ts.near) == 1
    _, ts, reached, _ = task.transition(S_at0, task.fk(S_at0[0]), ts, ts.u)
    assert bool(reached) and int(ts.g) == 1 and int(ts.near) == 0
    kp = task.keypoints(*task.tool(S_at0)[:2])
    assert float(ts.best_kp) == pytest.approx(float(torch.linalg.vector_norm(kp - task.goal_kp[1], dim=-1).amax()), abs=1e-6)
    last = ts._replace(g=torch.tensor([task.num_goals]))
    S_last = tool_at(model, scene, GOALS[-1])
    _, ts1, reached, m = task.transition(S_last, task.fk(S_last[0]), last, ts.u)
    assert not bool(m["near_goal"]) and not bool(reached) and int(ts1.g) == task.num_goals  # all reached: no bonus, no advance
    goal = task.goal(S_at0, task.fk(S_at0[0]), last, 2)
    assert goal.shape == (1, 24) and torch.equal(goal[:, :12], goal[:, 12:])  # past the last goal, the last


def test_termination(setup):
    model, scene, task = setup
    S = tool_at(model, scene, GOALS[0])
    fk = task.fk(S[0])
    assert not bool(task.termination(S, fk)) and float(task.soft_termination(S, fk)) < 0.01
    S_fallen = tool_at(model, scene, np.array([0.0, 0.55, 0.05, 1, 0, 0, 0]))
    assert bool(task.termination(S_fallen, task.fk(S_fallen[0]))) and float(task.soft_termination(S_fallen, task.fk(S_fallen[0]))) > 0.9


def strike_task(task, point=(0.05, 0.0, -0.01)):
    """The fixture's task with goal 1 a strike goal, J_min 0.08 N s, the nail's top at goal 1's striking point."""
    nail = GOALS[1, :3] + np.array(point)  # goal 1's rotation is the identity
    spec = StrikeSpec(point, tuple(nail), (1,), 0.08)
    return ToolTask(task.scene, task.kin, GOALS, task.cfg, tolerance=0.02, strike=spec)


def test_striking_point(setup):
    """The striking point's position about the nail and its downward speed are MuJoCo's (mj_jac at the point)."""
    model, scene, task = setup
    st = strike_task(task)
    d = random_state(model, scene, np.random.default_rng(3))
    sp, v_down = st.striking(as_state(d))
    R = d.xmat[scene.tool_body].reshape(3, 3)
    x = d.xpos[scene.tool_body] + R @ np.array(st.strike.point)
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jac(model, d, jacp, None, x, scene.tool_body)
    np.testing.assert_allclose(sp[0].numpy(), x - np.array(st.strike.nail_top), atol=1e-6)
    assert float(v_down) == pytest.approx(-(jacp @ d.qvel)[2], abs=1e-5)


def test_strike_rule(setup):
    """strike.py's rule: a strike starts at a step with impulse after one without, sums its first strike_window steps'
    impulse, takes the speed before its first step, and counts at v_min and J_min; the goal after a strike goal is not near
    until it is struck; the flag carries into that goal and clears after it; the reward adds the speed, the impulse and
    the bonus, scaled."""
    model, scene, task = setup
    st, c = strike_task(task), task.cfg
    S1 = tool_at(model, scene, GOALS[1])  # the striking point on the nail's top, at rest
    fk1 = task.fk(S1[0])
    j = lambda x: torch.tensor([x])  # noqa: E731
    ts = st.start_state(S1, fk1, torch.zeros(1, 29))._replace(g=j(1), v_down=j(1.2))
    r0, _, _, _ = st.transition(S1, fk1, ts, ts.u)
    # a strike at 1.2 m/s: 0.05 N s, then 0.05 more within the window, then a third step that does not count
    r1, ts1, _, m1 = st.transition(S1, fk1, ts, ts.u, j(0.05))
    assert int(ts1.hit) == 1 and float(ts1.strike_v) == pytest.approx(1.2) and float(ts1.strike_j) == pytest.approx(0.05) and not bool(ts1.struck)
    assert float(r1 - r0) == pytest.approx(c.strike_impulse_w * 0.05 / 0.08 * c.reward_scale, rel=1e-5)
    r2, ts2, _, m2 = st.transition(S1, fk1, ts1, ts.u, j(0.05))
    assert bool(m2["struck_now"]) and bool(ts2.struck) and float(ts2.strike_j) == pytest.approx(0.1)
    assert float(r2 - r0) == pytest.approx((c.strike_impulse_w * 0.03 / 0.08 + c.strike_bonus) * c.reward_scale, rel=1e-5)
    _, ts3, _, m3 = st.transition(S1, fk1, ts2, ts.u, j(0.05))
    assert int(ts3.hit) == 3 and float(ts3.strike_j) == pytest.approx(0.1) and not bool(m3["struck_now"])
    _, ts4, _, _ = st.transition(S1, fk1, ts3, ts.u)  # out of contact: the next impulse starts a new strike
    assert int(ts4.hit) == 0 and bool(ts4.struck)
    # too slow, or too weak: not struck
    _, slow, _, _ = st.transition(S1, fk1, ts._replace(v_down=j(0.9)), ts.u, j(0.5))
    _, weak, _, _ = st.transition(S1, fk1, ts, ts.u, j(0.07))
    _, weak, _, _ = st.transition(S1, fk1, weak, ts.u)
    assert not bool(slow.struck) and not bool(weak.struck)
    # a strike counts by the goal at the start of its first step (strike.py's spans): one that starts while goal 0 is
    # current, on the step that reaches it, does not count for goal 1, though its second step sees goal 1
    r_a, early, _, m_a = st.transition(S1, fk1, ts._replace(g=j(0)), ts.u, j(0.05))
    assert float(early.strike_v) == 0.0 and not bool(m_a["counting"])
    r_b, early, _, m_b = st.transition(S1, fk1, early._replace(g=j(1)), ts.u, j(0.05))
    r_n, _, _, _ = st.transition(S1, fk1, early._replace(g=j(1)), ts.u)
    assert not bool(m_b["struck_now"]) and not bool(early.struck) and not bool(m_b["counting"])
    assert float(r_b) == pytest.approx(float(r_n), abs=1e-6)  # nor does its impulse earn the reward
    # the gate: at goal 2's pose with goal 2 current, near only once goal 1 is struck
    S2 = tool_at(model, scene, GOALS[2])
    fk2 = task.fk(S2[0])
    at2 = st.start_state(S2, fk2, torch.zeros(1, 29))._replace(g=j(2))
    _, _, _, m = st.transition(S2, fk2, at2, at2.u)
    _, _, _, m_open = task.transition(S2, fk2, at2, at2.u)
    _, ts_s, _, m_s = st.transition(S2, fk2, at2._replace(struck=torch.tensor([True])), at2.u)
    assert not bool(m["near_goal"]) and bool(m_open["near_goal"]) and bool(m_s["near_goal"]) and bool(ts_s.struck)
    # the flag carries from the strike goal into the goal after it, and clears after that
    assert int(ts2.g) == 2 and bool(ts2.struck)  # the strike's steps were near goal 1 too: reached, the flag carried
    _, a, reached, _ = st.transition(S1, fk1, ts._replace(near=j(c.success_steps - 1), struck=torch.tensor([True])), ts.u)
    assert bool(reached) and int(a.g) == 2 and bool(a.struck)
    _, b, reached, _ = st.transition(S2, fk2, a._replace(near=j(c.success_steps - 1)), ts.u)
    assert bool(reached) and int(b.g) == 3 and not bool(b.struck)
    # the speed within the zone, up to v_min
    d = mujoco.MjData(model)
    d.qpos[:] = S1[0][0].numpy()
    d.qvel[scene.tool_d + 2] = -0.5
    Sv = as_state(d)
    rv, _, _, mv = st.transition(Sv, fk1, ts, ts.u)
    rn, _, _, _ = task.transition(Sv, fk1, ts, ts.u)
    assert bool(mv["zone"]) and float(rv - rn) == pytest.approx(c.strike_speed_w * 0.5 * c.reward_scale, rel=1e-4)
    assert st.obs(Sv, fk1, ts).shape[-1] == st.obs_dim == task.obs_dim + 7


def test_supertracks_impulse_error_counts_as_the_evaluation(setup):
    """SuperTrack's impulse error counts the steps SuperMimic's reward and the evaluation count: those of a strike at
    least v_min fast, within its first strike_window steps, with the strike's impulse so far; a slow press, or a step past
    the window, has none, however short of J_min."""
    model, scene, task = setup
    st = strike_task(task)
    S1 = tool_at(model, scene, GOALS[1])
    fk1 = task.fk(S1[0])
    j = lambda x: torch.tensor([x])  # noqa: E731
    k = ToolTask.ST_TERMS.index("strike_impulse")
    ts = st.start_state(S1, fk1, torch.zeros(1, 29))._replace(g=j(1), v_down=j(1.2))

    def err(state, impulse):
        _, ts1, _, m = st.transition(S1, fk1, state, state.u, impulse)
        return float(st.st_errors(S1, ts1, m, impulse)[0, k]), ts1

    # a fast strike of 0.05 then 0.05 N s against J_min 0.08: short by 0.03 after its first step, by nothing after both
    j1 = j(0.05).requires_grad_()
    _, ts1, _, m = st.transition(S1, fk1, ts, ts.u, j1)
    e1 = st.st_errors(S1, ts1, m, j1)[0, k]
    e1.backward()
    assert float(e1.detach()) == pytest.approx(0.03 / 0.08) and float(j1.grad) == pytest.approx(-1 / 0.08)
    e2, ts2 = err(ts1, j(0.05))
    assert e2 == pytest.approx(0.0, abs=1e-7)
    # a slow press near the nail, a weak touch past the window, and no contact: no impulse error
    assert err(ts._replace(v_down=j(0.3)), j(0.01))[0] == 0.0
    e3, ts3 = err(ts, j(0.01))
    assert e3 == pytest.approx(0.07 / 0.08)
    assert err(ts3._replace(hit=j(2)), j(0.01))[0] == 0.0
    assert err(ts, None)[0] == 0.0


def agent_and_replay(model, task, argv):
    args = parse_args(["--tool", "claw_hammer", "--task", "swing_down", "--wm_hidden", "64", "64", "--pi_batch", "16", "--wm_batch", "8",
                       "--wm_window", "4", "--horizon", "4", "--goal_frames", "2", "--num_envs", "4", "--buffer_steps", "16", *argv])  # fmt: skip
    algo = SHARPA_ALGOS[args.algo](args, model, task, "cpu", SUBSTEPS)
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, "cpu", fields=replay_fields(task), priorities=False)
    buffer.window_keys = WINDOW_KEYS
    rng = np.random.default_rng(0)
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)
    S = as_state(d)
    ts = task.start_state(S, task.fk(S[0]), S[0][:, :29])
    for _ in range(12):  # the simulator's transitions under random targets
        s = torch.cat(as_state(d), -1)
        a = torch.tensor(rng.uniform(-1, 1, (1, 29)), dtype=torch.float32)
        u = task.targets(a, ts.u)
        d.ctrl[:] = u[0].numpy()
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, d)
        S1 = as_state(d)
        _, ts1, _, _ = task.transition(S1, task.fk(S1[0]), ts, u)
        s1 = torch.cat(S1, -1)
        n = args.num_envs
        rep = lambda x: x.expand(n, *x.shape[1:]).clone()  # noqa: E731
        algo.update_wm_norms(unflatten_state(rep(s), task.nq), unflatten_state(rep(s1), task.nq), rep(u))
        j = torch.where(torch.arange(n) % 2 == 0, 0.0, torch.rand(n))  # half the worlds touching the nail
        buffer.add({"s": rep(s), "s1": rep(s1), "u": rep(u), **{k: rep(x) for k, x in zip(START_KEYS, ts, strict=True)},
                    "done": torch.zeros(n, dtype=torch.bool), "impulse": j})  # fmt: skip
        ts = ts1
    return args, algo, buffer


@pytest.mark.parametrize("argv", [["--algo", "supermimic", "--critic_minibatches", "2"], ["--algo", "supertrack"],
                                  ["--algo", "supertrack", "--st_fail_w", "1"], ["--algo", "supermimic", "--critic_minibatches", "2", "--strike"],
                                  ["--algo", "supertrack", "--strike"]])  # fmt: skip
def test_updates(setup, monkeypatch, argv):
    monkeypatch.setattr(torch, "compile", lambda f, **_: f)
    model, _, task = setup
    if "--strike" in argv:
        task = strike_task(task)
    args, algo, buffer = agent_and_replay(model, task, argv)
    assert (algo.imp is not None) == args.strike
    assert algo.wm.kind == ("accel" if args.algo == "supertrack" else "increment")
    before = [p.clone() for p in algo.pi.parameters()]
    assert torch.isfinite(algo.wm_update(buffer))
    loss, v_loss, imag_r, grad_norm, alive = algo.policy_update(buffer)
    assert all(torch.isfinite(x) for x in (loss, imag_r, grad_norm, alive)) and 0 < float(alive) <= 1
    assert torch.isfinite(v_loss) == (args.algo == "supermimic")
    assert any(not torch.equal(a, b) for a, b in zip(before, algo.pi.parameters(), strict=True))
    if args.strike:  # the impulse model fit: some contact found, its statistics finite
        assert torch.isfinite(algo.imp_stats).all()
        S = unflatten_state(buffer.data["s"][0], task.nq)
        assert (algo.imp(S, S) >= 0).all()
    algo2 = SHARPA_ALGOS[args.algo](args, model, task, "cpu", SUBSTEPS)
    algo2.load_state_dict(algo.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(algo2.pi.parameters(), algo.pi.parameters(), strict=True))


def test_parse_args():
    a = parse_args(["--tool", "mallet_hammer", "--task", "swing_side"])
    assert a.algo == "supermimic" and a.scene.endswith("mallet_hammer_plain_table.xml") and a.goals.endswith("mallet_hammer/swing_side.json")
    assert parse_args(["--tool", "claw_hammer", "--task", "swing_down"]).scene.endswith("claw_hammer_strike_table.xml")
    for bad in (["--algo", "supermimic", "--st_reg", "0.1"], ["--algo", "supertrack", "--gamma", "0.9"], ["--no_sync"], ["--hist", "3"],
                ["--reward_std_scale", "2"], ["--arm_moving_average", "0"], ["--target_tolerance", "0.1"], ["--xy_noise", "-1"]):  # fmt: skip
        with pytest.raises(SystemExit):
            parse_args(["--tool", "claw_hammer", "--task", "swing_down", *bad])


HAVE_SIM = torch.cuda.is_available() and importlib.util.find_spec("mujoco_warp") is not None
GPU = pytest.mark.skipif(not HAVE_SIM, reason="needs a GPU and MuJoCo-Warp")


@GPU
def test_simulator_matches_mujoco(setup):
    """SharpaSim's control step is MuJoCo's four physics steps under the same targets, and its impulse on the nail is the
    tool-nail contacts' normal force times the step (mj_contactForce), summed over the steps."""
    from ndm_gym.sim.rigid.sharpa_sim import SharpaSim

    model, scene, _ = setup
    task = ToolTask(scene, ToolKinematics(MjcfLayout.from_model(model), (scene.palm_body, *scene.tip_bodies)).cuda(), GOALS,
                    ToolCfg(success_steps=2), tolerance=0.02, device="cuda")  # fmt: skip
    start = np.array([0.1, 0.55, 0.62, 1, 0, 0, 0])  # the head over the nail, dropped onto it
    sim = SharpaSim(model, task, start, 2, "cuda", z_offset=0.0, xy_noise=0.0, z_noise=0.0, arm_noise=0.0, hand_noise=0.0)
    d = mujoco.MjData(model)
    d.qpos[:] = sim.qpos[0].cpu().numpy()
    d.ctrl[:] = sim.ctrl[0].cpu().numpy()
    hits = 0
    for _ in range(20):
        u = sim.ctrl.clone()
        s1, _, _, _, _, impulse, _ = sim.step(u, reset=False)
        J = 0.0
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, d)
            f = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                if scene.nail_geom in c.geom and (set(c.geom.tolist()) - {scene.nail_geom}) & set(scene.tool_geoms):
                    mujoco.mj_contactForce(model, d, i, f)
                    J += f[0] * model.opt.timestep
        q = s1[0, : model.nq].cpu().numpy()  # (the light fingers drift apart in single precision by a few mrad)
        np.testing.assert_allclose(q[: scene.tool_q], d.qpos[: scene.tool_q], atol=1e-2)
        np.testing.assert_allclose(q[scene.tool_q :], d.qpos[scene.tool_q :], atol=3e-3)  # the tool rocks on the nail
        assert float(impulse[0]) == pytest.approx(J, rel=0.05, abs=1e-4)
        hits += J > 0
    assert hits > 0


@GPU
def test_interaction_count_across_resume(tmp_path, monkeypatch):
    """train_sharpa's sim_steps counts every control step of every world, each start's warmup too (a resume refills the
    replay), and carries across --resume, as SimToolReal's rl_games counts and saves its frames."""
    import csv

    from ndm_gym import train_sharpa

    monkeypatch.setattr(torch, "compile", lambda f=None, **_: f if f is not None else (lambda g: g))
    n, w = 16, 10  # the warmup fills the world model's 8-step windows
    base = ["--tool", "claw_hammer", "--task", "swing_down", "--num_envs", str(n), "--warmup_steps", str(w), "--log_every", "1",
            "--ckpt_every", "100", "--wm_only_iters", "100", "--buffer_steps", "64", "--wm_batch", "64", "--log_dir", str(tmp_path)]  # fmt: skip
    last = str(tmp_path / "last.pt")
    train_sharpa.main([*base, "--iterations", "2"])
    assert torch.load(last, weights_only=False)["sim_steps"] == (w + 2) * n
    train_sharpa.main([*base, "--iterations", "4", "--resume", last])
    ck = torch.load(last, weights_only=False)
    assert ck["iteration"] == 4 and ck["sim_steps"] == (2 * w + 4) * n and ck["sim_steps_with_warmup"]
    with open(tmp_path / "train_log.csv") as f:
        logged = [int(float(r["sim_steps"])) for r in csv.DictReader(f)]
    assert logged == [(w + 1) * n, (w + 2) * n, (2 * w + 3) * n, (2 * w + 4) * n]
    # a checkpoint from before sim_steps counted every warmup cannot be resumed: how many warmups it left out is unknown
    old = torch.load(last, weights_only=False)
    del old["sim_steps_with_warmup"]
    torch.save(old, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="predates counting every warmup"):
        train_sharpa.main([*base, "--iterations", "6", "--resume", str(tmp_path / "old.pt")])


def test_resume_refuses_older_checkpoints():
    """On the CPU: a checkpoint whose sim_steps predate counting every warmup is refused, and so is one of another run."""
    from ndm_gym.train_sharpa import check_resume

    args = parse_args(["--tool", "claw_hammer", "--task", "swing_down"])
    ck = {"sim_steps_with_warmup": True, "args": vars(args)}
    check_resume(ck, args)
    with pytest.raises(ValueError, match="predates counting every warmup"):
        check_resume({"args": vars(args)}, args)
    with pytest.raises(ValueError, match="--task must match"):
        check_resume(ck, parse_args(["--tool", "claw_hammer", "--task", "swing_side"]))


def test_log_line_keeps_counts_whole():
    """train_log.csv writes the iteration and sim_steps whole, at the scale of a 40,000-iteration run of 2,048 worlds."""
    from ndm_gym.train_sharpa import LOG_COLUMNS, log_line

    row = [0.5] * len(LOG_COLUMNS)
    row[LOG_COLUMNS.index("iteration")], row[LOG_COLUMNS.index("sim_steps")] = 40_064, 82_051_072
    cells = dict(zip(LOG_COLUMNS, log_line(row).split(","), strict=True))
    assert cells["iteration"] == "40064" and cells["sim_steps"] == "82051072" and cells["lr"] == "0.5"


def test_adjacent_strike_goals_are_refused(setup):
    _, _, task = setup
    spec = StrikeSpec((0.05, 0.0, -0.01), (0.1, 0.55, 0.61), (1, 2), 0.08)
    with pytest.raises(ValueError, match="two goals apart"):
        ToolTask(task.scene, task.kin, GOALS, task.cfg, tolerance=0.02, strike=spec)
