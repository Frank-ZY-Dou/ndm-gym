"""Wuji hand and cube geometry, control, goal changes and reference scene parity."""

import numpy as np
import pytest
import torch

from ndm_gym.algos.wuji_reorientation_learner import collection_steps
from ndm_gym.sim.wuji_reorientation import contact_flags, transition_events
from ndm_gym.tasks.wuji_reorientation import contact_table, observation_frame, physical_state, policy_observation, position_target


def test_per_world_warmup_clipping_and_reset_history():
    raw = torch.full((2, 20), 3.0, requires_grad=True)
    home = torch.zeros(20)
    target = position_target(raw, raw * 0, torch.tensor([19, 20]), home, home - 0.2, home + 0.2)
    torch.testing.assert_close(target[0], home)
    torch.testing.assert_close(target[1], torch.full_like(home, 0.06))
    old = torch.arange(2 * 3 * 69).view(2, 3, 69).float()
    frame = torch.randn(2, 69)
    obs, hist = policy_observation(frame, old, torch.tensor([False, True]))
    torch.testing.assert_close(hist[0, :2], old[0, 1:])
    torch.testing.assert_close(hist[1], frame[1].expand(3, 69))
    torch.testing.assert_close(obs[:, :60], hist[:, :, :20].reshape(2, 60))


def test_timeout_follows_mujoco_substep_clock():
    from ndm_gym.sim.wuji_reorientation import timeout_step

    assert timeout_step(0.01, 2) == 701


def test_scene_export_matches_reference_and_detects_modified_files(tmp_path):
    pytest.importorskip("wuji_mjlab")
    import mujoco

    from benchmarks.wuji_reorientation.reference.export_scene import export_scene, reference_scene
    from ndm_gym.sim.wuji_reorientation import verify_scene

    root = tmp_path / "scene"
    export_scene(root)
    verify_scene(root)
    xml = root / "scene.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    official = reference_scene().model
    assert (model.nq, model.nv, model.nu) == (27, 26, 20)
    np.testing.assert_array_equal(model.key_qpos[0], official.key_qpos[0])
    np.testing.assert_array_equal(model.key_ctrl[0], official.key_ctrl[0])
    with pytest.raises(FileExistsError):
        export_scene(root)
    xml.write_text(xml.read_text() + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_scene(root)


def test_tensor_policy_io_matches_reference_rollout():
    sb = pytest.importorskip("wuji_mjlab.tasks.reorient.tooling.scene_builder")
    from wuji_mjlab.tasks.reorient.tooling.eval_core import ObsBuilder
    import mujoco

    from benchmarks.wuji_reorientation.reference.export_scene import reference_scene

    scene = reference_scene()

    def set_goal(goal):
        sb.set_goal_mocap(scene, goal)
        mujoco.mj_forward(scene.model, scene.data)

    sb.reset_scene(scene)
    rng = np.random.default_rng(403)
    home, lower, upper = map(torch.tensor, (scene.default_joint_pos, scene.soft_lower, scene.soft_upper))
    prev, raw = scene.default_joint_pos.copy(), np.zeros(20, dtype=np.float32)
    goal = np.array([0.5, 0.5, -0.5, 0.5])
    set_goal(goal)
    builder = ObsBuilder(3)
    hist = None
    for step in range(35):
        if step == 25:
            goal = -scene.default_cube_quat
            set_goal(goal)
        pose = np.concatenate([scene.cube_pos, scene.cube_quat])
        tag = scene.tag_site_id
        frame = observation_frame(*(torch.as_tensor(x, dtype=torch.float32) for x in (
            scene.joint_pos, pose, goal, prev, raw, scene.soft_lower, scene.soft_upper,
            scene.data.site_xpos[tag], scene.data.site_xmat[tag].reshape(3, 3))))
        obs, hist = policy_observation(frame, hist, torch.tensor(step == 0))
        np.testing.assert_allclose(obs.numpy(), builder.build(scene, prev, goal, raw), rtol=0, atol=1e-5)
        raw = rng.uniform(-2, 2, size=20).astype(np.float32)
        target = position_target(torch.tensor(raw), torch.tensor(prev), torch.tensor(step), home, lower, upper)
        prev = sb.apply_action(scene, raw, prev, step, action_scale=0.5, ema_alpha=0.3, warmup_time_s=0.4)
        np.testing.assert_allclose(target.numpy(), scene.data.ctrl[scene.ctrl_ids], rtol=0, atol=1e-6)
        mujoco.mj_step(scene.model, scene.data, nstep=scene.n_substeps)
        sb.set_goal_mocap(scene, goal)


def test_wuji_palm_frame_handles_free_joint_angular_velocity():
    qpos = torch.zeros(2, 27)
    qpos[:, 20:23] = torch.tensor([2., 3., 4.])
    qpos[:, 23:] = torch.tensor([1., 1., 0., 0.])
    qvel = torch.zeros(2, 26)
    qvel[:, 20:] = torch.tensor([1., 0., 0., 0., 1., 0.])
    palm = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    x = physical_state(qpos, qvel, torch.tensor([1., 2., 3.]), palm)
    assert x.shape == (2, 58)
    torch.testing.assert_close(x[0, 40:43], torch.tensor([1., -1., 1.]))
    torch.testing.assert_close(x[0, -6:], torch.tensor([0., -1., 0., 0., 0., 1.]))
    torch.testing.assert_close(x[0, 43:52].reshape(3, 3)[:, 1], x[0, -3:])


def test_budget_and_terminal_events():
    assert sum(collection_steps(i) for i in range(1, 8001)) == 20000
    assert [collection_steps(i) for i in range(1, 5)] == [2, 3, 2, 3]
    # At the final step a drop wins over success. Reaching the next target preserves the grasp.
    hold, success, drop, reset = transition_events(
        torch.tensor([0., 0., 1., 0.]), torch.tensor([0., -.16, .01, .02]),
        torch.tensor([4, 4, 4, 1]), torch.tensor([700, 700, 700, 17]), 700)
    assert hold.tolist() == [5, 5, 0, 2]
    assert success.tolist() == [True, False, False, False]
    assert drop.tolist() == [False, True, False, False]
    assert reset.tolist() == [False, True, True, False]


def test_self_contact_labels_follow_geometry_order_and_both_participants():
    names = ["floor", "robot/right_palm_collision", "object/cube"]
    # Hand 2 has one disabled link1 collision geometry per finger. Keep the output slot.
    for i in range(1, 6):
        names.extend(f"robot/right_finger{i}_{part}_col" for part in ("link1", "link2", "link3", "link4", "tip_sensor"))
    table, order = contact_table(names)
    assert len(order) == 25 and order[4] == "right_finger1_tip_sensor_col"
    assert np.array_equal(table, table.transpose(1, 0, 2))
    # Both tip geoms count once per finger. Proximal and distal contacts are separate.
    hits = table[[7, 6, 5, 4, 0], [2, 2, 2, 2, 2]].any(0)
    assert np.flatnonzero(hits).tolist() == [0, 5, 6]
    assert np.flatnonzero(table[1, 2]).tolist() == [5]
    assert np.flatnonzero(table[1, 7]).tolist() == [11]
    assert np.flatnonzero(table[6, 12]).tolist() == [10, 16]
    assert not table[0, 6].any()
    with pytest.raises(ValueError):
        contact_table(names[:-1])


def test_contact_flags_respect_world_count_and_padding():
    lookup = torch.zeros(3, 3, 32, dtype=torch.bool)
    lookup[1, 2, [3, 6]] = True
    lookup[0, 2, 5] = True
    flags = contact_flags(lookup, torch.tensor([[1, 2], [0, 2], [1, 2], [-1, 88]], dtype=torch.int32),
                          torch.tensor([1, 0, 0, 19], dtype=torch.int32), torch.tensor([2]), 2)
    assert flags.nonzero().tolist() == [[0, 5], [1, 3], [1, 6]]


def test_gpu_continuous_goal_and_physical_reset():
    import os
    from pathlib import Path

    from ndm_gym.sim.wuji_reorientation import CubeCollector, verify_scene

    if "WUJI_GPU_SCENE" not in os.environ:
        pytest.skip("Set WUJI_GPU_SCENE in a Slurm GPU allocation")
    scene = Path(os.environ["WUJI_GPU_SCENE"])
    verify_scene(scene)
    env = CubeCollector(scene, 8)
    env.goal[0] = env.task.orientation(env.x)[0]
    env.hold[0] = 4
    env.timer[1] = env.limit - 1
    env.q[2, 22] = env.height - .2
    env.x = env.read_state()
    tr = env.step(torch.ones_like(env.target) * .1)
    env.check()
    assert env.counts.tolist() == [1, 1, 1]
    assert tr["done"][:3].tolist() == [False, True, True]
    assert tr["f"][:3].tolist() == [False, False, True]
    assert env.age[:3].tolist() == [1, 0, 0]
    assert env.timer[:3].tolist() == [0, 0, 0]
    assert not torch.equal(env.goal[0], tr["goal"][0])
    torch.testing.assert_close(env.history[0, :2], tr["history"][0, 1:])
    torch.testing.assert_close(env.x[0], tr["s1"][0])
    assert (env.x[2, 40:43] - tr["s1"][2, 40:43]).norm() > .15
