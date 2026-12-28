"""Tests for standalone PenSpin scene loading, frame timing and collection."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from ndm_gym.train_wuji_pen_spin import parse_args


def test_scene_backend_exclusive():
    args, _ = parse_args(["--out", "run", "--scene", "exported"])
    assert args.scene == Path("exported") and args.assets is None
    with pytest.raises(SystemExit):
        parse_args(["--out", "run", "--scene", "exported", "--assets", "source"])


def test_bin_outcomes_and_partial_reset():
    from ndm_gym.sim.wuji_pen_spin_warp import PenMotion

    data = dict(commands=torch.zeros(82, 89), pose=torch.zeros(82, 7), ends=torch.tensor([51, 82]))
    motion = PenMotion(data, 3)
    motion.set_start(torch.arange(3), torch.tensor([0, 1, 0]), torch.tensor([-50, 25, 49]))
    assert motion.time_steps.tolist() == [-49, 26, 50]
    assert motion.frames.tolist() == [0, 77, 50]
    motion.time_steps[0] = 40
    motion.finish(torch.tensor([True, False, False]), torch.tensor([False, True, True]), torch.tensor([False, False, True]))
    assert motion.counts.tolist() == [1, 1, 0, 1]
    assert motion.failures.tolist() == [0, 1, 0, 0]
    motion.update_scores()
    assert motion.scores.tolist() == pytest.approx([0, 0.01, 0, 0], abs=2e-7)
    assert motion.probabilities().tolist() == pytest.approx([0.05, 0.85, 0.05, 0.05])
    motion.set_start(torch.tensor([0]), torch.tensor([1]), torch.tensor([-50]))
    assert motion.frames.tolist() == [51, 77, 50]


def test_pen_state_uses_wrist_frame_and_local_angular_velocity():
    from ndm_gym.sim.wuji_pen_spin_warp import wrist_state

    wrist = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    q = torch.zeros(1, 27)
    q[0, :7] = torch.tensor([2.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0])
    v = torch.arange(26.0).reshape(1, 26)
    x, y = wrist_state(q, v, wrist)
    torch.testing.assert_close(x[0, :7], torch.tensor([-1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    assert y[0, :6].tolist() == [0, -1, 2, 3, 4, 5]
    torch.testing.assert_close(y[:, 6:], v[:, 6:])


def test_pen_training_thresholds():
    from ndm_gym.sim.wuji_pen_spin_warp import termination

    pose = torch.zeros(4, 7)
    pose[:, 3] = 1
    actual = pose.clone()
    actual[0, 0] = 0.051
    actual[1, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    v = torch.zeros(4, 26)
    v[2, 6] = 81
    for training in (True, False):
        term, bad = termination(actual, v, pose, training, actual[:, :3])
        assert term.tolist() == [training, training, True, False]
        assert bad.tolist() == [False, False, True, False]


def scene_dir():
    if "PEN_SCENE" not in os.environ:
        pytest.skip("set PEN_SCENE to an exported scene")
    return Path(os.environ["PEN_SCENE"])


def test_exported_motion_and_checksum(tmp_path):
    from ndm_gym.sim.wuji_pen_spin_warp import load_scene

    root = scene_dir()
    pytest.importorskip("mujoco")
    model, data = load_scene(root, "cpu")
    assert (model.nq, model.nv, model.nu, model.nmocap) == (27, 26, 20, 1)
    assert model.opt.timestep == 0.005 and model.opt.iterations == 10
    assert data["ends"][0] == 970 and len(data["ends"]) == 9
    assert data["commands"].shape == (int(data["ends"][-1]), 89)
    np.testing.assert_allclose(model.geom("object/cube").size[:2], [0.00745, 0.089])
    meta = json.loads((root / "scene.json").read_text())
    meta["files"]["motion.npz"] = "0" * 64
    (tmp_path / "scene.json").write_text(json.dumps(meta))
    (tmp_path / "motion.npz").write_bytes((root / "motion.npz").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        load_scene(tmp_path, "cpu")


def test_export_pinned_source(tmp_path):
    if "PEN_EXPORT_SOURCE" not in os.environ:
        pytest.skip("requires pinned Wuji environment")
    from benchmarks.wuji_pen_spin.reference.export_scene import export_scene
    from ndm_gym.sim.wuji_pen_spin_warp import load_scene

    out = tmp_path / "bundle"
    export_scene(Path(os.environ["PEN_EXPORT_SOURCE"]), out)
    model, data = load_scene(out, "cpu")
    assert model.nmesh > 0 and data["pose"].shape[1] == 7
    with pytest.raises(FileExistsError):
        export_scene(Path(os.environ["PEN_EXPORT_SOURCE"]), out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs one allocated CUDA GPU")
def test_partial_warp_reset_and_ema():
    from ndm_gym.sim.wuji_pen_spin_warp import PenCollector

    pytest.importorskip("mujoco_warp")
    env = PenCollector(scene_dir(), 48, "cuda:0", False)
    obs, _ = env.reset(seed=40703)
    assert obs["policy"].shape == (48, 155)
    assert (env.motion.time_steps == -49).all()
    target = obs["policy"][:, :20].clone()
    raw = torch.ones_like(target) * 0.04
    env.step(raw)
    torch.testing.assert_close(env.ctrl, target + 0.01)
    before = env.qpos.clone()
    env.reset(env_ids=torch.tensor([1], device="cuda:0"))
    assert env.motion.time_steps[:2].tolist() == [-48, -49]
    torch.testing.assert_close(env.qpos[0], before[0], atol=0, rtol=0)
    assert not env.ema[1].any() and not env.previous[1].any()
    torch.testing.assert_close(env.ema[0], raw[0] * 0.25)
    env.close()


def test_adaptive_hold_draws_only_for_selected_worlds():
    from ndm_gym.sim.wuji_pen_spin_warp import PenMotion

    motion = PenMotion(dict(commands=torch.zeros(51, 89), pose=torch.zeros(51, 7), ends=torch.tensor([51])), 48)
    rng = torch.Generator().manual_seed(40703)
    bins = torch.multinomial(motion.probabilities(), 48, replacement=True, generator=rng)
    reset = motion.lo[bins] + (25 * torch.rand(48, generator=rng)).long()
    held = torch.rand(48, generator=rng) < 0.15
    reset[held] = -torch.randint(25, 151, (int(held.sum()),), generator=rng)
    motion.sample(torch.arange(48), True, rng.manual_seed(40703))
    torch.testing.assert_close(motion.time_steps, reset + 1)


def test_instability_uses_world_position():
    from ndm_gym.sim.wuji_pen_spin_warp import termination

    pose = torch.tensor([[0.0, 0.0, 2.8, 1.0, 0.0, 0.0, 0.0]])
    world = torch.tensor([[0.0, 0.0, 3.1]])
    term, bad = termination(pose, torch.zeros(1, 26), pose, False, world)
    assert term.item() and bad.item()


def test_manual_reset_credits_next_frame_after_score_update():
    from ndm_gym.sim.wuji_pen_spin_warp import PenMotion

    motion = PenMotion(dict(commands=torch.zeros(51, 89), pose=torch.zeros(51, 7), ends=torch.tensor([51])), 1)
    motion.set_start(torch.tensor([0]), torch.tensor([0]), torch.tensor([23]))
    motion.ticks = 39
    # Wuji updates scores and increments its clock before the learner calls reset.
    motion.advance(torch.tensor([True]), torch.tensor([False]), torch.tensor([False]), training=True)
    assert motion.time_steps.item() == 25
    assert motion.scores.tolist() == [0, 0]
    assert motion.counts.tolist() == [1, 1]
    assert motion.failures.tolist() == [0, 1]


def test_contact_workspace_is_scoped():
    from types import SimpleNamespace
    from ndm_gym.sim.wuji_pen_spin_warp import pen_contact_workspace

    convex = SimpleNamespace(MJ_MAX_EPAHORIZON=24)
    with pytest.raises(RuntimeError):
        with pen_contact_workspace(convex):
            assert convex.MJ_MAX_EPAHORIZON >= 64
            raise RuntimeError("capture failed")
    assert convex.MJ_MAX_EPAHORIZON == 24
