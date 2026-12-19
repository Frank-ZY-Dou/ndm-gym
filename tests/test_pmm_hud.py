"""The HUD recording of PMM's locomotion (benchmarks/pmm_locomotion/hud.py) and Geno's MuJoCo skin (skin.py) on the CPU: held
keys read as PMM's web demo reads them, the recordings with the learned world model and in physics against run.py's
rollouts, and the skin bound to the 24 bodies against the release's own skinning. Needs onnxruntime and the submodule third_party/pmm; skipped without them."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
mujoco = pytest.importorskip("mujoco")

from benchmarks.pmm_locomotion import hud, pmm, skin  # noqa: E402

if not os.path.isfile(pmm.GOLDEN):
    pytest.skip("third_party/pmm is not checked out (bash benchmarks/pmm_locomotion/download.sh)", allow_module_level=True)

ROUTE = os.path.join(os.path.dirname(hud.__file__), "keys_route.json")


def test_keys_are_read_as_the_web_demo_reads_them():
    assert hud.keys_command([]) == ([0.0, 0.0], "walk")
    assert hud.keys_command(["w", "d", "shift"]) == ([1.0, 1.0], "run")
    assert hud.keys_command(["s", "a", "shift", "space"]) == ([-1.0, -1.0], "sprint")
    assert hud.keys_command(["w", "s", "d"]) == ([1.0, 0.0], "walk")
    with pytest.raises(ValueError, match="keys"):
        hud.keys_command(["q"])
    keys = hud.HeldKeys([{"t": 0, "keys": []}, {"t": 0.5, "keys": ["w", "shift"]}, {"t": 2, "end": True}], cam_yaw=0.3)
    assert keys.events[1] == {"t": 0.5, "stick": [0.0, 1.0], "gait": "run"} and keys.end == 2
    assert keys.held(0.49) == [] and keys.held(0.5) == ["w", "shift"] and keys.held(1.9) == ["w", "shift"]
    assert keys.at(1.0) == {"stick": [0.0, 1.0], "gait": "run", "facing": None, "cam_yaw": 0.3}
    with pytest.raises(ValueError):
        hud.HeldKeys([{"t": 0.5, "keys": ["w"]}, {"t": 2, "end": True}])  # no start at 0
    with pytest.raises(ValueError):
        hud.HeldKeys([{"t": 0, "keys": []}, {"t": 1, "keys": ["w"]}])  # no end


def test_route_timeline():
    with open(ROUTE) as f:
        timeline = json.load(f)
    keys = hud.HeldKeys(timeline)
    assert 19 <= keys.end <= 21 and keys.held(keys.end) == []
    assert {g for _, g in (hud.keys_command(e["keys"]) for e in timeline if "keys" in e)} == {"walk", "run", "sprint"}


def test_skin_matches_the_release():
    """MuJoCo's skin on the bodies' bind poses reproduces the release's skinning (rig.mjs: bone * bind^-1, PMM's
    pmm_infer/rig.py bone poses) within a millimetre, at the standing start and at random poses"""
    b = skin.binding()
    assert len(b.vert) == 10329 and len(b.face) == 18660 and len(b.bodies) == 24
    assert np.allclose(b.weight_sum, 1, atol=1e-6) and b.residual < 0.01
    spec = mujoco.MjSpec.from_file(pmm.SCENE)
    b.add_to(spec)
    m = spec.compile()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    for trial in range(4):
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.95
        if trial:
            q = rng.normal(size=4)
            d.qpos[3:7] = q / np.linalg.norm(q)
            d.qpos[7:] = rng.normal(0, 0.3, m.nq - 7)
        mujoco.mj_kinematics(m, d)
        mine = skin.skin_vertices(m, d)
        ref = skin.release_vertices(b.rig, d.xpos[None, 1:25], d.xquat[None, 1:25])[0]
        assert np.linalg.norm(mine - ref, axis=1).max() < 1e-3, trial


def test_recording_is_the_rollout():
    """2 s of held keys in physics: the probed recording's motion is pmm.rollout's (record checks it), every call is timed, and the
    contact forces carry the body's weight while it stands"""
    demo = pmm.Demo(("physics",), threads=2)
    keys = hud.HeldKeys([{"t": 0, "keys": []}, {"t": 1.0, "keys": ["s", "d", "shift"]}, {"t": 2.0, "end": True}], cam_yaw=0.5)
    rec = hud.record(demo, keys, 2.0, mode="physics")
    assert rec["qpos"].shape == (121, 76) and not rec["fell"].any()
    assert len(rec["g_ms"]) == len(rec["plan_step"]) == 20 and len(rec["pi_ms"]) == 120 and len(rec["mj_ms"]) == 4 * 120
    assert rec["plan_xyz"].shape == (20, 46, 3) and rec["keys"][-1].tolist() == [False, False, True, True, True, False]
    standing = (rec["fn"].sum(1) + rec["fn_other"])[10:55] / rec["weight"]
    assert abs(standing.mean() - 1) < 0.05 and rec["fn_other"].max() == 0
    assert np.all(rec["mu"][rec["fn"] > 0] == 1.0)
    assert np.linalg.norm(rec["qpos"][-1, :2] - rec["qpos"][0, :2]) > 0.5
    flat = hud.HeldKeys(keys.timeline + [{"t": 2.0, "end": True}])  # cam_yaw 0: the stick as PMM's scripts read it
    a = pmm.rollout(demo, "physics", flat, 2.0)
    b = pmm.rollout(demo, "physics", pmm.ScriptInput([dict(e) for e in flat.fresh().events]), 2.0)
    assert np.array_equal(a["qpos"], b["qpos"])


def test_wm_recording_is_the_rollout():
    """2 s of held keys with the learned world model: the recording's motion is pmm.rollout's in wm mode, W is timed once per
    control step (no simulator is stepped), and inverse dynamics of the motion W predicts carries the body's weight while
    it stands"""
    demo = pmm.Demo(("wm",), threads=2)
    assert demo.mj is None
    keys = hud.HeldKeys([{"t": 0, "keys": []}, {"t": 1.0, "keys": ["s", "d", "shift"]}, {"t": 2.0, "end": True}], cam_yaw=0.5)
    rec = hud.record(demo, keys, 2.0)
    plain = pmm.rollout(demo, "wm", keys.fresh(), 2.0)
    assert rec["qpos"].shape == (121, 76) and np.array_equal(rec["qpos"], plain["qpos"]) and not rec["fell"].any()
    assert len(rec["g_ms"]) == len(rec["plan_step"]) == 20 and len(rec["pi_ms"]) == len(rec["wm_ms"]) == 120 and "mj_ms" not in rec
    assert rec["fn"].shape == (121, 2) and rec["ft"].shape == (121, 2, 2) and rec["fn"].min() >= 0
    standing = (rec["fn"].sum(1) + rec["fn_other"])[10:55] / rec["weight"]
    assert abs(standing.mean() - 1) < 0.05
    assert np.all(rec["mu"][rec["fn"] > 0] == 1.0)
    assert np.linalg.norm(rec["qpos"][-1, :2] - rec["qpos"][0, :2]) > 0.5
    with pytest.raises(ValueError, match="wm"):
        hud.record(pmm.Demo(("physics",)), keys, 0.5)
