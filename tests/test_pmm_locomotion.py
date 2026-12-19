"""PMM's real-time locomotion (benchmarks/pmm_locomotion) on the CPU: the first seconds of PMM's browser golden run on the
MuJoCo model compiled from PMM's MJCF, a key stream against the script of its events, and a few seconds of the physics
loop without a fall. Needs onnxruntime (pip install -e '.[pmm]') and the submodule third_party/pmm
(bash benchmarks/pmm_locomotion/download.sh); skipped without them."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("mujoco")

from benchmarks.pmm_locomotion import pmm  # noqa: E402

if not os.path.isfile(pmm.GOLDEN):
    pytest.skip("third_party/pmm is not checked out (bash benchmarks/pmm_locomotion/download.sh)", allow_module_level=True)


@pytest.fixture(scope="module")
def physics():
    return pmm.Demo(("physics",), threads=2)


def test_golden_first_seconds_on_the_mjcf_model():
    """Every character of PMM's golden run (baseline, kinematic, world model, physics), 2 s, with PMM's tolerances."""
    z = np.load(pmm.GOLDEN, allow_pickle=False)
    modes, script = [str(m) for m in z["modes"]], json.loads(str(z["script"]))
    demo = pmm.Demo(modes, threads=2)
    q, ses = pmm.pmm_module("parity").free_run(demo.meta, demo.L, demo.start, demo.infer, demo.mj, modes, script, demo.noise(int(z["seed"])), 2.0)
    err = np.abs(q[..., :3] - z["qpos"][: len(q), :, :3]).max(axis=(0, 2))
    kin = [i for i, m in enumerate(modes) if m in ("kinematic", "base")]
    assert err[kin].max() <= 1e-4, err
    assert np.delete(err, kin).max() <= 2e-2, err
    assert not ses.falls


def test_keys_are_the_scripts_events(physics):
    """Synthetic presses make the events of a script, and drive the character exactly as that script does."""
    keys = pmm.KeyInput()
    assert keys.press(pmm.KEY_UP, 0.5) == {"t": 0.5, "stick": [0.0, 1.0]}
    assert keys.press(pmm.KEY_PAGE_UP, 1.0) == {"t": 1.0, "gait": "run"}
    assert keys.press(pmm.KEY_RIGHT, 1.5) == {"t": 1.5, "stick": [1.0, 0.0]}
    assert keys.press(ord("W"), 1.6) is None  # the viewer's own keys make no event
    for _ in range(3):
        keys.press(pmm.KEY_PAGE_UP, 2.0)
    assert keys.events[-1]["gait"] == "sprint" and keys.gait == "sprint"
    keys.press(pmm.KEY_HOME, 2.5)
    with pytest.raises(ValueError):
        keys.press(pmm.KEY_UP, 1.0)
    script = pmm.ScriptInput([dict(e) for e in keys.events] + [{"t": 3.0, "end": True}])
    a = pmm.rollout(physics, "physics", keys, 3.0)
    b = pmm.rollout(physics, "physics", script, 3.0)
    assert np.array_equal(a["qpos"], b["qpos"]) and list(a["gait"]) == list(b["gait"])
    assert a["gait"][-1] == "sprint" and np.array_equal(a["stick"][-1], [0, 0])
    assert np.abs(a["qpos"][-1, :2] - a["qpos"][0, :2]).max() > 1.0  # it moved


def test_physics_script_without_a_fall(physics):
    rec = pmm.rollout(physics, "physics", pmm.ScriptInput("sharp"), 4.0, seed=1)
    assert not rec["fell"].any() and len(rec["falls"]) == 0
    assert rec["qpos"].shape == (241, 76) and rec["body_pos"].shape == (241, 24, 3)
    assert rec["body_pos"][:, rec["body_names"].tolist().index("Head"), 2].min() > 1.2


def test_refusals():
    with pytest.raises(ValueError, match="kinematic"):
        pmm.session_char("physics", "baseline")
    with pytest.raises(ValueError):
        pmm.session_char("mujoco", "ours")
    with pytest.raises(ValueError, match="no script"):
        pmm.ScriptInput("moonwalk")
    with pytest.raises(ValueError, match="gait"):
        pmm.ScriptInput([{"t": 0, "gait": "jog"}])
