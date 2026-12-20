"""PMM's real-time locomotion (benchmarks/pmm_locomotion) on the CPU: the first seconds of PMM's browser golden run on the
MuJoCo model compiled from PMM's MJCF, a key stream against the script of its events, a few seconds of the physics loop
without a fall, and the route rows scored before a fall against PMM's cell_rows. Needs onnxruntime (pip install -e
'.[pmm]') and the submodule third_party/pmm (bash benchmarks/pmm_locomotion/download.sh); skipped without them."""

import json
import os
from types import SimpleNamespace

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


def _pmm_fell_row(fell, hop=3, stride=2):
    """PMM's fell_row of a 60 Hz fall flag (frame 0 = the start), as eval/rollout.py records it (L254-274): block blk
    runs the control steps j = 0 .. stride * hop - 1, the state after step j is frame stride * hop * blk + j + 1, and the
    first fallen one is row hop * blk + (j + 1) // stride (gen_library.STRIDE = 2, rollout.py's --hop 3); -1 without one."""
    for blk in range((len(fell) - 1) // (stride * hop)):
        for j in range(stride * hop):
            if fell[stride * hop * blk + j + 1]:
                return hop * blk + (j + 1) // stride
    return -1


@pytest.mark.parametrize("k, rows", [(60, 29), (61, 29), (62, 30)])
def test_route_metrics_scores_pmms_rows_before_a_fall(k, rows):
    """An upright character whose first fall under PMM's own rule is at 60 Hz frame k: route_metrics scores the rows
    PMM's cell_rows (eval/metrics/task.py) scores on the same rollout, row k // 2 and after left out, every metric equal."""
    T, task = 1800, pmm.task_metrics()
    r, f = np.arange(T + 1), np.arange(2 * T + 1) / 2.0  # 30 fps rows; 60 Hz frames on the rows' clock
    c = np.stack([0.02 * r, 0.5 * np.sin(r / 150.0)], -1)  # the commanded route, BVH (x, z), m
    x = np.stack([0.019 * f - 0.1, 0.45 * np.sin(f / 150.0) + 0.05], -1)  # the pelvis, slower and beside it
    qpos = np.zeros((2 * T + 1, 76), np.float32)
    qpos[:, 0], qpos[:, 1], qpos[:, 2], qpos[:, 3] = x[:, 1], x[:, 0], 0.85, 1.0  # MuJoCo (x, y) = BVH (z, x), upright
    hips = np.stack([qpos[:, 0], qpos[:, 1], qpos[:, 2]], -1)
    body_pos = np.stack([hips, hips + [0.0, 0.0, 0.65]], 1).astype(np.float32)  # Hips, Head: never the common rule's fall
    fell = np.zeros(2 * T + 1, bool)
    fell[k:] = True
    rec = dict(qpos=qpos, body_names=np.array(["Hips", "Head"]), body_pos=body_pos, fell=fell)
    source = SimpleNamespace(route=SimpleNamespace(xz=c))
    ours = pmm.route_metrics(rec, source)

    E = np.zeros((1, T, task.HEAD + 1, 3), np.float32)  # PMM's lc_exec: the 30 fps frames 2, 4, .., 3600
    E[0, :, task.PEL], E[0, :, task.HEAD] = body_pos[2::2, 0], body_pos[2::2, 1]
    assert _pmm_fell_row(fell) == k // 2
    z = dict(lc_exec=E, qpos=qpos[None, 1:, :7], route_xz=c[None], fell_row=np.array([_pmm_fell_row(fell)]))
    (theirs,) = task.cell_rows(z, qpos[None, 0, [1, 0]])  # the start root, BVH (x, z)
    assert ours["ff"] == theirs["ff"] == rows
    for key in task.KEYS:
        assert ours[key] == pytest.approx(theirs[key], nan_ok=True), key
