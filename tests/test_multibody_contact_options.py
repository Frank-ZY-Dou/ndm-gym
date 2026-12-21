"""Options of ``benchmarks/multibody_contact/train_and_eval.py`` for training to convergence: the default path bit for bit against
the script before them (31475769), the stable-then-anneal schedule and its plateau rule, the recorded curves, RF zero-shot by N
(open loop and MPC), and every refusal.

CPU only, development seed offsets only (< 13000); every value checked below is worked out by hand in the comments.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from benchmarks.multibody_contact import train_and_eval as te
from benchmarks.multibody_contact.mj_scenes import ClutterPushEnv

REPO = Path(__file__).resolve().parents[1]
OLD_SHA = "31475769b64d558d46aa350ac7377c6b1fbe7706"
OLD_SCRIPT_SHA256 = "f410d1ab83f5ee925f7810ce27cd5048fdf5fcb1c75ff54b92df51fae7b9cdbc"
# Keys that differ between two runs of the same code: timings, paths, argv and the script/tree identity.
VOLATILE = {"argv", "script_sha256", "train_wall_s", "ms_per_step", "collect_s", "wall_s", "checkpoint_path"}
VOLATILE |= {"git_sha", "git_dirty", "git_status_sha256"}
TINY = [
    "--nets", "rigidformer", "mlp", "--seed", "1", "--train-eps", "3", "--val-eps", "2", "--test-eps", "2",
    "--steps", "6", "--batch", "4", "--window", "2", "--lr", "2e-3", "--eval-every", "3",
    "--rf-dim", "32", "--rf-layers", "1", "--rf-heads", "4", "--mlp-hidden", "32", "32", "--device", "cpu",
]  # fmt: skip
TINY_MPC = ["--mpc-episodes", "2", "--mpc-steps", "3", "--mpc-horizon", "4", "--mpc-knots", "2", "--mpc-candidates", "8", "--mpc-cem-iters", "1"]
NEW_HYPER = {"plateau_patience", "plateau_min_gain", "plateau_min_steps", "anneal_steps", "record_curves", "zs_n", "mpc_zs_n"}
NEW_INFO = {"schedule", "plateau_patience", "plateau_min_gain", "plateau_min_steps", "anneal_steps", "stable_cap", "plateau_step"}
NEW_INFO |= {"stop_reason"}
NEW_INFO |= {"steps_run", "converged"}


@pytest.fixture(autouse=True)
def _seed_fence(monkeypatch):
    """Fail before simulating any seed >= 13000 (as tests/test_multibody_rf.py does)."""
    orig_scene = te.collect_scene_episodes
    orig_reset = ClutterPushEnv.reset

    def scene_guard(scene, n_episodes, *args, seed_offset, **kwargs):
        if int(n_episodes) > 0 and int(seed_offset) + int(n_episodes) > te.REPORTABLE_SEED_MIN:
            raise AssertionError(f"seed fence: {scene} [{seed_offset}, {seed_offset + n_episodes})")
        return orig_scene(scene, n_episodes, *args, seed_offset=seed_offset, **kwargs)

    def reset_guard(self, seed, *args, **kwargs):
        if int(seed) >= te.REPORTABLE_SEED_MIN:
            raise AssertionError(f"seed fence: ClutterPushEnv.reset({seed})")
        return orig_reset(self, seed, *args, **kwargs)

    monkeypatch.setattr(te, "collect_scene_episodes", scene_guard)
    monkeypatch.setattr(ClutterPushEnv, "reset", reset_guard)


@pytest.fixture(scope="module")
def small_data() -> dict[str, list[dict[str, Any]]]:
    torch.set_num_threads(1)
    mk = te.collect_scene_episodes
    return {
        "train": mk("domino_cascade", 3, seed_offset=1000, n_bodies=8),
        "val": mk("domino_cascade", 2, seed_offset=2000, n_bodies=8),
        "test": mk("domino_cascade", 2, seed_offset=3000, n_bodies=8),
    }


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if k not in VOLATILE}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _old_source() -> bytes:
    try:
        raw = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{OLD_SHA}:benchmarks/multibody_contact/train_and_eval.py"], check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        path = os.environ.get("MB_OLD_TRAIN_AND_EVAL")
        if not path:
            pytest.skip(f"needs this repository's git history ({OLD_SHA[:8]}) or MB_OLD_TRAIN_AND_EVAL=<that file>")
        raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == OLD_SCRIPT_SHA256
    return raw


def _run_script(script: Path, argv: list[str], cwd: Path) -> None:
    code = (
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); script = sys.argv[2]; "
        "sys.argv = [script] + sys.argv[3:]; runpy.run_path(script, run_name='__main__')"
    )
    env = {**os.environ, "MUJOCO_GL": "disable", "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(REPO), str(script), *argv],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert proc.returncode == 0, f"{script} failed (rc {proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"


@pytest.mark.parametrize(
    "scene_argv",
    [
        ["--scenes", "domino_cascade", "--ordered-slots"],
        ["--scenes", "rigid_pile"],
        ["--scenes", "clutter_push_mpc", "--run-mpc-refs", *TINY_MPC],
    ],
    ids=["domino_ordered", "rigid_pile", "clutter_mpc_refs"],
)
def test_default_path_bit_for_bit_against_the_earlier_script(tmp_path, scene_argv):
    old_tree = tmp_path / "old_tree" / "benchmarks" / "multibody_contact"
    old_tree.mkdir(parents=True)
    old_script = old_tree / "train_and_eval.py"
    old_script.write_bytes(_old_source())
    new_script = REPO / "benchmarks" / "multibody_contact" / "train_and_eval.py"
    docs, ckpts = {}, {}
    for tag, script in (("old", old_script), ("new", new_script)):
        out = tmp_path / tag / "result.json"
        _run_script(script, [*scene_argv, *TINY, "--out-json", str(out)], cwd=tmp_path)
        docs[tag] = json.loads(out.read_text(encoding="utf-8"))
        ckpts[tag] = sorted((out.parent / "checkpoints").glob("best_*.pt"))
    assert docs["old"]["script_sha256"] == OLD_SCRIPT_SHA256
    assert docs["new"]["script_sha256"] == hashlib.sha256(new_script.read_bytes()).hexdigest() != OLD_SCRIPT_SHA256
    assert _strip(docs["old"]) == _strip(docs["new"])
    assert not NEW_HYPER & set(docs["new"]["hyperparams"])
    for scene_doc in docs["new"]["scenes"].values():
        assert "n_zero_shot_list" not in scene_doc and "n_mpc_zero_shot_list" not in scene_doc
        for entry in scene_doc["models"].values():
            assert not NEW_INFO & set(entry)
            assert "test_zero_shot_by_n" not in entry and "mpc_zero_shot_by_n" not in entry
            assert all(set(rec) == {"step", "train_loss", "val"} for rec in entry["val_history"])
    assert [p.name for p in ckpts["old"]] == [p.name for p in ckpts["new"]] and len(ckpts["new"]) == 2
    for p_old, p_new in zip(ckpts["old"], ckpts["new"], strict=True):
        c_old = torch.load(p_old, map_location="cpu", weights_only=False)
        c_new = torch.load(p_new, map_location="cpu", weights_only=False)
        assert set(c_old["model"]) == set(c_new["model"])
        assert all(torch.equal(c_old["model"][k], c_new["model"][k]) for k in c_old["model"])
        assert _strip({k: v for k, v in c_old.items() if k != "model"}) == _strip({k: v for k, v in c_new.items() if k != "model"})


def test_default_train_world_model_long_matches_the_earlier_script(monkeypatch, small_data, lr_log, tmp_path):
    # The default path at a length where the last-500 fields matter: 700 steps, evals every 100 (scripted, the same for both files).
    # By hand: best 60 at step 700; best before step 200 = 90 -> gain 33.333 %, best_step 700 >= 600 -> late flag.
    old_path = tmp_path / "train_and_eval_31475769.py"
    old_path.write_bytes(_old_source())
    spec = importlib.util.spec_from_file_location("mb_train_and_eval_31475769", old_path)
    te_old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(te_old)
    runs = {}
    for tag, mod in (("old", te_old), ("new", te)):
        monkeypatch.setattr(mod, "eval_open_loop", _fake_eval([100.0, 90.0, 80.0, 79.5, 79.4, 70.0, 60.0], []))
        start = len(lr_log)
        kw = dict(seed=0, steps=700, batch=2, window=1, lr=1e-3, eval_every=100, mlp_hidden=(16,), device=torch.device("cpu"))
        model, info = mod.train_world_model("mlp", "domino_cascade", small_data["train"], small_data["val"], **kw)
        runs[tag] = (model.state_dict(), _strip(info), lr_log[start:])
    (sd_o, info_o, lr_o), (sd_n, info_n, lr_n) = runs["old"], runs["new"]
    assert info_o == info_n and lr_o == lr_n and len(lr_n) == 700
    assert all(torch.equal(sd_o[k], sd_n[k]) for k in sd_o)
    assert (info_n["best_step"], info_n["last_500_val_gain_pct"], info_n["late_improvement_flag"]) == (700, 33.333, True)
    assert not NEW_INFO & set(info_n)


def test_plateaued_rule_by_hand():
    p = te.plateaued
    assert not p([5.0, 5.0, 5.0], 3, 0.01)  # len 3 <= P 3: never before len > P
    assert p([5.0, 5.0, 5.0, 5.0], 3, 0.01)  # 5 > 0.99 * 5
    assert not p([10.0, 9.0, 8.5], 2, 0.1)  # min(9, 8.5) = 8.5 > 0.9 * 10 = 9? no
    assert p([10.0, 9.0, 8.5, 8.4], 2, 0.1)  # 8.4 > 0.9 * 9 = 8.1
    assert not p([10.0, 9.0], 1, 0.1)  # 9.0 > 9.0? no: a gain of exactly G still counts as progress
    assert not p([1.0] * 9, 0, 0.01)  # patience 0: off


def _fake_eval(values: list[float], seen: list[float]):
    it = iter(values)

    def fake(model, data, horizons=(8, 16, 32), **kwargs):
        v = next(it)  # StopIteration (a failure) if the loop evaluates more often than worked out by hand
        seen.append(v)
        return {"windows": 1.0, **{f"pos_rmse_mm_{h}": v for h in horizons}}

    return fake


def _scripted_eval(monkeypatch, values: list[float]) -> list[float]:
    seen: list[float] = []
    monkeypatch.setattr(te, "eval_open_loop", _fake_eval(values, seen))
    return seen


@pytest.fixture
def lr_log(monkeypatch) -> list[float]:
    log: list[float] = []
    orig = torch.optim.AdamW.step

    def step(self, *args, **kwargs):
        log.append(float(self.param_groups[0]["lr"]))
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    return log


def _train(small_data, net="mlp", **kw):
    base = dict(seed=0, batch=2, window=1, lr=1e-3, rf_dim=32, rf_layers=1, rf_heads=4, mlp_hidden=(16,), device=torch.device("cpu"))
    base.update(kw)
    return te.train_world_model(net, "domino_cascade", small_data["train"], small_data["val"], **base)


def test_wsd_plateau_lrs_steps_and_best(monkeypatch, small_data, lr_log):
    # eval every step; P=2, G=0.1: plateau at the 4th eval (8.4 > 0.9 * min(10, 9) = 8.1), then 4 anneal steps (steps 5-8).
    seen = _scripted_eval(monkeypatch, [10.0, 9.0, 8.5, 8.4, 8.2, 8.0, 7.9, 8.5])
    _, info = _train(small_data, steps=20, eval_every=1, plateau_patience=2, plateau_min_gain=0.1, anneal_steps=4)
    assert len(seen) == 8 and [r["step"] for r in info["val_history"]] == list(range(1, 9))
    # anneal LRs by hand: eta = 5e-5; k=1: 1e-3; k=2: 5e-5 + 9.5e-4 * (1 + cos(pi/4)) / 2; k=3: 5.25e-4; k=4: 5e-5 + 9.5e-4 * 0.1464466
    expect = [1e-3] * 4 + [1e-3, 8.6087572106361e-4, 5.25e-4, 1.8912427893639e-4]
    assert lr_log == pytest.approx(expect, rel=1e-12, abs=0.0)
    assert info["schedule"] == "wsd_plateau" and info["stop_reason"] == "plateau" and info["converged"] is True
    assert (info["plateau_step"], info["steps_run"], info["stable_cap"], info["anneal_steps"]) == (4, 8, 20, 4)
    assert (info["plateau_patience"], info["plateau_min_gain"]) == (2, 0.1)
    assert info["best_step"] == 7 and info["best_val_rmse_mm_16"] == 7.9
    assert info["last_500_val_gain_pct"] is None and info["late_improvement_flag"] is False  # steps_run 8 < 500


def test_wsd_stable_cap_and_off_grid_cap(monkeypatch, small_data, lr_log):
    # eval every 2, cap 5 (off the grid: evaluated as the default path evaluates its last step); 10 -> 8 -> 6.4 never plateaus
    # (P=2, G=0.1: 6.4 > 0.9 * 10 = 9? no), so the stable phase ends at the cap; anneal 6, 7, 8 with evals at 6 and 8 (the end).
    seen = _scripted_eval(monkeypatch, [10.0, 8.0, 6.4, 6.0, 5.5])
    _, info = _train(small_data, lr=2e-3, steps=5, eval_every=2, plateau_patience=2, plateau_min_gain=0.1, anneal_steps=3)
    assert len(seen) == 5 and [r["step"] for r in info["val_history"]] == [2, 4, 5, 6, 8]
    # eta = 1e-4; k=1: 2e-3; k=2: 1e-4 + 1.9e-3 * (1 + cos(pi/3)) / 2 = 1.525e-3; k=3: 1e-4 + 1.9e-3 * 0.25 = 5.75e-4
    assert lr_log == pytest.approx([2e-3] * 5 + [2e-3, 1.525e-3, 5.75e-4], rel=1e-12, abs=0.0)
    assert info["stop_reason"] == "stable_cap" and info["converged"] is False
    assert (info["plateau_step"], info["steps_run"], info["best_step"]) == (5, 8, 8)


def test_wsd_plateau_at_the_cap_counts_as_plateau(monkeypatch, small_data):
    # the plateau fires at the 4th eval, which is also the cap (steps=4): the run counts as converged, not capped.
    _scripted_eval(monkeypatch, [10.0, 9.0, 8.5, 8.4, 8.0])
    _, info = _train(small_data, steps=4, eval_every=1, plateau_patience=2, plateau_min_gain=0.1, anneal_steps=1)
    assert (info["stop_reason"], info["converged"], info["plateau_step"], info["steps_run"]) == ("plateau", True, 4, 5)


def test_wsd_patience_waits_for_len_above_p(monkeypatch, small_data):
    # flat curve, P=3: no stop at evals 1-3 (len <= 3), stop at eval 4; one anneal step (5) closes the run.
    seen = _scripted_eval(monkeypatch, [5.0] * 5)
    _, info = _train(small_data, steps=10, eval_every=1, plateau_patience=3, plateau_min_gain=0.01, anneal_steps=1)
    assert len(seen) == 5 and info["plateau_step"] == 4 and info["steps_run"] == 5 and info["best_step"] == 1


def test_wsd_late_flag_and_ms_per_step_use_steps_run(monkeypatch, small_data):
    # evals every 100; P=2, G=0.01: plateau at step 500 (79.4 > 0.99 * 80 = 79.2), anneal 200 -> evals at 600, 700; best 60 at 700.
    # On steps_run 700: best before step 200 = 90, gain 100 * (90 - 60) / 90 = 33.333 %, best_step 700 >= 600 -> late flag.
    # (On the cap 1000 instead: best before step 500 = 79.4, 24.433 %, and 700 < 900 -> no flag.)
    _scripted_eval(monkeypatch, [100.0, 90.0, 80.0, 79.5, 79.4, 70.0, 60.0])
    _, info = _train(small_data, steps=1000, eval_every=100, plateau_patience=2, plateau_min_gain=0.01, anneal_steps=200)
    assert (info["plateau_step"], info["steps_run"], info["best_step"]) == (500, 700, 700)
    assert info["last_500_val_gain_pct"] == 33.333 and info["late_improvement_flag"] is True
    wall = info["train_wall_s"]  # rounded to 0.01 s; ms_per_step = 1e3 * wall / 700 within that rounding
    assert wall > 0.05
    assert abs(info["ms_per_step"] - 1e3 * wall / 700) <= 1e3 * 0.005 / 700 + 1e-3
    assert abs(info["ms_per_step"] - 1e3 * wall / 1000) > 1e3 * 0.005 / 700 + 1e-3


@pytest.mark.parametrize("net", ["mlp", "rigidformer"])
def test_record_curves_fields_and_no_effect_on_selection(small_data, net):
    kw = dict(net=net, steps=6, eval_every=2, window=2, batch=4, lr=2e-3)
    m_a, a = _train(small_data, **kw)
    test_d = te.stack_episodes(small_data["test"], torch.device("cpu"))
    m_b, b = _train(small_data, record_curves=True, curve_test_data=test_d, **kw)
    # the curve's test entry at the selected step is the returned (best) checkpoint's own test result
    assert next(r for r in b["val_history"] if r["step"] == b["best_step"])["test"] == te.eval_open_loop(m_b, test_d, horizons=(8, 16, 32))
    assert (a["best_step"], a["best_val_rmse_mm_16"]) == (b["best_step"], b["best_val_rmse_mm_16"])
    assert [(r["step"], r["train_loss"], r["val"]) for r in a["val_history"]] == [(r["step"], r["train_loss"], r["val"]) for r in b["val_history"]]
    sd_a, sd_b = m_a.state_dict(), m_b.state_dict()
    assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
    assert all(set(r) == {"step", "train_loss", "val"} for r in a["val_history"])
    walls = [r["wall_s"] for r in b["val_history"]]
    assert walls == sorted(walls) and walls[0] >= 0.0
    for r in b["val_history"]:
        assert set(r) == {"step", "train_loss", "val", "test", "wall_s", "eval_s", "val_s", "test_s", "lr", "phase"}
        assert isinstance(r["wall_s"], float) and isinstance(r["eval_s"], float) and 0.0 <= r["eval_s"] <= r["wall_s"]
        # validation's and the test set's own durations make up the evaluation (each rounded to 0.1 ms)
        assert isinstance(r["val_s"], float) and isinstance(r["test_s"], float) and r["val_s"] > 0.0 and r["test_s"] > 0.0
        assert abs(r["val_s"] + r["test_s"] - r["eval_s"]) <= 2.5e-4
        assert isinstance(r["lr"], float) and 0.0 < r["lr"] <= 2e-3 and r["phase"] == "cosine"
        assert set(r["test"]) == {"windows", "pos_rmse_mm_8", "pos_rmse_mm_16", "pos_rmse_mm_32"} and r["test"]["windows"] == 12.0
    # first eval at step 2: the step just taken used the cosine LR after one scheduler step, 1e-4 + 1.9e-3 * (1 + cos(pi / 6)) / 2
    assert b["val_history"][0]["lr"] == pytest.approx(1e-4 + 1.9e-3 * (1.0 + math.cos(math.pi / 6.0)) / 2.0, rel=1e-9)
    with pytest.raises(ValueError, match="curve_test_data requires record_curves=True"):
        _train(small_data, curve_test_data=te.stack_episodes(small_data["test"], torch.device("cpu")), **kw)


def test_record_curves_phases_under_wsd(monkeypatch, small_data):
    _scripted_eval(monkeypatch, [3.0, 3.0, 3.0, 2.0])  # P=1: plateau at the 2nd eval (3.0 > 0.99 * 3.0); anneal 2 steps -> evals 3, 4
    _, info = _train(small_data, steps=50, eval_every=1, plateau_patience=1, anneal_steps=2, record_curves=True)
    assert [r["phase"] for r in info["val_history"]] == ["stable", "stable", "anneal", "anneal"]
    assert [r["lr"] for r in info["val_history"]] == pytest.approx([1e-3, 1e-3, 1e-3, 5e-5 + 9.5e-4 * 0.5], rel=1e-12, abs=0.0)
    assert "test" not in info["val_history"][0]  # no test data given
    assert all(r["test_s"] == 0.0 and abs(r["val_s"] - r["eval_s"]) <= 2.5e-4 for r in info["val_history"])
    assert info["plateau_min_steps"] == 0


def test_record_curves_val_and_test_times(monkeypatch, small_data):
    # validation takes 0.05 s and the test set 0.20 s in this scripted evaluation: val_s and test_s must name them, not the reverse
    import time as _time

    test_d = te.stack_episodes(small_data["test"], torch.device("cpu"))

    def fake(model, data, horizons=(8, 16, 32), **kwargs):
        _time.sleep(0.20 if data is test_d else 0.05)
        return {"windows": 1.0, **{f"pos_rmse_mm_{h}": 5.0 for h in horizons}}

    monkeypatch.setattr(te, "eval_open_loop", fake)
    _, info = _train(small_data, steps=2, eval_every=1, record_curves=True, curve_test_data=test_d)
    # floors just under the two sleeps tell them apart (swapped, test_s would be near 0.05); the ceilings are loose on purpose:
    # on a shared CI runner a sleep can overrun several times over, and a tight ceiling would fail there without any fault
    for r in info["val_history"]:
        assert 0.045 <= r["val_s"] <= 0.5 and 0.195 <= r["test_s"] <= 1.0 and abs(r["val_s"] + r["test_s"] - r["eval_s"]) <= 2.5e-4
    _, info = _train(small_data, steps=2, eval_every=1, record_curves=True)
    for r in info["val_history"]:
        assert r["test_s"] == 0.0 and 0.045 <= r["val_s"] <= 0.5 and abs(r["val_s"] - r["eval_s"]) <= 2.5e-4


def test_wsd_min_steps_blocks_an_early_plateau(monkeypatch, small_data):
    # flat curve, eval every step, P=2, G=0.01: without a minimum the rule fires at step 3 (len 3 > 2, 5 > 0.99 * 5) ...
    _scripted_eval(monkeypatch, [5.0] * 5)
    _, info = _train(small_data, steps=20, eval_every=1, plateau_patience=2, anneal_steps=2)
    assert (info["plateau_step"], info["steps_run"], info["plateau_min_steps"]) == (3, 5, 0)
    # ... with plateau_min_steps=6 it is first checked at step 6, where the prior best (steps 1-4) still counts: plateau at 6.
    seen = _scripted_eval(monkeypatch, [5.0] * 8)
    _, info = _train(small_data, steps=20, eval_every=1, plateau_patience=2, anneal_steps=2, plateau_min_steps=6)
    assert len(seen) == 8 and (info["plateau_step"], info["steps_run"], info["stop_reason"]) == (6, 8, "plateau")
    assert info["plateau_min_steps"] == 6 and [r["step"] for r in info["val_history"]] == list(range(1, 9))


def test_wsd_min_steps_keeps_earlier_evaluations_in_the_curve(monkeypatch, small_data):
    # 10, 9, 8, 7, 6, 6, 6 with P=2, G=0.01, M=4: step 4: 7 > 0.99 * 9? no; 5: 6 > 0.99 * 8? no; 6: 6 > 0.99 * 7? no;
    # 7: 6 > 0.99 * 6 = 5.94 -> plateau at 7, as without M (the evaluations before M are part of the prior best).
    _scripted_eval(monkeypatch, [10.0, 9.0, 8.0, 7.0, 6.0, 6.0, 6.0, 6.0])
    _, info = _train(small_data, steps=20, eval_every=1, plateau_patience=2, anneal_steps=1, plateau_min_steps=4)
    assert (info["plateau_step"], info["steps_run"]) == (7, 8)


def test_wsd_min_steps_at_the_cap_and_the_cap_rule(monkeypatch, small_data):
    # M equal to the cap: the rule is checked only at the cap's evaluation; a flat curve plateaus there (not "stable_cap").
    _scripted_eval(monkeypatch, [5.0] * 6)
    _, info = _train(small_data, steps=5, eval_every=1, plateau_patience=2, anneal_steps=1, plateau_min_steps=5)
    assert (info["plateau_step"], info["stop_reason"], info["steps_run"]) == (5, "plateau", 6)
    # an improving curve meets the cap: stable_cap as before
    _scripted_eval(monkeypatch, [10.0, 8.0, 6.0, 4.0, 2.0, 1.0])
    _, info = _train(small_data, steps=5, eval_every=1, plateau_patience=2, anneal_steps=1, plateau_min_steps=5)
    assert (info["plateau_step"], info["stop_reason"], info["converged"]) == (5, "stable_cap", False)


@pytest.mark.parametrize(
    ("values", "bad_step", "phase", "bad"),
    [
        ([10.0, float("nan")], 2, "stable", "nan"),
        ([10.0, 9.0, float("inf")], 3, "stable", "inf"),
        ([3.0, 3.0, float("nan")], 3, "anneal", "nan"),  # P=1: plateau at the 2nd evaluation, the 3rd is in the anneal
        ([3.0, 3.0, float("inf")], 3, "anneal", "inf"),
    ],
)
def test_wsd_non_finite_validation_raises(monkeypatch, small_data, values, bad_step, phase, bad):
    seen = _scripted_eval(monkeypatch, values)
    with pytest.raises(FloatingPointError, match=rf"pos_rmse_mm_16={bad}.* at step {bad_step} \({phase} phase\) for domino_cascade/mlp seed=0"):
        _train(small_data, steps=20, eval_every=1, plateau_patience=1, anneal_steps=4)
    assert len(seen) == bad_step


def test_default_path_does_not_raise_on_non_finite_validation(monkeypatch, small_data):
    # the default path keeps its behaviour: a NaN validation value is never selected and the run ends normally
    _scripted_eval(monkeypatch, [float("nan"), float("nan")])
    _, info = _train(small_data, steps=2, eval_every=1)
    assert info["best_step"] == 0 and "schedule" not in info


def test_episode_set_record_by_hand(small_data):
    eps = small_data["test"]
    h = hashlib.sha256()
    for key in ("q", "v", "cond"):
        h.update(np.ascontiguousarray(np.stack([e[key] for e in eps], axis=0), dtype=np.float32).tobytes())
    rec = te.episode_set_record(eps, n_bodies=8, seed_offset=3000)
    assert rec == {"n_bodies": 8, "seed_offset": 3000, "episodes": 2, "sha256": h.hexdigest()}
    assert te.episode_set_record(eps[:1], n_bodies=8, seed_offset=3000)["sha256"] != rec["sha256"]


def test_eval_sets_match_across_runs(tmp_path):
    # An MLP trained at N=14 tests on seeds 3000-3001 at N=14; an RF trained at 8 runs zero-shot at 14 and 20 on the same seeds.
    # The two N=14 sets are the same episodes (equal sha256); N=20, and N=14 on other seeds, are not.
    a = _run_cli(tmp_path / "a", ["--scenes", "domino_cascade", *TINY, "--nets", "mlp", "--train-n", "14", "--skip-zero-shot",
                                  "--test-seed-offset", "3000", "--record-curves"])  # fmt: skip
    b = _run_cli(tmp_path / "b", ["--scenes", "domino_cascade", *TINY, "--zs-n", "14", "20", "--zs-seed-offset", "3000",
                                  "--test-seed-offset", "4000"])  # fmt: skip
    c = _run_cli(tmp_path / "c", ["--scenes", "domino_cascade", *TINY, "--zs-n", "14", "--zs-seed-offset", "3002",
                                  "--test-seed-offset", "4000"])  # fmt: skip
    ea, eb, ec = (d["scenes"]["domino_cascade"]["eval_sets"] for d in (a, b, c))
    assert ea["test"]["n_bodies"] == 14 and ea["test"]["seed_offset"] == 3000 and ea["test"]["episodes"] == 2
    assert ea["zero_shot_by_n"] == {} and "zero_shot_N" not in ea
    assert eb["test"] == {**eb["test"], "n_bodies": 8, "seed_offset": 4000, "episodes": 2} and "zero_shot_N" not in eb
    assert sorted(eb["zero_shot_by_n"]) == ["14", "20"]
    assert eb["zero_shot_by_n"]["14"] == ea["test"]  # same N, seeds and episodes: the same records, hash included
    assert eb["zero_shot_by_n"]["20"]["sha256"] != ea["test"]["sha256"] and eb["zero_shot_by_n"]["20"]["n_bodies"] == 20
    assert ec["zero_shot_by_n"]["14"]["sha256"] != ea["test"]["sha256"] and ec["zero_shot_by_n"]["14"]["seed_offset"] == 3002


def test_eval_sets_single_n_record_and_absent_by_default(tmp_path):
    d = _run_cli(tmp_path / "d", ["--scenes", "domino_cascade", *TINY, "--record-curves"])  # a new option, the single-N zero-shot
    es = d["scenes"]["domino_cascade"]["eval_sets"]
    assert es["zero_shot_N"]["n_bodies"] == 14 and es["zero_shot_N"]["seed_offset"] == 4000 and es["zero_shot_by_n"] == {}
    e = _run_cli(tmp_path / "e", ["--scenes", "domino_cascade", *TINY])  # no new option: no record at all
    assert "eval_sets" not in e["scenes"]["domino_cascade"] and "plateau_min_steps" not in e["hyperparams"]


def test_zs_n_equals_the_single_n_path(tmp_path):
    # --zs-n 14 20 gives at N=14 exactly the single-N zero-shot (dominoes' default N=14), training unchanged
    script = REPO / "benchmarks" / "multibody_contact" / "train_and_eval.py"
    for tag, extra in (("single", []), ("by_n", ["--zs-n", "14", "20"])):
        _run_script(script, ["--scenes", "domino_cascade", *TINY, *extra, "--out-json", str(tmp_path / tag / "result.json")], tmp_path)
    a, b = (json.loads((tmp_path / tag / "result.json").read_text())["scenes"]["domino_cascade"]["models"]["rigidformer"]
            for tag in ("single", "by_n"))  # fmt: skip
    assert b["test_zero_shot_by_n"]["14"] == a["test_zero_shot_N"]
    assert b["test_in_dist"] == a["test_in_dist"] and b["val_history"] == a["val_history"]


def test_mpc_zs_n_equals_the_single_n_path(tmp_path):
    # --mpc-zs-n 10 14 gives at N=10 exactly the single-N MPC row (clutter's default N=10), wall time aside
    script = REPO / "benchmarks" / "multibody_contact" / "train_and_eval.py"
    for tag, extra in (("single", []), ("by_n", ["--mpc-zs-n", "10", "14"])):
        argv = ["--scenes", "clutter_push_mpc", *TINY, *TINY_MPC, *extra, "--out-json", str(tmp_path / tag / "result.json")]
        _run_script(script, argv, tmp_path)
    a, b = (json.loads((tmp_path / tag / "result.json").read_text())["scenes"]["clutter_push_mpc"]["models"]["rigidformer"]
            for tag in ("single", "by_n"))  # fmt: skip
    row_a = {k: v for k, v in a["mpc_zero_shot_N"].items() if k != "wall_s"}
    row_b = {k: v for k, v in b["mpc_zero_shot_by_n"]["10"].items() if k != "wall_s"}
    assert row_a == row_b and row_a["n_blocks"] == 10 and len(row_a["successes"]) == 2


@pytest.mark.parametrize(
    ("kw", "msg"),
    [
        (dict(plateau_patience=-1), "plateau_patience must be >= 0"),
        (dict(plateau_patience=2), "requires anneal_steps >= 1"),
        (dict(anneal_steps=3), "requires plateau_patience > 0"),
        (dict(plateau_patience=2, anneal_steps=3, plateau_min_gain=1.0), "plateau_min_gain must be finite"),
        (dict(plateau_patience=2, anneal_steps=3, plateau_min_gain=float("nan")), "plateau_min_gain must be finite"),
        (dict(plateau_patience=2, anneal_steps=3, plateau_min_steps=-1), "plateau_min_steps must be >= 0"),
        (dict(plateau_min_steps=5), "plateau_min_steps=5 requires plateau_patience > 0"),
        (dict(plateau_patience=2, anneal_steps=3, steps=10, plateau_min_steps=11), "plateau_min_steps=11 exceeds the stable-phase cap"),
    ],
)
def test_train_world_model_refusals(kw, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        te.train_world_model("mlp", "domino_cascade", [], [], **kw)  # refused before any data is touched


def _run_cli(tmp_path, argv: list[str]) -> dict[str, Any]:
    out = tmp_path / "out" / "result.json"
    te.run_benchmark(te.parse_args([*argv, "--out-json", str(out)]))
    return json.loads(out.read_text(encoding="utf-8"))


def test_zs_n_open_loop_by_n(tmp_path):
    doc = _run_cli(tmp_path, ["--scenes", "domino_cascade", *TINY, "--zs-n", "10", "12"])
    sc = doc["scenes"]["domino_cascade"]
    assert sc["n_zero_shot"] is None and sc["n_zero_shot_list"] == [10, 12] and "n_mpc_zero_shot_list" not in sc
    rf, mlp = sc["models"]["rigidformer"], sc["models"]["mlp"]
    assert list(rf["test_zero_shot_by_n"]) == ["10", "12"] and "test_zero_shot_N" not in rf
    for m in rf["test_zero_shot_by_n"].values():
        assert set(m) == {"windows", "pos_rmse_mm_8", "pos_rmse_mm_16", "pos_rmse_mm_32"} and m["windows"] == 12.0  # 2 eps x 6 starts
    assert "test_zero_shot_by_n" not in mlp and "test_zero_shot_N" not in mlp
    hp = doc["hyperparams"]
    assert {k: hp[k] for k in NEW_HYPER} == dict(
        plateau_patience=0, plateau_min_gain=None, plateau_min_steps=0, anneal_steps=0, record_curves=False, zs_n=[10, 12], mpc_zs_n=None
    )
    assert not NEW_INFO & set(rf) and not NEW_INFO & set(mlp)


def test_mpc_zs_n_and_wsd_end_to_end(tmp_path):
    wsd = ["--steps", "8", "--plateau-patience", "2", "--anneal-steps", "2", "--plateau-min-steps", "6", "--record-curves"]
    tiny = [a for a in TINY]
    tiny[tiny.index("--steps") + 1] = "8"
    argv = ["--scenes", "clutter_push_mpc", *tiny, *TINY_MPC, "--zs-n", "8", "--mpc-zs-n", "8", "9", *wsd[2:]]
    doc = _run_cli(tmp_path, argv)
    sc = doc["scenes"]["clutter_push_mpc"]
    assert sc["n_zero_shot"] is None and sc["n_zero_shot_list"] == [8] and sc["n_mpc_zero_shot_list"] == [8, 9]
    rf, mlp = sc["models"]["rigidformer"], sc["models"]["mlp"]
    assert list(rf["mpc_zero_shot_by_n"]) == ["8", "9"] and "mpc_zero_shot_N" not in rf
    for n_key, row in rf["mpc_zero_shot_by_n"].items():
        assert row["n_blocks"] == int(n_key) and row["episodes"] == 2 and row["seeds"] == [5000, 5001]
    assert list(rf["test_zero_shot_by_n"]) == ["8"] and "mpc_in_dist" in rf and "mpc_in_dist" in mlp
    assert "mpc_zero_shot_by_n" not in mlp and "rf_vs_mlp_in_dist" in sc["mpc_paired"]
    for entry in (rf, mlp):
        assert NEW_INFO <= set(entry) and entry["stable_cap"] == 8 and entry["anneal_steps"] == 2
        assert entry["steps_run"] == entry["plateau_step"] + 2 and entry["converged"] == (entry["stop_reason"] == "plateau")
        assert all({"test", "wall_s", "eval_s", "lr", "phase"} <= set(r) for r in entry["val_history"])
        # --plateau-min-steps reaches train_world_model through the command line
        assert entry["plateau_min_steps"] == 6 and entry["plateau_step"] >= 6
    hp = doc["hyperparams"]
    assert hp["plateau_patience"] == 2 and hp["plateau_min_gain"] == 0.01 and hp["record_curves"] is True and hp["mpc_zs_n"] == [8, 9]
    assert hp["plateau_min_steps"] == 6


def test_mpc_zs_n_alone_keeps_the_single_n_open_loop(tmp_path):
    # --mpc-zs-n without --zs-n: the open-loop zero-shot stays the scene's single N (10), only the MPC zero-shot goes by N.
    doc = _run_cli(tmp_path, ["--scenes", "clutter_push_mpc", *TINY, *TINY_MPC, "--mpc-zs-n", "8"])
    sc = doc["scenes"]["clutter_push_mpc"]
    rf = sc["models"]["rigidformer"]
    assert sc["n_zero_shot"] == 10 and "n_zero_shot_list" not in sc and sc["n_mpc_zero_shot_list"] == [8]
    assert "test_zero_shot_N" in rf and "test_zero_shot_by_n" not in rf
    assert list(rf["mpc_zero_shot_by_n"]) == ["8"] and "mpc_zero_shot_N" not in rf


DOM = ["--scenes", "domino_cascade", "--device", "cpu"]
CP = ["--scenes", "clutter_push_mpc", "--device", "cpu"]
WSD_OK = ["--plateau-patience", "3", "--anneal-steps", "10"]


@pytest.mark.parametrize(
    ("argv", "msg"),
    [
        ([*DOM, "--zs-n", "14", "--skip-zero-shot"], "--zs-n cannot be combined with --skip-zero-shot or --skip-test"),
        ([*DOM, "--zs-n", "14", "--skip-test"], "--zs-n cannot be combined with --skip-zero-shot or --skip-test"),
        ([*DOM, "--zs-n", "8"], "includes the training count N=8"),
        ([*DOM, "--train-n", "14", "--zs-n", "14", "20"], "includes the training count N=14"),
        ([*DOM, "--zs-n", "0"], "--zs-n body counts must be >= 1"),
        ([*DOM, "--zs-n", "14", "14"], "--zs-n repeats a body count"),
        (["--scenes", "domino_cascade", "rigid_pile", "--device", "cpu", "--zs-n", "14"], "--zs-n needs exactly one scene"),
        ([*DOM, "--nets", "mlp", "--zs-n", "14"], "--zs-n evaluates the RF zero-shot"),
        ([*CP, "--mpc-refs-only", "--zs-n", "10"], "--mpc-refs-only trains nothing"),
        ([*DOM, "--mpc-zs-n", "10"], "--mpc-zs-n needs --scenes clutter_push_mpc"),
        (["--scenes", "domino_cascade", "rigid_pile", "--device", "cpu", "--mpc-zs-n", "10"], "--mpc-zs-n needs exactly one scene"),
        ([*CP, "--mpc-zs-n", "10", "--skip-mpc"], "--mpc-zs-n cannot be combined with --skip-mpc"),
        ([*CP, "--mpc-zs-n", "6"], "includes the training count N=6"),
        ([*CP, "--train-n", "10", "--mpc-zs-n", "10"], "includes the training count N=10"),
        ([*CP, "--mpc-zs-n", "-1"], "--mpc-zs-n body counts must be >= 1"),
        ([*CP, "--mpc-zs-n", "10", "10"], "--mpc-zs-n repeats a body count"),
        ([*CP, "--mpc-zs-n", "10", "--skip-zero-shot"], "--mpc-zs-n cannot be combined with --skip-zero-shot or --skip-test"),
        ([*CP, "--mpc-zs-n", "10", "--skip-test"], "--mpc-zs-n cannot be combined with --skip-zero-shot or --skip-test"),
        ([*CP, "--nets", "mlp", "--mpc-zs-n", "10"], "--mpc-zs-n evaluates the RF zero-shot"),
        ([*CP, "--mpc-zs-n", "10", "--run-mpc-refs"], "--mpc-zs-n with --run-mpc-refs"),
        ([*CP, "--mpc-refs-only", "--mpc-zs-n", "10"], "--mpc-refs-only trains nothing"),
        ([*CP, "--mpc-refs-only", *WSD_OK], "--mpc-refs-only trains nothing"),
        ([*CP, "--mpc-refs-only", "--record-curves"], "--mpc-refs-only trains nothing"),
        ([*DOM, "--plateau-patience", "-1"], "--plateau-patience must be >= 0"),
        ([*DOM, "--plateau-patience", "3"], "--plateau-patience > 0 requires --anneal-steps >= 1"),
        ([*DOM, "--anneal-steps", "100"], "--anneal-steps 100 requires --plateau-patience > 0"),
        ([*DOM, "--plateau-min-gain", "0.02"], "--plateau-min-gain requires --plateau-patience > 0"),
        ([*DOM, *WSD_OK, "--plateau-min-gain", "1.0"], "--plateau-min-gain must be finite and in [0, 1)"),
        ([*DOM, *WSD_OK, "--plateau-min-gain", "-0.1"], "--plateau-min-gain must be finite and in [0, 1)"),
        ([*DOM, *WSD_OK, "--plateau-min-gain", "nan"], "--plateau-min-gain must be finite and in [0, 1)"),
        ([*DOM, "--plateau-min-steps", "100"], "--plateau-min-steps requires --plateau-patience > 0"),
        ([*DOM, *WSD_OK, "--plateau-min-steps", "-1"], "--plateau-min-steps must be >= 0"),
        ([*DOM, *WSD_OK, "--steps", "2000", "--plateau-min-steps", "2001"], "--plateau-min-steps 2001 exceeds the stable-phase cap"),
        ([*CP, "--mpc-refs-only", "--plateau-min-steps", "10"], "--plateau-min-steps requires --plateau-patience > 0"),
    ],
)
def test_cli_refusals_before_any_collection(tmp_path, monkeypatch, argv, msg):
    def no_sim(*args, **kwargs):
        raise AssertionError("data collection or MPC started before the refusal")

    monkeypatch.setattr(te, "collect_scene_episodes", no_sim)
    monkeypatch.setattr(te, "eval_clutter_push_mpc", no_sim)
    monkeypatch.setattr(ClutterPushEnv, "reset", no_sim)
    with pytest.raises(ValueError, match=re.escape(msg)):
        te.run_benchmark(te.parse_args([*argv, "--out-json", str(tmp_path / "r.json")]))
    assert not (tmp_path / "r.json").exists()
