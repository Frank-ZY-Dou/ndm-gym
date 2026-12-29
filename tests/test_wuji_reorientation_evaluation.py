"""Wuji checkpoint validation, actor export and both evaluation protocols."""

import json

import numpy as np
import pytest
import torch

from ndm_gym.algos.wuji_reorientation_algos import NATIVE_FORMAT, WujiHandSuperMimic
from ndm_gym.evaluate_wuji_reorientation import export, outcome_counts, parse_args, score, summarize_worlds
from ndm_gym.policies.hand_policy import HandPolicy
from ndm_gym.tasks.wuji_reorientation import TASK
from ndm_gym.tasks.wuji_reorientation_reference import REVISION, digest


@pytest.fixture
def checkpoint():
    actor = HandPolicy(207, 0, 20, hidden=(512, 256, 128))
    actor.norm.update(torch.randn(12, 207))
    state = actor.state_dict()
    return dict(format_version=NATIVE_FORMAT, config=dict(seed=42, control_hz=50, horizon=32,
                task="wuji-hand2-reorientation", algo="hand-supermimic"),
                joint_names=[f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)],
                iteration=500, sim_steps=1345536, wall_seconds=123., modules={"actor": state})


@pytest.mark.parametrize("horizon", [3, 32])
def test_horizon_tagged_hand_checkpoints(checkpoint, horizon):
    cfg = checkpoint["config"]
    cfg.update(algo=f"hand-supermimic-h{horizon}", horizon=horizon)
    WujiHandSuperMimic.actor_from_checkpoint(checkpoint)
    cfg["horizon"] += 1
    with pytest.raises(ValueError, match="algorithm"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)
    cfg["algo"] = "other-learner"
    with pytest.raises(ValueError, match="algorithm"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)


def test_wuji_actor_export_and_provenance(tmp_path, checkpoint):
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    out = tmp_path / "first"
    with pytest.raises(ValueError, match="SHA-256"):
        export(path, out, "0" * 64)
    assert not out.exists()
    export(path, out, digest(path))
    meta = json.loads((out / "source.json").read_text())
    assert meta["sim_steps"] == 1345536 and meta["iteration"] == 500
    assert meta["source_sha256"] == digest(path) and meta["policy_sha256"] == digest(out / "policy.pt")
    policy = torch.jit.load(str(out / "policy.pt"))
    obs = torch.randn(9, 207)
    weights = checkpoint["modules"]["actor"]
    x = (obs - weights["norm.mean"]) / (weights["norm.var"] + .0001).sqrt()
    for i in (0, 2, 4, 6):
        x = torch.nn.functional.linear(x, weights[f"net.{i}.weight"], weights[f"net.{i}.bias"])
        if i != 6:
            x = torch.nn.functional.elu(x)
    torch.testing.assert_close(policy(obs), x.tanh(), atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        export(path, out, digest(path))


def test_wuji_rejects_incompatible_actor(checkpoint):
    checkpoint["config"]["task"] = "pen"
    with pytest.raises(ValueError, match="Hand 2"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)
    checkpoint["config"]["task"] = "wuji-hand2-reorientation"
    checkpoint["config"]["control_hz"] = 20
    with pytest.raises(ValueError, match="50 Hz"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)
    checkpoint["config"]["control_hz"] = 50
    checkpoint["joint_names"].reverse()
    with pytest.raises(ValueError, match="joint"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)
    checkpoint["joint_names"].reverse()
    checkpoint["modules"]["actor"]["norm.var"][3] = -1.
    with pytest.raises(ValueError, match="statistics"):
        WujiHandSuperMimic.actor_from_checkpoint(checkpoint)


def test_reject_mislabeled_hand_run_before_export(tmp_path, checkpoint):
    path = tmp_path / "model_final.pt"
    torch.save(checkpoint, path)
    record = dict(task="wuji-hand2-reorientation", algo="hand-supermimic-h3", format_version=NATIVE_FORMAT,
                  checkpoint=path.name, sha256=digest(path), wuji_revision=REVISION)
    (tmp_path / "ndm_run.json").write_text(json.dumps(record))
    args = parse_args(["--run", str(tmp_path), "--out", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="manifest"):
        score(args)
    assert not args.out.exists()


def test_wuji_evaluation_options_and_integrity(tmp_path):
    base = ["--out", str(tmp_path / "new")]
    for invalid in ([], ["--checkpoint", "missing"], ["--run", ".", "--sha256", "0"*64],
                    ["--run", ".", "--trials", "0"], ["--run", ".", "--seeds", "1", "1"], ["--run", ".", "--seeds", "-1"]):
        with pytest.raises(SystemExit):
            parse_args(base + invalid)
    path = tmp_path / "model_final.pt"
    path.write_bytes(b"corrupt")
    record = dict(task="wuji-hand2-reorientation", algo="hand-supermimic", wuji_revision=REVISION,
                  format_version=NATIVE_FORMAT, checkpoint=path.name,
                  iteration=3, seed=42, sim_steps=4544, sha256="0" * 64)
    manifest = tmp_path / "ndm_run.json"
    manifest.write_text(json.dumps(record))
    args = parse_args(base + ["--run", str(tmp_path)])
    with pytest.raises(ValueError, match="SHA-256"):
        score(args)
    assert not args.out.exists()
    record["task"] = "pen"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="manifest"):
        score(args)
    record["task"] = "wuji-hand2-reorientation"
    record["wuji_revision"] = "unknown"
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="manifest"):
        score(args)


def test_native_counts_from_wuji_trials():
    assert outcome_counts([{"status": s} for s in ("timeout", "success", "drop", "success")]) == dict(success=2, drop=1, timeout=1)
    with pytest.raises(ValueError):
        outcome_counts([{"status": "other"}])


def test_checkpoint_metadata_and_format_are_checked_before_export(tmp_path):
    path = tmp_path / "file.pt"
    torch.save({"format_version": 3, "config": {"control_hz": 50, "task": "pen"}}, path)
    with pytest.raises(ValueError, match="Hand 2"):
        export(path, tmp_path / "export", digest(path))
    assert not (tmp_path / "export").exists()


def test_equal_trial_quota_ignores_extra_goals_in_fast_worlds():
    # World 0 reaches four goals while world 1 drops its first cube and times out on the second.
    events = np.array([[1, 0], [1, 2], [1, 0], [1, 3]])
    before = np.array([[135., 115.], [120., 32.], [140., 95.], [96., 60.]])
    after = np.array([[1., 32.], [2., 41.], [3., 60.], [4., 78.]])
    rows = summarize_worlds(events, before, after, trials=2)
    assert [(r["world"], r["trial"], r["status"], r["steps"]) for r in rows] == [
        (0, 1, "success", 1), (0, 2, "success", 1), (1, 1, "drop", 2), (1, 2, "timeout", 2)]
    assert rows[-1]["initial_deg"] == 95 and rows[-1]["final_deg"] == 78 and rows[-1]["min_deg"] == 60
    assert rows[-1]["seconds"] == pytest.approx(.04)
    assert rows[2]["final_deg"] == 41
    with pytest.raises(RuntimeError, match="incomplete"):
        summarize_worlds(events[:-1], before[:-1], after[:-1], trials=2)
    after[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        summarize_worlds(events, before, after, trials=2)


def test_backend_selection_does_not_change_official_defaults(tmp_path):
    base = ["--run", str(tmp_path), "--out", str(tmp_path / "eval")]
    args = parse_args(base)
    assert (args.backend, args.num_envs, args.trials, args.seeds) == ("official", 1, 100, [43100, 43200])
    for invalid in (["--num-envs", "2"], ["--scene", "other"], ["--backend", "ndm", "--num-envs", "0"]):
        with pytest.raises(SystemExit):
            parse_args(base + invalid)
    args = parse_args(base + ["--backend", "ndm", "--num-envs", "100", "--trials", "5"])
    assert args.num_envs * args.trials * len(args.seeds) == 1000


@pytest.mark.parametrize("scene_metadata", [{}, {"scene_sha256": "0" * 64}])
def test_ndm_backend_rejects_missing_or_different_training_scene(tmp_path, scene_metadata):
    model = tmp_path / "model_final.pt"
    torch.save(dict(config=dict(algo="hand-supermimic", task=TASK, wuji_revision=REVISION, **scene_metadata),
                    format_version=NATIVE_FORMAT), model)
    (tmp_path / "ndm_run.json").write_text(json.dumps(dict(task=TASK, algo="hand-supermimic",
        wuji_revision=REVISION, format_version=NATIVE_FORMAT, checkpoint=model.name, sha256=digest(model))))
    (tmp_path / "scene.json").write_text("{}")
    args = parse_args(["--run", str(tmp_path), "--out", str(tmp_path / "eval"),
                       "--backend", "ndm", "--scene", str(tmp_path)])
    with pytest.raises(ValueError, match="scene"):
        score(args)
    assert not args.out.exists()
