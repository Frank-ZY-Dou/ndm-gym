"""NDM Gym PenSpin entry points, independent of mjlab, Dex and a CUDA device."""

import json
from types import SimpleNamespace

import pytest
import torch

from ndm_gym.algos import WUJI_PEN_SPIN_ALGOS
from ndm_gym.algos.hand_algos import HandSuperMimic, HandSuperTrack
from ndm_gym.algos.wuji_pen_spin_learner import PenReplay
from ndm_gym.buffer import ReplayBuffer
from ndm_gym.train_wuji_pen_spin import parse_args


def test_pen_registry_and_schedule():
    assert WUJI_PEN_SPIN_ALGOS["hand-supermimic"].policy_update is HandSuperMimic.policy_update
    assert WUJI_PEN_SPIN_ALGOS["hand-supertrack"].policy_update is HandSuperTrack.policy_update
    for method, steps, batches in (("hand-supermimic", 41091072, 7500), ("hand-supertrack", 41025536, 19700)):
        args, plan = parse_args(["--out", "run", "--algo", method])
        assert plan.steps(plan.rounds) * plan.worlds == steps
        assert plan.rounds - plan.wm_only == batches
        assert plan.lookahead == 5 and args.seed == 42


@pytest.mark.parametrize(
    "bad",
    [
        ["--num-envs", "1"],
        ["--seed", "-1"],
        ["--iterations", "2"],
        ["--lookahead", "-1"],
        ["--horizon", "0"],
        ["--save-interval", "0"],
        ["--algo", "unknown"],
    ],
)
def test_pen_rejects_invalid_schedule(bad):
    with pytest.raises(SystemExit):
        parse_args(["--out", "run", *bad])


def test_pen_replay_rollover_terminal_and_holdout():
    replay = PenReplay(5, 4, "cpu", 0.25)
    assert isinstance(replay, ReplayBuffer)
    for i in range(7):
        tr = {name: torch.zeros_like(x[0]) for name, x in replay.data.items()}
        tr["q"][:, 0] = i
        tr["q"][:, 1] = torch.arange(4)
        tr["valid"].fill_(True)
        if i == 3:
            tr["done"][1] = tr["terminated"][1] = True
        replay.add(tr)
    b = replay.sample(50, 3, failure_frac=1.0, failure_horizon=1)
    assert (b["q"][:, 0, :2] == torch.tensor([3, 1])).all()
    assert (b["mask"] == torch.tensor([1.0, 0.0, 0.0])).all()
    test = replay.sample(50, 3, holdout=True)
    assert (test["q"][:, :, 1] == 3).all()
    assert (test["q"][:, :, 0].diff() == 1).all()
    assert (test["q"][:, :, 0] >= 2).all()
    assert (replay.sample(128, 3)["q"][:, :, 1] < 3).all()


def tiny_agent():
    agent = SimpleNamespace(kind="increment", lookahead=5)
    for key, opt in (("pi", "opt_pi"), ("wm", "opt_wm"), ("critic", "opt_v")):
        layer = torch.nn.Linear(4, 2)
        setattr(agent, key, layer)
        setattr(agent, opt, torch.optim.Adam(layer.parameters()))
    return agent


def test_pen_checkpoint_and_actor_loading(tmp_path):
    from ndm_gym.algos.wuji_pen_spin_checkpoint import CONTRACT, load_weights, read_config, save_checkpoint, write_json

    cfg = dict(**CONTRACT, algorithm="supermimic", algo="hand-supermimic", seed=42, lookahead=5, wm="increment", rounds=8)
    write_json(tmp_path / "config.json", cfg)
    source = tiny_agent()
    source.pi(torch.ones(4)).sum().backward()
    source.opt_pi.step()
    save_checkpoint(tmp_path, cfg, 4, source, {"steps": 16})
    target = tiny_agent()
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path, cfg, target.pi)
    save_checkpoint(tmp_path, cfg, 8, source, {"steps": 32})
    hashes = load_weights(tmp_path, read_config(tmp_path), target.pi)
    assert hashes["model_final.pt"] == json.loads((tmp_path / "ndm_run.json").read_text())["sha256"]
    torch.testing.assert_close(source.pi.state_dict(), target.pi.state_dict())
    with (tmp_path / "model_final.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        load_weights(tmp_path, cfg, target.pi)
    write_json(tmp_path / "config.json", dict(cfg, control_hz=25))
    with pytest.raises(ValueError, match="contract"):
        read_config(tmp_path)


def test_pen_requires_verified_scene_and_checkpoint(tmp_path):
    from ndm_gym.algos.wuji_pen_spin_checkpoint import CONTRACT, load_weights, read_config, save_checkpoint, write_json
    from ndm_gym.sim.wuji_pen_spin import verify_assets

    with pytest.raises(FileNotFoundError, match="setup.sh"):
        verify_assets(tmp_path)
    cfg = dict(algorithm="supermimic", algo="hand-supermimic", seed=42, group=CONTRACT["group"], wm="increment", rounds=8)
    write_json(tmp_path / "config.json", cfg)
    with pytest.raises(ValueError, match="contract"):
        read_config(tmp_path)
    cfg.update(CONTRACT)
    agent = tiny_agent()
    with torch.no_grad():
        agent.pi.bias.fill_(float("nan"))
    save_checkpoint(tmp_path, cfg, 8, agent, {"steps": 32})
    with pytest.raises(ValueError, match="Nonfinite"):
        load_weights(tmp_path, cfg, agent.pi)


def test_pen_summary_counts_only_complete_two_turn_trials():
    from ndm_gym.tasks.wuji_pen_spin_score import completion_summary

    results = [dict(status="clip_end", completed_two=True), dict(status="clip_end", completed_two=False), dict(status="center", completed_two=False)]
    assert completion_summary(results) == dict(starts=3, clip_ends=2, completed_two=1, success_rate=1 / 3)


def test_pen_rejects_empty_imagination_window():
    from ndm_gym.algos.wuji_pen_spin_algos import imagination

    replay = PenReplay(3, 2, "cpu")
    row = {name: torch.zeros_like(x[0]) for name, x in replay.data.items()}
    row["valid"].fill_(True)
    row["end"].fill_(3)
    replay.add(row)
    with pytest.raises(ValueError, match="horizon"):
        imagination(replay, None, 3, 8, torch.Generator())


def test_pen_two_turns_requires_hold_and_clip_end():
    import numpy as np
    from ndm_gym.tasks.wuji_pen_spin_score import completed_two, evaluate_clip

    angle = np.linspace(0, 4.25 * np.pi, 101)
    ref = np.zeros((len(angle), 6))
    ref[:, 3:5] = np.column_stack((np.cos(angle), np.sin(angle)))
    trace = np.vstack([np.repeat(ref[:1], 50, axis=0), ref])
    result = evaluate_clip(ref, trace, 49)
    assert completed_two(ref, trace[49:], result["status"])
    trace[-1, 0] = 0.06
    result = evaluate_clip(ref, trace, 49)
    assert result["status"] == "center" and result["net_turns"] > 2
    assert not completed_two(ref, trace[49:], result["status"])
    trace[49, 0] = 0.06
    assert evaluate_clip(ref, trace, 49)["status"] == "hold_center"
