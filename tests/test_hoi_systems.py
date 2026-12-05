"""HOI training's speed options (ndm_gym.train_hoi; algos.hoi_algos) on CPU in eager mode: the updates written without host
synchronization (--no_sync, captured by --update_graphs) are the default updates bit for bit, skip a non-finite update on
the device and count it, select the default's imagination starts and count a draw without enough valid ones; the device
skip counter is the host one; the critic normalizer's gated update; the policy average and Muon; --bptt_decay; SuperTrack's
--st_fail_run_long and --st_fail_contact_soft; the failure-focused and first-frame resets; train_hoi's handling of
ndm_gym.train's speed options and BlinkMimic's and of the simulator's options. The simulator's tests (marked slow; CUDA and Isaac Lab, in processes of
this file or of train_hoi): the collection step with masked resets, eagerly and as one CUDA graph (--collect_graph
--reset_masked), plays the episodes of the eager step with its resets by index; a short run with all the systems options
captures and replays its graphs."""

import argparse
import copy
import csv
import importlib.util
import os
import subprocess
import sys

import pytest
import torch
from test_algo_equivalence import EXACT
from test_hoi_imagination import collect, fake_env
from test_systems import LR_ARGS, _cumprod_loop, check_separate_learning_rates

from ndm_gym.algos.hoi_guard import DeviceSkippedUpdates, SkippedUpdates
from ndm_gym.core.normalizer import RunningNorm

needs_isaaclab = pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="ndm_gym.algos.hoi_algos imports Isaac Lab")

WINDOW_KEYS = ("s", "s1", "o", "o1", "u", "ctx", "f_eef", "f_feet", "done", "bad")  # train_hoi's
SYSTEMS = ["--no_sync", "--fused_adam", "--update_graphs", "--graph_early", "--collect_graph", "--reset_masked", "--ckpt_light"]


@pytest.fixture()
def no_sync():
    """RunningNorm's device-side freeze test, as train_hoi --no_sync sets it."""
    RunningNorm.no_sync = True
    yield
    RunningNorm.no_sync = False


def eager_agent(env, algo: str, **kw):
    """A small agent with test_hoi_imagination.small_agent's arguments (``kw`` added or replacing them; B 16), its compiled
    functions eager (CPU)."""
    from types import SimpleNamespace

    from ndm_gym.algos.hoi_algos import HOI_ALGOS

    args = dict(wm_backbone="mlp", wm_hidden=[32], wm_act="silu", wm_no_ln=False, pi_batch=16, lr=1e-3, horizon=2, st_imag_noise=0.0, wm_batch=16,
                wm_window=4, st_fail_w=0.0, st_reg=0.0, gamma=0.99, lam=0.95, critic_epochs=1, critic_minibatches=1, st_contact_force=False,
                st_obj_w=1.0, st_obj_imag_noise=0.0, priv_obs=False, st_vel_terms=False, st_task_penalties=False)  # fmt: skip
    agent = HOI_ALGOS[algo](SimpleNamespace(**{**args, **kw}), env, "cpu")
    agent.wm_window, agent.imag_step, agent.imag_start, agent.wm_smoothness = agent._wm_window, agent._imag_step, agent._imag_start, agent._wm_smoothness
    if algo == "supermimic":
        agent.critic_targets, agent.critic_loss = agent._critic_targets, agent._critic_loss
    return agent


def pair(algo: str, **kw):
    """Two agents with equal parameters, the second with --no_sync, and a replay each (equal)."""
    env = fake_env(4)
    agents = []
    for no_sync in (False, True):
        torch.manual_seed(0)
        agents.append(eager_agent(env, algo, fused_adam=True, no_sync=no_sync, **kw))
    torch.nn.init.normal_(agents[0].wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    agents[1].wm.load_state_dict(agents[0].wm.state_dict())
    buf, _ = collect(env, agents[0], 12)
    buf.window_keys = WINDOW_KEYS
    return agents, (buf, copy.deepcopy(buf))


def tensors(*mods):
    return [t.detach().clone() for m in mods if m is not None for t in list(m.parameters()) + list(m.buffers())]


def opt_states(opt):
    return [v.clone() for st in opt.state.values() for v in st.values() if torch.is_tensor(v)]


@pytest.mark.parametrize("algo", ["supertrack", "supertrack-instant", "supertrack-runlong", "supertrack-contactsoft", "supertrack-config",
                                  "supertrack-door", "supermimic", "supermimic-config"])  # fmt: skip
@needs_isaaclab
def test_graphable_updates_are_the_default_ones(no_sync, monkeypatch, algo):
    """wm_update_graphable and policy_update_graphable give the default updates' values and parameters bit for bit: the
    same windows and starts (the stable sort keeps the default's first valid ones), the same imagination, losses and
    critic steps, the optimizer steps gated on the device instead of skipped on the host, the policy average's lerp; for
    SuperTrack with its failure penalty, also with --st_fail_instant, with --st_fail_run_long (every term's run is longer
    than this horizon), with --st_fail_contact_soft (lost contact's run fits a horizon of 26); for both algorithms also with
    the options of their configurations (configs.py's hoi-supertrack and hoi-supermimic, with the privileged observations, at
    a horizon of 26 for SuperTrack; SuperTrack's traverse_door additions too). The default updates' cumprod is the graphable
    ones' loop here (equal up to rounding: test_systems)."""
    monkeypatch.setattr(torch, "cumprod", _cumprod_loop)
    algo, variant = algo.split("-")[0], algo.split("-")[1] if "-" in algo else ""
    kw = {"instant": {"st_fail_instant": True}, "runlong": {"st_fail_instant": True, "st_fail_run_long": True},
          "contactsoft": {"st_fail_instant": True, "st_fail_contact_soft": True, "horizon": 26}}  # fmt: skip
    if algo == "supertrack":  # hoi-supertrack's options of the update; traverse_door's additions
        kw["config"] = dict(st_fail_instant=True, st_fail_run_long=True, st_fail_contact_soft=True, st_task_weights=True, st_task_penalties=True,
                            st_contact_force=True, st_contact_w=2.0, st_vel_terms=True, st_ref_replay=0.4, st_imag_noise=0.2, priv_obs=True,
                            horizon=26)  # fmt: skip
        kw["door"] = dict(kw["config"], st_contact_lead=32, st_obj_w=4.0, st_obj_tail=64, st_fail_contact_frc=5.0)
    else:  # hoi-supermimic's
        kw["config"] = dict(bptt_decay=0.95, gamma=0.995, priv_obs=True)
    (a0, a1), (b0, b1) = pair(algo, pi_ema=0.995, **kw.get(variant, {}))
    if algo == "supertrack":
        a0.args.st_fail_w = a1.args.st_fail_w = 5.0  # the survival products
        assert a0.fail_instant == a1.fail_instant == (variant in ("instant", "runlong", "contactsoft", "config", "door"))
        assert (a0.fail_run_long is not None) == (a1.fail_run_long is not None) == (variant in ("runlong", "config", "door"))
        assert (a0.contact_soft is not None) == (a1.contact_soft is not None) == (variant in ("contactsoft", "config", "door"))
        assert a0.obj_tail == a1.obj_tail == (64 if variant == "door" else 0) and bool(a0.replay) == (variant in ("config", "door"))
    else:
        assert a0.bptt_decay == a1.bptt_decay == (0.95 if variant == "config" else 1.0)
    critic = lambda a: getattr(a, "critic", None)  # noqa: E731
    assert all(torch.equal(x, y) for x, y in zip(tensors(a0.wm, a0.pi, critic(a0)), tensors(a1.wm, a1.pi, critic(a1))))
    for step in range(2):  # the second policy update steps the policy average (the first copies it)
        torch.manual_seed(10 + step)
        r0 = a0.wm_update(b0)
        torch.manual_seed(10 + step)
        r1, ok = a1.wm_update_graphable(b1)
        assert bool(ok)
        torch.testing.assert_close(r1, r0, **EXACT)
        torch.manual_seed(20 + step)
        p0 = a0.policy_update(b0)
        a0.update_pi_avg()
        torch.manual_seed(20 + step)
        n_avg = int(a1.pi_avg.n_averaged)
        *p1, ok = a1.policy_update_graphable(b1)
        if int(a1.pi_avg.n_averaged) == n_avg:
            a1.pi_avg.n_averaged += 1  # as train_hoi does
        assert bool(ok) and p0.pop("skipped") is False and set(p0) == set(a1.graph_keys)
        for k, v in zip(a1.graph_keys, p1):
            torch.testing.assert_close(v, p0[k], **EXACT, msg=k)
    for x, y in zip(tensors(a0.wm, a0.pi, critic(a0), a0.pi_avg.module), tensors(a1.wm, a1.pi, critic(a1), a1.pi_avg.module)):
        torch.testing.assert_close(y, x, **EXACT)
    opts = lambda a: [a.opt_wm, a.opt_pi] + ([a.opt_v] if algo == "supermimic" else [])  # noqa: E731
    for o0, o1 in zip(opts(a0), opts(a1)):
        for x, y in zip(opt_states(o0), opt_states(o1)):
            torch.testing.assert_close(y, x, **EXACT)
    assert int(a0.pi_avg.n_averaged) == int(a1.pi_avg.n_averaged) == 2
    assert a1.wm_skips.take() == (0, 0) and a1.pi_skips.take() == (0, 0) and int(a1.short_starts) == 0


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
@needs_isaaclab
def test_nonfinite_updates_are_skipped_on_the_device(no_sync, algo):
    """--no_sync: a model update with a non-finite gradient, and a policy update whose imagined rollout is not finite,
    leave the networks (SuperMimic: the critic and its normalizer too) and the optimizers' states unchanged and are
    counted on the device; finite updates step again."""
    (_, agent), (_, buf) = pair(algo)
    assert bool(agent.wm_update_graphable(buf)[1]) and bool(agent.policy_update_graphable(buf)[-1])  # the optimizers' states exist
    snap = lambda: (tensors(agent.wm, agent.pi, getattr(agent, "critic", None)), [opt_states(o) for o in agent.optimizers])  # noqa: E731
    same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a[0], b[0])) and all(  # noqa: E731
        torch.equal(x, y) for p, q in zip(a[1], b[1]) for x, y in zip(p, q))
    s0 = snap()
    good = buf.data["s1"].clone()
    buf.data["s1"][:] = float("nan")  # every window's targets
    loss, ok = agent.wm_update_graphable(buf)
    assert not bool(ok) and same(s0, snap()) and (agent.wm_skips.n, agent.wm_skips.run) == (1, 1)
    buf.data["s1"].copy_(good)
    w0 = agent.wm.net[0].weight.view(-1)[0].item()
    with torch.no_grad():
        agent.wm.net[0].weight.view(-1)[0] = float("nan")  # the imagined rollout's states
    s0 = snap()
    assert not bool(agent.policy_update_graphable(buf)[-1]) and agent.pi_skips.take() == (1, 1)
    s1 = snap()
    for x, y in zip(s0[0] + [t for ts in s0[1] for t in ts], s1[0] + [t for ts in s1[1] for t in ts]):
        torch.testing.assert_close(y, x, rtol=0, atol=0, equal_nan=True)
    with torch.no_grad():
        agent.wm.net[0].weight.view(-1)[0] = w0
    s0 = snap()
    assert bool(agent.wm_update_graphable(buf)[1]) and agent.wm_skips.run == 0 and not same(s0, snap())
    assert bool(agent.policy_update_graphable(buf)[-1]) and agent.pi_skips.run == 0


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
@needs_isaaclab
def test_update_graphs_learning_rates_are_each_optimizers_own(no_sync, algo):
    """--update_graphs with Adam for the world model and the policy (and SuperMimic's critic): each optimizer has its own
    device learning rate, so that train_hoi's --wm_lr sets the world model's alone and --pi_lr_mult the policy's alone, as
    without the option (test_systems.check_separate_learning_rates)."""
    env = fake_env(4)
    agents = []
    for graphs in (False, True):
        torch.manual_seed(0)
        agents.append(eager_agent(env, algo, fused_adam=True, no_sync=True, update_graphs=graphs, **LR_ARGS))
    torch.nn.init.normal_(agents[0].wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    agents[1].wm.load_state_dict(agents[0].wm.state_dict())
    buf, _ = collect(env, agents[0], 12)
    buf.window_keys = WINDOW_KEYS
    check_separate_learning_rates(*agents, (buf, copy.deepcopy(buf)))


@needs_isaaclab
def test_starts_without_enough_valid_candidates_are_counted(no_sync):
    """starts_nosync's draw of 2B candidates with fewer than B valid starts (start frames within the horizon of the
    clip's end) is counted in short_starts; train_hoi stops at the log row."""
    (_, agent), (_, buf) = pair("supertrack")
    agent.starts_nosync(buf)
    assert int(agent.short_starts) == 0
    buf.data["t"][:] = agent.L - 1  # every replay state at the clip's end
    agent.starts_nosync(buf)
    assert int(agent.short_starts) == 1


@needs_isaaclab
def test_fail_run_long():
    """--st_fail_run_long (with --st_fail_instant): the terms whose run is longer than the imagined window keep HDMI's run
    rule. On roll_ball-hand at a horizon of 26 that is lost contact (500 steps) of its seven terms. The imagined rollout
    is the one without the option; each step's failure probability is the instant rule's over the other six terms
    combined with the run rule's for lost contact, counted on from the recorded run: a rollout that loses contact
    survives the window where the instant rule alone fails it, and one whose recorded run is at 499 steps ends at its first
    imagined step without contact. Refused without --st_fail_instant."""
    from ndm_gym.algos.hoi_algos import instant_failure

    env = fake_env(4, task="roll_ball-hand")
    H, agents = 26, []
    for long in (False, True):
        torch.manual_seed(0)
        agents.append(eager_agent(env, "supertrack", fused_adam=True, st_fail_instant=True, st_fail_run_long=long, st_fail_w=5.0, horizon=H))
    base, opt = agents
    torch.nn.init.normal_(base.wm.net[-1].weight, std=0.05)
    opt.wm.load_state_dict(base.wm.state_dict())
    names, K = base.task.term_names, len(base.task.term_names)
    lost = names.index("cum_lost_contact_steps")
    assert base.fail_run_long is None and opt.fail_run_long.tolist() == [k == lost for k in range(K)]
    assert base.task.term_min_steps.tolist() == [500 if k == lost else 25 for k in range(K)]
    buf, _ = collect(env, base, 40)
    buf.window_keys = WINDOW_KEYS
    recorded, runs = [], []
    for agent in agents:
        agent.task.term_thresholds[[k for k in range(K) if k != lost]] = 1e3  # the stand-in's random states: only lost contact exceeds
        errors, evaluate = [], agent.task.termination_errors

        def recording(x, errors=errors, evaluate=evaluate):
            e = evaluate(x)
            errors.append(e.detach().clone())
            return e

        agent.task.termination_errors = recording
        torch.manual_seed(3)
        st = agent.starts(buf)
        st["count0"][:8, lost] = 499.0  # eight rollouts' recorded runs of lost contact one step short of HDMI's 500
        count0 = st["count0"].clone()
        _, steps = agent.imagine(st)
        del agent.task.termination_errors
        recorded.append(torch.stack(errors[1::2]))  # HDMITask.step evaluates each step's errors too, first
        runs.append(steps)
    assert recorded[0].shape == (H, 16, K) and torch.equal(recorded[0], recorded[1])  # the same rollout
    for (e0, _, a0), (e1, _, a1) in zip(*runs):
        assert torch.equal(e0, e1) and torch.equal(a0, a1)
    E, thr = recorded[1], opt.task.term_thresholds
    over = E[..., lost] >= thr[lost]
    assert 0.2 < float(over.float().mean()) < 0.8 and bool(over.any(0).all())  # every rollout loses contact at some step
    count, want, ended = count0[:, lost].clone(), [], torch.zeros(16, dtype=torch.bool)
    short = [k for k in range(K) if k != lost]
    for h in range(H):
        count = torch.where(over[h], count + 1, 0.0)  # HDMI's counter
        ended |= count >= 500
        want.append(1 - (1 - instant_failure(E[h][:, short], thr[short])) * (1 - (count >= 500).float()))
    P0, P1 = torch.stack([s[1] for s in runs[0]]).detach(), torch.stack([s[1] for s in runs[1]]).detach()
    torch.testing.assert_close(P1, torch.stack(want), atol=1e-4, rtol=0)  # a fired run's probability is 1 - 5e-5
    torch.testing.assert_close(P0, instant_failure(E, thr), atol=0, rtol=0)
    alive0, alive1 = torch.cumprod(1 - P0, 0)[-1], torch.cumprod(1 - P1, 0)[-1]
    assert float(alive0.max()) < 1e-3  # the instant rule: every rollout failed by lost contact
    assert torch.equal(ended[8:], torch.zeros(8, dtype=torch.bool)) and float(alive1[8:].min()) > 0.98  # no run of 500 within the window
    assert torch.equal(ended[:8], over[0, :8]) and bool(ended[:8].any()) and not bool(ended[:8].all())
    assert float(alive1[:8][ended[:8]].max()) < 1e-3 and float(alive1[:8][~ended[:8]].min()) > 0.98
    out = opt.policy_update(buf)
    assert not out["skipped"] and float(out["imag_survival"]) > 0.5 > float(base.policy_update(buf)["imag_survival"])
    with pytest.raises(ValueError, match="needs --st_fail_instant"):
        eager_agent(env, "supertrack", st_fail_run_long=True)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_fail_run_long(capsys):
    """train_hoi's --st_fail_run_long: off by default, an option of SuperTrack's --st_fail_instant."""
    from ndm_gym import train_hoi

    base = ["--algo", "supertrack", "--task", "roll_ball-hand"]
    assert not train_hoi.parse_args(base).st_fail_run_long and not train_hoi.parse_args(base + ["--st_fail_instant"]).st_fail_run_long
    assert train_hoi.parse_args(base + ["--st_fail_instant", "--st_fail_run_long"]).st_fail_run_long
    for argv, msg in ((base + ["--st_fail_run_long"], "needs --st_fail_instant"),
                      (["--algo", "supermimic", "--task", "roll_ball-hand", "--st_fail_run_long"], "--st_fail_run_long is an option of --algo supertrack")):  # fmt: skip
        with pytest.raises(SystemExit):
            train_hoi.parse_args(argv)
        assert msg in capsys.readouterr().err, msg


def test_fail_contact_soft(monkeypatch):
    """--st_fail_contact_soft (with --st_fail_instant): lost contact's failure probability is its run's, as HDMI's rule,
    with a gradient. On move_suitcase (a run of 25 steps) at a horizon of 26 the imagined rollout is the one without the
    option; each step's failure probability is the instant rule's over the other six terms combined with the run chain's
    for lost contact, the chain driven by the soft exceedances of hdmi.lost_contact_margin and started at the recorded
    run (float64 reference; fp32). A rollout whose contact phase begins cannot end on it for 24 steps, one whose recorded
    run is at 24 ends at its first step with that step's soft exceedance; the steps' probabilities have a gradient to the
    imagined states' soft exceedances. Where the run is longer than the window nothing changes; refused without
    --st_fail_instant."""
    from test_hoi_imagination import _chain_reference

    from ndm_gym.algos import hoi_algos
    from ndm_gym.algos.hoi_algos import instant_failure

    env = fake_env(4)
    H, agents = 26, []
    for kw in ({}, {"st_fail_contact_soft": True}):
        torch.manual_seed(0)
        agents.append(eager_agent(env, "supertrack", **{**dict(fused_adam=True, st_fail_instant=True, st_fail_w=5.0, horizon=H), **kw}))
    base, opt = agents
    torch.nn.init.normal_(base.wm.net[-1].weight, std=0.05)
    opt.wm.load_state_dict(base.wm.state_dict())
    names, K = base.task.term_names, len(base.task.term_names)
    lost = names.index("cum_lost_contact_steps")
    assert base.contact_soft is None and opt.contact_soft == (lost, 25, 0.2, 1.0)
    buf, _ = collect(env, base, 40)
    buf.window_keys = WINDOW_KEYS
    margin, margins = hoi_algos.lost_contact_margin, []

    def recording_margin(x, pos_thres, frc_thres):
        m = margin(x, pos_thres, frc_thres)
        # the stand-in's states are random at every step: kept near the threshold here (0.95 .. 1.15), so that runs of several
        # steps carry a probability and each step's exceedance a slope
        margins.append(m if squash is None else 1.05 + 0.1 * torch.tanh(m / squash - 1.0))
        return margins[-1]

    monkeypatch.setattr(hoi_algos, "lost_contact_margin", recording_margin)
    short = [k for k in range(K) if k != lost]

    def rollout(agent):
        agent.task.term_thresholds[short] = 1e3  # the stand-in's random states: only lost contact exceeds
        errors, evaluate = [], agent.task.termination_errors

        def recording(x, errors=errors, evaluate=evaluate):
            e = evaluate(x)
            errors.append(e.detach().clone())
            return e

        agent.task.termination_errors = recording
        del margins[:]
        torch.manual_seed(3)
        st = agent.starts(buf)
        st["count0"][:4, lost] = 24.0  # four rollouts' recorded runs of lost contact one step short of HDMI's 25,
        st["count0"][4:8, lost] = 22.0  # four three steps short (their first imagined steps follow the policy's actions),
        st["count0"][8:, lost] = 0.0  # and the others' contact phase begins in the window
        _, steps = agent.imagine(st)
        del agent.task.termination_errors
        return torch.stack(errors[1::2]), steps, st["count0"][:, lost].long(), torch.stack(margins) if margins else None

    # the stand-in's end effectors are metres from their targets: a first pass measures the distances (the force's ratio out of
    # the way), whose median then centres the margins the test keeps near the threshold
    squash = None
    opt.contact_soft = (lost, 25, 1.0, 1e-6)
    _, _, _, dist = rollout(opt)
    squash = float(dist[dist > 0].median())
    E0, steps0, _, none = rollout(base)
    E1, steps1, c0, M = rollout(opt)
    m1 = list(margins)  # the soft exceedances' inputs of this rollout, in its graph
    assert none is None and M.shape == (H, 16) and torch.equal(E0, E1)  # the same rollout
    for (e0, _, a0), (e1, _, a1) in zip(steps0, steps1):
        assert torch.equal(e0, e1) and torch.equal(a0, a1)
    S = torch.sigmoid((M.detach() - 1.0) / 0.1)
    assert 0.3 < float(S.min()) and float(S.max()) < 0.9
    hazards, ended = _chain_reference(c0, S, 25)
    thr = opt.task.term_thresholds
    others = torch.stack([instant_failure(E1[h][:, short], thr[short]) for h in range(H)])
    P0, P1 = (torch.stack([s[1] for s in steps]) for steps in (steps0, steps1))
    torch.testing.assert_close(P1.detach().double(), 1 - (1 - others.double()) * (1 - hazards), atol=1e-4, rtol=0)
    torch.testing.assert_close(P0.detach(), instant_failure(E0, thr), atol=0, rtol=0)
    assert float(P1[:24, 8:].max()) < 1e-3  # a contact phase that begins in the window: HDMI's 25 steps
    # a recorded run of 24: the first imagined step ends the rollout with that step's soft exceedance (the other terms' 3e-4 apart)
    torch.testing.assert_close(P1[0, :4].detach(), S[0, :4], atol=1e-3, rtol=0)
    assert float(torch.cumprod(1 - P0.detach(), 0)[-1].max()) < 1e-3 < float(torch.cumprod(1 - P1.detach(), 0)[-1].max())
    # the steps' probabilities have a gradient to the soft exceedances of the imagined states, the margins as the chain read
    # them (the first step's margin reads the start state's snapshot, which has none)
    assert len(m1) == H and not m1[0].requires_grad and all(m.requires_grad for m in m1[1:])
    grads = torch.autograd.grad(P1.sum(), m1[1:], allow_unused=True)
    assert all(g is not None and bool((g != 0).any()) for g in grads)
    out = opt.policy_update(buf)
    assert not out["skipped"] and float(out["imag_survival"]) > float(base.policy_update(buf)["imag_survival"])
    ball = eager_agent(fake_env(4, task="roll_ball-hand"), "supertrack", st_fail_instant=True, st_fail_contact_soft=True, st_fail_w=5.0, horizon=H)
    assert ball.contact_soft is None  # a run of 500 steps: longer than the window
    with pytest.raises(ValueError, match="needs --st_fail_instant"):
        eager_agent(env, "supertrack", st_fail_contact_soft=True)
    # --st_fail_contact_frc: the imagined rule's force threshold in the place of HDMI's 1 N; the margin is read with it at every step
    frc = eager_agent(env, "supertrack", fused_adam=True, st_fail_instant=True, st_fail_contact_soft=True, st_fail_contact_frc=5.0, st_fail_w=5.0, horizon=H)
    assert frc.contact_soft == (lost, 25, 0.2, 5.0)
    seen = []

    def seeing_margin(x, pos_thres, frc_thres):
        seen.append((pos_thres, frc_thres))
        return margin(x, pos_thres, frc_thres)

    monkeypatch.setattr(hoi_algos, "lost_contact_margin", seeing_margin)
    frc.imagine(frc.starts(buf))
    assert len(seen) == H and set(seen) == {(0.2, 5.0)}
    with pytest.raises(ValueError, match="needs --st_fail_contact_soft"):
        eager_agent(env, "supertrack", st_fail_instant=True, st_fail_contact_frc=5.0)
    with pytest.raises(ValueError, match="must be >= 0"):
        eager_agent(env, "supertrack", st_fail_instant=True, st_fail_contact_soft=True, st_fail_contact_frc=-1.0)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_fail_contact_soft(capsys):
    """train_hoi's --st_fail_contact_soft: off by default, an option of SuperTrack's --st_fail_instant; --st_fail_contact_frc,
    its force threshold, an option of --st_fail_contact_soft."""
    from ndm_gym import train_hoi

    base = ["--algo", "supertrack", "--task", "topple_wood_board_and_cross"]
    assert not train_hoi.parse_args(base + ["--st_fail_instant"]).st_fail_contact_soft
    assert train_hoi.parse_args(base + ["--st_fail_instant", "--st_fail_contact_soft", "--st_fail_run_long"]).st_fail_contact_soft
    assert train_hoi.parse_args(base + ["--st_fail_instant", "--st_fail_contact_soft"]).st_fail_contact_frc == 0
    assert train_hoi.parse_args(base + ["--st_fail_instant", "--st_fail_contact_soft", "--st_fail_contact_frc", "5"]).st_fail_contact_frc == 5
    for argv, msg in ((base + ["--st_fail_contact_soft"], "needs --st_fail_instant"),
                      (base + ["--st_fail_instant", "--st_fail_contact_frc", "5"], "needs --st_fail_contact_soft"),
                      (base + ["--st_fail_instant", "--st_fail_contact_soft", "--st_fail_contact_frc", "-1"], "must be >= 0"),
                      (["--algo", "supermimic", "--task", "move_suitcase", "--st_fail_contact_frc", "5"], "--st_fail_contact_frc is an option of --algo supertrack"),
                      (["--algo", "supermimic", "--task", "move_suitcase", "--st_fail_contact_soft"], "--st_fail_contact_soft is an option of --algo supertrack")):  # fmt: skip
        with pytest.raises(SystemExit):
            train_hoi.parse_args(argv)
        assert msg in capsys.readouterr().err, msg


def test_failure_resets():
    """--fail_reset, --bin_fix on HDMI's one-clip reset (FailureResets): before any failure the start frames are uniform over
    the start range; the share moves to the bin before a failing bin; the masked update of the statistic is the update
    of the ended episodes (with --bin_fix up to rounding; without it, while no two ended episodes share a bin)."""
    from ndm_gym.sim.rigid.reset_stats import FailureResets

    torch.manual_seed(0)
    fr = FailureResets(268, 300, 0.3, True, "cpu")  # 6 bins, the last of 18 frames
    assert fr.nb == 6 and fr.end.tolist() == [50, 100, 150, 200, 250, 268] and int(fr.frame_bin[299]) == 5
    f = fr.sample(200_000)
    assert int(f.min()) == 0 and int(f.max()) == 267
    counts = torch.bincount(f, minlength=268).float()
    assert float((counts / counts.mean() - 1).abs().max()) < 0.2  # uniform: about 750 draws per frame, 3.7% standard deviation
    torch.testing.assert_close(torch.bincount(fr.frame_bin[f], minlength=6).float() / len(f), fr.width, rtol=0, atol=0.005)
    fr.record(torch.tensor([120, 130, 10]), torch.tensor([True, True, False]))  # bin 2 fails
    f = fr.sample(200_000)
    share = float(((f >= 50) & (f < 100)).float().mean())
    assert abs(share - (0.7 * 50 / 268 + 0.3)) < 0.01  # the bin before the failures
    for bin_fix in (True, False):
        a, b = FailureResets(268, 300, 0.3, bin_fix, "cpu"), FailureResets(268, 300, 0.3, bin_fix, "cpu")
        for _ in range(5):
            frames = torch.randint(0, 300, (64,))
            term, done = torch.rand(64) < 0.5, torch.rand(64) < 0.3
            if not bin_fix:  # at most one ended episode per bin (index_put_ keeps an arbitrary one of several)
                keep = {}
                for i in done.nonzero().squeeze(-1).tolist():
                    keep.setdefault(int(fr.frame_bin[frames[i]]), i)
                done = torch.zeros(64, dtype=torch.bool)
                done[list(keep.values())] = True
            if bool(done.any()):  # the training loop records only steps where episodes ended
                a.record(frames[done], term[done])
            b.record_masked(frames, term, done)
        torch.testing.assert_close(b.fail, a.fail, **(dict(rtol=1e-6, atol=1e-7) if bin_fix else EXACT))


@needs_isaaclab
def test_frame0_resets():
    """--reset_frame0 (HDMISim.start_frames, the start frames of reset and reset_masked): off, the frames are HDMI's uniform
    draw, or --fail_reset's, with the same random stream; on, each frame of that same draw is replaced by frame 0 with the
    given probability (one more draw, after it); HDMISim refuses a share outside (0, 1) and the option in evaluation."""
    from types import SimpleNamespace

    from ndm_gym.sim.rigid.hdmi_sim import HDMISim
    from ndm_gym.sim.rigid.reset_stats import FailureResets
    from ndm_gym.tasks.hdmi_tasks import get

    n = 200_000
    for fail in (False, True):
        fr = FailureResets(268, 300, 0.3, True, "cpu") if fail else None
        if fail:
            fr.record(torch.tensor([120, 130]), torch.tensor([True, True]))  # bin 2 fails: the share goes to bin 1
        env = SimpleNamespace(L=300, device="cpu", fail_resets=fr, frame0=0.0)
        torch.manual_seed(0)
        default = torch.randint(0, 268, (n,)) if fr is None else fr.sample(n)
        torch.manual_seed(0)
        assert torch.equal(HDMISim.start_frames(env, n), default)
        env.frame0 = 0.25
        torch.manual_seed(0)
        f = HDMISim.start_frames(env, n)
        torch.manual_seed(0)
        _ = torch.randint(0, 268, (n,)) if fr is None else fr.sample(n)
        zero = torch.rand(n) < 0.25
        assert f.dtype == torch.long and torch.equal(f, torch.where(zero, 0, default))
        assert abs(float(zero.float().mean()) - 0.25) < 0.005 and int(f.max()) == 267
    sim_cfg = SimpleNamespace(dt=0.005, device="cpu")  # refused before the simulator is touched
    for kw in ({"frame0": 1.0}, {"frame0": -0.1}, {"frame0": 0.2, "eval_mode": True}):
        with pytest.raises(ValueError, match="frame0 is a share of the training resets"):
            HDMISim(sim_cfg, get("truman"), 4, **kw)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_reset_frame0(capsys):
    """train_hoi's --reset_frame0: off (0) by default, a share in [0, 1) for either algorithm, refused outside it."""
    from ndm_gym import train_hoi

    for algo in ("supertrack", "supermimic"):
        base = ["--algo", algo, "--task", "truman"]
        assert train_hoi.parse_args(base).reset_frame0 == 0.0
        assert train_hoi.parse_args(base + ["--reset_frame0", "0.2", "--fail_reset", "0.3", "--bin_fix"]).reset_frame0 == 0.2
        for bad in ("1", "-0.1"):
            with pytest.raises(SystemExit):
                train_hoi.parse_args(base + ["--reset_frame0", bad])
            assert "--reset_frame0 must be in [0, 1)" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher; hdmi_sim its packages")
def test_sim_contact_manifold_option():
    """--sim_contact_manifold and --sim_solid_props: off by default, for either algorithm; make_hdmi_sim turns MuJoCo-Warp's
    multiccd on with the first and leaves the solver's other settings as they are."""
    from ndm_gym import train_hoi
    from ndm_gym.sim.rigid.hdmi_sim import make_hdmi_sim

    for algo in ("supertrack", "supermimic"):
        base = ["--algo", algo, "--task", "topple_wood_board_and_cross"]
        assert train_hoi.parse_args(base).sim_contact_manifold is False and train_hoi.parse_args(base).sim_solid_props is False
        assert train_hoi.parse_args(base + ["--sim_contact_manifold"]).sim_contact_manifold is True
        both = train_hoi.parse_args(base + ["--sim_contact_manifold", "--sim_solid_props"])
        assert both.sim_solid_props is True and both.sim_contact_manifold is True
    plain, manifold = make_hdmi_sim("cpu").physics.solver_cfg, make_hdmi_sim("cpu", contact_manifold=True).physics.solver_cfg
    assert plain.enable_multiccd is False and manifold.enable_multiccd is True
    assert {k: v for k, v in vars(plain).items() if k != "enable_multiccd"} == {k: v for k, v in vars(manifold).items() if k != "enable_multiccd"}
    assert make_hdmi_sim("cpu", substeps=4, contact_manifold=True).physics.num_substeps == 4


def test_device_skip_counter_is_the_host_one():
    """DeviceSkippedUpdates counts what SkippedUpdates counts: the window's skipped updates and longest run, a run
    carrying over windows."""
    host, dev = SkippedUpdates(), DeviceSkippedUpdates("cpu")
    for window in ([1, 1, 0, 1, 1, 1, 0], [1, 1], [0, 0], [1, 0, 1, 1]):
        for s in window:
            host(bool(s)), dev(torch.tensor(bool(s)))
        assert dev.run == host.run and dev.take() == host.take()


def test_gated_running_norm_update():
    """RunningNorm.update's gate (--no_sync): the update where it holds, nothing where it does not; refused without
    --no_sync."""
    torch.manual_seed(0)
    xs = [torch.randn(50, 7) * 3 + 1 for _ in range(3)]
    a, b = RunningNorm(7), RunningNorm(7)
    with pytest.raises(ValueError):
        b.update(xs[0], gate=torch.tensor(True))
    RunningNorm.no_sync = True
    try:
        for x in xs:
            a.update(x)
            b.update(x, gate=torch.tensor(True))
            b.update(torch.full_like(x, float("nan")), gate=torch.tensor(False))
    finally:
        RunningNorm.no_sync = False
    for k in ("mean", "var", "count"):
        torch.testing.assert_close(getattr(b, k), getattr(a, k), **EXACT)


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
@needs_isaaclab
def test_policy_average_and_muon(algo):
    """--pi_ema: checkpoints hold the average as "pi" and the trained policy as "pi_live", and a resumed agent continues
    both; --pi_opt muon, --wm_opt muon: Muon on the hidden matrices of the policy's encoder and decoder and of the world
    model's MLP, Adam on the rest, and a policy update steps."""
    env = fake_env(4)
    torch.manual_seed(0)
    agent = eager_agent(env, algo, wm_hidden=[32, 32], pi_ema=0.9, pi_opt="muon", wm_opt="muon")
    torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)
    buf, _ = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    hidden = {id(lin.weight) for m in (agent.pi.enc, agent.pi.dec) for lin in [x for x in m.modules() if isinstance(x, torch.nn.Linear)][1:-1]}
    assert {id(p) for g in agent.opt_pi.muon.param_groups for p in g["params"]} == hidden
    assert len(agent.opt_wm.muon.param_groups[0]["params"]) == len([x for x in agent.wm.net if isinstance(x, torch.nn.Linear)]) - 2
    for _ in range(2):
        assert agent.wm_update(buf) is not None
        assert agent.policy_update(buf).pop("skipped") is False
        agent.update_pi_avg()
    sd = agent.state_dict()
    assert {"pi", "pi_live", "pi_avg"} <= set(sd) and int(agent.pi_avg.n_averaged) == 2
    live = {k: v for k, v in agent.pi.state_dict().items()}
    assert all(torch.equal(sd["pi_live"][k], live[k]) for k in live) and not all(torch.equal(sd["pi"][k], live[k]) for k in live)
    torch.manual_seed(1)
    other = eager_agent(env, algo, wm_hidden=[32, 32], pi_ema=0.9, pi_opt="muon", wm_opt="muon")
    other.load_state_dict(sd)
    assert all(torch.equal(other.pi.state_dict()[k], live[k]) for k in live)
    assert all(torch.equal(other.pi_avg.module.state_dict()[k], sd["pi"][k]) for k in sd["pi"]) and int(other.pi_avg.n_averaged) == 2


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
@needs_isaaclab
def test_bptt_decay(algo):
    """--bptt_decay lam (either algorithm; hoi-supermimic's 0.95): the imagined rollout and the policy's loss are the default's
    at every lam, and lam = 1 is the default bit for bit, its gradient too. Over one imagined step each path from the policy's
    action to the loss crosses the imagined state's decay once or not at all (SuperMimic's rewards read the action itself), so
    the policy's gradient is affine in lam; SuperTrack's loss reads the state alone, so its gradient is lam times the default's."""
    env = fake_env(4)

    def run(H, **kw):
        torch.manual_seed(0)
        agent = eager_agent(env, algo, horizon=H, **kw)
        torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
        buf, _ = collect(env, agent, 12)
        buf.window_keys = WINDOW_KEYS
        torch.manual_seed(2)
        _, steps = agent.imagine(agent.starts(buf))
        if algo == "supertrack":
            loss, _ = agent._loss(steps, lambda d: torch.cumprod(1 - d, 0))
        else:
            r, d = torch.stack([s[0] for s in steps]), torch.stack([s[1] for s in steps])
            loss = agent._actor_loss(r, torch.cumprod(1 - d, 0), steps)
        params = list(agent.pi.parameters())
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return loss.detach(), torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g, p in zip(grads, params)])

    for H in (1, 3):
        (l0, g0), (l1, g1) = run(H), run(H, bptt_decay=1.0)
        assert torch.equal(l1, l0) and torch.equal(g1, g0)  # lam = 1: the default (a run without the option)
    out = {lam: run(1, bptt_decay=lam) for lam in (0.25, 0.5, 1.0)}
    assert all(torch.equal(out[lam][0], out[1.0][0]) for lam in out)  # the same forward pass
    g = {lam: v[1] for lam, v in out.items()}
    assert float((g[1.0] - g[0.5]).norm()) > 1e-3 * float(g[1.0].norm())  # the decay reaches the gradient
    torch.testing.assert_close(g[1.0] - g[0.5], 2 * (g[0.5] - g[0.25]), rtol=0, atol=1e-5 * float(g[1.0].norm()))
    if algo == "supertrack":
        torch.testing.assert_close(g[0.5], 0.5 * g[1.0], rtol=0, atol=1e-6 * float(g[1.0].norm()))
    else:
        assert float((g[0.5] - 0.5 * g[1.0]).norm()) > 1e-3 * float(g[1.0].norm())  # the rewards on the action: no decay


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_speed_options():
    """Every speed option of ndm_gym.train (add_speed_args) and BlinkMimic option (add_blinkmimic_args) is either
    implemented by train_hoi or refused unless at its default; the implemented ones' constraints."""
    from ndm_gym import train_hoi
    from ndm_gym.algos.blinkmimic import add_blinkmimic_args
    from ndm_gym.train import add_speed_args

    p = argparse.ArgumentParser()
    add_speed_args(p)
    add_blinkmimic_args(p)
    actions = {a.dest: a for a in p._actions if a.dest != "help"}
    implemented = {"fused_adam", "pi_ema", "pi_opt", "wm_opt", "pi_lr_mult", "lr_decay_len", "lr_decay_by", "fail_reset", "bin_fix", "no_sync",
                   "update_graphs", "graph_early", "collect_graph", "reset_masked", "ckpt_light", "last_every_min"}  # fmt: skip
    refused = set(train_hoi.SPEED_UNSUPPORTED)
    assert not implemented & refused and implemented | refused == set(actions)
    base = ["--algo", "supertrack", "--task", "move_suitcase"]
    recipe = ["--pi_ema", "0.995", "--pi_opt", "muon", "--wm_opt", "muon", "--pi_lr_mult", "4", "--lr_decay_by", "1400", "--fail_reset", "0.3",
              "--bin_fix"]  # fmt: skip
    a = train_hoi.parse_args(base + SYSTEMS + recipe)
    assert a.update_graphs and a.graph_early and a.collect_graph and a.reset_masked and a.ckpt_light and a.pi_ema == 0.995 and a.pi_opt == "muon"
    assert a.lr_decay_by == 1400
    early = ["--no_sync", "--fused_adam", "--update_graphs", "--graph_early"]
    for bad in (["--no_sync"], ["--update_graphs", "--fused_adam"], ["--graph_early"], ["--no_sync", "--fused_adam", "--pi_rollout_clip", "3"],
                ["--lr_decay_by", "100"], ["--pi_ema", "1"], ["--pi_lr_mult", "0"], ["--wm_opt", "muon", "--wm_backbone", "rigidformer"],
                early + ["--collect_graph"], early + ["--reset_masked"], early[:3] + ["--collect_graph", "--reset_masked"], ["--bin_fix"],
                ["--fail_reset", "1"]):  # fmt: skip
        with pytest.raises(SystemExit):
            train_hoi.parse_args(base + bad)
    for name in refused:
        a = actions[name]
        if a.nargs == 0:
            value = []
        elif a.choices:
            value = [next(c for c in a.choices if c != a.default)]
        elif a.type in (int, float):
            value = [str(a.default + 1)]
        else:
            value = ["elsewhere"]
        with pytest.raises(SystemExit):
            train_hoi.parse_args(base + [f"--{name}"] + value)


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_last_every_min(capsys):
    """train_hoi's --last_every_min: off (None) by default; minutes with --ckpt_light, for either algorithm; refused without
    --ckpt_light (every periodic checkpoint then writes the full last.pt) and at M <= 0. When a periodic checkpoint writes
    last.pt too: ndm_gym.train.last_due (test_systems)."""
    from ndm_gym import train_hoi

    for algo in ("supertrack", "supermimic"):
        base = ["--algo", algo, "--task", "move_suitcase"]
        assert train_hoi.parse_args(base + SYSTEMS).last_every_min is None
        assert train_hoi.parse_args(base + SYSTEMS + ["--last_every_min", "30"]).last_every_min == 30.0
        for bad, why in ((["--last_every_min", "30"], "needs --ckpt_light"), (["--ckpt_light", "--last_every_min", "0"], "must be > 0"),
                         (["--ckpt_light", "--last_every_min", "-1"], "must be > 0")):  # fmt: skip
            with pytest.raises(SystemExit):
                train_hoi.parse_args(base + bad)
            assert f"--last_every_min {why}" in capsys.readouterr().err


HAVE_SIM = torch.cuda.is_available() and importlib.util.find_spec("isaaclab") is not None
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def worker_collect(out: str, mode: str, task_name: str):
    """HDMISim on ``task_name`` without reset noise, 8 envs, episodes of at most 5 steps, HDMITask without observation
    noise, fixed random actions: 24 collection steps by train_hoi's eager step with its resets by index (``indexed``), by
    GraphedCollector's core with the masked resets, eagerly (``masked``) or as one CUDA graph (``graph``). Each env's k-th
    reset goes to its k-th entry of fixed tables of start frames (some within 5 frames of the clip's end, so that envs
    reset at different steps) and of the reset's other draws (joint offsets, action delay and filter, a hinge's friction
    and damping), so that all runs play the same episodes."""
    import dataclasses
    from types import SimpleNamespace

    sys.path.insert(0, REPO)
    from isaaclab.app import add_launcher_args, launch_simulation

    from ndm_gym.algos.hoi_algos import GUARD_FIELDS, policy_groups, sanitize_transition, task_fields
    from ndm_gym.algos.hoi_guard import NonfiniteMonitor, guard_terms, record_layout
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.sim.rigid.hdmi_sim import HDMISim, make_hdmi_sim
    from ndm_gym.tasks.hdmi import NUM_ACTIONS, HDMITask
    from ndm_gym.tasks.hdmi_tasks import TASKS
    from ndm_gym.train_hoi import WINDOW_KEYS as KEYS
    from ndm_gym.train_hoi import GraphedCollector, collect_step, task_functions

    p = argparse.ArgumentParser()
    add_launcher_args(p)
    launcher = p.parse_args([])
    torch.manual_seed(0)
    dev, n, steps = "cuda:0", 8, 24
    cfg = TASKS[task_name]
    quiet = dataclasses.replace(cfg.reset, pose_range={}, velocity_range={}, joint_pos_noise=0.0, joint_vel_noise=0.0, object_pose_range={},
                                object_joint_pos_noise=0.0, object_joint_vel_noise=0.0)  # fmt: skip
    cfg = dataclasses.replace(cfg, reset=quiet, max_episode_length=5)
    g = torch.Generator().manual_seed(1)
    acts = (0.3 * torch.randn(steps, n, NUM_ACTIONS, generator=g)).to(dev)
    tabs = {"offset": 0.02 * torch.rand(n, steps + 1, 29, generator=g) - 0.01, "delay": torch.randint(2, 7, (n, steps + 1), generator=g),
            "alpha": 0.8 + 0.2 * torch.rand(n, steps + 1, 1, generator=g), "hinge_f": 5 + 5 * torch.rand(n, steps + 1, generator=g),
            "hinge_c": 1 + 4 * torch.rand(n, steps + 1, generator=g)}  # fmt: skip
    tabs = {k: v.to(dev) for k, v in tabs.items()}
    sim_cfg = make_hdmi_sim(dev)
    with launch_simulation(sim_cfg, launcher), torch.no_grad():
        env = HDMISim(sim_cfg, cfg, n)
        L = env.L
        frames = torch.randint(0, L - 32, (n, steps + 1), generator=g).to(dev)
        frames[::2] = L - 1 - (torch.arange(steps + 1, device=dev) % 5)  # even envs: episodes of 1-5 steps at the clip's end
        task = HDMITask(cfg, n, env.joint_limits, env.robot_mass, noise=False, device=dev)
        count, ar = torch.zeros(n, dtype=torch.long, device=dev), torch.arange(n, device=dev)
        reset, reset_masked = env.reset, env.reset_masked

        def draws(sel):  # the tables' reset draws of the envs ``sel`` selects (index or mask), and the PD targets they set
            c = count[sel] if sel.dtype != torch.bool else count
            rows = sel if sel.dtype != torch.bool else ar
            vals = {k: v[rows, c] for k, v in tabs.items()}
            if sel.dtype == torch.bool:
                m = sel.unsqueeze(-1)
                env.offset.copy_(torch.where(m, vals["offset"], env.offset)), env.alpha.copy_(torch.where(m, vals["alpha"], env.alpha))
                env.delay.copy_(torch.where(sel, vals["delay"], env.delay))
                if env.hinged:
                    env.hinge_f.copy_(torch.where(sel, vals["hinge_f"], env.hinge_f)), env.hinge_c.copy_(torch.where(sel, vals["hinge_c"], env.hinge_c))
                env.robot.actuators.target_command.set_position_mask(value=env.q0.expand(n, -1) + env.offset, env_mask=env._mask_wp)
                count.add_(sel.long())
                return
            env.offset[sel], env.alpha[sel], env.delay[sel] = vals["offset"], vals["alpha"], vals["delay"]
            if env.hinged:
                env.hinge_f[sel], env.hinge_c[sel] = vals["hinge_f"], vals["hinge_c"]
            env.robot.actuators.target_command.set_position_index(value=env.q0.expand(len(sel), -1) + env.offset[sel], env_ids=sel)
            count[sel] += 1

        def reset_(ids, frames_=None):
            reset(ids, frames[ids, count[ids]])
            draws(ids)

        def reset_masked_(mask, frames_=None):
            reset_masked(mask, frames[ar, count])
            draws(mask)

        env.reset, env.reset_masked = reset_, reset_masked_
        env.reset(torch.arange(n, device=dev))
        env.refresh()
        groups = policy_groups(False)
        step_task, reset_obs = task_functions(task, groups)
        fns = (step_task, reset_obs, sanitize_transition)
        prev = env.read()
        task.reset(ar, prev)
        x0 = env.reset_input(prev)
        obs = reset_obs(x0, None)
        fields = {**env.transition_fields(), **task_fields(len(task.term_names)), **GUARD_FIELDS}
        buf = ReplayBuffer(steps, n, dev, fields=fields, priorities=False)
        buf.window_keys = KEYS
        monitor = NonfiniteMonitor(os.path.dirname(out), record_layout(x0, obs, torch.zeros(n, NUM_ACTIONS, device=dev)),
                                   [k for k, _, _ in guard_terms(x0, obs)], n, dev, compile=False)  # fmt: skip
        a = torch.zeros(n, NUM_ACTIONS, device=dev)
        algo = SimpleNamespace(update_pi_norms=lambda o: None, act=lambda o, t: a, update_wm_norms=lambda tr: None)
        args = SimpleNamespace(action_noise=0.0, num_envs=n)
        state, ep_len = {"obs": obs, "prev": prev, "steps": 0, "sim_steps": 0}, torch.zeros(n, device=dev)
        stats = {k: [] for k in ("r", "ep_len", "term", "done")}
        graphed = None
        if mode != "indexed":
            buf.use_device_ptr(device_size=True)
            graphed = GraphedCollector(env, task, algo, buf, step_task, reset_obs, sanitize_transition, state, ep_len, args)
        rec = {k: [] for k in ("obs", "t", "ep_step", "ep_len")}
        for t in range(steps):
            a.copy_(acts[t])
            if mode == "indexed":
                collect_step(env, task, algo, buf, fns, state, ep_len, monitor, stats, args, 0)
                o = state["obs"]
            else:
                if mode == "graph":
                    graphed()
                else:
                    graphed.core()
                    buf.advance_host()
                o = graphed.obs
            rec["obs"].append(torch.cat([o[k] for k in groups], -1).cpu())
            rec["t"].append(env.t.cpu()), rec["ep_step"].append(env.ep_step.cpu()), rec["ep_len"].append(ep_len.cpu())
        rec = {k: torch.stack(v) for k, v in rec.items()}
        rec.update({f"buf_{k}": v.cpu() for k, v in buf.data.items()}, count=count.cpu())
    torch.save(rec, out)


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the simulator needs a GPU and Isaac Lab")
@pytest.mark.parametrize("task", ["move_suitcase", "push_door-hand"])
def test_masked_collection_steps_are_the_indexed_ones(tmp_path, task):
    """--collect_graph --reset_masked: GraphedCollector's step (the masked resets, eagerly and as one CUDA graph) plays
    the episodes of train_hoi's eager step with its resets by index, for the same actions and reset targets: the same
    episode boundaries, frame counters, feet timers and replay flags, the reset states bit for bit, and the transitions
    and observations within the simulator's own run-to-run differences. MuJoCo-Warp is not bitwise reproducible across
    processes: two indexed runs of move_suitcase differ by up to 1.1e-4 in the robot's state, 1e-4 in the object's and
    4.5e-3 N in the feet's forces over these 24 steps (A100), the masked and graphed runs from them by 1.6e-4 to 2.1e-4,
    1.7e-4 and 6.6e-3 N; the tolerances are about five times those."""
    recs = {}
    for mode in ("indexed", "masked", "graph"):
        out = tmp_path / f"{mode}.pt"
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", mode, "--task", task, "--out", str(out)], cwd=REPO,
                           capture_output=True, text=True, timeout=1800)  # fmt: skip
        err = r.stderr[r.stderr.find("Traceback") :] if "Traceback" in r.stderr else r.stderr
        assert r.returncode == 0, r.stdout[-2000:] + err[:4000]
        recs[mode] = torch.load(out)
    a = recs["indexed"]
    assert int(a["count"].min()) >= 4, "too few resets"
    first = torch.cat((torch.ones_like(a["buf_done"][:1]), a["buf_done"][:-1]))  # rows from a reset state
    assert bool((first.sum(1) % first.shape[1] != 0).any()), "no step with a partial reset"
    for mode in ("masked", "graph"):
        b = recs[mode]
        for k in ("count", "t", "ep_step", "ep_len", "buf_done", "buf_term", "buf_t", "buf_ep_step", "buf_bad", "buf_term_count", "buf_feet_air",
                  "buf_feet_cnt"):  # fmt: skip
            assert torch.equal(b[k], a[k]), (mode, k)
        assert torch.equal(b["buf_s"][first], a["buf_s"][first]) and torch.equal(b["buf_o"][first], a["buf_o"][first]), (mode, "reset states")
        for k in ("buf_s", "buf_s1", "buf_o", "buf_o1", "buf_u", "buf_ctx", "buf_q_obs", "buf_feet_last", "obs"):
            torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3, msg=lambda m, k=k, mode=mode: f"{mode} {k}: {m}")
        for k in ("buf_f_eef", "buf_f_feet"):  # contact forces (N)
            torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=3e-2, msg=lambda m, k=k, mode=mode: f"{mode} {k}: {m}")


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_train_hoi_systems_options(tmp_path, algo):
    """A short train_hoi run with the systems options and the policy average: the model and policy updates are captured
    and replayed, none is skipped, the periodic checkpoints hold the policy average only (--last_every_min, here at each
    of them: the full last.pt too) and the last one is complete."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = tmp_path / "run"
    cmd = [sys.executable, "-m", "ndm_gym.train_hoi", "--task", "move_suitcase", "--algo", algo, "--num_envs", "64", "--pi_batch", "256",
           "--wm_batch", "256", "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "2", "--ckpt_every", "4", "--iterations", "8",
           "--pi_ema", "0.995", *SYSTEMS, "--last_every_min", "1e-6", "--log_dir", str(log)]  # fmt: skip
    r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for what in ("the world-model update", "the policy update"):
        assert f"captured {what}" in r.stdout, what
    assert "last.pt at it 4 (" in r.stdout
    rows = list(csv.DictReader(open(log / "train_log.csv")))
    assert [int(x["iteration"]) for x in rows] == [2, 4, 6, 8] and all(x["wm_skipped"] == "0" and x["pi_skipped"] == "0" for x in rows)
    assert all(x["pi_loss"] != "" for x in rows[1:])
    light = torch.load(log / "ckpt_000004.pt", map_location="cpu", weights_only=False)
    assert set(light) == {"pi", "iteration", "wall_time", "sim_steps", "args", "saved_at"} and light["iteration"] == 4
    last = torch.load(log / "last.pt", map_location="cpu", weights_only=False)
    assert last["iteration"] == 8 and {"wm", "opt_pi", "pi_live", "pi_avg"} <= set(last)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["indexed", "masked", "graph"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    cli = ap.parse_args()
    worker_collect(cli.out, cli.worker, cli.task)
