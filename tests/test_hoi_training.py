"""HOI training's guard against non-finite simulator states and its bookkeeping (ndm_gym.algos.hoi_guard, the replay,
normalizer and update handling of ndm_gym.algos.hoi_algos, ndm_gym.train_hoi's options) on CPU: the guard flags each
checked quantity per env, NaN included; a flagged transition is finite in the replay and left out of the model's windows
and normalizers; the masked normalizer update is RunningNorm's on the kept rows; the monitor records the run's first
event; the checks stop training; updates with a non-finite gradient are skipped and counted; train_hoi refuses the
LAFAN1 options it does not implement. A short GPU run of train_hoi (marked slow, needs CUDA and Isaac Lab) checks the
log's columns, the checkpoints, --ckpt_hours, --lr_decay_hours and --resume."""

import argparse
import csv
import importlib.util
import os
import subprocess
import sys

import pytest
import torch
from test_hdmi_task import at_reference, make_task
from test_hoi_imagination import HINGES, collect, fake_env, small_agent

from ndm_gym.algos.hoi_guard import FORCE_BOUND, VEL_BOUND, NonfiniteMonitor, SkippedUpdates, check, guard_terms, nonfinite, record_layout
from ndm_gym.core.normalizer import RunningNorm
from ndm_gym.tasks.hdmi import NUM_ACTIONS

WINDOW_KEYS = ("s", "s1", "o", "o1", "u", "ctx", "f_eef", "f_feet", "done", "bad")  # train_hoi's


def step_input(name="move_suitcase"):
    task = make_task(name, dtype=torch.float32)
    x = at_reference(task, dtype=torch.float32)
    return task, x, task.observations(x)


def with_now(x, **kw):
    return x._replace(now=x.now._replace(**kw))


def test_guard_flags_each_quantity_per_env():
    """Every checked quantity of every env: NaN, an infinity and a value beyond its bound fail, values at the bound pass;
    the record holds the quantities, the action and the frame counter, as record_layout splits it."""
    task, x, obs = step_input()
    a, t = torch.zeros(4, NUM_ACTIONS), torch.arange(4)
    failed, record = nonfinite(x, obs, a, t)
    names = [n for n, _, _ in guard_terms(x, obs)]
    assert failed.shape == (4, len(names)) and not failed.any()
    assert {"body_pos", "joint_vel", "eef_force", "feet_force", "applied_torque", "obs/command", "obs/priv"} <= set(names)
    jv, ff, bp = x.now.joint_vel.clone(), x.feet_force.clone(), x.now.body_pos.clone()
    jv[1, 3], ff[2, 1, 0, 2], bp[3, 7, 0] = float("nan"), float("inf"), 1.5e3
    jv[0, 0], ff[0, 0, 0, 0] = VEL_BOUND, -FORCE_BOUND  # at the bounds
    x2 = with_now(x, joint_vel=jv, body_pos=bp)._replace(feet_force=ff)
    obs2 = dict(obs, object=obs["object"].clone())
    obs2["object"][0, 1] = float("nan")
    failed, record = nonfinite(x2, obs2, a, t)
    want = torch.zeros_like(failed)
    for env, name in ((1, "joint_vel"), (2, "feet_force"), (3, "body_pos"), (0, "obs/object")):
        want[env, names.index(name)] = True
    assert torch.equal(failed, want)
    layout = record_layout(x, obs, a)
    widths = [torch.Size(s).numel() for _, s in layout]
    assert sum(widths) == record.shape[1] and layout[-2:] == [("action", (NUM_ACTIONS,)), ("t", ())]
    assert torch.equal(record[:, -1], t.float()) and torch.isnan(record[1]).any() and torch.isfinite(record[3]).all()
    hinged_task, hx, hobs = step_input("open_door-feet")
    assert {"hinge_pos", "hinge_vel", "hinge_torque"} <= {n for n, _, _ in guard_terms(hx, hobs)}


def test_sanitize_transition():
    """A flagged row: the state and object after the step become those before it, the forces zero, the pushed joint
    observation the previous one; the other rows are untouched, and every value is finite."""
    from ndm_gym.algos.hoi_algos import sanitize_transition

    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    tr = {"s": r(4, 71), "s1": r(4, 71), "o": r(4, 13), "o1": r(4, 13), "f_eef": r(4, 2, 3), "f_feet": r(4, 4, 2, 3), "q_obs": r(4, 29), "a": r(4, 23)}
    bad = torch.tensor([False, True, False, True])
    tr["s1"][1], tr["o1"][3], tr["f_eef"][1, 0, 0], tr["f_feet"][3, 2, 1, 0], tr["q_obs"][1, 4] = float("nan"), float("inf"), float("nan"), 1e9, float("nan")
    q_prev = r(4, 29)
    out = sanitize_transition(tr, bad, q_prev)
    assert all(torch.isfinite(v).all() for k, v in out.items() if k != "bad") and torch.equal(out["bad"], bad)
    for k, src in (("s1", "s"), ("o1", "o")):
        assert torch.equal(out[k][bad], tr[src][bad]) and torch.equal(out[k][~bad], tr[k][~bad])
    assert (out["f_eef"][bad] == 0).all() and (out["f_feet"][bad] == 0).all() and torch.equal(out["f_feet"][~bad], tr["f_feet"][~bad])
    assert torch.equal(out["q_obs"][bad], q_prev[bad]) and torch.equal(out["q_obs"][~bad], tr["q_obs"][~bad]) and out["a"] is tr["a"]


def test_masked_normalizer_update():
    """RunningNorm.update on the kept rows (NaN in the others), in place; without kept rows or once frozen, unchanged."""
    from ndm_gym.algos.hoi_algos import masked_update

    torch.manual_seed(0)
    a, b = RunningNorm(5), RunningNorm(5)
    ptrs = [t.data_ptr() for t in a.buffers()]
    for _ in range(3):
        x, keep = 3 * torch.randn(64, 5) + 1, torch.rand(64) > 0.3
        x[~keep] = float("nan")
        masked_update(a, x, keep)
        b.update(x[keep])
    for p, q in zip(a.buffers(), b.buffers()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
    assert ptrs == [t.data_ptr() for t in a.buffers()]
    before = [t.clone() for t in a.buffers()]
    masked_update(a, x, torch.zeros(64, dtype=torch.bool))
    assert all(torch.equal(p, q) for p, q in zip(before, a.buffers()))
    a.count.fill_(a.max_count)
    before = [t.clone() for t in a.buffers()]
    masked_update(a, torch.randn(64, 5), torch.ones(64, dtype=torch.bool))
    assert all(torch.equal(p, q) for p, q in zip(before, a.buffers()))


def test_monitor_records_the_first_event(tmp_path):
    """The flagged envs are counted per window; the first event's env, step, failed quantities and its last five
    records are written once, and a later monitor of the same run directory does not overwrite them."""
    task, x, obs = step_input()
    a = torch.zeros(4, NUM_ACTIONS)
    layout, fields = record_layout(x, obs, a), [n for n, _, _ in guard_terms(x, obs)]
    mon = NonfiniteMonitor(str(tmp_path), layout, fields, 4, "cpu", compile=False)
    for step in range(9):
        jv = x.now.joint_vel.clone()
        if step == 6:
            jv[2, 0] = float("nan")
        if step == 8:
            jv[3, 0], jv[1, 0] = float("nan"), float("nan")  # later events do not replace the first
        failed, record = nonfinite(with_now(x, joint_vel=jv), obs, a + step, torch.full((4,), 100 + step))
        mon.step(failed.any(-1), failed, record)
    assert mon.take() == 3 and mon.take() == 0 and bool(mon.captured) and mon.event_step() == 6
    mon.dump(iteration=11)
    ev = torch.load(tmp_path / "nonfinite_event.pt")
    assert (ev["env"], ev["iteration"], ev["step"], ev["t"], ev["failed"]) == (2, 11, 6, 106, ["joint_vel"])
    h = ev["history"]
    assert h["t"].tolist() == [102, 103, 104, 105, 106] and h["action"][:, 0].tolist() == [2, 3, 4, 5, 6]
    assert torch.isnan(h["joint_vel"][-1, 0]) and torch.isfinite(h["joint_vel"][:-1]).all() and h["joint_vel"].shape == (5, 29)
    assert NonfiniteMonitor(str(tmp_path), layout, fields, 4, "cpu", compile=False).dumped


@pytest.mark.skipif(not torch.cuda.is_available(), reason="host synchronizations are a CUDA notion")
def test_guard_and_monitor_compiled_without_host_sync(tmp_path):
    """The compiled guard and the monitor's capture, as the trainers run them every step, read nothing on the host (CUDA's
    synchronization debug mode raises on any synchronization)."""
    task = make_task("move_suitcase", dtype=torch.float32)
    cpu = at_reference(task, dtype=torch.float32)
    cuda = lambda v: v.cuda() if torch.is_tensor(v) else type(v)(*map(cuda, v)) if isinstance(v, tuple) else v  # noqa: E731
    x, obs = cuda(cpu), {k: v.cuda() for k, v in task.observations(cpu).items()}
    a, t = torch.zeros(4, NUM_ACTIONS, device="cuda"), torch.arange(4, device="cuda")
    guard = torch.compile(nonfinite)
    mon = NonfiniteMonitor(str(tmp_path), record_layout(x, obs, a), [n for n, _, _ in guard_terms(x, obs)], 4, "cuda")
    jv = x.now.joint_vel.clone()
    jv[2, 0] = float("nan")
    for step in range(4):  # compiled on the first calls, with and without an event
        failed, record = guard(with_now(x, joint_vel=jv) if step % 2 else x, obs, a, t)
        mon.step(failed.any(-1), failed, record)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step in range(4):
            failed, record = guard(with_now(x, joint_vel=jv) if step % 2 else x, obs, a, t)
            mon.step(failed.any(-1), failed, record)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert mon.take() == 4 and mon.event_step() == 1


def test_checks_stop_training():
    """Non-finite parameters or normalizer buffers, an event rate above MAX_EVENT_RATE and runs of more than MAX_SKIPPED
    skipped updates raise; the counter of skipped updates counts and carries a run over windows."""
    m = torch.nn.ModuleDict({"lin": torch.nn.Linear(3, 2), "norm": RunningNorm(3)})
    check(1, {"m": m}, n_flagged=10, env_steps=10**5)
    check(1, {"m": m}, skipped={"model": 20, "policy": 0})
    with pytest.raises(RuntimeError, match="flagged"):
        check(1, {"m": m}, n_flagged=11, env_steps=10**5)
    with pytest.raises(RuntimeError, match="21 consecutive policy"):
        check(1, {"m": m}, skipped={"model": 0, "policy": 21})
    m["norm"].mean[1] = float("nan")
    with pytest.raises(RuntimeError, match="m.norm.mean"):
        check(1, {"m": m, "none": None})
    s = SkippedUpdates()
    for skipped in (True, True, False, True, True, True):
        s(skipped)
    assert s.take() == (5, 3)
    s(True), s(False)
    assert s.take() == (1, 4)  # the run of 3 continued into the new window


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_wm_obj_rel_w_reaches_the_model_loss(algo):
    """--wm_obj_rel_w (both algorithms): the agent's world model carries the weight, and its window loss on replay windows is
    the default agent's plus the weight times the object's relative error; without the option the model has no such term."""
    env = fake_env(4)
    plain, agent = small_agent(env, algo), small_agent(env, algo, wm_obj_rel_w=0.3)
    assert plain.wm.obj_rel_w == 0.0 and agent.wm.obj_rel_w == 0.3
    agent.wm.load_state_dict(plain.wm.state_dict())
    buf, _ = collect(env, plain, 12)
    buf.window_keys = WINDOW_KEYS
    w = buf.windows_at(torch.tensor([1, 2]), torch.tensor([0, 3]), 4)
    w["mask"], w["bad"] = torch.ones_like(w["mask"]), torch.zeros_like(w["bad"])  # every step of the windows counts
    preds = agent.wm.rollout(*[f(w[k][:, 0]) for f, k in ((agent_state, "s"), (agent.obj, "o"))], w["u"], w["ctx"])
    trues = [(agent_state(w["s1"][:, j]), agent.obj(w["o1"][:, j]), (w["f_eef"][:, j], w["f_feet"][:, j])) for j in range(4)]
    rel = agent.wm.object_relative_error(preds, trues, w["mask"]).detach()
    assert float(rel) > 0
    torch.testing.assert_close(agent._wm_window(w), plain._wm_window(w) + 0.3 * rel, rtol=1e-5, atol=0.0)


def test_window_mask_leaves_out_flagged_steps():
    """A flagged step and the window's steps after it are out of the model's loss; its sanitized values keep the loss
    finite, and so does the mask on its own (window_loss leaves masked steps out even when their error is NaN)."""
    env = fake_env(4)
    agent = small_agent(env)
    buf, _ = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    w = buf.windows_at(torch.tensor([1, 2]), torch.tensor([0, 3]), 4)
    w["bad"] = w["bad"].clone()
    w["bad"][0, 2] = True
    loss = agent._wm_window(w)
    preds = agent.wm.rollout(*[f(w[k][:, 0]) for f, k in ((agent_state, "s"), (agent.obj, "o"))], w["u"], w["ctx"])
    trues = [(agent_state(w["s1"][:, j]), agent.obj(w["o1"][:, j]), (w["f_eef"][:, j], w["f_feet"][:, j])) for j in range(4)]
    mask = w["mask"].clone()
    mask[0, 2:] = 0
    torch.testing.assert_close(loss, agent.wm.window_loss(preds, trues, mask)[0])
    w["s1"] = w["s1"].clone()
    w["s1"][0, 2] = float("nan")
    torch.testing.assert_close(agent._wm_window(w), loss)


def agent_state(s):
    from ndm_gym.state import unflatten_state

    return unflatten_state(s)


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_updates_with_a_nonfinite_gradient_are_skipped(algo):
    """A model update whose loss is not finite leaves the model and its optimizer unchanged and is counted; so does a
    policy update whose imagined rollout is not finite (SuperMimic: the critic's too). Finite updates step."""
    torch.manual_seed(0)
    env = fake_env(4)
    agent = small_agent(env, algo, B=16)
    agent.wm_window, agent.imag_step, agent.imag_start = agent._wm_window, agent._imag_step, agent._imag_start  # eager on CPU
    if algo == "supermimic":
        agent.critic_targets, agent.critic_loss = agent._critic_targets, agent._critic_loss
    buf, _ = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    assert agent.wm_update(buf) is not None and agent.wm_skips.run == 0
    out = agent.policy_update(buf)
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values())
    snap = lambda m: [p.detach().clone() for p in m.parameters()]  # noqa: E731
    same = lambda m, ps: all(torch.equal(p, q) for p, q in zip(m.parameters(), ps))  # noqa: E731
    wm0, pi0, critic0 = snap(agent.wm), snap(agent.pi), snap(agent.critic) if algo == "supermimic" else None
    adam0 = {k: v.clone() for k, v in agent.opt_wm.state[next(agent.wm.parameters())].items()}
    good = buf.data["s1"].clone()
    buf.data["s1"][:] = float("nan")  # every window's targets
    assert agent.wm_update(buf) is None and agent.wm_skips.n == 1 and agent.wm_skips.run == 1
    assert same(agent.wm, wm0) and all(torch.equal(v, adam0[k]) for k, v in agent.opt_wm.state[next(agent.wm.parameters())].items())
    buf.data["s1"].copy_(good)
    with torch.no_grad():
        next(agent.wm.parameters()).view(-1)[0] = float("nan")  # the imagined rollout's states
    assert agent.policy_update(buf) == {"skipped": True} and agent.pi_skips.take() == (1, 1) and same(agent.pi, pi0)
    if critic0 is not None:
        assert same(agent.critic, critic0)
    with torch.no_grad():
        next(agent.wm.parameters()).view(-1)[0] = wm0[0].view(-1)[0]
    assert agent.wm_update(buf) is not None and agent.wm_skips.run == 0 and not same(agent.wm, wm0)


def test_supertrack_contact_force_column():
    """--st_contact_force changes only SuperTrack's contact column, to contact_error of the state the step ends at with the
    task's contact reward; the default keeps the end effectors' distance. A policy update with it is finite."""
    from ndm_gym.tasks.hdmi import contact_error, contact_reward

    torch.manual_seed(0)
    env = fake_env(4)
    plain, force = small_agent(env), small_agent(env, contact_force=True)
    x = at_reference(make_task("move_suitcase"))
    flag = x.ref.contact[:, 0].double()
    e0, e1 = plain._errors(x), force._errors(x)
    assert torch.equal(e0[:, :-1], e1[:, :-1])
    dist = (x.now.eef_pos - x.now.target_pos).norm(dim=-1)
    torch.testing.assert_close(e0[:, -1], (dist * flag.expand_as(dist)).mean(-1))
    kind, kw = contact_reward(env.cfg)
    torch.testing.assert_close(e1[:, -1], contact_error(x.now, flag, kind, **kw))
    force.wm_window, force.imag_step, force.imag_start = force._wm_window, force._imag_step, force._imag_start  # eager on CPU
    buf, _ = collect(env, force, 12)
    buf.window_keys = WINDOW_KEYS
    assert force.wm_update(buf) is not None
    out = force.policy_update(buf)
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values())


def test_supertrack_contact_all_column():
    """--st_contact_all changes only SuperTrack's contact column, and only where the task's contact reward counts the best
    end effector (roll_ball-hand): there the column is contact_error's mean over the end effectors. On a task whose reward
    counts every flagged end effector the errors are the same bit for bit. It needs --st_contact_force."""
    from ndm_gym.tasks.hdmi import contact_error, contact_reward

    for task, acts in (("roll_ball-hand", True), ("move_suitcase", False)):
        torch.manual_seed(0)
        env = fake_env(4, task=task)
        force, both = small_agent(env, contact_force=True), small_agent(env, contact_force=True, st_contact_all=True)
        assert both.contact_every is acts and force.contact_every is False
        x = at_reference(make_task(task))
        g = torch.Generator().manual_seed(5)
        now = x.now._replace(eef_pos=x.now.target_pos + 0.6 * torch.randn(x.now.eef_pos.shape, generator=g, dtype=x.now.eef_pos.dtype),
                             eef_force=8.0 * torch.randn(x.now.eef_force.shape, generator=g, dtype=x.now.eef_force.dtype))  # fmt: skip
        x = x._replace(now=now)
        e0, e1 = force._errors(x), both._errors(x)
        assert torch.equal(e0[:, :-1], e1[:, :-1])
        if not acts:
            assert torch.equal(e0, e1)
            continue
        kind, kw = contact_reward(env.cfg)
        flag = x.ref.contact[:, 0].double()
        torch.testing.assert_close(e1[:, -1], contact_error(x.now, flag, kind, **kw, every=True))
        assert (e1[:, -1] >= e0[:, -1]).all() and (e1[:, -1] > e0[:, -1]).any()
    with pytest.raises(ValueError, match="st_contact_all"):
        small_agent(fake_env(4), st_contact_all=True)


def test_supertrack_contact_lead_column():
    """--st_contact_lead n adds, to SuperTrack's contact column alone, contact_error's distance part over the frames before a
    contact phase: where the flag is off and one of the reference's future flags up to n frames ahead is on. During a phase,
    and where no phase is near, the errors are the default ones bit for bit. It needs --st_contact_force and one of the
    reference's future frames."""
    from ndm_gym.tasks.hdmi import FUTURE_STEPS, contact_error, contact_reward

    for task in ("roll_ball-hand", "move_suitcase"):
        torch.manual_seed(0)
        env = fake_env(4, task=task)
        force, lead = small_agent(env, contact_force=True), small_agent(env, contact_force=True, st_contact_lead=16)
        assert force.contact_lead is None and [FUTURE_STEPS[i] for i in lead.contact_lead] == [2, 8, 16]
        x = at_reference(make_task(task))
        g = torch.Generator().manual_seed(6)
        now = x.now._replace(eef_pos=x.now.target_pos + 0.6 * torch.randn(x.now.eef_pos.shape, generator=g, dtype=x.now.eef_pos.dtype),
                             eef_force=8.0 * torch.randn(x.now.eef_force.shape, generator=g, dtype=x.now.eef_force.dtype))  # fmt: skip
        C = x.ref.contact.shape[-1]
        flags = torch.zeros_like(x.ref.contact)  # (N, F, C): env 0 in a phase, env 1 eight frames before one, env 2 thirty-two, env 3 none
        flags[0] = True
        flags[1, FUTURE_STEPS.index(8):] = True
        flags[2, FUTURE_STEPS.index(32):] = True
        x = x._replace(now=now, ref=x.ref._replace(contact=flags))
        e0, e1 = force._errors(x), lead._errors(x)
        assert torch.equal(e0[:, :-1], e1[:, :-1]) and torch.equal(e0[[0, 2, 3], -1], e1[[0, 2, 3], -1])
        assert e0[1, -1] == 0 and e1[1, -1] > 0
        kind, kw = contact_reward(env.cfg)
        soon = torch.zeros(len(e0), C, dtype=torch.float64)
        soon[1] = 1.0
        torch.testing.assert_close(e1[:, -1] - e0[:, -1], contact_error(x.now, soon, kind, **kw, force=False).to(e1.dtype))
        assert (contact_error(x.now, soon, kind, **kw, force=False) <= contact_error(x.now, soon, kind, **kw)).all()
        assert small_agent(env, contact_force=True, st_contact_lead=32).contact_lead == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="st_contact_lead"):
        small_agent(fake_env(4), st_contact_lead=16)
    with pytest.raises(ValueError, match="future frames"):
        small_agent(fake_env(4), contact_force=True, st_contact_lead=5)


def test_supertrack_object_weight_and_noise():
    """--st_obj_w scales the object's three terms in SuperTrack's loss after calibration (1: the default code path, the same
    loss bit for bit); --st_obj_imag_noise perturbs the imagined object's velocities (0: no noise drawn, the same rollout)."""
    torch.manual_seed(0)
    env = fake_env(4)
    agents = {}
    for key, kw in {"plain": {}, "w1": {"obj_w": 1.0}, "w3": {"obj_w": 3.0}, "noise": {"obj_imag_noise": 0.5}}.items():
        torch.manual_seed(0)
        agents[key] = small_agent(env, **kw)
        agents[key].wm_window, agents[key].imag_step, agents[key].imag_start = agents[key]._wm_window, agents[key]._imag_step, agents[key]._imag_start
    assert agents["plain"].term_scale is None and agents["w1"].term_scale is None
    assert torch.equal(agents["w3"].term_scale, torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0]))
    buf, _ = collect(env, agents["plain"], 12)
    buf.window_keys = WINDOW_KEYS
    losses = {}
    for key, a in agents.items():
        a.bal.calibrate(torch.ones(len(a.TERMS)), torch.ones(len(a.TERMS)))
        torch.manual_seed(1)
        st = a.starts(buf)
        torch.manual_seed(2)
        _, steps = a.imagine(st)
        losses[key] = torch.stack([x[0] for x in steps]).sum(0).mean(0)  # (terms,)
    assert torch.equal(losses["plain"], losses["w1"]) and torch.equal(losses["plain"], losses["w3"])  # the terms themselves are unchanged
    assert not torch.equal(losses["plain"], losses["noise"])  # the object's velocities were perturbed in imagination
    w = agents["w3"].bal.w * agents["w3"].term_scale
    torch.testing.assert_close(w[4:], 3 * agents["plain"].bal.w[4:])


def test_supertrack_object_tail():
    """--st_obj_tail n: past the imagined window the world model predicts the object n more steps with the robot on its
    reference (HOISuperTrack._tail_step) and the object's pose errors of those steps join the policy loss at a window step's
    weights, on one rollout in TAIL_SHARE (_tail_loss). 0, the default, builds none of it; the window's own records are the
    same with it; steps past the clip's last frame count nothing; the tail's gradient reaches the policy."""
    from ndm_gym.tasks.hdmi import DECIMATION, relative_rot, rot_angle

    for task in ("move_suitcase",):
        env = fake_env(4, task=task)
        agents = {}
        for key, kw in {"plain": {}, "tail": {"st_obj_tail": 3}}.items():
            torch.manual_seed(0)
            a = small_agent(env, B=16, **kw)
            a.wm_window, a.imag_step, a.imag_start = a._wm_window, a._imag_step, a._imag_start
            for q in a.wm.parameters():  # a model whose object moves with the actions (its output layer starts at zero)
                q.data.add_(0.05 * torch.randn_like(q))
            agents[key] = a
        plain, tail = agents["plain"], agents["tail"]
        tail.tail_step = tail._tail_step
        assert plain.obj_tail == 0 and not hasattr(plain, "tail_step") and tail.obj_tail == 3 and tail.tail_rollouts == 16 // tail.TAIL_SHARE
        buf, _ = collect(env, plain, 12)
        buf.window_keys = WINDOW_KEYS
        recs, end = {}, []
        for key, a in agents.items():
            a.bal.calibrate(torch.ones(len(a.TERMS)), torch.ones(len(a.TERMS)))
            torch.manual_seed(1)
            st = a.starts(buf)
            torch.manual_seed(2)
            _, steps = a.imagine(st, None, end if key == "tail" else None)
            recs[key] = torch.stack([x[0] for x in steps])
        assert torch.equal(recs["plain"], recs["tail"]) and len(end) == 1  # the window is the same
        So, t, ctx, kp = end[0]
        n = tail.tail_rollouts
        loss = tail._tail_loss(So, t, ctx, kp)
        w, i, j = tail.bal.w, tail.terms.index("object_pos"), tail.terms.index("object_ori")
        So_m, total = tuple(x[:n] for x in So), torch.zeros(n)
        for k in range(3):
            Sr, _ = tail.reference_state((t[:n] + k - 1).clamp(min=0), kp[:n])
            u = tail.base_action(t[:n] + k).unsqueeze(1).expand(-1, DECIMATION, -1)
            _, So_m, _ = tail.wm.step(Sr, So_m, u, ctx[:n])
            f = (t[:n] + k).clamp(max=tail.L - 1)
            if tail.hinged:
                total = total + w[i] * (So_m[0].squeeze(-1) - tail.clip.obj_joint_pos[f]).abs()
            else:
                total = total + w[i] * (So_m[0] - tail.clip.obj_pos[f]).abs().sum(-1) + w[j] * rot_angle(relative_rot(tail.clip.obj_rot[f], So_m[1]))
        torch.testing.assert_close(loss, total.mean())
        assert loss > 0
        grads = torch.autograd.grad(loss, list(tail.pi.parameters()), allow_unused=True)
        assert any(g is not None and bool((g != 0).any()) for g in grads)  # through the object's state at the window's end
        past = torch.full_like(t[:n], tail.L + 5)
        _, e_op, e_oo = tail._tail_step(tuple(x[:n] for x in So), past, ctx[:n], kp[:n])
        assert not e_op.any() and not e_oo.any()
        out = tail.policy_update(buf)
        assert not out["skipped"] and bool(torch.isfinite(out["pi_loss"]))
    # a hinged object: the tail's step reads the hinge's angle against the clip's, and no orientation error
    door = fake_env(4, task="open_door-feet")
    door.hinged, door.hinge_frames, door.hinge_lim, door.ref_obj_joint_vel = True, (lambda: HINGES["open_door-feet"][0]), (-2.6, 0.0), torch.zeros(door.L)
    door.clip = door.clip._replace(obj_joint_pos=-torch.rand(door.L, generator=torch.Generator().manual_seed(4)))
    torch.manual_seed(0)
    hinged = small_agent(door, B=16, st_obj_tail=2)
    for q in hinged.wm.parameters():
        q.data.add_(0.05 * torch.randn_like(q))
    g = torch.Generator().manual_seed(5)
    So = (-torch.rand(2, 1, generator=g), torch.randn(2, 1, generator=g))
    t, ctx, kp = torch.tensor([7, door.L + 3]), torch.zeros(2, hinged.layout.dim), hinged.kp_com_b[:2]
    So1, e_op, e_oo = hinged._tail_step(So, t, ctx, kp)
    Sr, _ = hinged.reference_state(t - 1, kp)
    _, want, _ = hinged.wm.step(Sr, So, hinged.base_action(t).unsqueeze(1).expand(-1, DECIMATION, -1), ctx)
    assert torch.equal(So1[0], want[0]) and torch.equal(So1[1], want[1]) and not e_oo.any()
    torch.testing.assert_close(e_op[0], (want[0][0, 0] - door.clip.obj_joint_pos[7]).abs())
    assert e_op[0] > 0 and e_op[1] == 0  # the second starts past the clip's last frame
    with pytest.raises(ValueError, match="st_obj_tail"):
        small_agent(fake_env(4), st_obj_tail=-1)


def test_supertrack_contact_weight():
    """--st_contact_w scales the contact term in SuperTrack's loss after calibration, on top of --st_obj_w (1: the default
    code path); refused at 0 or below."""
    env = fake_env(4)
    assert small_agent(env, st_contact_w=1.0).term_scale is None
    assert torch.equal(small_agent(env, st_contact_w=3.0).term_scale, torch.tensor([1.0] * 6 + [3.0]))
    both = small_agent(env, st_contact_w=3.0, obj_w=2.0, vel_terms=True)
    assert torch.equal(both.term_scale, torch.tensor([1.0] * 4 + [2.0, 2.0, 6.0] + [1.0] * 3))
    with pytest.raises(ValueError, match="st_contact_w"):
        small_agent(env, st_contact_w=0.0)


def test_supertrack_task_weights():
    """--st_task_weights: no calibration. Each term's weight per imagined step is the slope at zero error of the task's own
    rewards on its quantity, here by hand from HDMI's reward table (exp(-error / sigma): weight / sigma; the root's world
    position 0.5 / 0.5, the local positions 2 x 0.5 / 0.5, the orientations 0.5 / 0.5 + 2 x 0.5 / 1, the joints 0.5 / 0.25,
    the object's 1 / 0.5 each, the contact reward's weight x gain 1 x 5 (eef_contact_exp; roll_ball-hand's eef_contact_exp_max
    has none; on the distance alone also / pos_sigma 0.3), the velocities 0.5 / 0.5, 0.5 / 2.5 and 0.5 / 2.5), over the
    horizon; a hinged object's angle as its position term (1 / 0.5) and no orientation term; --st_obj_w and --st_contact_w on
    top; the failure penalty's step worth the task's full tracking score (12, 8, 11). Off: calibration and the number of
    terms, the default code path. Refused with --st_late_w, which sets weights itself."""
    H = 4
    base = [1.0, 2.0, 2.0, 2.0, 2.0, 2.0]  # keypoint_pos, keypoint_pos_local, keypoint_ori, joint_pos, object_pos, object_ori
    vel = [1.0, 0.2, 0.2]
    for task, contact, worth in (("move_suitcase", 5.0, 12.0), ("truman", 5.0, 12.0), ("roll_ball-hand", 1.0, 8.0)):
        env = fake_env(4, task=task)
        plain = small_agent(env, horizon=H, contact_force=True, vel_terms=True)
        assert not bool(plain.bal.ready) and plain.step_worth == len(plain.terms) == 10
        agent = small_agent(env, horizon=H, contact_force=True, vel_terms=True, st_task_weights=True)
        assert bool(agent.bal.ready) and agent.step_worth == worth
        torch.testing.assert_close(agent.bal.w, torch.tensor(base + [contact] + vel) / H)
        dist = small_agent(env, horizon=H, st_task_weights=True)  # the contact term on the distance alone
        torch.testing.assert_close(dist.bal.w, torch.tensor(base + [contact / 0.3]) / H)
        both = small_agent(env, horizon=H, contact_force=True, st_task_weights=True, obj_w=2.0, st_contact_w=0.5)
        torch.testing.assert_close(both.bal.w * both.term_scale, torch.tensor([1.0, 2.0, 2.0, 2.0, 4.0, 4.0, contact]) / H)
    door = fake_env(4, task="open_door-feet")
    door.hinged = True
    door.hinge_frames = lambda: HINGES["open_door-feet"][0]
    door.clip = door.clip._replace(obj_joint_pos=torch.zeros(door.L))
    hinged = small_agent(door, horizon=H, contact_force=True, st_task_weights=True)
    assert hinged.step_worth == 11.0
    torch.testing.assert_close(hinged.bal.w, torch.tensor([1.0, 2.0, 2.0, 2.0, 2.0, 0.0, 5.0]) / H)
    with pytest.raises(ValueError, match="st_task_weights"):
        small_agent(fake_env(4), st_task_weights=True, st_late_w=1.0)


def test_supertrack_task_weights_with_task_penalties():
    """--st_task_weights with --st_task_penalties: the terms are in the reward's units, so the penalties cost HDMI's own
    weights (w_pen 1) where the calibrated terms take n / the full tracking score; the terms' weights and a failed step's
    worth are --st_task_weights' unchanged, and the loss is the loss without the penalties plus their mean over the
    imagined steps and rollouts."""
    env = fake_env(8, task="truman")
    kw = dict(horizon=3, contact_force=True, st_task_weights=True)
    plain, pen = small_agent(env, **kw), small_agent(env, **kw, task_penalties=True)
    assert plain.w_pen == 0.0 and plain.penalties == [] and pen.w_pen == 1.0 and len(pen.penalties) > 2
    assert torch.equal(pen.bal.w, plain.bal.w) and pen.step_worth == plain.step_worth == 12.0
    assert small_agent(env, task_penalties=True).w_pen == 7 / 12  # without --st_task_weights: as before
    g = torch.Generator().manual_seed(0)
    E, d, A = torch.rand(3, 8, len(plain.terms), generator=g), torch.zeros(3, 8), torch.zeros(3, 8, NUM_ACTIONS)
    c = torch.rand(3, 8, generator=g)  # the steps' penalty costs (minus HDMI's weighted penalties)
    survive = lambda x: torch.cumprod(1 - x, 0)  # noqa: E731
    base, _ = plain._loss([(E[h], d[h], A[h]) for h in range(3)], survive)
    loss, _ = pen._loss([(E[h], d[h], A[h], c[h]) for h in range(3)], survive)
    torch.testing.assert_close(loss, base + c.mean())


def test_supertrack_task_weights_loss_and_penalty():
    """With --st_task_weights the loss is the weights times the terms' sums over the window, and a failed imagined step adds
    st_fail_w x the full tracking score / H per rollout; the first loss leaves the weights as they are (no calibration)."""
    env = fake_env(8, task="move_suitcase")
    agent = small_agent(env, horizon=3, contact_force=True, st_task_weights=True)
    agent.args.st_fail_w = 2.0  # small_agent's runs have none
    w0 = agent.bal.w.clone()
    E = torch.rand(3, 8, len(agent.terms))
    d = torch.zeros(3, 8)
    d[1, :4] = 1.0  # half the rollouts fail at their second step
    A = torch.zeros(3, 8, NUM_ACTIONS)
    steps = [(E[h], d[h], A[h]) for h in range(3)]
    loss, alive = agent._loss(steps, lambda x: torch.cumprod(1 - x, 0))
    assert torch.equal(agent.bal.w, w0)
    fail = 2.0 * (12.0 / 3) * (1 - alive).sum(0).mean()  # two failed steps in half the rollouts: 2 x 4 x 1
    torch.testing.assert_close(loss, (w0 * E.sum(0).mean(0)).sum() + fail)
    torch.testing.assert_close(fail, torch.tensor(8.0))


def test_supertrack_keypoints_on_the_object():
    """A task whose rewards have keypoint_pos_object_product gives SuperTrack its L1 error as the last term, with the
    reward's slope as its weight; the terms before it stay as they are, and HDMI's tasks have none."""
    import dataclasses

    from ndm_gym.tasks.hdmi_tasks import Term

    env = fake_env(4)
    plain = small_agent(env, contact_force=True, vel_terms=True, st_task_weights=True)
    assert plain.object_idx is None and "keypoint_object" not in plain.terms
    rewards = {g: dict(ts) for g, ts in env.cfg.rewards.items()}
    rewards["tracking"]["on_object"] = Term("keypoint_pos_object_product", 1.0, params={"body_names": (".*_wrist_yaw_link",), "sigma": 0.04})
    env.cfg = dataclasses.replace(env.cfg, rewards=rewards)
    agent = small_agent(env, contact_force=True, vel_terms=True, st_task_weights=True, obj_w=2.0)
    assert agent.terms == plain.terms + ("keypoint_object",) and agent.step_worth == plain.step_worth + 1
    torch.testing.assert_close(agent.bal.w[-1] / agent.bal.w[0], torch.tensor(25.0))
    assert agent.term_scale.tolist() == [1.0] * 4 + [2.0] * 3 + [1.0] * 4
    task = make_task("move_suitcase")
    x = at_reference(task)
    x = x._replace(ref=x.ref._replace(contact=torch.ones_like(x.ref.contact)))
    d = torch.tensor((0.03, 0.0, -0.04), dtype=torch.float64)
    x = with_now(x, obj_pos=x.now.obj_pos + d)
    e0, e1 = plain._errors(x), agent._errors(x)
    assert torch.equal(e1[:, :-1], e0)
    torch.testing.assert_close(e1[:, -1], (d @ x.now.obj_rot).abs().sum(-1))


def test_supertrack_velocity_terms_and_task_penalties():
    """--st_vel_terms appends to SuperTrack's errors the L1 errors of the velocities HDMI's tracking group tracks, against
    CU(n-1)'s reference: its 14 keypoints' linear and angular velocities, its 19 joints' velocities. --st_task_penalties
    appends to the record minus HDMI's loco and feet terms but survival, which the loss adds as their mean over imagined
    steps and rollouts times n / full score, n the tracking terms (LAFAN1's SuperTrack rule; move_suitcase's full score is
    12). The first seven columns stay the default's, and with both off the agent and its record are the default ones. With
    both: --st_obj_w's scale covers the longer list, the new quantities' gradients reach the policy, and a policy update's
    loss is the calibrated tracking terms plus the weighted penalty."""
    from test_hdmi_task import JOINT_REWARD, VEL

    from ndm_gym.algos.hoi_algos import HOISuperTrack
    from ndm_gym.state import CONTROL_DT

    torch.manual_seed(0)
    env = fake_env(4)
    plain, both = small_agent(env), small_agent(env, vel_terms=True, task_penalties=True)
    assert plain.terms == HOISuperTrack.TERMS and plain.vel_idx is None and plain.penalties == [] and plain.bal.w.shape == (7,)
    assert both.terms == HOISuperTrack.TERMS + HOISuperTrack.VEL_TERMS and both.bal.w.shape == (10,) and both.w_pen == 10 / 12
    assert small_agent(env, task_penalties=True).w_pen == 7 / 12
    assert [v.tolist() for v in both.vel_idx] == [VEL, VEL, JOINT_REWARD]
    assert torch.equal(small_agent(env, obj_w=3.0, vel_terms=True).term_scale, torch.tensor([1.0] * 4 + [3.0] * 3 + [1.0] * 3))
    task = make_task("move_suitcase")
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    x = with_now(at_reference(task), body_lin_vel=r(4, 16, 3), body_ang_vel=r(4, 16, 3), joint_vel=r(4, 29))
    feet = torch.zeros(4, 4, 2, 3, dtype=torch.float64)
    feet[..., 2] = 300.0  # a touchdown: the impact force term
    x = x._replace(action_buf=r(4, NUM_ACTIONS, 3), joint_vel_sub=r(4, 2, 29), applied_torque=100 * r(4, 29), feet_force=feet)
    o = task.step(x)
    e0, e1 = plain._errors(x), both._errors(x)
    assert e1.shape == (4, 10) and torch.equal(e1[:, :7], e0)
    now, ref = x.now, x.ref
    torch.testing.assert_close(e1[:, 7], (now.body_lin_vel[:, VEL] - ref.body_lin_vel[:, 0, VEL]).abs().sum(-1).mean(-1))
    torch.testing.assert_close(e1[:, 8], (now.body_ang_vel[:, VEL] - ref.body_ang_vel[:, 0, VEL]).abs().sum(-1).mean(-1))
    torch.testing.assert_close(e1[:, 9], (now.joint_vel[:, JOINT_REWARD] - ref.joint_vel[:, 0, JOINT_REWARD]).abs().mean(-1))
    survival = sum(t.weight for grp in ("loco", "feet") for t in env.cfg.rewards[grp].values() if t.enabled and t.kind == "survival")
    pen = survival - (o.reward[:, 2] + o.reward[:, 3]) / CONTROL_DT
    assert survival == 2.0 and (pen > 0).all()
    torch.testing.assert_close(both._penalties(o), pen)
    args = (torch.zeros(4, NUM_ACTIONS, dtype=torch.float64), torch.zeros(4, dtype=torch.long), torch.zeros(4))
    rec, rec0 = both._record(o, x, *args), plain._record(o, x, *args)
    assert len(rec0) == 3 and len(rec) == 4 and torch.equal(rec[0], e1) and torch.equal(rec[3], both._penalties(o))
    # the new quantities' gradients through the imagined rollout, and a policy update's loss
    torch.nn.init.normal_(both.wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    both.wm_window, both.imag_step, both.imag_start = both._wm_window, both._imag_step, both._imag_start  # eager on CPU
    buf, _ = collect(env, both, 12)
    buf.window_keys = WINDOW_KEYS
    _, steps = both.imagine(both.starts(buf))
    for q in (torch.stack([s[0] for s in steps])[..., 7:], torch.stack([s[3] for s in steps])):
        grads = torch.autograd.grad(q.sum(), list(both.pi.parameters()), retain_graph=True, allow_unused=True)
        assert any(gr is not None and gr.abs().max() > 0 for gr in grads)
    assert both.wm_update(buf) is not None
    both.bal.calibrate(torch.ones(10), torch.ones(10))
    torch.manual_seed(5)
    _, steps = both.imagine(both.starts(buf))
    expected = torch.stack([s[0] for s in steps]).sum(0).mean(0).sum() + 10 / 12 * torch.stack([s[3] for s in steps]).mean()
    torch.manual_seed(5)
    out = both.policy_update(buf)  # st_fail_w and st_reg are 0
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values())
    torch.testing.assert_close(out["pi_loss"], expected.detach())


def test_train_hoi_explore_options(capsys):
    """train_hoi's --st_explore_shift (0: off) with --st_explore_share, --st_explore_tau and --st_explore_dir: either algorithm's
    collection; the share, the correlation time and the direction only with the shift, each in its range."""
    from ndm_gym import train_hoi

    base = ["--algo", "supertrack", "--task", "traverse_door"]
    a = train_hoi.parse_args(base)
    assert a.st_explore_shift == 0 and a.st_explore_share == 0.25 and a.st_explore_tau == 50
    a = train_hoi.parse_args(base + ["--st_explore_shift", "0.3", "--st_explore_share", "0.5", "--st_explore_tau", "25"])
    assert (a.st_explore_shift, a.st_explore_share, a.st_explore_tau) == (0.3, 0.5, 25) and a.st_explore_dir == "random"
    sm = ["--algo", "supermimic", "--task", "traverse_door"]
    a = train_hoi.parse_args(sm + ["--st_explore_shift", "0.3", "--st_explore_dir", "object"])
    assert a.st_explore_shift == 0.3 and a.st_explore_dir == "object"
    assert train_hoi.parse_args(base + ["--st_explore_shift", "0.3", "--st_explore_dir", "object"]).st_explore_dir == "object"
    for argv, msg in ((base + ["--st_explore_share", "0.5"], "needs --st_explore_shift"), (base + ["--st_explore_tau", "20"], "needs --st_explore_shift"),
                      (sm + ["--st_explore_dir", "object"], "needs --st_explore_shift"),
                      (base + ["--st_explore_shift", "-0.1"], "must be >= 0"), (base + ["--st_explore_shift", "0.3", "--st_explore_share", "0"], "(0, 1]"),
                      (base + ["--st_explore_shift", "0.3", "--st_explore_share", "1.5"], "(0, 1]"),
                      (base + ["--st_explore_shift", "0.3", "--st_explore_tau", "0.5"], ">= 1")):  # fmt: skip
        with pytest.raises(SystemExit):
            train_hoi.parse_args(argv)
        assert msg in capsys.readouterr().err, msg


def test_observation_shift_toward_object():
    """ObservationShift with toward_object (--st_explore_dir object): the same random state and so the same offset sizes, gate
    and cap as the random direction, each shift planar and pointed from the reference root towards the object (``toward``)."""
    from ndm_gym.train_hoi import ObservationShift

    N = 400
    toward = torch.randn(N, 3)
    toward[:, 2] = 5.0  # height is not a direction
    ahead = torch.arange(N) < 50
    torch.manual_seed(1)
    rand = ObservationShift(N, 0.3, 0.5, 50.0, "cpu")
    a = [rand.advance(ahead if t > 30 else torch.zeros(N, dtype=torch.bool)) for t in range(60)]
    torch.manual_seed(1)
    obj = ObservationShift(N, 0.3, 0.5, 50.0, "cpu", toward_object=True)
    b = [obj.advance(ahead if t > 30 else torch.zeros(N, dtype=torch.bool), toward) for t in range(60)]
    u = toward[:, :2] / toward[:, :2].norm(dim=-1, keepdim=True)
    for sa, sb in zip(a, b):
        torch.testing.assert_close(sb.norm(dim=-1), sa.norm(dim=-1), atol=1e-6, rtol=1e-6)  # the same sizes
        assert (sb[:, 2] == 0).all() and (sb[N // 2 :] == 0).all()
        on = sb.norm(dim=-1) > 0
        torch.testing.assert_close(sb[on, :2] / sb[on, :2].norm(dim=-1, keepdim=True), u[on], atol=1e-5, rtol=0)  # towards the object


def test_observation_shift():
    """train_hoi's ObservationShift (--st_explore_shift): the first round(share N) environments get a planar offset of the
    given RMS size and correlation time, the others none; the gate opens over 16 steps, closes over 16 while a contact is
    ahead, and an ended episode starts again at zero; ``deviation`` averages the planar distance from the reference root."""
    from types import SimpleNamespace

    from ndm_gym.train_hoi import ObservationShift

    torch.manual_seed(0)
    N, size, tau = 800, 0.3, 50.0
    sh = ObservationShift(N, size, 0.25, tau, "cpu")
    assert sh.n_on == 200
    none = torch.zeros(N, dtype=torch.bool)
    out, raw = [], []
    for _ in range(3000):
        out.append(sh.advance(none))
        raw.append(sh.d.clone())
    out, raw = torch.stack(out), torch.stack(raw)  # (T, N, 3): the shifts, and the offsets before the gate and the cap
    assert (out[:, 200:] == 0).all() and (out[..., 2] == 0).all()
    assert (out[0, :200, :2] != 0).all()  # the first step: a fresh offset at a gate of 1/16
    assert out.norm(dim=-1).max() <= ObservationShift.CAP + 1e-6  # shortened to 0.4 m
    D = raw[500:, :200, :2]
    rms = D.pow(2).sum(-1).mean().sqrt().item()
    assert abs(rms - size) < 0.02, rms
    lag = int(tau)
    corr = ((D[lag:] * D[:-lag]).sum(-1).mean() / D.pow(2).sum(-1).mean()).item()
    assert abs(corr - torch.exp(torch.tensor(-1.0)).item()) < 0.05, corr  # exp(-lag / tau)
    frac = (out[500:, :200, :2].norm(dim=-1) > ObservationShift.CAP - 1e-6).float().mean().item()
    assert abs(frac - torch.exp(torch.tensor(-((ObservationShift.CAP / size) ** 2))).item()) < 0.03, frac  # Rayleigh: P(|d| > cap)
    torch.testing.assert_close(sh.g, torch.ones(N), atol=0, rtol=0)  # opened by 1/16 a step from zero
    ahead = torch.arange(N) < 100  # a contact ahead for the first 100 environments
    for _ in range(16):
        s = sh.advance(ahead)
    assert (s[:100] == 0).all() and (s[100:200, :2] != 0).all()
    torch.testing.assert_close(sh.g[:100], torch.zeros(100), atol=0, rtol=0)
    done = (torch.arange(N) >= 150) & (torch.arange(N) < 175)
    sh.reset(done)
    assert (sh.d[done] == 0).all() and (sh.g[done] == 0).all() and (sh.d[175:200, :2] != 0).all()
    sh.advance(none)
    torch.testing.assert_close(sh.g[done], torch.full((25,), 1 / 16), atol=0, rtol=0)  # the gate reopens from zero
    root = torch.zeros(N, 3)
    root[:200, 0] = 0.4
    x = SimpleNamespace(now=SimpleNamespace(root_pos=root), ref=SimpleNamespace(body_pos=torch.zeros(N, 5, 16, 3)))
    dev, dev0 = sh.deviation(x)
    assert abs(dev.item() - 0.4) < 1e-6 and dev0.item() == 0


def eager(agent):
    """The agent's compiled functions as their eager originals (CPU tests)."""
    agent.wm_window, agent.imag_step, agent.imag_start = agent._wm_window, agent._imag_step, agent._imag_start
    agent.wm_smoothness = agent._wm_smoothness
    if hasattr(agent, "critic"):
        agent.critic_targets, agent.critic_loss = agent._critic_targets, agent._critic_loss
    return agent


def one_step(agent, st, seed: int = 5):
    """One imagined step (``_imag_step``) from the starts ``st``, with its random draws from ``seed``."""
    kp, sc = agent.kp_com_b[st["env"]], agent.obj_scale[st["env"]]
    torch.manual_seed(seed)
    prev, obs0 = agent._imag_start(st, kp, sc, agent.task.draw_noise(push=False))
    obs = {k: obs0[k] for k in agent.groups}
    return agent._imag_step(st["S"], st["So"], obs, st["t"], st["abuf"], st["afilt"], prev, st["count0"], st["ctx"], kp, sc, st["delay"], st["alpha"])


def test_supertrack_reference_replay():
    """--st_ref_replay tau (DiffMimic's demonstration replay): after an imagined step, exactly the rollouts whose keypoints'
    mean distance to CU(n-1)'s reference exceeds tau continue from the reference's state (reference_state: the pelvis's
    pose, its link velocity from the reference's centre-of-mass velocity, every joint clamped as HDMI's reset clamps it,
    the object at rest), with no gradient through it, their soft run lengths and the task's counters restarted and their
    histories filled with it; the others' next inputs are the default step's. The step returns the rollout's HDMIState
    and the reference's (without the contact forces), which imagine mixes into the next prev (mix_states). The record is
    the default step's, then the mask; a policy update reports the replaced fraction. 0 (and a run from before the
    option) is the default code path."""
    from ndm_gym.algos.hoi_algos import mix_states
    from ndm_gym.tasks.hdmi import HDMIState

    torch.manual_seed(0)
    env = fake_env(4)
    plain = eager(small_agent(env, B=16))
    assert plain.replay == 0 and eager(small_agent(env, B=16, st_ref_replay=0.0)).replay == 0
    torch.nn.init.normal_(plain.wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    buf, _ = collect(env, plain, 12)
    buf.window_keys = WINDOW_KEYS
    torch.manual_seed(3)
    st = plain.starts(buf)
    out0 = one_step(plain, st)
    f = st["t"].clamp(max=env.L - 1)
    dist = (out0[4].body_pos - env.clip.body_pos[f]).norm(dim=-1).mean(-1).detach()
    tau = float(dist.median())
    rep = eager(small_agent(env, B=16, st_ref_replay=tau))
    rep.wm.load_state_dict(plain.wm.state_dict()), rep.pi.load_state_dict(plain.pi.state_dict())
    torch.manual_seed(3)
    st = rep.starts(buf)
    out1 = one_step(rep, st)
    hit = out1[7][-1]
    assert torch.equal(hit, dist > tau) and 0 < int(hit.sum()) < 16
    assert len(out1[7]) == len(out0[7]) + 1 and all(torch.equal(a, b) for a, b in zip(out1[7][:-1], out0[7]))  # the step's losses
    kp = env.kp_com_b[st["env"]]
    Sr, Sor = rep.reference_state(st["t"], kp)
    keep = ~hit
    for x, y, r in zip(out1[0] + out1[1], out0[0] + out0[1], Sr + Sor):
        assert torch.equal(x[keep], y[keep]) and torch.equal(x[hit], r[hit])
    for g in rep.groups:  # the command group is the reference's alone; the others observe the replaced state
        assert torch.equal(out1[5][g][keep], out0[5][g][keep]) and torch.equal(out1[5][g][hit], out0[5][g][hit]) == (g == "command")
    assert torch.equal(out1[6][keep], out0[6][keep]) and (out1[6][hit] == 0).all()
    assert (rep.task.term_count[hit] == 0).all()
    # the reference state: the pelvis's centre-of-mass velocity is the reference's, the joints clamped, the object at rest
    rollout, ref = out1[4]
    assert all(torch.equal(a, b) for a, b in zip(rollout, out0[4]) if a is not None) and ref.eef_force is None
    now_r = rep.imag.state(Sr, Sor, rollout.eef_force, st["ctx"], kp, env.obj_scale[st["env"]])
    torch.testing.assert_close(now_r.body_lin_vel[:, 0], env.clip.body_lin_vel[f, 0])
    assert torch.equal(Sr[4], env.ref_joint_pos_all[f].clamp(-2.5, 2.0)) and torch.equal(Sr[5], env.ref_joint_vel_all[f].clamp(-30.0, 30.0))
    assert (Sr[4] == 2.0).any() and (Sr[5] == -30.0).any() and torch.equal(Sor[2], torch.zeros(16, 3))
    nxt = mix_states(hit, rollout, ref)  # the next step's prev
    assert isinstance(nxt, HDMIState) and nxt.eef_force is rollout.eef_force
    assert torch.equal(nxt.body_pos[hit], now_r.body_pos[hit]) and torch.equal(nxt.body_pos[keep], rollout.body_pos[keep])
    ang = rep.task.ang_vel_priv[hit]  # the histories filled with the replaced state, as HDMI's reset fills them
    assert torch.equal(ang, ang[:, :1].expand_as(ang))
    # no gradient through a replaced state; the others' reach the policy
    params = list(rep.pi.parameters())
    for rows, live in ((hit, False), (keep, True)):
        grads = torch.autograd.grad(out1[0][0][rows].sum(), params, retain_graph=True, allow_unused=True)
        assert any(g is not None and g.abs().max() > 0 for g in grads) == live
    assert rep.wm_update(buf) is not None
    out = rep.policy_update(buf)
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values()) and 0 <= float(out["replay_frac"]) <= 1


def replay_finite(agent, buf, frac: float):
    """With the agent's --st_ref_replay: more than ``frac`` of the rollouts are replaced after the imagined steps, the
    losses and their gradients to the policy are finite, and a policy update is not skipped."""
    torch.manual_seed(3)
    _, steps = agent.imagine(agent.starts(buf))
    hit = torch.stack([s[-1] for s in steps]).float()
    assert float(hit.mean()) > frac, float(hit.mean())
    E, p = torch.stack([s[0] for s in steps]), torch.stack([s[1] for s in steps])
    assert bool(torch.isfinite(E).all()) and bool(torch.isfinite(p).all())
    grads = torch.autograd.grad(E.sum() + p.sum(), list(agent.pi.parameters()), allow_unused=True)  # one backward: a compiled one may not be retained
    assert all(g is None or bool(torch.isfinite(g).all()) for g in grads)
    out = agent.policy_update(buf)
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values()) and float(out["replay_frac"]) > frac


@pytest.mark.parametrize("priv_obs", [False, True])
def test_supertrack_reference_replay_most_rollouts(priv_obs):
    """--st_ref_replay with a threshold that replaces nearly every rollout after every imagined step, with and without
    --priv_obs (whose privileged group observes the replaced state and the step before it): finite losses, gradients and
    policy update (replay_finite)."""
    torch.manual_seed(0)
    env = fake_env(4)
    agent = eager(small_agent(env, B=16, horizon=4, contact_force=True, priv_obs=priv_obs, st_ref_replay=1e-3))
    agent.args.st_fail_w = 5.0  # imag02's failure penalty
    torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    buf, _ = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    assert agent.wm_update(buf) is not None
    replay_finite(agent, buf, 0.9)


@pytest.mark.slow
@pytest.mark.parametrize("priv_obs", [False, True])
def test_supertrack_reference_replay_compiled(priv_obs):
    """The imagination step compiled as in training (Inductor, on the CPU here) with --st_ref_replay replacing most
    rollouts, with and without --priv_obs: finite losses, gradients and policy update (replay_finite), and without random
    draws the compiled step's policy gradient is the eager step's. With the mixed next prev an output of the step's graph
    (before mix_states), Inductor's backward was non-finite here from the first update, as in training on GPUs."""
    from ndm_gym.algos.common import set_requires_grad

    torch.manual_seed(0)
    env = fake_env(4, task="move_stool-climb")
    agent = small_agent(env, B=16, horizon=4, contact_force=True, priv_obs=priv_obs, st_ref_replay=0.2)
    agent.args.st_fail_w = 5.0  # imag02's failure penalty
    agent.wm_window, agent.imag_start = agent._wm_window, agent._imag_start  # the imagination step stays compiled
    torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)
    buf, _ = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    assert agent.wm_update(buf) is not None
    replay_finite(agent, buf, 0.5)
    agent.imag_noise, agent.task.noise = 0.0, False  # no random draws: the compiled and the eager step compute the same
    grads, compiled = [], agent.imag_step
    for step in (compiled, agent._imag_step):
        agent.imag_step = step
        torch.manual_seed(3)
        st = agent.starts(buf)
        set_requires_grad(agent.wm, False)
        _, steps = agent.imagine(st)
        loss = torch.stack([s[0] for s in steps]).sum() + torch.stack([s[1] for s in steps]).sum()
        grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(agent.pi.parameters()))]))
        set_requires_grad(agent.wm, True)
    assert bool(torch.isfinite(grads[0]).all()) and float(grads[1].abs().max()) > 0
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-3, atol=1e-4 * float(grads[1].abs().max()))


def test_supertrack_late_weights():
    """--st_late_w w (LAFAN1's): the tracking terms of imagined step h weigh 1 + w h / (H - 1) before the calibration; 0
    (and a run from before the option) is the default."""
    torch.manual_seed(0)
    env = fake_env(4)
    plain, late = eager(small_agent(env, horizon=3)), eager(small_agent(env, horizon=3, st_late_w=2.0))
    assert plain.late is None and torch.equal(late.late, torch.tensor([1.0, 2.0, 3.0]))
    torch.nn.init.normal_(late.wm.net[-1].weight, std=0.05)
    buf, _ = collect(env, late, 12)
    buf.window_keys = WINDOW_KEYS
    late.bal.calibrate(torch.ones(7), torch.ones(7))
    torch.manual_seed(5)
    _, steps = late.imagine(late.starts(buf))
    expected = (torch.stack([s[0] for s in steps]) * late.late[:, None, None]).sum(0).mean(0).sum()
    torch.manual_seed(5)
    out = late.policy_update(buf)  # st_fail_w and st_reg are 0
    assert out.pop("skipped") is False
    torch.testing.assert_close(out["pi_loss"], expected.detach())


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_pi_rollout_clip(algo, monkeypatch):
    """--pi_rollout_clip k (LAFAN1's, either algorithm): 0 (and a run from before the option) and a cap no rollout reaches
    are the default update bit for bit; with k = 1 the policy gradient is sum_b w_b G_b, every rollout's part G_b its own
    vector-Jacobian product through the policy and w_b = min(1, k median / size_b), size_b the norm over the horizon of
    the gradient that reached the policy's output; the loss is unchanged; k < 0 is refused."""
    from ndm_gym.algos import hoi_algos
    from ndm_gym.algos.common import set_lr

    clip, seen = hoi_algos.clip_rollout_output_grads, []

    def spy(rerun, outs, k):
        seen.append((rerun, torch.stack([t.grad.clone() for t in outs])))
        return clip(rerun, outs, k)

    monkeypatch.setattr(hoi_algos, "clip_rollout_output_grads", spy)
    env = fake_env(4)
    out, grads = {}, {}
    for k in (None, 0.0, 1e9, 1.0):
        torch.manual_seed(0)
        agent = eager(small_agent(env, algo, B=16, **({} if k is None else {"pi_rollout_clip": k})))
        torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)
        buf, _ = collect(env, agent, 12)
        buf.window_keys = WINDOW_KEYS
        for o in agent.optimizers:
            set_lr(o, 0.0)
        params = list(agent.pi.parameters())
        raw = [None] * len(params)
        for i, p in enumerate(params):  # the gradient before the update's norm clipping
            p.register_post_accumulate_grad_hook(lambda p, i=i: raw.__setitem__(i, p.grad.detach().clone()))
        torch.manual_seed(2)
        out[k] = agent.policy_update(buf)
        grads[k] = torch.cat([g.flatten() for g in raw])
    assert len(seen) == 2  # only k = 1e9 and k = 1 tap the policy's output
    for k in (0.0, 1e9):
        assert torch.equal(grads[k], grads[None]) and all(torch.equal(out[k][n], out[None][n]) for n in out[None] if n != "skipped")
    assert torch.equal(out[1.0]["pi_loss"], out[None]["pi_loss"])  # the same forward pass
    rerun, A = seen[1]  # (H, B, 23)
    size = A.square().sum((0, 2)).sqrt()
    w = torch.clamp(size[size > 0].median() / size.clamp_min(1e-30), max=1.0)
    assert 0 < int((w < 1).sum()) < len(w)
    expect = 0
    for b in range(A.shape[1]):
        with torch.enable_grad():
            parts = torch.autograd.grad(rerun(torch.tensor([b])), params, A[:, b])
        expect = expect + w[b] * torch.cat([x.flatten() for x in parts])
    torch.testing.assert_close(grads[1.0], expect, rtol=1e-4, atol=1e-6 * float(expect.abs().max()))
    with pytest.raises(ValueError, match="pi_rollout_clip"):
        small_agent(env, algo, pi_rollout_clip=-1.0)


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_world_model_input_noise_and_smoothness(algo):
    """LAFAN1's --wm_input_noise (noise on the model's normalized inputs while fitting) and --wm_smooth_w (the mean
    squared directional derivative of its network at the windows' first inputs, those the window loss keeps, against
    central differences in float64) for either algorithm; 0 (and a run from before them) is the default fit bit for bit
    without a random draw; the penalty changes the parameters' update but not the reported fit loss; a step below 0.01 is
    refused."""
    import copy

    from ndm_gym.state import unflatten_state

    torch.manual_seed(0)
    env = fake_env(4)
    plain = eager(small_agent(env, algo, B=16))
    torch.nn.init.normal_(plain.wm.net[-1].weight, std=0.05)
    buf, _ = collect(env, plain, 12)
    buf.window_keys = WINDOW_KEYS
    agents = {"plain": plain}
    for key, kw in {"zero": dict(wm_input_noise=0.0, wm_smooth_w=0.0, wm_smooth_eps=0.1, wm_smooth_dirs=1), "noise": dict(wm_input_noise=0.3),
                    "smooth": dict(wm_smooth_w=1.0, wm_smooth_eps=1e-2, wm_smooth_dirs=3)}.items():  # fmt: skip
        agents[key] = eager(small_agent(env, algo, B=16, **kw))
        agents[key].wm.load_state_dict(plain.wm.state_dict())
    torch.manual_seed(1)
    w = buf.sample_windows(16, 4)
    w["bad"][:3, 0] = True  # windows whose first step the guard flagged: left out of the penalty as of the loss
    losses, rng = {}, {}
    for key, a in agents.items():
        torch.manual_seed(2)
        losses[key], rng[key] = a._wm_window(w), torch.get_rng_state()
    assert torch.equal(losses["zero"], losses["plain"]) and torch.equal(rng["zero"], rng["plain"])
    assert not torch.equal(losses["noise"], losses["plain"]) and torch.equal(losses["smooth"], losses["plain"])
    sm = agents["smooth"]
    torch.manual_seed(5)
    pen = sm._wm_smoothness(w)
    torch.manual_seed(5)  # the same directions
    x = sm.wm.in_norm(sm.wm.inputs(unflatten_state(w["s"][:, 0]), sm.obj(w["o"][:, 0]), w["u"][:, 0], w["ctx"][:, 0])).detach().double()
    u = torch.randn((3,) + x.shape, dtype=torch.float32).double()
    u = u / u.norm(dim=-1, keepdim=True)
    net, h = copy.deepcopy(sm.wm.net).double(), 1e-4
    ju = torch.stack([(net(x + h * ui) - net(x - h * ui)) / (2 * h) for ui in u])[:, 3:]
    torch.testing.assert_close(pen.double(), (ju**2).sum(-1).mean(), rtol=2e-2, atol=0)
    fits, params = {}, {}
    for key in ("plain", "smooth"):
        a = agents[key]
        torch.manual_seed(7)
        fits[key] = a.wm_update(buf)
        params[key] = [p.detach().clone() for p in a.wm.parameters()]
    assert torch.equal(fits["smooth"], fits["plain"]) and any(not torch.equal(p, q) for p, q in zip(params["smooth"], params["plain"]))
    with pytest.raises(ValueError, match="wm_smooth_eps"):
        small_agent(env, algo, wm_smooth_w=1.0, wm_smooth_eps=1e-3, wm_smooth_dirs=1)


@pytest.mark.parametrize("algo", ["supertrack", "supermimic"])
def test_privileged_observations(algo):
    """--priv_obs: the policy also reads HDMI's privileged group (either algorithm), through an encoder of it and the
    object group as HDMI's PPO teacher's, in imagination as in collection; its normalizer is fit with the others; a
    policy update's gradient reaches the encoder. Without the option the policy has no such parts."""
    from ndm_gym.policies.hoi_policy import PRIV_FEATURES

    torch.manual_seed(0)
    env = fake_env(4)
    plain = small_agent(env, algo, B=16)
    assert plain.groups == ("command", "policy", "object") and not hasattr(plain.pi, "priv_enc")
    agent = small_agent(env, algo, B=16, priv_obs=True)
    assert agent.groups == ("command", "policy", "object", "priv") and agent.pi.priv_enc[-1].out_features == PRIV_FEATURES
    from ndm_gym.algos.ppo_hoi import make_mlp

    dims = agent.task.obs_dims
    teacher = torch.nn.Sequential(*make_mlp(dims["priv"] + dims["object"], (PRIV_FEATURES,)), torch.nn.Linear(PRIV_FEATURES, PRIV_FEATURES))
    shape = lambda net: [(type(m), tuple(p.shape for p in m.parameters())) for m in net]  # noqa: E731
    assert shape(agent.pi.priv_enc) == shape(teacher)  # HDMI's teacher encoder, layer by layer
    torch.nn.init.normal_(agent.wm.net[-1].weight, std=0.05)  # zero at initialization: the imagined states would not depend on the actions
    agent.wm_window, agent.imag_step, agent.imag_start = agent._wm_window, agent._imag_step, agent._imag_start  # eager on CPU
    agent.pi_norm_update = agent._pi_norm_update
    if algo == "supermimic":
        agent.critic_targets, agent.critic_loss = agent._critic_targets, agent._critic_loss
    buf, seen = collect(env, agent, 12)
    buf.window_keys = WINDOW_KEYS
    obs = {k: seen[3][k] for k in agent.groups}
    agent.update_pi_norms(obs)
    assert float(agent.pi.priv_norm.count) == 4 and float(agent.pi.command_norm.count) == 4
    assert agent.act(obs, env.t).shape == (4, NUM_ACTIONS)
    st = agent.starts(buf)
    obs0, steps = agent.imagine(st)
    assert "priv" in obs0 and obs0["priv"].shape == (16, agent.task.obs_dims["priv"])
    out = agent.policy_update(buf)
    assert out.pop("skipped") is False and all(torch.isfinite(v) for v in out.values())
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in agent.pi.priv_enc.parameters())


@pytest.mark.skipif(importlib.util.find_spec("isaaclab") is None, reason="train_hoi imports Isaac Lab's launcher")
def test_train_hoi_refuses_the_options_it_does_not_implement():
    """Every argument of ndm_gym.train is either implemented by train_hoi or refused unless at its default."""
    from ndm_gym import train_hoi
    from ndm_gym.train import add_train_args

    p = argparse.ArgumentParser()
    add_train_args(p)
    actions = {a.dest: a for a in p._actions if a.dest != "help"}
    implemented = {"algo", "st_reg", "st_imag_noise", "st_fail_w", "num_envs", "iterations", "buffer_steps", "utd", "horizon", "wm_window",
                   "wm_hidden", "wm_act", "wm_no_ln", "wm_backbone", "rf_dim", "rf_layers", "rf_heads", "rf_registers", "wm_batches", "wm_batch",
                   "pi_batch", "lr", "wm_lr", "gamma", "lam", "action_noise", "critic_epochs", "critic_minibatches", "warmup_steps",
                   "wm_only_iters", "lr_decay_iters", "lr_decay_hours", "ckpt_every", "max_hours", "ckpt_hours", "log_every", "log_dir", "seed",
                   "resume", "amp", "st_late_w", "pi_rollout_clip", "wm_input_noise", "wm_smooth_w", "wm_smooth_eps", "wm_smooth_dirs",
                   "bptt_decay"}  # fmt: skip
    refused = set(train_hoi.UNSUPPORTED) | {"clips"}
    assert len(train_hoi.UNSUPPORTED) == 38 and not implemented & refused and implemented | refused == set(actions)
    base = ["--algo", "supertrack", "--task", "move_suitcase"]
    assert not train_hoi.parse_args(base).st_contact_force and train_hoi.parse_args(base + ["--st_contact_force"]).st_contact_force
    for extra in (["--st_contact_force"], ["--st_obj_w", "3"], ["--st_obj_imag_noise", "0.1"], ["--st_vel_terms"], ["--st_task_penalties"],
                  ["--st_late_w", "1"], ["--st_ref_replay", "0.4"], ["--st_contact_w", "3"], ["--st_task_weights"],
                  ["--st_contact_force", "--st_contact_all"], ["--st_contact_force", "--st_contact_lead", "16"], ["--st_obj_tail", "8"]):  # fmt: skip
        with pytest.raises(SystemExit):
            train_hoi.parse_args(["--algo", "supermimic", "--task", "move_suitcase"] + extra)
    assert train_hoi.parse_args(base + ["--st_task_weights", "--st_vel_terms", "--st_obj_w", "2"]).st_task_weights
    with pytest.raises(SystemExit):  # it sets the terms' weights itself
        train_hoi.parse_args(base + ["--st_task_weights", "--st_late_w", "1"])
    a = train_hoi.parse_args(["--algo", "supertrack", "--task", "truman", "--st_task_weights", "--st_task_penalties"])
    assert a.st_task_weights and a.st_task_penalties
    assert train_hoi.parse_args(base).st_contact_w == 1 and train_hoi.parse_args(base + ["--st_contact_w", "3"]).st_contact_w == 3
    assert not train_hoi.parse_args(base).st_contact_all and train_hoi.parse_args(base + ["--st_contact_force", "--st_contact_all"]).st_contact_all
    with pytest.raises(SystemExit):  # the option sets --st_contact_force's term
        train_hoi.parse_args(base + ["--st_contact_all"])
    assert train_hoi.parse_args(base).st_contact_lead == 0 and train_hoi.parse_args(base + ["--st_contact_force", "--st_contact_lead", "16"]).st_contact_lead == 16
    assert train_hoi.parse_args(base).st_obj_tail == 0 and train_hoi.parse_args(base + ["--st_obj_tail", "128"]).st_obj_tail == 128
    with pytest.raises(SystemExit):  # no negative tail
        train_hoi.parse_args(base + ["--st_obj_tail", "-1"])
    for extra in (["--st_contact_lead", "16"], ["--st_contact_force", "--st_contact_lead", "5"]):  # its term, and the reference's frames
        with pytest.raises(SystemExit):
            train_hoi.parse_args(base + extra)
    sm = ["--algo", "supermimic", "--task", "traverse_door"]  # the training reward's contact term: supermimic's option
    assert train_hoi.parse_args(sm).rew_contact_w == 1 and train_hoi.parse_args(sm + ["--rew_contact_w", "8"]).rew_contact_w == 8
    for bad in (base + ["--rew_contact_w", "2"], sm + ["--rew_contact_w", "0"]):  # supermimic's, and positive
        with pytest.raises(SystemExit):
            train_hoi.parse_args(bad)
    a = train_hoi.parse_args(base + ["--st_obj_w", "3", "--st_obj_imag_noise", "0.1"])
    assert a.st_obj_w == 3 and a.st_obj_imag_noise == 0.1 and not a.st_vel_terms and not a.st_task_penalties and a.st_ref_replay == 0
    a = train_hoi.parse_args(base + ["--st_vel_terms", "--st_task_penalties", "--st_ref_replay", "0.4", "--st_late_w", "1"])
    assert a.st_vel_terms and a.st_task_penalties and a.st_ref_replay == 0.4 and a.st_late_w == 1
    assert not a.priv_obs and train_hoi.parse_args(base + ["--priv_obs"]).priv_obs
    assert a.wm_obj_rel_w == 0 and train_hoi.parse_args(base + ["--wm_obj_rel_w", "0.3"]).wm_obj_rel_w == 0.3  # both algorithms' option
    assert train_hoi.parse_args(["--algo", "supermimic", "--task", "move_suitcase", "--wm_obj_rel_w", "1"]).wm_obj_rel_w == 1
    with pytest.raises(SystemExit):
        train_hoi.parse_args(base + ["--wm_obj_rel_w", "-0.1"])
    assert train_hoi.parse_args(["--algo", "supermimic", "--task", "move_suitcase", "--priv_obs"]).priv_obs
    sm = ["--algo", "supermimic", "--task", "move_suitcase"]
    a = train_hoi.parse_args(sm + ["--pi_rollout_clip", "3", "--wm_input_noise", "0.1", "--wm_smooth_w", "1"])  # both algorithms' options
    assert a.pi_rollout_clip == 3 and a.wm_input_noise == 0.1 and a.wm_smooth_w == 1
    assert train_hoi.parse_args(sm).bptt_decay == 1 and train_hoi.parse_args(sm + ["--bptt_decay", "0.95"]).bptt_decay == 0.95  # both algorithms'
    assert train_hoi.parse_args(base + ["--bptt_decay", "0.95"]).bptt_decay == 0.95
    for bad in (["--st_obj_w", "0"], ["--st_obj_imag_noise", "-1"], ["--st_ref_replay", "-0.1"], ["--st_contact_w", "0"], ["--bptt_decay", "0"],
                ["--bptt_decay", "1.5"]):  # fmt: skip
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


HAVE_SIM = torch.cuda.is_available() and importlib.util.find_spec("isaaclab") is not None


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
def test_train_hoi_gpu_smoke(tmp_path):
    """SuperTrack on move_suitcase with 64 envs: four iterations with a checkpoint at a training time (--ckpt_hours) and
    the learning rate decayed over a fraction of a second (--lr_decay_hours); a new run in the same directory is refused;
    the resumed run continues the log without a second header, from last.pt (optimizers and loss weights included)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log = tmp_path / "run"
    cmd = [sys.executable, "-m", "ndm_gym.train_hoi", "--task", "move_suitcase", "--algo", "supertrack", "--num_envs", "64", "--pi_batch", "256",
           "--wm_batch", "256", "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "2", "--ckpt_every", "4", "--lr_decay_hours", "1e-4",
           "--log_dir", str(log)]  # fmt: skip
    run = lambda *a: subprocess.run(cmd + list(a), cwd=repo, capture_output=True, text=True, timeout=1800)  # noqa: E731
    r = run("--iterations", "4", "--ckpt_hours", "1e-6")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "checkpoint at 1e-06 h of training: it 1" in r.stdout
    rows = list(csv.DictReader(open(log / "train_log.csv")))
    assert [int(x["iteration"]) for x in rows] == [2, 4] and rows[0]["nonfinite_envs"] == "0" and rows[1]["pi_skipped"] == "0"
    assert rows[1]["v_loss"] == "" and rows[1]["imag_r"] == "" and float(rows[1]["lr"]) == pytest.approx(0.03 * 2e-4)  # decayed to its floor
    ck = torch.load(log / "last.pt", map_location="cpu", weights_only=False)
    assert {"wm", "pi", "opt_wm", "opt_pi", "bal", "iteration"} <= set(ck) and ck["iteration"] == 4 and bool(ck["bal"]["ready"])
    assert (log / "ckpt_000001.pt").exists() and (log / "ckpt_000004.pt").exists()
    r = run("--iterations", "6")
    assert r.returncode != 0 and "--resume" in r.stderr
    r = run("--iterations", "6", "--resume", str(log / "last.pt"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    lines = (log / "train_log.csv").read_text().strip().splitlines()
    assert sum(x.startswith("iteration,") for x in lines) == 1 and [x.split(",")[0] for x in lines[1:]] == ["2", "4", "6"]
    assert torch.load(log / "last.pt", map_location="cpu", weights_only=False)["iteration"] == 6
