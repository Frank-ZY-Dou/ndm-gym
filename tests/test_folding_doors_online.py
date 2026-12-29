"""The online comparison: conditions, start, replay, exploration, stopping rule, selection and the final test."""

import csv
import json
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

if sys.platform == "win32":
    pytest.skip("NDM algorithms require POSIX signals", allow_module_level=True)

from benchmarks.folding_doors import conditions, online, online_study, panda, train_drawer, train_trifold

FIXTURES, METHODS = ["drawer", "trifold"], ["supertrack", "supermimic"]
# sha256 of the 20 validation conditions of each fixture, as a run records them
VALIDATION = {
    "drawer": "03d67fa02ae38f8501e6121e51e4af27340e95eb54eec90d590b9e7c89a55ae5",
    "trifold": "71ebf14d7629bbb87e37ca6569aa5ac73b5d3ea4766f9ecdfd4e9692588c5780",
}
needs_panda = pytest.mark.skipif(not (panda.CACHE / "panda.xml").exists(), reason="Run python -m benchmarks.folding_doors.panda")


@pytest.fixture(scope="module")
def demos():
    """Each fixture's demonstration, made once."""
    return {name: online.demonstration(name, make()) for name, make in conditions.ENVS.items()}


def small(**changes):
    return online.Budget(**(dict(cap=16, interval=8, every=4, batch=6, target=2, start=(3, 4, 2)) | changes))


def equal(a, b):
    """Every tensor, number and name of two nested states."""
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(equal, a, b))
    return a == b


@needs_panda
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name, transitions", [("drawer", 113), ("trifold", 200)])
def test_start_is_the_pilots_own_training(demos, name, transitions, method):
    """At zero transitions the run holds the pilot's networks and optimizers, in every digit."""
    pilot, _, _, _ = train_drawer.train(demos[name], method, 5, "cpu", 6, 7, 5, task_cls=online.TASKS[name])
    algo, replay, _ = online.begin(name, demos[name], method, 5, True, 1e-5, small(start=(6, 7, 5), batch=64))
    ours, theirs = algo.state_dict(), pilot.state_dict()
    for key in ("task_identity", "reference_actions"):  # the reference is now held at its last state
        ours.pop(key), theirs.pop(key)
    assert equal(ours, theirs)
    assert replay.size == transitions and replay.windows == transitions - 3
    assert algo.task.frames == 505 and algo.reference_actions.shape == (504, 8) and not algo.reference_actions.any()
    assert torch.equal(algo.task.q[: transitions + 1], pilot.task.q) and (algo.task.q[transitions:] == pilot.task.q[-1]).all()


@needs_panda
def test_without_imitation_the_policy_first_holds_still(demos):
    algo, _, _ = online.begin("drawer", demos["drawer"], "supertrack", 0, False, 3e-5, small(start=(1, 50, 0)))
    q = algo.task.q
    with torch.no_grad():
        assert not algo.pi(q[:-1], q[1:], algo.reference_actions).any()
    assert [group["lr"] for group in algo.opt_pi.param_groups] == [3e-5]
    assert [group["lr"] for group in algo.opt_wm.param_groups] == [1e-3]


def test_replay_windows_stay_in_one_episode():
    """Episodes of 5, 3 and 6 transitions leave windows of four at 0, 1, 8, 9 and 10."""
    replay = online.Replay(20, 4)
    for episode, length in enumerate((5, 3, 6)):
        for frame in range(length):
            x = torch.full((10,), 100.0 * episode + frame)
            replay.add(x, -x, x[:8] + 0.5, x + 1, -x - 1, x[:8] - 1, frame)
    assert replay.size == 14 and replay.starts[: replay.windows].tolist() == [0, 1, 8, 9, 10]
    q, v, ctrl, frame, previous = replay.sample(400, torch.Generator().manual_seed(0))
    assert q.shape == v.shape == (5, 400, 10) and ctrl.shape == (4, 400, 8)
    first = q[0, :, 0]
    assert set(first.tolist()) == {0.0, 1.0, 200.0, 201.0, 202.0}
    steps = torch.arange(5.0)[:, None]
    assert torch.equal(q[..., 0], first + steps) and torch.equal(v, -q) and torch.equal(ctrl[..., 7], first + steps[:4] + 0.5)
    assert torch.equal(frame, (first % 100).long()) and torch.equal(previous[:, 0], first - 1)


@needs_panda
@pytest.mark.parametrize("name", FIXTURES)
def test_recorded_velocity(demos, name):
    """The default is the pilot's demonstration. With the mean velocity, moving by the new velocity gives the recorded position."""
    data = demos[name]
    pilot = (train_drawer if name == "drawer" else train_trifold).prepare(conditions.ENVS[name]())
    assert equal(data["states"], pilot["states"]) and equal(data["ctrl"], pilot["ctrl"])
    mean = online.demonstration(name, conditions.ENVS[name](), "mean")
    (q, v), (q_mean, v_mean) = (x["states"].double().split(10, -1) for x in (data, mean))
    assert torch.equal(q, q_mean) and torch.equal(v[0], v_mean[0]) and equal(data["ctrl"], mean["ctrl"])
    assert (q[1:] - q[:-1] - 0.02 * v_mean[1:]).abs().max() < 1e-8
    assert (q[1:] - q[:-1] - 0.02 * v[1:]).abs().max() > 1e-4


@needs_panda
@pytest.mark.parametrize("name", FIXTURES)
def test_training_world_follows_the_pilots_simulation(demos, name):
    """The demonstration's controls give its states again. The episode ends when the fixture has been open for 0.5 s."""
    data, world = demos[name], online.World(name)
    states = [world.reset()]
    for step, target in enumerate(data["ctrl"].double().numpy(), 1):
        state, done, success = world.step(target)
        states.append(state)
        assert done == success
        if done:
            break
    np.testing.assert_allclose(np.stack(states), data["states"][: step + 1], atol=1e-4)
    opening, target = (data["states"][:, 9], 0.18) if name == "drawer" else (torch.tensor(data["widths"]), 0.9 * train_trifold.MAX_GAP)
    first = int((opening >= target).int().argmax())
    assert step - first in (24, 25)


@needs_panda
@pytest.mark.parametrize("name, method, rail", [("drawer", "supertrack", 2.0), ("trifold", "supermimic", 4.0)])
def test_validation_is_the_pilots_evaluation(demos, name, method, rail):
    """At the pilot's mass and one of its rail settings, over a whole 10 s episode with the goal held after the reference."""
    data, env = demos[name], conditions.ENVS[name]()
    pilot, _, _, _ = train_drawer.train(data, method, 1, "cpu", 3, 4, 2, task_cls=online.TASKS[name])
    algo, _, _ = online.begin(name, data, method, 1, True, 1e-5, small(batch=64))
    widths = list(map(float, data["widths"])) if name == "trifold" else None
    expected = train_trifold.evaluate(env, pilot, widths, rail) if widths else train_drawer.evaluate(env, pilot, rail)
    (row,) = online.assess(name, env, algo, online.held_widths(data), [{"mass": 1.0, "rail": rail}])
    assert row.pop("condition") == 0 and (row.pop("mass"), row.pop("rail")) == (1.0, rail) and row["samples"] == 500
    expected["opening_cm"] = expected.pop("gap_cm" if widths else "travel_cm")
    assert expected.pop("damping" if widths else "friction_N") == rail
    assert row == expected
    (heavy,) = online.assess(name, env, algo, online.held_widths(data), [{"mass": 2.0, "rail": rail}])
    assert heavy["rmse_cm"] != row["rmse_cm"]


@needs_panda
@pytest.mark.parametrize("velocity", ["end", "mean"])
def test_exploration_is_the_same_for_both_methods(demos, velocity):
    """501 transitions hold at least one whole episode: the live policy plus the given noise, on conditions of the run's own stream."""
    first = []
    for method, imitation in (("supertrack", True), ("supermimic", False)):
        world = online.World("drawer")
        algo, _, _ = online.begin("drawer", demos["drawer"], method, 2, imitation, 1e-5, small())
        log = dict(episodes=0, opened=0, contact_samples=0)
        source, drawn = online.transitions(world, algo, 2, 0.02, velocity, log), []
        noise, previous, last = np.random.default_rng([2, 2]).standard_normal((501, 8)), None, None
        for k in range(501):
            q, v, target, q1, v1, before, frame = next(source)
            if frame == 0:
                m = world.env.model
                drawn.append((m.body("drawer").mass[0] / 1.75, m.dof_frictionloss[m.joint("slide").dofadr[0]]))
                assert not before.any()
            else:
                assert torch.equal(before, previous) and torch.equal(q, last[0]) and torch.equal(v, last[1])
            with torch.no_grad():
                action = algo.pi(q, algo.task.q[frame + 1], torch.zeros(8)) + torch.tensor(0.02 * noise[k], dtype=torch.float32)
            previous, last = action.clamp(-1, 1), (q1, v1)
            assert torch.equal(target, algo.task.setpoint(previous))
            if velocity == "mean":
                assert (q1.double() - q.double() - 0.02 * v1.double()).abs().max() < 3e-7  # float32 at 2 rad
        assert log["episodes"] >= 1 and len(drawn) == log["episodes"] + (not world.env.done)
        source.close()
        assert world.env.model.body("drawer").mass[0] == 1.75
        first.append(drawn[0])
    own = np.random.default_rng([2, 1])
    mass, rail = (float(f"{np.exp(own.uniform(np.log(0.5), np.log(2.0))):.4g}") for _ in range(2))
    assert first[0] == first[1] == pytest.approx((mass, rail))


@needs_panda
def test_explored_action_is_clipped(demos):
    """The untrained policy's output is zero, so the noise alone is the action."""
    algo, _, _ = online.begin("drawer", demos["drawer"], "supertrack", 2, False, 1e-5, small(start=(0, 0, 0)))
    source = online.transitions(online.World("drawer"), algo, 2, 1.5, "end", dict(episodes=0, opened=0, contact_samples=0))
    noise = 1.5 * np.random.default_rng([2, 2]).standard_normal((10, 8))
    assert (abs(noise) > 1).any() and (abs(noise) < 1).any()
    for k in range(10):
        action = torch.tensor(noise[k].clip(-1, 1), dtype=torch.float32)
        assert torch.equal(next(source)[2], algo.task.setpoint(action))


@needs_panda
@pytest.mark.parametrize("method", METHODS)
def test_run_counts_updates_and_stops_by_the_rule(tmp_path, monkeypatch, demos, method):
    monkeypatch.setattr(online, "demonstration", lambda name, env, velocity: demos[name])
    opened, seen = iter([0, 1, 2, 0, 1, 1, 3]), []

    def assess(name, env, algo, widths, items):
        assert [group["lr"] for group in algo.opt_pi.param_groups] == [2e-5] and len(items) == 3
        seen.append({k: int(v["step"]) for k, o in (("wm", algo.opt_wm), ("pi", algo.opt_pi)) for v in o.state.values()})
        n = next(opened)
        return [dict(condition=i, success=i < n, samples=500, rmse_cm=1.0) for i in range(3)]

    monkeypatch.setattr(online, "assess", assess)
    monkeypatch.setattr(conditions, "load", lambda name, split: {("drawer", "validation"): [{}] * 3}[name, split])  # no other split is read
    options = dict(imitation=False, actor_lr=2e-5, noise=0.02, report=lambda *_, **__: None)
    done = online.run("drawer", method, 0, tmp_path / "a", budget=small(cap=32), **options)  # two of three open at the third checkpoint
    assert (done["transitions"], done["opened"], done["reached"], done["zero_step"]) == (16, 2, True, False)
    assert (done["updates"], done["validation_transitions"]) == (4, 4500)
    assert seen == [{"wm": 3, "pi": 2}, {"wm": 5, "pi": 4}, {"wm": 7, "pi": 6}]
    assert sorted(p.name for p in (tmp_path / "a").glob("*.pt")) == ["000000.pt", "000008.pt", "000016.pt"]
    assert json.loads((tmp_path / "a/done.json").read_text()) == done
    config = json.loads((tmp_path / "a/config.json").read_text())
    assert config["cpu"] and config["threads"] == torch.get_num_threads() and config["budget"]["cap"] == 32
    assert config["conditions"] == "964b423a0eb0a0d5eb2662c1671bed9f090681192b58e3243f42e560575ea572"  # sha256 of "[{}, {}, {}]"
    with pytest.raises(FileExistsError):
        online.run("drawer", method, 0, tmp_path / "a", budget=small(), **options)
    saved = torch.load(tmp_path / "a/000016.pt", weights_only=True)
    assert saved["wm"]["in_norm.count"] == 113 + 16 and saved["pi"]["norm.count"] == 113 and saved["transitions"] == 16
    done = online.run("drawer", method, 0, tmp_path / "b", budget=small(cap=16), **options)  # the cap, without the target
    assert (done["transitions"], done["reached"]) == (16, False)
    for name in ("000000.pt", "000008.pt", "000016.pt"):  # the same training again, in every digit
        assert equal(*(torch.load(tmp_path / x / name, weights_only=True) for x in "ab"))
    done = online.run("drawer", method, 0, tmp_path / "c", budget=small(), **options)
    assert (done["transitions"], done["zero_step"], done["updates"]) == (0, True, 0)


def test_the_plans_budget():
    plan = online.Budget()
    assert (plan.cap, plan.interval, plan.every, plan.batch, plan.target, plan.start) == (100000, 5000, 4, 64, 18, (300, 1600, 100))
    for wrong in (dict(cap=0), dict(cap=12), dict(interval=6, cap=12)):
        with pytest.raises(ValueError):
            small(**wrong)


def write_run(root, job, transitions, opened, rmse):
    """A finished run's three small files. Its first validation must not count: it would turn the order of the errors around."""
    folder = root / job.path
    folder.mkdir(parents=True)
    options = job.options() | {"imitation": job.imitation, "conditions": VALIDATION[job.fixture]}
    options |= {"end_on_failure": True} if job.end_on_failure else {}  # a run from before the option does not name it
    (folder / "config.json").write_text(json.dumps(options | {"budget": {"cap": options.pop("cap")}, "demo_transitions": 113}))
    done = dict(transitions=transitions, reached=opened >= 18, opened=opened, zero_step=False, validation_transitions=1, seconds={})
    (folder / "done.json").write_text(json.dumps(done))
    with (folder / "validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["transitions", "rmse_cm"])
        writer.writerows([[0, 1000 - 10 * rmse], [transitions, rmse - 1], [transitions, rmse + 1]])


@pytest.mark.parametrize(
    "a, b, chosen",
    [
        ((15000, 18, 5.0), (10000, 18, 9.0), 3e-5),  # fewer transitions to the target
        ((10000, 18, 9.0), (20000, 17, 1.0), 1e-5),
        ((20000, 18, 2.0), (20000, 17, 1.0), 1e-5),  # reached at the cap against not reached
        ((20000, 12, 9.0), (20000, 11, 1.0), 1e-5),  # more validation successes
        ((5000, 19, 3.0), (5000, 20, 4.0), 3e-5),
        ((20000, 11, 9.0), (20000, 11, 8.0), 3e-5),  # lower tracking error
        ((5000, 19, 3.0), (5000, 19, 3.0), 1e-5),  # a tie keeps the pilot's rate
    ],
)
def test_selection_rule(tmp_path, a, b, chosen):
    for job in online_study.tuning("mean"):
        write_run(tmp_path, job, *(a if job.actor_lr == 1e-5 else b))
    assert online_study.select(tmp_path, "mean") == {f: {m: chosen for m in METHODS} for f in FIXTURES}
    with pytest.raises(FileNotFoundError):  # each set has its own tuning
        online_study.select(tmp_path, "end")


def test_selection_reads_the_set_it_is_asked_for(tmp_path):
    for ending, better in ((False, 1e-5), (True, 3e-5)):
        for job in online_study.tuning("end", end_on_failure=ending):
            write_run(tmp_path, job, 5000 if job.actor_lr == better else 10000, 18, 2.0)
    for ending, better in ((False, 1e-5), (True, 3e-5)):
        assert online_study.select(tmp_path, "end", end_on_failure=ending) == {f: {m: better for m in METHODS} for f in FIXTURES}


@pytest.mark.parametrize("velocity", ["end", "mean"])
def test_both_methods_get_the_same_runs(velocity):
    trials = online_study.tuning(velocity)
    assert {(j.fixture, j.method, j.actor_lr) for j in trials} == {(f, m, r) for f in FIXTURES for m in METHODS for r in (1e-5, 3e-5)}
    assert len(trials) == 8 and {(j.seed, j.cap, j.imitation) for j in trials} == {(3, 20000, False)}
    jobs = online_study.counted(velocity, {f: {"supertrack": 1e-5, "supermimic": 3e-5} for f in FIXTURES})
    assert len(jobs) == 24 and len({j.path for j in trials + jobs}) == 32 and {j.velocity for j in trials + jobs} == {velocity}
    expected = {(f, s, i, 100000) for f in FIXTURES for s in (0, 1, 2) for i in (True, False)}
    for method, rate in (("supertrack", 1e-5), ("supermimic", 3e-5)):
        assert {(j.fixture, j.seed, j.imitation, j.cap) for j in jobs if j.method == method and j.actor_lr == rate} == expected


def test_sets_that_end_on_failure():
    """The same 8 tuning runs and the same 12 runs without imitation, in a folder of their own."""
    rates = {f: {"supertrack": 1e-5, "supermimic": 3e-5} for f in FIXTURES}
    plain, ending = ([*online_study.tuning("mean", **on), *online_study.counted("mean", rates, **on)] for on in ({}, {"end_on_failure": True}))
    assert len(ending) == 20 and all(job.end_on_failure and not job.imitation for job in ending)
    assert [str(job.path) for job in ending[::8]] == [
        "mean-end_on_failure/tuning/drawer-supertrack-1e-05",
        "mean-end_on_failure/runs/drawer-supertrack-no_imitation-0",
        "mean-end_on_failure/runs/trifold-supertrack-no_imitation-2",
    ]
    names = [job.path.relative_to("mean-end_on_failure") for job in ending]
    same = [job for job in plain if job.path.relative_to("mean") in names]
    assert [job.options() for job in same] == [job.options() for job in ending]
    root = online_study.Path("out")
    for a, b in zip(same, ending, strict=True):
        words = b.command(root)
        assert words.count("--end-on-failure") == 1 and "--end-on-failure" not in a.command(root)
        words.remove("--end-on-failure")
        assert words[:-1] == a.command(root)[:-1]  # the last word is the folder


@pytest.mark.parametrize("ending", [False, True])
def test_study_tunes_first_and_counts_with_the_chosen_rates(tmp_path, monkeypatch, ending):
    stages = []

    def fake(root, jobs, cpus):
        stages.append(jobs)
        for job in jobs:  # trial B is better for SuperMimic in the first set and for SuperTrack in the second
            better = (job.method, job.velocity) in (("supermimic", "end"), ("supertrack", "mean")) and job.actor_lr == 3e-5
            write_run(root, job, 5000 if better else 10000, 18, 2.0)

    monkeypatch.setattr(online_study, "execute", fake)
    words = ["online_study", "run", str(tmp_path / "out"), "--velocity", "end", "mean", "--fixtures", "trifold"]
    monkeypatch.setattr(sys, "argv", words + ["--end-on-failure"] * ending)
    online_study.main()
    trials, runs = stages
    assert [(j.velocity, j.seed) for j in trials] == [("end", 3)] * 4 + [("mean", 3)] * 4 and {j.fixture for j in trials + runs} == {"trifold"}
    arms = (False,) if ending else (False, True)
    assert [(j.velocity, j.imitation) for j in runs] == [(v, i) for v in ("end", "mean") for i in arms for _ in range(6)]
    assert {j.end_on_failure for j in trials + runs} == {ending}
    chosen = {("end", "supertrack", 1e-5), ("end", "supermimic", 3e-5), ("mean", "supertrack", 3e-5), ("mean", "supermimic", 1e-5)}
    assert {(j.velocity, j.method, j.actor_lr) for j in runs} == chosen


def test_the_test_waits_for_every_run(tmp_path):
    for job in online_study.tuning("end"):
        write_run(tmp_path, job, 5000, 18, 2.0)
    for job in online_study.counted("end", {f: {m: 1e-5 for m in METHODS} for f in FIXTURES})[:-1]:
        write_run(tmp_path, job, 5000, 18, 2.0)
    with pytest.raises(SystemExit, match="Missing: end/runs/trifold-supermimic-imitation-2$"):
        online_study.test(tmp_path, "end")
    with pytest.raises(SystemExit, match="Missing: mean/tuning/drawer-supertrack-1e-05, "):
        online_study.test(tmp_path, "mean")
    assert not list(tmp_path.glob("*/online_*.csv"))
    with pytest.raises(ValueError, match="another configuration"):
        online_study.finished(tmp_path, online_study.Job("drawer", "supertrack", 0, True, 3e-5, 100000, "end"))
    job = online_study.Job("trifold", "supertrack", 0, True, 1e-5, 100000, "end")
    path = tmp_path / job.path / "config.json"
    assert online_study.finished(tmp_path, job)
    path.write_text(path.read_text().replace(VALIDATION["trifold"], VALIDATION["drawer"]))  # validated on other conditions
    with pytest.raises(ValueError, match="another configuration: {'conditions': '03d67fa0"):
        online_study.finished(tmp_path, job)


def test_the_test_of_a_set_that_ends_on_failure(tmp_path, monkeypatch):
    jobs = online_study.tuning("end", end_on_failure=True)
    for job in jobs:
        write_run(tmp_path, job, 5000, 18, 2.0)
    with pytest.raises(SystemExit, match="Missing: end-end_on_failure/runs/drawer-supertrack-no_imitation-0, .*trifold-supermimic-no_imitation-2$"):
        online_study.test(tmp_path, "end", True)
    counted = online_study.counted("end", {f: {m: 1e-5 for m in METHODS} for f in FIXTURES}, True)
    for job in counted:
        write_run(tmp_path, job, 5000, 18, 2.0)
    examined = []
    monkeypatch.setattr(conditions, "ENVS", {name: lambda name=name: name for name in FIXTURES})  # stand-ins: the Panda's files are not needed
    monkeypatch.setattr(online_study, "examine", lambda root, job, env: examined.append((job, env)) or ([{"row": 1}], {"line": 2}))
    monkeypatch.setattr(sys, "argv", ["online_study", "test", str(tmp_path), "--velocity", "end", "--end-on-failure"])
    online_study.main()
    assert examined == [(job, job.fixture) for job in counted]
    folder = tmp_path / "end-end_on_failure"
    assert (folder / "online_runs.csv").read_text() == "line\n" + "2\n" * 12 and (folder / "online_test.csv").read_text() == "row\n" + "1\n" * 12
    path, changed = tmp_path / counted[0].path / "config.json", counted[0]
    path.write_text(path.read_text().replace('"end_on_failure": true', '"end_on_failure": false'))
    with pytest.raises(ValueError, match="another configuration: {'end_on_failure': False}"):
        online_study.finished(tmp_path, changed)


@needs_panda
@pytest.mark.parametrize("fixture, method", [("drawer", "supermimic"), ("trifold", "supertrack")])
def test_final_checkpoint_on_the_test_conditions(tmp_path, monkeypatch, fixture, method):
    """A real run of eight transitions. Its last checkpoint gives the same episodes as the live policy (here on validation conditions)."""
    held, assess = [], online.assess
    monkeypatch.setattr(online, "assess", lambda *args, **options: held.append(args[2:4]) or assess(*args, **options))
    job, budget = online_study.Job(fixture, method, 0, False, 3e-5, 8, "mean"), small(cap=8)
    options = dict(imitation=False, actor_lr=3e-5, noise=online_study.NOISE, velocity="mean", budget=budget, report=lambda *_, **__: None)
    first, *items = conditions.load(fixture, "validation")[:3]
    done = online.run(fixture, method, 0, tmp_path / job.path, items=[first], **options)
    monkeypatch.setattr(conditions, "load", lambda name, split: {(fixture, "test"): items}[name, split])
    env = conditions.ENVS[fixture]()
    rows, line = online_study.examine(tmp_path, job, env)
    live = assess(fixture, env, *held[1], items, motion=True)
    ident = dict(velocity="mean", end_on_failure=False, fixture=fixture, imitation=False, method=method, seed=0)
    assert rows == [ident | row for row in live] and [row["mass"] for row in rows] == [item["mass"] for item in items]
    assert {key: line[key] for key in ("transitions", "reached", "zero_step")} == dict(transitions=8, reached=False, zero_step=False)
    assert line["test_transitions"] == 1000 and line["validation_transitions"] == done["validation_transitions"] == 1000
    assert line["test_rmse_cm"] == pytest.approx((live[0]["rmse_cm"] + live[1]["rmse_cm"]) / 2)
    assert line["test_contact_fraction"] == (live[0]["contact_samples"] + live[1]["contact_samples"]) / 1000
    assert line["test_joint_speed"] == max(row["joint_speed"] for row in live) > 0


def test_motion_of_a_run_is_that_of_its_worst_episodes():
    rows = [dict(joint_speed=s, link_samples=a, finger_samples=b) for s, a, b in ((0.4, 0, 7), (1.6, 3, 1), (0.2, 0, 0))]
    assert online_study.motion(rows) == dict(test_joint_speed=1.6, test_link_episodes=1, test_finger_episodes=2)


@needs_panda
@pytest.mark.parametrize("name", FIXTURES)
def test_failure_is_15_cm_of_the_hand_or_the_fixture(demos, name):
    """Turning the arm by an angle a about its base moves the hand on a circle of radius r, by the chord 2 r sin(a / 2)."""
    env = conditions.ENVS[name]()
    algo, _, _ = online.begin(name, demos[name], "supertrack", 0, False, 1e-5, small(start=(0, 0, 0)))
    rule, d = online.Failure(env, algo), env.data
    q = demos[name]["states"][60, :10].double().numpy()

    def failed(turn=0.0, travel=0.0):
        d.qpos[:9] = q[:9]
        d.qpos[0] += turn
        mujoco.mj_kinematics(env.model, d)
        return rule.failed(q[9] + travel, 60)

    assert not failed() and not failed(travel=0.1499) and not failed(travel=-0.1499) and failed(travel=0.1501) and failed(travel=-0.1501)
    failed()
    radius = np.hypot(*(d.body("hand").xpos - d.body("link0").xpos)[:2])
    for distance in (0.1499, 0.1501):
        assert failed(turn=2 * np.arcsin(distance / 2 / radius)) == (distance > 0.15)
    assert not failed(turn=2 * np.arcsin(0.12 / 2 / radius), travel=0.12)  # neither is over the limit


@needs_panda
def test_survival_is_a_sigmoid_at_the_limit(demos):
    """One half at 15 cm, one quarter 1.5 cm x ln 3 beyond it, almost one on the reference. The two distances multiply."""
    env = conditions.ENVS["drawer"]()
    algo, _, _ = online.begin("drawer", demos["drawer"], "supermimic", 0, False, 1e-5, small(start=(0, 0, 0)))
    rule, frame = online.Failure(env, algo), torch.tensor([[60, 60, 60], [7, 7, 7]])
    q = algo.task.q[frame].clone()
    hand = rule.kinematics(q[0, 0])[0]
    turn = 2 * np.arcsin(0.15 / 2 / np.hypot(*hand[:2].tolist()))
    q[0, :, 9] += torch.tensor([0.0, 0.15, 0.15 + 0.015 * np.log(3)])
    q[1, 0, 9] -= 0.15
    q[0, 1, 0] += turn
    q.requires_grad_(True)
    alive = rule.survival(q, frame)
    on = 1 / (1 + np.exp(-10))  # one distance at zero
    np.testing.assert_allclose(alive.detach(), [[on * on, 0.25, 0.25 * on], [0.5 * on, on * on, on * on]], atol=2e-4)
    alive.sum().backward()
    assert q.grad[0, 2, 9] < -10 and q.grad[1, 0, 9] > 10 and q.grad[0, 1, 0] < -1  # farther out is worse


@needs_panda
def test_no_reward_after_a_failure(demos):
    """SuperMimic's return for four imagined steps, worked out by hand. The rewards are 1, 2, 3, 4, every value is 10.

    The episode goes on with probability 1/2 after the first step and ends for certain after the third.
    """

    class Ten(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value, self.norm = torch.nn.Parameter(torch.tensor(10.0)), SimpleNamespace(update=lambda x: None)

        def forward(self, x):
            return self.value.expand(x.shape[:-1])

    seen = {}
    for name, alive in (("off", None), ("on", [0.5, 1.0, 0.0, 1.0])):
        algo, replay, rng = online.begin("drawer", demos["drawer"], "supermimic", 0, False, 1e-5, small(start=(0, 0, 0)))
        rewards = iter([1.0, 2.0, 3.0, 4.0])
        algo.task.reward = lambda state, frame, action, previous: next(rewards) + 0 * action.sum(-1)
        algo.critic = Ten()
        algo.opt_v = torch.optim.Adam(algo.critic.parameters(), lr=1e-3)
        if alive:
            algo.survival = lambda q, frame: torch.tensor(alive)[:, None].expand(q.shape[:2])
        loss = online.policy_update(algo, replay.sample(6, rng))
        seen[name] = loss, algo.last_value_loss.item()
    g = 0.99
    assert seen["off"][0] == pytest.approx(-(1 + 2 * g + 3 * g**2 + 4 * g**3 + 10 * g**4), rel=1e-6)
    assert seen["on"][0] == pytest.approx(-(1 + 0.5 * 2 * g + 0.5 * 3 * g**2), rel=1e-6)
    fourth = 4 + g * 10
    second = 2 + g * (0.05 * 10 + 0.95 * 3)  # the third step's target is its reward alone
    first = 1 + g * 0.5 * (0.05 * 10 + 0.95 * second)
    assert seen["on"][1] == pytest.approx(np.mean([(10 - x) ** 2 for x in (first, second, 3, fourth)]), rel=1e-5)


@needs_panda
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name, last", [("drawer", 74), ("trifold", 78)])
def test_an_episode_ends_with_the_transition_that_fails(demos, name, last, method):
    """The untrained policy holds still and the reference leaves it behind. The replay keeps the failing transition and starts anew."""
    algo, replay, _ = online.begin(name, demos[name], method, 2, False, 1e-5, small(start=(0, 0, 0), cap=168))
    world, log = online.World(name), dict(episodes=0, opened=0, contact_samples=0, failed=0)
    source, frames, far = online.transitions(world, algo, 2, 0.0, "end", log, online.Failure(world.env, algo)), [], []
    own, demo = replay.windows, replay.size
    for _ in range(2 * last + 5):
        transition = next(source)
        replay.add(*transition)
        frames.append(transition[-1])
        far.append(bool((algo.task.q[transition[-1] + 1, 9] - transition[3][9]).abs() > 0.15))
    assert frames == [*range(last), *range(last), *range(5)]
    assert far == [frame == last - 1 for frame in frames]  # here the fixture is the first to be 15 cm away
    assert (log["episodes"], log["failed"], log["opened"]) == (2, 2, 0)
    starts = replay.starts[own : replay.windows] - demo
    assert starts.tolist() == [*range(last - 3), *range(last, 2 * last - 3), 2 * last, 2 * last + 1]


@needs_panda
@pytest.mark.parametrize("name", FIXTURES)
def test_an_episode_on_the_reference_never_fails(demos, name):
    """The demonstration's own controls open the fixture, in as many steps with the rule as without it.

    An episode that opens the fixture is not a failure, also if its last step were over the limit.
    """
    algo, _, _ = online.begin(name, demos[name], "supertrack", 0, False, 1e-5, small(start=(0, 0, 0)))
    task, ends = algo.task, []
    actions = (demos[name]["ctrl"] - task.ctrl_mid) / task.ctrl_half
    actions = torch.cat((actions, actions[-1:].expand(300, -1)))  # the last one is held until the episode ends
    last = SimpleNamespace(failed=lambda travel, frame: frame > ends[0][0])  # over the limit from the opening's step on
    for rule in (lambda env: None, lambda env: online.Failure(env, algo), lambda env: last):
        world, log, script = online.World(name), dict(episodes=0, opened=0, contact_samples=0, failed=0), iter(actions)
        stub = SimpleNamespace(task=task, reference_actions=algo.reference_actions, pi=lambda *_: next(script))
        source = online.transitions(world, stub, 0, 0.0, "end", log, rule(world.env))
        while not log["episodes"]:
            frame = next(source)[-1]
        ends.append((frame, log["opened"], log["failed"]))
    assert ends[0] == ends[1] == ends[2] and ends[0][1:] == (1, 0) and ends[0][0] > 100


@needs_panda
@pytest.mark.parametrize("method", METHODS)
def test_ending_on_failure_changes_the_training_episodes_only(tmp_path, monkeypatch, demos, method):
    """Same start, same validation. Only SuperMimic's return takes the survival, and the counts say how many episodes failed."""
    monkeypatch.setattr(online, "demonstration", lambda name, env, velocity: demos[name])
    held, assess = [], online.assess
    monkeypatch.setattr(online, "assess", lambda *args: held.append(args[2]) or assess(*args))
    options = dict(imitation=False, actor_lr=1e-5, noise=0.01, budget=small(cap=160, interval=80, target=2), report=lambda *_, **__: None)
    items = [{"mass": 1.0, "rail": 1.0}]
    for name, ending in (("off", {}), ("on", {"end_on_failure": True})):
        online.run("drawer", method, 0, tmp_path / name, items=items, **options, **ending)
    config = {name: json.loads((tmp_path / name / "config.json").read_text()) for name in ("off", "on")}
    assert (config["off"].pop("end_on_failure"), config["on"].pop("end_on_failure")) == (False, True) and config["off"] == config["on"]
    first = [torch.load(tmp_path / name / "000000.pt", weights_only=True) for name in ("off", "on")]
    assert equal(*first)
    assert [getattr(algo, "survival", None) is not None for algo in (held[0], held[3])] == [False, method == "supermimic"]
    rows = {}
    for name in ("off", "on"):
        with (tmp_path / name / "training.csv").open(newline="") as stream:
            rows[name] = list(csv.DictReader(stream))
    assert list(rows["off"][0]) == ["transitions", "episodes", "opened", "contact_samples", "model_loss", "policy_loss"]
    assert [int(row["failed"]) for row in rows["on"]] == [int(row["episodes"]) for row in rows["on"]] and "failed" not in rows["off"][0]
    assert sum(int(row["episodes"]) for row in rows["on"]) == 2 and sum(int(row["episodes"]) for row in rows["off"]) == 0


@needs_panda
def test_motion_reads_speeds_and_contacts_beside_the_handle(demos):
    """The drawer is pushed into the resting arm: 5 cm brings its front to the hand, 9 cm also to the fingers.

    With the elbow bent by 0.2 rad 3 cm bring it to the fingers alone.
    """
    env = conditions.ENVS["drawer"]()
    env.reset()
    m, d, start = env.model, env.data, env.data.qpos.copy()
    motion, seen = online.Motion("drawer", env), []
    for push, bend, joint, speed in ((0.0, 0, 0, 0.0), (0.05, 0, 0, -4.35), (0.09, 0, 6, 5.22), (0.03, 0.2, 1, 0.1), (0.0, 0, 4, 1.305)):
        d.qpos[:], d.qvel[:] = start, 0
        d.joint("slide").qpos[0] += push
        d.qpos[3] += bend
        d.qvel[joint] = speed
        mujoco.mj_forward(m, d)
        motion.append(None)
        seen.append(tuple(motion.summary().values()))
    assert seen == [(0.0, 0, 0), (2.0, 1, 0), (2.0, 2, 1), (2.0, 2, 2), (2.0, 2, 2)]
    assert list(motion.summary()) == ["joint_speed", "link_samples", "finger_samples"]
    single = online.Motion("drawer", env)
    single.append(None)
    assert single.summary() == dict(joint_speed=pytest.approx(0.5), link_samples=0, finger_samples=0)


def test_summary_reads_live_and_saved_rows():
    rows = [
        dict(samples=100, contact_samples=100, success=True, lost_grasp=False, rmse_cm=1.0),
        dict(samples=300, contact_samples=200, success=False, lost_grasp=True, rmse_cm=4.0),
    ]
    expected = dict(x_opened=1, x_lost_contact=1, x_contact_fraction=0.75, x_rmse_cm=2.5)
    assert online_study.summary(rows, "x") == expected
    assert online_study.summary([{key: str(value) for key, value in row.items()} for row in rows], "x") == expected


def test_study_keeps_finished_runs_and_stops_on_a_failure(tmp_path, monkeypatch):
    jobs, started = online_study.tuning("end", ["drawer"])[:3], []
    write_run(tmp_path, jobs[0], 5000, 18, 2.0)
    (tmp_path / jobs[1].path).mkdir(parents=True)

    def fake(command, stdout, stderr, env):
        assert command[:3] == ["taskset", "-c", "7"] and env["CUDA_VISIBLE_DEVICES"] == ""
        started.append(command[command.index("--output") + 1])
        if len(started) == 1:
            write_run(tmp_path, jobs[1], 5000, 18, 2.0)
        return SimpleNamespace(returncode=len(started) - 1)

    monkeypatch.setattr(online_study.subprocess, "run", fake)
    with pytest.raises(SystemExit, match="Failed: end/tuning/drawer-supermimic-1e-05$"):
        online_study.execute(tmp_path, jobs, [7])
    assert started == [str(tmp_path / job.path) for job in jobs[1:]]
    assert (tmp_path / "end/tuning/drawer-supertrack-3e-05.interrupted1").is_dir()


@needs_panda
@pytest.mark.parametrize(
    "name, moving, own, rail", [("drawer", ["drawer"], 1.75, "slide"), ("trifold", ["first", "middle", "last", "carriage"], 0.64, "rail")]
)
def test_condition_is_applied_and_removed(name, moving, own, rail):
    env = conditions.ENVS[name]()
    m = env.model
    before = np.empty(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, before)
    mass, inertia, total = {b: m.body(b).mass[0] for b in moving}, {b: m.body(b).inertia.copy() for b in moving}, m.body_mass.sum()
    assert sum(mass.values()) == pytest.approx(own)
    set_, kept = (m.dof_frictionloss, m.dof_damping) if name == "drawer" else (m.dof_damping, m.dof_frictionloss)
    dof, other = m.joint(rail).dofadr[0], kept.copy()
    with pytest.raises(KeyError):
        with conditions.applied(env, {"mass": 3.0, "rail": 7.0}):
            assert m.body_mass.sum() == pytest.approx(total + 2 * own)
            assert all(m.body(b).mass[0] == 3 * mass[b] and np.array_equal(m.body(b).inertia, 3 * inertia[b]) for b in moving)
            assert set_[dof] == 7.0 and np.array_equal(kept, other)
            raise KeyError
    after = np.empty_like(before)
    mujoco.mj_saveModel(m, None, after)
    assert np.array_equal(before, after)


def test_committed_conditions():
    """20 and 20 per fixture, in the order of the seed-28 stream, within half to twice the pilot's nominal setting."""
    data = json.loads(conditions.PATH.read_text())
    for index, (name, nominal) in enumerate((("drawer", 1.0), ("trifold", 2.0))):
        kept = data[name]["validation"] + data[name]["test"]
        assert [len(conditions.load(name, split)) for split in ("validation", "test")] == [20, 20]
        assert len({(c["mass"], c["rail"]) for c in kept}) == 40
        assert all(0.5 <= c["mass"] <= 2 and 0.5 * nominal <= c["rail"] <= 2 * nominal for c in kept)
        rng, screened = np.random.default_rng([28, index]), list(data[name]["screened_out"])
        for c in kept:
            while True:
                mass, rail = (float(f"{scale * np.exp(rng.uniform(np.log(0.5), np.log(2))):.4g}") for scale in (1, nominal))
                if (mass, rail) == (c["mass"], c["rail"]):
                    break
                assert screened.pop(0) == {"mass": mass, "rail": rail}
        assert not screened
    with pytest.raises(ValueError):
        conditions.load("drawer", "training")
