"""The faster training step of the ``libuipc`` trainers (``ndm_gym/worldmodels/uipc_accel.py``): what each option may and may not change.

On the CPU with made-up episodes: the same flags in both trainers, off by default; ``--no-sync`` trains to the same bits; what ``--compile``
gives to the compiler is one graph for all rollout steps, and run operation by operation it trains to the same bits; ``--fused-adamw`` and
``--amp bf16`` stay close; bf16 never leaves the network and never enters an evaluation; the recorded step's learning rate is the scheduler's;
options that cannot be honoured raise. The one-time work done before the training clock starts leaves no trace; evaluations at given training
times come at the steps they should, and change nothing. With a GPU: the compiled and recorded step trains as the plain one does.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
from pathlib import Path
import types

import numpy as np
import pytest
from test_libuipc_log_test_every_eval import cloth_dataset, token_dataset
import torch

from benchmarks.libuipc import step1_bunny_train as bunny, step1_equal_budget_read as reader, step1_train as train
from ndm_gym.core.normalizer import RunningNorm
from ndm_gym.worldmodels import uipc_accel
from ndm_gym.worldmodels.rigidformer import Block, Rope3d, rope_rotate, rope_rotate_fused
from ndm_gym.worldmodels.uipc_accel import ClockMarks, HostCosine, StepOptions
from ndm_gym.worldmodels.uipc_wm import UipcWorldModel

CASES = [("token", "mlp"), ("token", "rigidformer"), ("cloth", "mlp"), ("cloth", "rigidformer")]
ALL = StepOptions(no_sync=True, fused_adamw=True, amp="bf16", compile=True, cuda_graph=True)
ALL_FLAGS = ["--no-sync", "--fused-adamw", "--amp", "bf16", "--compile", "--cuda-graph"]
ALL_RECORD = {"no_sync": True, "fused_adamw": True, "amp": "bf16", "compile": True, "cuda_graph": True}
gpu = pytest.mark.skipif(
    torch.cuda.device_count() != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"), reason="needs one GPU, named by CUDA_VISIBLE_DEVICES"
)


@pytest.fixture(autouse=True)
def a_fresh_process(monkeypatch):
    torch.set_num_threads(1)
    torch.compiler.reset()  # a run compiles rollout_step once; these tests do it more often than Dynamo allows in one process (8 times)
    monkeypatch.setattr(RunningNorm, "no_sync", False)  # the trainers set it for their run; put back after every test


@pytest.fixture
def graphs(monkeypatch):
    """torch.compile captures its graphs and runs them operation by operation; the list of the captured graphs."""
    seen, compile_ = [], torch.compile

    def backend(gm, example_inputs):
        seen.append(gm)
        return gm.forward

    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_(fn, backend=backend, **kw))
    return seen


@pytest.fixture
def ticks(monkeypatch):
    """A clock for the trainers that goes on by one second every time it is read, and by nothing else."""
    count = itertools.count()
    for mod in (train, bunny, uipc_accel):
        monkeypatch.setattr(mod, "time", types.SimpleNamespace(perf_counter=lambda: float(next(count))))


def episodes(kind: str, tmp: Path) -> Path:
    """Made-up episodes; among the tokens the first and the third are driven, so that the loss reads tokens that are not contiguous."""
    if kind == "cloth":
        return cloth_dataset(tmp)
    d = token_dataset(tmp)
    for f in sorted((d / "episodes").glob("*.npz")):
        ep = dict(np.load(f))
        ep["dynamic_mask"] = np.array([False, True, False, True])
        np.savez(f, **ep)
    return d


def run(kind: str, data: Path, out: Path, net: str, opts: StepOptions | None, steps: int = 20, device: str = "cpu", **more) -> dict:
    """A short training with evaluations every 10 steps: its summary with the weights and the torch random state after it."""
    kw = {"net": net, "size": 32, "eval_every": 10, "patience": 0, "seed": 7, "window": 4, "device_str": device} | more
    kw |= {"layers": 2, "heads": 4} if net == "rigidformer" else {}
    kw |= {} if opts is None else {"opts": opts}
    if kind == "token":
        s = train.train_one(data, out, steps=steps, batch=8, **kw)
    else:
        s = bunny.train_bunny_patch_ndm(data, out, k_patches=8, n_modes=3, max_steps=steps, batch=4, **kw)
    s["_rng"] = torch.get_rng_state().clone()
    s["_weights"] = torch.load(out / "best.pt", map_location="cpu", weights_only=False)["model"]
    return s


def assert_same_bits(a: dict, b: dict) -> None:
    assert a["history"] == b["history"] and a["test"] == b["test"] and torch.equal(a["_rng"], b["_rng"])
    assert a["_weights"].keys() == b["_weights"].keys() and all(torch.equal(a["_weights"][k], b["_weights"][k]) for k in a["_weights"])


def assert_close(a: dict, b: dict, rel: float) -> None:
    """The same evaluation steps and test errors up to ``rel``; the training losses are too small here for the digits that are logged."""
    assert [h["step"] for h in a["history"]] == [h["step"] for h in b["history"]]
    assert b["test"] == pytest.approx(a["test"], rel=rel)


def test_both_trainers_have_the_same_flags_and_all_are_off():
    base = ["--data-dir", "d", "--out-dir", "o", "--net", "mlp", "--size", "8"]
    for mod in (train, bunny):
        off, on, new = (uipc_accel.step_options(mod.parse_args(base + f)) for f in ([], ALL_FLAGS, [*ALL_FLAGS, "--empty-compile-cache"]))
        assert off == StepOptions() and off.record() == {} and off.prepare_steps == 0 and off.amp_dtype is None
        assert on == ALL and on.record() == ALL_RECORD and on.amp_dtype is torch.bfloat16
        assert new.record() == ALL_RECORD | {"empty_compile_cache": True}
        with pytest.raises(SystemExit):
            mod.parse_args(base + ["--amp", "fp16"])
        a, b = mod.parse_args(base), mod.parse_args(base + ["--eval-at-seconds", "10", "20", "--eval-at-pair", "p/summary.json"])
        assert (a.eval_at_seconds, a.eval_at_pair, b.eval_at_seconds, b.eval_at_pair) == ([], None, [10.0, 20.0], Path("p/summary.json"))


def test_options_that_cannot_be_honoured_raise(tmp_path):
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    for opts, device, text in (
        (StepOptions(amp="fp16"), cpu, "--amp"),
        (StepOptions(compile=True), cuda, "--compile needs --no-sync"),
        (StepOptions(cuda_graph=True), cuda, "--cuda-graph needs --no-sync"),
        (StepOptions(no_sync=True, cuda_graph=True), cpu, "needs a CUDA device"),
    ):
        with pytest.raises(ValueError, match=text):
            opts.check(device)
    ALL.check(cuda)
    # the trainers check before they read or write anything
    for kind in ("token", "cloth"):
        with pytest.raises(ValueError, match="needs a CUDA device"):
            run(kind, tmp_path / "no_data", tmp_path / "out", "mlp", ALL)
        with pytest.raises(ValueError, match="need --log-test-every-eval"):
            run(kind, tmp_path / "no_data", tmp_path / "out", "mlp", None, eval_at_seconds=[1.0])
    assert not (tmp_path / "out").exists()


def test_an_empty_compile_cache_is_demanded(tmp_path, monkeypatch):
    opts, cache = dataclasses.replace(ALL, empty_compile_cache=True), tmp_path / "cache"
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(cache))
    opts.check(torch.device("cuda"))  # a new folder
    cache.mkdir()
    opts.check(torch.device("cuda"))  # an empty one
    with pytest.raises(ValueError, match="--empty-compile-cache needs --compile"):
        StepOptions(empty_compile_cache=True).check(torch.device("cuda"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    with pytest.raises(ValueError, match="TRITON_CACHE_DIR unset"):
        opts.check(torch.device("cuda"))
    monkeypatch.delenv("TRITON_CACHE_DIR")
    (cache / "kernel").touch()
    with pytest.raises(ValueError, match="an empty or a new folder"):
        opts.check(torch.device("cuda"))
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    with pytest.raises(ValueError, match="TORCHINDUCTOR_CACHE_DIR naming"):
        opts.check(torch.device("cuda"))


@pytest.mark.parametrize("kind, net", CASES)
def test_no_sync_and_the_one_captured_graph_train_to_the_same_bits(tmp_path, graphs, kind, net):
    data = episodes(kind, tmp_path)
    off = run(kind, data, tmp_path / "off", net, None)
    assert "step_options" not in off and "one_time" not in off and "clock_marks" not in off
    no_sync = run(kind, data, tmp_path / "no_sync", net, StepOptions(no_sync=True))
    assert no_sync["step_options"] == {"no_sync": True} and "one_time" not in no_sync
    assert_same_bits(off, no_sync)
    assert not graphs
    fn = run(kind, data, tmp_path / "compile", net, StepOptions(no_sync=True, compile=True))
    assert fn["step_options"] == {"no_sync": True, "compile": True} and fn["one_time"]["steps"] == 1 and fn["one_time"]["seconds"] > 0
    assert_same_bits(off, fn)  # after a warm-up step before the clock started
    assert len(graphs) == 1
    saved = json.loads((tmp_path / "compile" / "summary.json").read_text())
    assert saved["step_options"] == fn["step_options"] and saved["one_time"] == fn["one_time"]


@pytest.mark.parametrize("kind", ["token", "cloth"])
def test_the_trainers_switch_the_normalizers_freeze_test(tmp_path, monkeypatch, kind):
    seen = []
    mod, name = (train, "evaluate_open_loop") if kind == "token" else (bunny, "eval_bunny_open_loop")
    evaluate = getattr(mod, name)
    monkeypatch.setattr(mod, name, lambda *a, **kw: (seen.append(RunningNorm.no_sync), evaluate(*a, **kw))[1])
    data = episodes(kind, tmp_path)
    for name, opts, want in (("a", None, False), ("b", StepOptions(no_sync=True), True), ("c", None, False)):
        seen.clear()
        run(kind, data, tmp_path / name, "mlp", opts, steps=10)
        assert set(seen) == {want}


@pytest.mark.parametrize("no_sync", [False, True])
def test_the_warm_up_leaves_no_trace(monkeypatch, no_sync):
    """Weights, normalizer, AdamW's state and random states are back though its steps changed them all; with --no-sync, which every option with
    one-time work needs, at the same addresses."""
    monkeypatch.setattr(RunningNorm, "no_sync", no_sync)
    torch.manual_seed(0)
    model = UipcWorldModel(4, 3, 1, 0.01, torch.ones(3), net="mlp", hidden=(16, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    where, rng, seen = {k: v.data_ptr() for k, v in model.state_dict().items()}, torch.get_rng_state(), []

    def train_step(e_idx, t_idx):
        assert model.training and e_idx.tolist() == [0] * 6 and t_idx.tolist() == [1] * 6
        q, v, c = torch.randn(6, 4, 3), torch.randn(6, 4, 3), torch.randn(6, 4, 1)
        q1, v1 = model.step(q, v, c, torch.ones(6, 4, dtype=torch.bool), update_norms=True)
        opt.zero_grad(set_to_none=True)
        (q1.pow(2).mean() + v1.pow(2).mean()).backward()
        opt.step()
        seen.append(sum(not torch.equal(v, before[k]) for k, v in model.state_dict().items()))

    model.eval()
    uipc_accel.warm_up(train_step, model, opt, 3, 6)
    assert len(seen) == 3 and seen[0] > 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not no_sync or all(v.data_ptr() == where[k] for k, v in model.state_dict().items())
    assert torch.equal(torch.get_rng_state(), rng)
    n = len(list(model.parameters()))
    assert len(opt.state) == n and all(set(s) == {"step", "exp_avg", "exp_avg_sq"} for s in opt.state.values())
    assert all(not v.any() for s in opt.state.values() for v in s.values())


def test_steps_of_one_time_work():
    """The compilation is done in the first step. The recording is the fifth: one plain step, three on a side stream, then the graph."""
    for compiles, records, n in ((False, False, 0), (True, False, 1), (False, True, 5), (True, True, 5)):
        assert StepOptions(no_sync=True, compile=compiles, cuda_graph=records).prepare_steps == n


def test_clock_marks_come_at_the_first_step_that_reaches_them(ticks):
    """Hand-worked: the clock goes on by one second whenever it is read, and the run has spent 3 s on one-time work."""
    marks = ClockMarks([2.0, 4.0, 1000.0], (8.5, 1.0), 3.0, torch.device("cpu"))
    assert [(m["of"], m["at"], m["one_time"], m["clock"]) for m in marks.marks] == [
        ("budget", 2.0, False, 2.0),
        ("budget", 2.0, True, -1.0),  # the one-time work alone takes longer
        ("budget", 4.0, False, 4.0),
        ("budget", 4.0, True, 1.0),
        ("budget", 1000.0, False, 1000.0),
        ("budget", 1000.0, True, 997.0),
        ("pair", 8.5, False, 8.5),
        ("pair", 9.5, True, 6.5),  # the paired run's one-time second is part of its time, this one's own three are then taken off
    ]
    zero, calls = uipc_accel.time.perf_counter(), itertools.count()
    for step in range(1, 9):
        marks.after_step(step, zero, lambda: {"val": step, "test": next(calls)})
    # reading 0 is the start. Step 1 ends at 1 (reading 1), a mark; evaluated from 2, which reaches the mark at 2 too, to 3: 1 s to leave out.
    # Step 2 ends at 4 - 1 = 3, step 3 at 5 - 1 = 4, a mark; evaluated from 6 - 1 = 5 on for 1 s: 2 s to leave out. Step 4 ends at 8 - 2 = 6,
    # step 5 at 9 - 2 = 7, past the mark at 6.5; evaluated from 10 - 2 = 8 on: 3 s to leave out. Step 6 ends at 12 - 3 = 9, past 8.5; from 10 on.
    got = {(m["at"], m["one_time"]): (m.get("step"), m.get("train_s"), m.get("test")) for m in marks.marks}
    assert got == {
        (4.0, True): (1, 2.0, 0),
        (2.0, False): (1, 2.0, 0),
        (4.0, False): (3, 5.0, 1),
        (9.5, True): (5, 8.0, 2),
        (8.5, False): (6, 10.0, 3),
        (2.0, True): (None, None, None),
        (1000.0, False): (None, None, None),
        (1000.0, True): (None, None, None),
    }
    assert marks.record() == {"seconds": 4.0, "marks": marks.marks} and len(marks.left) == 2
    assert not ClockMarks([], None, 3.0, torch.device("cpu")).marks
    assert [m["one_time"] for m in ClockMarks([5.0], (1.0, 0.0), 0.0, torch.device("cpu")).marks] == [False, False]  # nothing done once


@pytest.mark.parametrize("kind, net", CASES)
def test_evaluations_at_given_times_change_nothing(tmp_path, graphs, ticks, kind, net):
    data, opts = episodes(kind, tmp_path), StepOptions(no_sync=True, compile=True)
    logged = run(kind, data, tmp_path / "logged", net, opts, log_test_every_eval=True)
    other = "mlp" if net == "rigidformer" else "rigidformer"
    pair = run(kind, data, tmp_path / "pair", other, opts, steps=10, log_test_every_eval=True)
    path = tmp_path / "pair" / "summary.json"
    more = {"log_test_every_eval": True, "eval_at_seconds": [0.5, 10.0, 1000.0], "eval_at_pair": path}
    with pytest.raises(ValueError, match="not the run of the network other than"):  # its maximum number of steps is not this run's
        run(kind, data, tmp_path / "wrong", net, opts, **more)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"max_steps": 20}))
    on = run(kind, data, tmp_path / "on", net, opts, **more)
    keys = ("step", "train_loss", "val", "test")
    assert [[h[k] for k in keys] for h in on["history"]] == [[h[k] for k in keys] for h in logged["history"]]
    assert on["best_step"] == logged["best_step"] and on["test"] == logged["test"] and torch.equal(on["_rng"], logged["_rng"])
    assert all(torch.equal(on["_weights"][k], logged["_weights"][k]) for k in on["_weights"])
    marks = {(m["of"], m["one_time"], m["at"]): m for m in on["clock_marks"]["marks"]}
    own, w = on["one_time"]["seconds"], pair["history"][-1]["train_s"]
    assert set(marks) == {("budget", c, b) for b in (0.5, 10.0, 1000.0) for c in (False, True)} | {
        ("pair", False, w),
        ("pair", True, w + pair["one_time"]["seconds"]),
    }
    assert all(m["clock"] == pytest.approx(m["at"] - own * m["one_time"]) for m in marks.values())
    for (_, _, at), m in marks.items():
        reached = 0 < m["clock"] <= on["history"][-1]["train_s"]
        assert ("step" in m) == reached == (set(m) == {"of", "at", "one_time", "clock", "step", "train_s", "val", "test"})
        assert not reached or m["train_s"] >= m["clock"]
        assert at < 1000.0 or not reached
    by_step = {h["step"]: h for h in on["history"]}
    same = [m for m in marks.values() if m.get("step") in by_step]
    assert all(m["val"] == by_step[m["step"]]["val"] and m["test"] == by_step[m["step"]]["test"] for m in same)
    assert on["clock_marks"]["seconds"] > 0 and json.loads((tmp_path / "on" / "summary.json").read_text())["clock_marks"] == on["clock_marks"]


@pytest.mark.parametrize("kind", ["token", "cloth"])
def test_a_mark_on_a_regular_evaluation_reads_the_same_weights(tmp_path, ticks, kind):
    """With the made-up clock, one second per step while a mark is left, the mark at 10 s falls on step 10, which is evaluated anyway."""
    s = run(kind, episodes(kind, tmp_path), tmp_path / "a", "mlp", None, log_test_every_eval=True, eval_at_seconds=[10.0])
    (m,), h = s["clock_marks"]["marks"], s["history"][0]
    assert m["step"] == h["step"] == 10 and m["val"] == h["val"] and m["test"] == h["test"]


@pytest.mark.parametrize("kind, mod", [("token", train), ("cloth", bunny)])
def test_all_the_seconds_of_the_one_time_work_are_told(tmp_path, graphs, ticks, monkeypatch, kind, mod):
    def slow(*args):
        for _ in range(100):
            uipc_accel.time.perf_counter()

    monkeypatch.setattr(mod, "warm_up", slow)
    s = run(kind, episodes(kind, tmp_path), tmp_path / "a", "mlp", StepOptions(no_sync=True, compile=True), log_test_every_eval=True)
    assert s["one_time"]["seconds"] >= 100 and s["history"][-1]["train_s"] < 100


@pytest.mark.parametrize("kind, mod, name", [("token", train, "evaluate_open_loop"), ("cloth", bunny, "eval_bunny_open_loop")])
def test_train_s_leaves_out_the_evaluations_at_given_times(tmp_path, ticks, monkeypatch, kind, mod, name):
    """Every open-loop evaluation takes 100 s of the made-up clock."""
    evaluate = getattr(mod, name)

    def slow(*args, **kw):
        for _ in range(100):
            uipc_accel.time.perf_counter()
        return evaluate(*args, **kw)

    monkeypatch.setattr(mod, name, slow)
    data, at = episodes(kind, tmp_path), [5.0, 15.0, 25.0]
    s = run(kind, data, tmp_path / "a", "mlp", StepOptions(no_sync=True), steps=40, log_test_every_eval=True, eval_at_seconds=at)
    assert sum("step" in m for m in s["clock_marks"]["marks"]) == 3 and s["clock_marks"]["seconds"] >= 600
    assert [h["train_s"] for h in s["history"]] == sorted(h["train_s"] for h in s["history"]) and s["history"][-1]["train_s"] < 100


def test_the_paired_run_must_be_the_other_networks(tmp_path):
    p, opts = tmp_path / "summary.json", StepOptions(no_sync=True, compile=True)
    history, once = [{"train_s": 1.0}, {"train_s": 2.5}], {"seconds": 8.0}
    p.write_text(json.dumps({"net": "mlp", "scene": "a", "seed": 10, "step_options": opts.record(), "history": history, "one_time": once}))
    assert uipc_accel.read_pair(p, "rigidformer", {"scene": "a", "seed": 10}, opts) == (2.5, 8.0)
    for net, same, o in (
        ("mlp", {"scene": "a", "seed": 10}, opts),
        ("rigidformer", {"scene": "b", "seed": 10}, opts),
        ("rigidformer", {"scene": "a", "seed": 11}, opts),
        ("rigidformer", {"scene": "a", "seed": 10, "floor_y": -1.0}, opts),
        ("rigidformer", {"scene": "a", "seed": 10}, StepOptions(no_sync=True)),
    ):
        with pytest.raises(ValueError, match="--eval-at-pair"):
            uipc_accel.read_pair(p, net, same, o)


@pytest.mark.parametrize("kind, keys", [("token", ["scene", "floor_y", "seed", "max_steps"]), ("cloth", ["scene", "seed", "max_steps"])])
def test_each_trainer_refuses_the_record_of_another_pair(tmp_path, kind, keys):
    data, other = episodes(kind, tmp_path), tmp_path / "other.json"
    run(kind, data, tmp_path / "mlp", "mlp", None, log_test_every_eval=True)
    s = json.loads((tmp_path / "mlp" / "summary.json").read_text())
    for key in keys:
        other.write_text(json.dumps(s | {key: "another" if key == "scene" else -5}))
        with pytest.raises(ValueError, match="--eval-at-pair"):
            run(kind, data, tmp_path / f"rf_{key}", "rigidformer", None, log_test_every_eval=True, eval_at_pair=other)


@pytest.mark.parametrize("kind", ["token", "cloth"])
def test_the_reader_reads_what_the_trainers_write(tmp_path, graphs, ticks, kind):
    """The MLP and then, evaluated at its clock as well, the RigidFormer: ``step1_equal_budget_read.py`` takes both records, and reads each
    network at each time at the best validation among its regular evaluations up to there and the one made at that time."""
    data, runs, opts, found = episodes(kind, tmp_path), tmp_path / "runs", StepOptions(no_sync=True, compile=True), {}
    # The made-up clock reads every step's end while a time is left, here always: 1000 s are never reached.
    more = {"steps": 40, "patience": 2, "min_gain": 0.05, "log_test_every_eval": True, "eval_at_seconds": [15.0, 1000.0]}
    for name, net in (("mlp", "mlp"), ("rf", "rigidformer")):
        found[name] = run(kind, data, runs / f"{name}_s7", net, opts, **more)
        more["eval_at_pair"] = runs / f"{name}_s7" / "summary.json"
    sc = reader.read_scene(runs, patience=2, min_gain=0.05)
    (pair,), key = sc["pairs"], {"token": "pos_rmse_mm_32", "cloth": "vertex_rmse_mm_32"}[kind]
    assert (sc["select_key"], sc["training_times_s"], sc["step_options"]) == (key, [15.0, 1000.0], {"no_sync": True, "compile": True})
    clock = {name: s["history"][-1]["train_s"] for name, s in found.items()}
    assert pair["equal_time"]["clock_s"] == clock and pair["equal_time"]["W_s"] == min(clock.values())
    for reading, of, one_time in (("equal_time", "pair", False), ("at_15s", "budget", False), ("at_15s_one_time", "budget", True)):
        for name, s in found.items():
            marks = [m for m in s["clock_marks"]["marks"] if (m["of"], m["one_time"]) == (of, one_time) and m["at"] < 1000.0]
            (m,) = marks or [{"clock": clock["mlp"]}]  # the MLP itself has no evaluation at a paired run's time: it is read at its own clock
            until = min(m["clock"], min(clock.values())) if of == "pair" else m["clock"]
            seen = [h["val"][key] for h in s["history"] if h["train_s"] <= until] + ([m["val"][key]] if "val" in m and m["clock"] <= until else [])
            assert pair[reading][name]["val"][32] == min(seen), (reading, name)


@pytest.mark.parametrize("kind, net", CASES)
@pytest.mark.parametrize(
    "opts, record, rel", [(StepOptions(fused_adamw=True), {"fused_adamw": True}, 1e-3), (StepOptions(amp="bf16"), {"amp": "bf16"}, 0.01)]
)
def test_fused_adamw_and_bf16_stay_close(tmp_path, kind, net, opts, record, rel):
    data = episodes(kind, tmp_path)
    off, on = run(kind, data, tmp_path / "off", net, None), run(kind, data, tmp_path / "on", net, opts)
    assert on["step_options"] == record
    assert_close(off, on, rel)
    assert opts.amp == "none" or on["history"] != off["history"]  # bf16 reaches the training steps: close, but not the same numbers


def test_bf16_stays_inside_the_network_and_out_of_the_evaluation():
    torch.manual_seed(0)
    model = UipcWorldModel(4, 3, 1, 0.01, torch.ones(3), net="rigidformer", dim=32, layers=1, heads=4)
    torch.nn.init.normal_(model.net.head.weight, std=0.1)  # starts at zero
    seen = []
    model.net.blocks[0].proj.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    q, v, c, dyn = torch.randn(2, 4, 3), torch.randn(2, 4, 3), torch.randn(2, 4, 1), torch.ones(2, 4, dtype=torch.bool)
    q1, v1 = model.step(q, v, c, dyn, amp=torch.bfloat16)
    q0, v0 = model.step(q, v, c, dyn)
    assert seen == [torch.bfloat16, torch.float32] and {t.dtype for t in (q1, v1, q0, v0)} == {torch.float32}
    assert not torch.equal(v0, v1) and torch.allclose(v0, v1, rtol=0.05, atol=0.05)
    (q1.sum() + v1.sum()).backward()
    assert {p.grad.dtype for p in model.parameters() if p.grad is not None} == {torch.float32}
    assert uipc_accel.run_net(torch.nn.Linear(3, 3), torch.bfloat16, torch.ones(1, 3)).dtype == torch.float32


def test_compiled_switches_every_block_to_the_fused_rotary_form():
    model = UipcWorldModel(4, 3, 1, 0.01, torch.ones(3), net="rigidformer", dim=32, layers=2, heads=4)
    blocks = [m for m in model.modules() if isinstance(m, Block)]
    assert len(blocks) == 2 and not any(m.fused_rope for m in blocks)
    uipc_accel.compiled(model.step, model)
    assert all(m.fused_rope for m in blocks)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_the_fused_rotary_form_is_bit_equal_when_run_eagerly(device):
    """``--compile`` switches the blocks to ``rope_rotate_fused``, the evaluations included, and those run eagerly in fp32."""
    torch.manual_seed(0)
    cos, sin = Rope3d(24, 10.0).to(device)(torch.randn(64, 130, 3, device=device))  # the stacks' 128 cubes and 2 registers
    x = torch.randn(64, 6, 130, 32, device=device)
    assert torch.equal(rope_rotate(x, cos, sin), rope_rotate_fused(x, cos, sin))


def test_adamw_keeps_its_settings_under_every_option():
    want = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 1e-4, "amsgrad": False, "maximize": False, "decoupled_weight_decay": True}
    for opts, own in ((StepOptions(), (None, False)), (StepOptions(fused_adamw=True), (True, False)), (ALL, (True, True))):
        opt, _ = uipc_accel.make_optimizer([torch.nn.Parameter(torch.zeros(3))], 1e-3, 10, opts, torch.device("cpu"))
        group = opt.param_groups[0]
        assert {k: group[k] for k in want} == want and (group["fused"], group["capturable"]) == own
        assert float(group["lr"]) == pytest.approx(1e-3)


def test_the_recorded_learning_rate_is_the_schedulers():
    lr, steps = 1e-3, 60
    p = torch.nn.Parameter(torch.zeros(1))
    opt, sched = uipc_accel.make_optimizer([p], lr, steps, StepOptions(), torch.device("cpu"))
    lr_device = torch.tensor(lr, dtype=torch.float32)
    mine = HostCosine(lr_device, lr, steps)
    for _ in range(steps):
        opt.step()
        sched.step()
        mine.step()
        assert lr_device.item() == torch.tensor(opt.param_groups[0]["lr"], dtype=torch.float32).item()
    assert lr_device.item() == pytest.approx(0.05 * lr)


@pytest.mark.parametrize("kind", ["token", "cloth"])
def test_the_gradient_is_clipped_at_one(tmp_path, monkeypatch, kind):
    limits, clip = [], torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, limit, **kw: (limits.append(limit), clip(params, limit, **kw))[1])
    run(kind, episodes(kind, tmp_path), tmp_path / "a", "mlp", None, steps=10)
    assert limits == [1.0] * 10


@gpu
@pytest.mark.parametrize("kind, net", CASES)
def test_compiled_and_recorded_steps_train_as_the_plain_one(tmp_path, kind, net):
    data = episodes(kind, tmp_path)
    off = run(kind, data, tmp_path / "off", net, None, steps=40, device="cuda")
    assert_same_bits(off, run(kind, data, tmp_path / "no_sync", net, StepOptions(no_sync=True), steps=40, device="cuda"))
    exact = dataclasses.replace(ALL, amp="none")
    on = run(kind, data, tmp_path / "exact", net, exact, steps=40, device="cuda")
    assert on["step_options"] == {k: v for k, v in ALL_RECORD.items() if k != "amp"} and on["one_time"]["steps"] == 5
    assert_close(off, on, 1e-3)
    assert_close(off, run(kind, data, tmp_path / "all", net, ALL, steps=40, device="cuda"), 0.05)


@gpu
@pytest.mark.parametrize("kind, net", CASES)
def test_the_one_time_work_before_the_clock_changes_no_bit(tmp_path, monkeypatch, kind, net):
    """All options: compiled and recorded on a throwaway window before training, or in the first training steps themselves; and with evaluations at
    given times, which wait for the device after every step."""
    data = episodes(kind, tmp_path)
    before = run(kind, data, tmp_path / "before", net, ALL, steps=40, device="cuda")
    marks = run(kind, data, tmp_path / "marks", net, ALL, steps=40, device="cuda", log_test_every_eval=True, eval_at_seconds=[0.01, 0.02, 1000.0])
    found = [m for m in marks["clock_marks"]["marks"] if "step" in m]
    assert len(found) == 2 and all(1 < m["step"] < 40 and m["train_s"] > 0 for m in found)
    monkeypatch.setattr(train if kind == "token" else bunny, "warm_up", lambda *a: None)
    during = run(kind, data, tmp_path / "during", net, ALL, steps=40, device="cuda")
    assert_same_bits(before, during)
    keys = ("step", "train_loss", "val")
    assert [[h[k] for k in keys] for h in marks["history"]] == [[h[k] for k in keys] for h in before["history"]]
    assert marks["test"] == before["test"] and all(torch.equal(marks["_weights"][k], before["_weights"][k]) for k in before["_weights"])
