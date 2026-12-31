"""The partner dance's tuning round (benchmarks/g1_partner_dance/README.md, "Rules"): the stop rule and its steps
(stop_rule.py, run.sh) and the pick (summarize.py), on made-up records. CPU only."""

import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import pytest

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "g1_partner_dance")


def load(name: str):
    """The benchmark's script ``name``.py as a module."""
    spec = importlib.util.spec_from_file_location(f"partner_dance_{name}", os.path.join(BENCH, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stop_rule = load("stop_rule")
summarize = load("summarize")


def curve(h, e, last: int = 15000) -> dict:
    """One run's means at its kept checkpoints 1,000 ... ``last``: the hold share h(i) and the global MPJPE e(i)."""
    return {i: {"hold_share": h(i), "mpjpe_g": e(i), "pair_success": 1.0} for i in range(1000, last + 1, 1000)}


def test_the_rule_stops_at_the_first_plateau():
    run = curve(lambda i: min(i, 8000) / 10000, lambda i: 0.1)  # 10 points a checkpoint up to 8,000, flat after
    assert stop_rule.stop_of([run], 15000) == (13000, "rule")  # at 12,000, H has still risen 3.3 points


def test_the_rule_never_stops_before_6000_and_otherwise_runs_to_the_cap():
    assert stop_rule.stop_of([curve(lambda i: 0.5, lambda i: 0.1)], 15000) == (6000, "rule")
    assert stop_rule.stop_of([curve(lambda i: i / 20000, lambda i: 0.1)], 15000) == (15000, "cap")  # still rising
    assert stop_rule.stop_of([curve(lambda i: 0.5, lambda i: 0.1 * 0.95 ** (i / 1000))], 15000) == (15000, "cap")  # error still falling
    assert stop_rule.stop_of([curve(lambda i: 0.5, lambda i: 0.1, last=2000)], 2000) == (2000, "cap")  # the smoke runs' cap


def test_the_rule_reads_three_checkpoint_means():
    run = curve(lambda i: 0.6 if i == 6000 else 0.5, lambda i: 0.1)  # one checkpoint's spike holds the rule off for three
    assert stop_rule.stop_of([run], 15000) == (9000, "rule")


def test_the_rule_averages_the_seeds():
    up, down = curve(lambda i: i / 20000, lambda i: 0.1), curve(lambda i: 1 - i / 20000, lambda i: 0.1)
    assert stop_rule.stop_of([up], 15000) == (15000, "cap")
    assert stop_rule.stop_of([up, down], 15000) == (6000, "rule")


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_window_stops_nothing(bad):
    run = curve(lambda i: 0.5, lambda i: bad if i == 4000 else 0.1)  # 4,000 is in a window (at i or i - 3,000) for i = 6,000-9,000
    assert stop_rule.stop_of([run], 15000) == (10000, "rule")


def test_the_kept_checkpoints():
    assert stop_rule.kept({"iterations": 15000, "ckpt_every": 1000}) == list(range(1000, 15001, 1000))
    assert stop_rule.kept({"iterations": 2000, "ckpt_every": 1000}) == [1000, 2000]
    with pytest.raises(ValueError, match="--ckpt_every"):
        stop_rule.kept({"iterations": 15000, "ckpt_every": 500})
    with pytest.raises(ValueError, match="--iterations"):
        stop_rule.kept({"iterations": 2500, "ckpt_every": 1000})


def write_eval(run, it: int, **values) -> str:
    """ndm-eval's means of checkpoint ``it`` (ckpt_<it>_eval.json), with ``values`` over the defaults; a value None is
    written as null, and a key given as ... is left out."""
    ev = {"norm_return": 0.8, "n_failed": 0.0, "failed": [], "mpjpe_g": 0.06, "mpjpe_l": 0.02, "pair_success": 1.0, "hold_share": 0.9,
          "hold_share_turn": 0.9, "grip_share": 0.85, "repeats": [{}, {}, {}]}  # fmt: skip
    ev.update(values)
    path = os.path.join(run, f"ckpt_{it:06d}_eval.json")
    json.dump({k: v for k, v in ev.items() if v is not ...}, open(path, "w"))
    return path


def test_read_evals_refuses_what_is_missing(tmp_path):
    run = str(tmp_path)
    write_eval(run, 1000)
    write_eval(run, 2000, mpjpe_g=math.nan)
    got = stop_rule.read_evals(run, [1000, 2000], grip=True, turn=False)
    assert got[1000] == {"hold_share": 0.9, "mpjpe_g": 0.06, "pair_success": 1.0}
    assert math.isnan(got[2000]["mpjpe_g"])  # a non-finite value is a result, not an error
    with pytest.raises(ValueError, match="ckpt_003000_eval.json"):
        stop_rule.read_evals(run, [1000, 3000], grip=True, turn=False)
    write_eval(run, 3000, hold_share=None)
    with pytest.raises(ValueError, match="ckpt_003000_eval.json"):
        stop_rule.read_evals(run, [3000], grip=True, turn=False)
    write_eval(run, 3000, mpjpe_g=...)
    with pytest.raises(ValueError, match="ckpt_003000_eval.json"):
        stop_rule.read_evals(run, [3000], grip=True, turn=False)
    write_eval(run, 3000, grip_share=...)  # evaluated without --grip
    assert stop_rule.read_evals(run, [3000], grip=False, turn=False)[3000]["hold_share"] == 0.9
    with pytest.raises(ValueError, match="--grip"):
        stop_rule.read_evals(run, [3000], grip=True, turn=False)


GPU = "NVIDIA A100-SXM4-80GB"


def write_run(root, name: str, *, seed: int = 5, grip: bool = True, cap: int = 15000, exit: int | None = 0, last: int | None = None,
              evals: bool = True, lr: float = 2e-4, h=lambda i: 0.5, e=lambda i: 0.1, tail: str = "",
              clip: str = "interhuman_1995.npz") -> str:  # fmt: skip
    """A made-up run of two-g1-hold-supertrack --lr 2e-4 on ``clip`` as run.sh and ndm-eval leave it: args.json, run.args,
    gpu.txt, train.out (ending in ``tail``), train_log.csv, train_end.json (``exit``; None: none), the kept checkpoints up
    to ``last`` (default: the cap) as empty files and, with ``evals``, their evaluations (hold share h(i), MPJPE e(i))."""
    run = os.path.join(str(root), name)
    os.makedirs(run)
    clip = os.path.join(str(root), "home", "data", clip)
    args = {"config": "two-g1-hold-supertrack", "seed": seed, "log_dir": run, "motions": "interhuman", "paired": True, "grip": grip,
            "shared_state": True, "motion_dir": clip, "iterations": cap, "ckpt_every": 1000, "lr": lr}  # fmt: skip
    json.dump(args, open(os.path.join(run, "args.json"), "w"))
    open(os.path.join(run, "run.args"), "w").write("\n".join(["two-g1-hold-supertrack", clip, str(seed), "--lr", "2e-4"]) + "\n")
    open(os.path.join(run, "gpu.txt"), "w").write(GPU + "\n")
    open(os.path.join(run, "train.out"), "w").write(f"[it 50] ...\n{tail}\n")
    last = cap if last is None else last
    log = f"iteration,wall_h,sim_steps,wm_loss,it_per_s\n{last},{last * 2.4e-5:.4f},{last * 4096},0.1,27.5\n"
    open(os.path.join(run, "train_log.csv"), "w").write(log)
    if exit is not None:
        open(os.path.join(run, "train_end.json"), "w").write(json.dumps({"exit": exit}))
    for i in range(1000, last + 1, 1000):
        open(os.path.join(run, f"ckpt_{i:06d}.pt"), "w").close()
        if evals:
            write_eval(run, i, hold_share=h(i), mpjpe_g=e(i), **({} if grip else {"grip_share": ...}))
    return run


def fake_evaluator(calls: list, grip: bool = True):
    """stop_rule.run_eval's stand-in: records each command and writes what ndm-eval would. In the all-checkpoint mode, each
    kept checkpoint's means; with --ckpt, three results of that checkpoint to --out_json. Without the grip's measures unless
    ``grip``, and with the turn's share only for a command with --turn."""

    def run_eval(cmd):
        calls.append(cmd)
        run = cmd[cmd.index("--run_dir") + 1]
        if "--ckpt" in cmd:
            res = {"norm_return": 0.8, "n_failed": 0, "failed": [], "mpjpe_g": 0.06, "pair_success": 1.0, "hold_share": 0.9,
                   **({"hold_share_turn": 0.9} if "--turn" in cmd else {}), **({"grip_share": 0.85} if grip else {}),
                   "pairs": {"interhuman_1995": {"success": True}}, "per_clip": {"a": 0.8}, "per_clip_err": {"a": {}},
                   "iteration": int(cmd[cmd.index("--ckpt") + 1][-9:-3]), "wall_time": 1200.0}  # fmt: skip
            json.dump([{**res, "repeat": r} for r in range(3)], open(cmd[cmd.index("--out_json") + 1], "w"))
        else:
            for f in sorted(os.listdir(run)):
                if f.startswith("ckpt_") and f.endswith(".pt"):
                    without = ([] if grip else ["grip_share"]) + ([] if "--turn" in cmd else ["hold_share_turn"])
                    write_eval(run, int(f[5:11]), **dict.fromkeys(without, ...))

    return run_eval


def test_the_evaluation_options_come_from_the_run():
    a = {"motions": "interhuman", "paired": True, "grip": True, "motion_dir": "/data/x/interhuman_1995.npz"}
    assert stop_rule.eval_options(a) == ["--motions", "interhuman", "--paired", "--grip", "--motion_dir", "/data/x/interhuman_1995.npz",
                                         "--turn", "4.1", "6.3"]  # fmt: skip
    assert stop_rule.eval_options({**a, "grip": False, "motion_dir": "interhuman_2255.npz"}) == [
        "--motions", "interhuman", "--paired", "--motion_dir", "interhuman_2255.npz", "--turn", "3.46"]  # fmt: skip
    assert "--turn" not in stop_rule.eval_options({**a, "motion_dir": "interhuman_2544_11to26.npz"})  # no turn given for this clip
    with pytest.raises(ValueError, match="--paired"):
        stop_rule.eval_options({**a, "paired": False})


def test_evaluate_runs_the_all_checkpoint_evaluations(tmp_path, monkeypatch):
    monkeypatch.delenv("PY", raising=False)
    run = write_run(tmp_path, "st_lr-2e-4_1995_s5", cap=2000, evals=False)
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.evaluate(run)
    args = json.load(open(os.path.join(run, "args.json")))
    assert calls == [[sys.executable, "-m", "ndm_gym.evaluate", "--run_dir", run, *stop_rule.eval_options(args), "--repeats", "3"]]


def test_a_grip_run_evaluated_without_the_grip_is_refused(tmp_path, monkeypatch):
    run = write_run(tmp_path, "st_lr-2e-4_1995_s5", cap=2000, evals=False)
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator([], grip=False))
    with pytest.raises(ValueError, match="--grip"):
        stop_rule.evaluate(run)


def test_evaluate_leaves_a_broken_run(tmp_path, monkeypatch):
    run = write_run(tmp_path, "st_lr-2e-4_1995_s5", exit=1, last=3000, evals=False, tail="RuntimeError: CUDA error")
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.evaluate(run)
    assert calls == []


def test_the_group_step_writes_the_records(tmp_path, monkeypatch):
    monkeypatch.delenv("PY", raising=False)
    a, b = write_run(tmp_path, "st_lr-2e-4_1995_s5"), write_run(tmp_path, "st_lr-2e-4_1995_s6", seed=6)
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.group([a, b])
    opts = stop_rule.eval_options(json.load(open(os.path.join(a, "args.json"))))
    assert calls == [[sys.executable, "-m", "ndm_gym.evaluate", "--run_dir", r, "--ckpt", f"{r}/ckpt_006000.pt", *opts, "--repeats", "3",
                      "--out_json", f"{r}/final.json"] for r in (a, b)]  # fmt: skip
    rec = json.load(open(os.path.join(a, "stop.json")))
    assert rec["run"] == {"config": "two-g1-hold-supertrack", "options": ["--lr", "2e-4"], "clip": "interhuman_1995.npz", "seed": 5}
    assert rec["group"] == ["st_lr-2e-4_1995_s5", "st_lr-2e-4_1995_s6"] and (rec["stop"], rec["reason"]) == (6000, "rule")
    assert list(rec["checkpoints"]) == [str(i) for i in range(1000, 15001, 1000)]
    assert rec["checkpoints"]["6000"] == {"hold_share": 0.5, "mpjpe_g": 0.1, "pair_success": 1.0}
    assert json.load(open(os.path.join(b, "stop.json")))["run"]["seed"] == 6
    ev = json.load(open(os.path.join(a, "eval.json")))
    assert [r["repeat"] for r in ev] == [0, 1, 2] and not any("per_clip" in r or "per_clip_err" in r for r in ev)
    want = {"iteration": 15000, "minutes": 21.6, "sim_steps": 61440000, "it_per_s": 27.5, "ms_per_iteration": 36.36, "gpu": GPU,
            "diverged": 0}  # fmt: skip
    assert json.load(open(os.path.join(a, "train.json"))) == want


def test_the_diverged_episodes_are_recorded(tmp_path):
    """train.json's ``diverged``: the last count in the training's output (train.py prints it when it grew)."""
    tail = "it 750: episodes ended for a diverged simulation so far: 7\nit 800 | 0.057 h | ...\n" \
           "it 800: episodes ended for a diverged simulation so far: 15\nit 850 | 0.060 h | ..."  # fmt: skip
    run = write_run(tmp_path, "sm_hold_1922_s6", tail=tail)
    assert stop_rule.train_record(run)["diverged"] == 15
    with open(os.path.join(run, "train.out"), "ab") as f:
        f.write(b"\xff\n")  # a byte that is not text, as a library or a compiler may print
    assert stop_rule.train_record(run)["diverged"] == 15


def test_a_broken_run_is_recorded_as_failing(tmp_path, monkeypatch):
    ok = write_run(tmp_path, "st_lr-2e-4_1995_s5", h=lambda i: min(i, 8000) / 10000)
    tail = (f'Traceback (most recent call last):\n  File "{tmp_path}/copy/ndm_gym/train.py", line 9, in <module>\n'
            f"FileNotFoundError: [Errno 2] No such file or directory: '{tmp_path}/home/data/interhuman_1995.npz'")  # fmt: skip
    broken = write_run(tmp_path, "st_lr-2e-4_1995_s6", seed=6, exit=1, last=3000, tail=tail)
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.group([ok, broken])
    rec = json.load(open(os.path.join(broken, "stop.json")))
    assert (rec["reason"], rec["stop"], rec["exit"], rec["last_checkpoint"]) == ("broken", None, 1, 3000) and "checkpoints" not in rec
    assert rec["error"] == "FileNotFoundError: [Errno 2] No such file or directory: 'interhuman_1995.npz'"
    assert [c[c.index("--run_dir") + 1] for c in calls] == [ok]  # no final evaluation of the broken run
    assert json.load(open(os.path.join(ok, "stop.json")))["stop"] == 13000  # its stop as a group of one
    for run in (ok, broken):
        for f in ("stop.json", "eval.json", "train.json"):
            if os.path.exists(os.path.join(run, f)):
                assert str(tmp_path) not in open(os.path.join(run, f)).read(), (run, f)


TRACE = 'Traceback (most recent call last):\n  File "{root}/copy/ndm_gym/train.py", line 700, in <module>\n    main()\n'
TORCH_CUDA = ("RuntimeError: CUDA error: an illegal memory access was encountered\n"
              "CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.\n"
              "For debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
              "Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n")  # fmt: skip
CHAIN = "\nDuring handling of the above exception, another exception occurred:\n\n"
STEPS = "".join(f"[it {i}] ...\n" for i in range(5))


@pytest.mark.parametrize("tail, want", [
    (TRACE + TORCH_CUDA, TORCH_CUDA.strip()),  # PyTorch's hints follow its CUDA error: the record keeps the error with them
    (TRACE + "ValueError: bad\n" + "".join(f"shutdown {i}\n" for i in range(9)), "ValueError: bad\nshutdown 0\nshutdown 1\nshutdown 2\nshutdown 3"),
    ("".join(f"[it {i}] ...\n" for i in range(9)) + "Segmentation fault", "[it 5] ...\n[it 6] ...\n[it 7] ...\n[it 8] ...\nSegmentation fault"),
    (TRACE + "OSError: ~/ndm-gym/data/x.npz, ~other/y.npz\n", "OSError: x.npz, y.npz"),  # a path under a home folder is one too
    # not an exception that Python only reports: a destructor's while the training ends, a thread's before a signal ends it
    (TRACE + "ValueError: bad\nbye\nException ignored in: <function Mesh.__del__ at 0x7f>\n" + TRACE + "TypeError: late\n", "ValueError: bad\nbye"),
    ("Exception in thread Thread-3 (watch):\n" + TRACE + "OSError: gone\n" + STEPS, STEPS.strip()),
    ("Exception in thread Thread-3 (watch):\n" + TRACE + "KeyError: 3\n" + CHAIN + TRACE + "OSError: gone\n" + STEPS, STEPS.strip()),
    ("Exception in thread Thread-3 (watch):\n" + TRACE + "OSError: gone\n" + TRACE + "KeyError: 3\n" + CHAIN + TRACE + "ValueError: bad\n",
     "ValueError: bad"),  # the training's own, raised while it handled another one
])  # fmt: skip
def test_a_broken_runs_error_is_its_exception(tmp_path, tail, want):
    """The exception that ended the training, at most five lines from it on, not a hint or a line printed after it, nor an
    exception that did not end it; with no traceback of it, the output's last five lines."""
    run = write_run(tmp_path, "r", exit=1, last=3000, tail=tail.format(root=tmp_path))
    assert stop_rule.training_end(run, json.load(open(os.path.join(run, "args.json"))))["error"] == want


def test_a_clip_without_a_turn_goes_through_both_steps(tmp_path, monkeypatch):
    """Five of the seven dances have no turn: they are evaluated without --turn, and have no turn's share."""
    run, calls = write_run(tmp_path, "st_hold_1922_s6", evals=False, clip="interhuman_1922.npz"), []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.evaluate(run)
    stop_rule.group([run])
    assert len(calls) == 2 and not any("--turn" in cmd for cmd in calls)
    assert ["hold_share_turn" in ev for ev in json.load(open(f"{run}/eval.json"))] == [False] * 3


def test_a_failed_final_evaluation_leaves_the_old_records(tmp_path, monkeypatch):
    run = write_run(tmp_path, "st_lr-2e-4_1995_s5")
    old = {"group": ["st_lr-2e-4_1995_s5"], "stop": 9000, "reason": "rule"}
    json.dump(old, open(os.path.join(run, "stop.json"), "w"))

    def failing(cmd):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(stop_rule, "run_eval", failing)
    with pytest.raises(subprocess.CalledProcessError):
        stop_rule.group([run])
    assert json.load(open(os.path.join(run, "stop.json"))) == old  # stop.json comes last: a group step cut short leaves no new stop


def test_a_second_group_step_keeps_the_complete_finals(tmp_path, monkeypatch):
    """The cluster can stop a group step: called again, it makes only the final evaluations that are missing or cut short."""
    runs = [write_run(tmp_path, f"st_lr-2e-4_1995_s{s}", seed=s) for s in (5, 6, 7)]
    calls = []
    fake = fake_evaluator(calls)

    def cut(cmd):
        if runs[2] in cmd:  # stopped while the third run's file is being written
            open(f"{runs[2]}/final.json", "w").write('[{"hold_share": 0.9')
            raise subprocess.CalledProcessError(-15, cmd)
        fake(cmd)

    monkeypatch.setattr(stop_rule, "run_eval", cut)
    with pytest.raises(subprocess.CalledProcessError):
        stop_rule.group(runs)
    monkeypatch.setattr(stop_rule, "run_eval", fake)
    for want in ([runs[2]], []):  # the second call makes the third run's; a third call makes none
        calls.clear()
        stop_rule.group(runs)
        assert [c[c.index("--run_dir") + 1] for c in calls] == want
    assert [json.load(open(f"{r}/stop.json"))["stop"] for r in runs] == [6000] * 3


def test_a_group_step_stopped_while_writing_a_record_can_be_called_again(tmp_path, monkeypatch):
    run = write_run(tmp_path, "st_lr-2e-4_1995_s5")
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator([]))

    def cut(obj, f, **kwargs):
        f.write('{"run": ')
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(stop_rule.json, "dump", cut)
        with pytest.raises(KeyboardInterrupt):
            stop_rule.write(f"{run}/stop.json", {})
    stop_rule.group([run])
    assert json.load(open(f"{run}/stop.json"))["stop"] == 6000


@pytest.mark.parametrize("old", [[9000] * 3, [6000] * 2])
def test_finals_of_another_checkpoint_or_too_few_are_made_again(tmp_path, monkeypatch, old):
    run, calls = write_run(tmp_path, "st_lr-2e-4_1995_s5"), []
    json.dump([{"iteration": i} for i in old], open(f"{run}/final.json", "w"))
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.group([run])
    assert len(calls) == 1 and [r["iteration"] for r in json.load(open(f"{run}/eval.json"))] == [6000] * 3


def test_a_broken_seed_leaves_the_rule_to_the_others(tmp_path, monkeypatch):
    runs = [write_run(tmp_path, "st_lr-2e-4_1995_s5", h=lambda i: i / 20000),  # on its own it runs to the cap
            write_run(tmp_path, "st_lr-2e-4_1995_s6", seed=6, exit=1, last=8000, tail="ValueError: bad"),
            write_run(tmp_path, "st_lr-2e-4_1995_s7", seed=7, h=lambda i: 1 - i / 20000)]  # fmt: skip
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.group(runs)
    recs = [json.load(open(f"{r}/stop.json")) for r in runs]
    assert [(r["stop"], r["reason"]) for r in recs] == [(6000, "rule"), (None, "broken"), (6000, "rule")]
    assert all(r["group"] == [os.path.basename(p) for p in runs] for r in recs) and len(calls) == 2


def test_the_time_per_iteration_is_the_median_after_1000(tmp_path):
    run = write_run(tmp_path, "r")
    rows = [(50, 1.0), (1000, 2.0), (1050, 8.0), (1100, 10.0), (1150, 12.5)]  # the first 1,000 iterations don't count
    log = "iteration,wall_h,sim_steps,wm_loss,it_per_s\n" + "".join(f"{i},0.1,4096,0.1,{s}\n" for i, s in rows)
    open(f"{run}/train_log.csv", "w").write(log)
    assert stop_rule.train_record(run)["ms_per_iteration"] == 100.0
    open(f"{run}/train_log.csv", "w").write("".join(log.splitlines(True)[:3]))  # broke by iteration 1,000
    assert stop_rule.train_record(run)["ms_per_iteration"] is None


def test_the_evaluations_run_from_the_repository(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # on the cluster, -m from another folder imports another checkout's ndm_gym
    out = tmp_path / "cwd.txt"
    stop_rule.run_eval([sys.executable, "-c", f"import os; open({str(out)!r}, 'w').write(os.getcwd())"])
    assert os.path.samefile(out.read_text(), os.path.join(BENCH, "..", ".."))


def test_a_relative_run_is_evaluated_by_its_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = "st_lr-2e-4_1995_s5"
    write_run(tmp_path, name, cap=2000, evals=False)
    calls = []
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls))
    stop_rule.evaluate(name)
    stop_rule.group([name])
    run = os.path.join(os.getcwd(), name)
    assert calls[0][calls[0].index("--run_dir") + 1] == run and calls[1][calls[1].index("--ckpt") + 1] == f"{run}/ckpt_002000.pt"
    assert json.load(open(os.path.join(run, "stop.json")))["group"] == [name]


@pytest.mark.parametrize("case, match", [
    ("no record", "how its training ended"),
    ("early", "before the cap"),
    ("error after the cap", "after its cap"),
    ("another lr", "differ in lr"),
    ("no evaluation", "ckpt_002000_eval.json"),
    ("the same run twice", "twice"),
    ("the same seed twice", "seed 5"),
    ("another group", "another group"),
    ("two evaluations of a checkpoint", "not three"),
    ("no turn's share", "--turn"),
    ("the grip's measures without the grip", "trained without --grip"),
    ("final evaluations without the grip's measures", "--grip"),
])  # fmt: skip
def test_the_group_step_refuses(tmp_path, monkeypatch, case, match):
    """Each time without a record, and before any evaluation unless the final ones themselves are at fault."""
    calls, finals = [], case == "final evaluations without the grip's measures"
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator(calls, grip=not finals))
    run = write_run(tmp_path, "a", cap=2000, exit={"no record": None, "error after the cap": 1}.get(case, 0), last=1000 if case == "early" else None,
                    grip=case != "the grip's measures without the grip")  # fmt: skip
    runs = [run]
    if case in ("another lr", "the same seed twice"):
        other = {"seed": 6, "lr": 4e-4} if case == "another lr" else {}
        runs.append(write_run(tmp_path, "b", cap=2000, **other))
    if case == "the same run twice":
        runs.append(run)
    if case == "no evaluation":
        os.remove(os.path.join(run, "ckpt_002000_eval.json"))
    if case == "another group":
        json.dump({"group": ["a", "z"]}, open(os.path.join(run, "stop.json"), "w"))
    if case == "two evaluations of a checkpoint":
        write_eval(run, 2000, repeats=[{}, {}])
    if case == "no turn's share":
        write_eval(run, 2000, hold_share_turn=...)
    if case == "the grip's measures without the grip":
        write_eval(run, 2000)
    with pytest.raises(ValueError, match=match):
        stop_rule.group(runs)
    assert len(calls) == finals and (case == "another group" or not any(os.path.exists(os.path.join(r, "stop.json")) for r in runs))


@pytest.mark.parametrize("step, case", [
    *((step, case) for step in ("evaluate", "group") for case in ("no args.json", "a cut args.json", "--ckpt_every", "--paired")),
    ("group", "a cut evaluation"),
])  # fmt: skip
def test_every_refusal_names_its_run(tmp_path, monkeypatch, step, case):
    monkeypatch.setattr(stop_rule, "run_eval", fake_evaluator([]))
    name = "st_lr-2e-4_1995_s5"
    run = write_run(tmp_path, name, cap=2000)
    path = os.path.join(run, "args.json")
    args = json.load(open(path))
    if case == "no args.json":
        os.remove(path)
    elif case == "a cut args.json":
        open(path, "w").write('{"config": "two-g1')
    elif case == "a cut evaluation":
        open(os.path.join(run, "ckpt_002000_eval.json"), "w").write('{"hold_share": 0.9')
    else:
        json.dump({**args, **({"ckpt_every": 500} if case == "--ckpt_every" else {"paired": False})}, open(path, "w"))
    with pytest.raises(ValueError, match=name):
        stop_rule.evaluate(run) if step == "evaluate" else stop_rule.group([run])


RUN_SH = os.path.join(BENCH, "run.sh")
STUB = """import os, signal, sys, time
open(os.environ["FAKE_LOG"], "a").write(" ".join(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["-m", "ndm_gym.train"]:
    if os.environ["FAKE_TRAIN"] == "fail":
        print("Traceback (most recent call last):\\nRuntimeError: CUDA error: an illegal memory access was encountered")
        sys.exit(3)
    if os.environ["FAKE_TRAIN"] == "sleep":
        open(os.path.join(sys.argv[sys.argv.index("--log_dir") + 1], "started"), "w").close()
        time.sleep(30)
    if os.environ["FAKE_TRAIN"] == "term":
        os.kill(os.getpid(), signal.SIGTERM)
"""


@pytest.fixture
def stubs(tmp_path):
    """run.sh's environment: a stub PY that appends its arguments to $FAKE_LOG and, as ``-m ndm_gym.train``, acts by
    $FAKE_TRAIN (ok: exits 0; fail: a traceback, exit 3; sleep: touches <log_dir>/started and sleeps 30 s; term: kills
    itself with SIGTERM), every other call exiting 0; a stub nvidia-smi on PATH; and a clip file. Returns (env, the calls' log, the clip)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "py").write_text(f"#!{sys.executable}\n{STUB}")
    (bin_dir / "nvidia-smi").write_text(f"#!/bin/sh\necho '{GPU}'\n")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    clip = tmp_path / "interhuman_1995.npz"
    clip.write_bytes(b"")
    env = {**os.environ, "PY": str(bin_dir / "py"), "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(tmp_path / "calls.txt")}
    return env, tmp_path / "calls.txt", str(clip)


def run_sh(env, clip: str, run: str, mode: str) -> subprocess.CompletedProcess:
    argv = ["bash", RUN_SH, "two-g1-hold-supertrack", clip, "5", run, "--lr", "2e-4"]
    return subprocess.run(argv, env={**env, "FAKE_TRAIN": mode}, capture_output=True, text=True, timeout=60)


def test_run_sh_trains_then_evaluates(tmp_path, stubs):
    env, log, clip = stubs
    run = str(tmp_path / "r")
    p = run_sh(env, clip, run, "ok")
    assert p.returncode == 0, p.stderr
    assert log.read_text().splitlines() == [
        f"-m ndm_gym.train --config two-g1-hold-supertrack --motion_dir {clip} --seed 5 --log_dir {run} --lr 2e-4",
        f"benchmarks/g1_partner_dance/stop_rule.py --evaluate {run}",
    ]
    assert open(os.path.join(run, "run.args")).read().splitlines() == ["two-g1-hold-supertrack", clip, "5", "--lr", "2e-4"]
    assert open(os.path.join(run, "gpu.txt")).read().strip() == GPU
    assert json.load(open(os.path.join(run, "train_end.json"))) == {"exit": 0}


def test_run_sh_records_a_failed_training(tmp_path, stubs):
    env, log, clip = stubs
    run = str(tmp_path / "r")
    assert run_sh(env, clip, run, "fail").returncode == 0
    assert json.load(open(os.path.join(run, "train_end.json"))) == {"exit": 3}
    assert "CUDA error" in open(os.path.join(run, "train.out")).read()
    assert log.read_text().splitlines()[-1] == f"benchmarks/g1_partner_dance/stop_rule.py --evaluate {run}"  # it records the break


@pytest.mark.parametrize("problem", ["an existing folder", "a missing clip"])
def test_run_sh_refuses(tmp_path, stubs, problem):
    env, log, clip = stubs
    run = tmp_path / "r"
    if problem == "an existing folder":
        run.mkdir()
    else:
        os.remove(clip)
    p = run_sh(env, clip, str(run), "ok")
    assert p.returncode == 2 and (str(run) if problem == "an existing folder" else clip) in p.stderr and not log.exists()
    assert problem == "an existing folder" or not run.exists()


def test_run_sh_prints_its_usage_from_any_folder():
    p = subprocess.run(["bash", "run.sh"], cwd=BENCH, capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "Usage: bash benchmarks/g1_partner_dance/run.sh" in p.stderr


@pytest.mark.parametrize("smi", ["exit 0", "exit 9"], ids=["prints nothing", "fails"])
def test_run_sh_refuses_without_a_gpu(tmp_path, stubs, smi):
    env, log, clip = stubs
    (tmp_path / "bin" / "nvidia-smi").write_text(f"#!/bin/sh\n{smi}\n")
    p = run_sh(env, clip, str(tmp_path / "r"), "ok")
    assert p.returncode == 2 and "gave no GPU's name" in p.stderr
    assert not (tmp_path / "r").exists() and not log.exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP], ids=lambda s: s.name)
def test_a_signal_leaves_no_training_record(tmp_path, stubs, sig):
    env, log, clip = stubs
    run = tmp_path / "r"
    argv = ["bash", RUN_SH, "two-g1-hold-supertrack", clip, "5", str(run)]

    def caught():
        signal.signal(sig, signal.SIG_DFL)  # bash can't trap a signal that the tests' own caller ignores (nohup)

    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    proc = subprocess.Popen(argv, env={**env, "FAKE_TRAIN": "sleep"}, start_new_session=True, preexec_fn=caught, **quiet)
    try:
        deadline = time.time() + 20
        while not (run / "started").exists():
            assert proc.poll() is None and time.time() < deadline
            time.sleep(0.05)
        os.killpg(proc.pid, sig)  # as Slurm signals the whole job
        assert proc.wait(timeout=10) == 143
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    assert not (run / "train_end.json").exists() and len(log.read_text().splitlines()) == 1


def test_a_training_stopped_alone_leaves_no_record(tmp_path, stubs):
    env, log, clip = stubs
    run = tmp_path / "r"
    assert run_sh(env, clip, str(run), "term").returncode == 143  # the cluster may signal the training alone: it did not end on its own
    assert not (run / "train_end.json").exists() and len(log.read_text().splitlines()) == 1


def test_the_picks_are_the_rounds():
    """test_configs.PICK, which the configurations are tested against, is the pick the round's committed records give."""
    from test_configs import PICK

    _, picks = summarize.round_table(os.path.join(BENCH, "a100_runs", "round"))
    assert picks == {name: (f"--{pick[0]}", pick[1]) if pick else () for name, pick in PICK.items()}


def cand(hold: float, mpjpe: float, fails: int = 0, nan: int = 0) -> dict:
    """A candidate's score from six final evaluations, three per clip, each with this hold share and global MPJPE:
    ``fails`` of them with pair_success 0, and the last ``nan`` with a NaN MPJPE."""
    evs = [{"pair_success": 0.0 if i < fails else 1.0, "hold_share": hold, "mpjpe_g": math.nan if i >= 6 - nan else mpjpe} for i in range(6)]
    stop = {"reason": "rule"}
    return summarize.score({"interhuman_1995.npz": summarize.evaluations(stop, evs[:3]), "interhuman_2255.npz": summarize.evaluations(stop, evs[3:])})


def test_the_candidates_are_the_rules():
    from test_configs import ROUND  # tests/ is on the path, as test_shared_state imports test_paired_tracking

    assert summarize.CANDIDATES == {n: [()] + [(f"--{o}", v) for o, _, v in c] for n, c in ROUND.items()}


@pytest.mark.parametrize("cands, want", [
    ([cand(0.80, 0.06), cand(0.85, 0.07), cand(0.83, 0.05)], 1),   # the highest hold share; 0.83 is two points off
    ([cand(0.85, 0.07), cand(0.84, 0.05)], 1),                     # exactly one point apart: tied, the lower MPJPE
    ([cand(0.95, 0.05, fails=1), cand(0.80, 0.06)], 1),            # a failed evaluation leaves the candidate out
    ([cand(0.95, 0.05, nan=1), cand(0.80, 0.06)], 1),              # so does a non-finite MPJPE
    ([cand(0.90, 0.05, fails=2), cand(0.70, 0.05, fails=1), cand(0.95, 0.05, fails=3)], 1),  # none at six: the most
    ([cand(0.80, 0.05, nan=1), cand(0.795, 0.06, fails=1)], 1),    # five each, tied: without an MPJPE after with one
    ([cand(0.80, 0.05), cand(0.80, 0.05)], 0),                     # an exact tie: the rules' order
])  # fmt: skip
def test_the_pick(cands, want):
    assert summarize.pick(cands) == want


def test_a_broken_run_is_three_failures_holding_nothing():
    assert summarize.evaluations({"reason": "broken"}, None) == [(False, 0.0, None)] * 3


SHORT = {"two-g1-hold-supertrack": "st", "two-g1-hold-supermimic": "sm"}


def name_of(config: str, change: tuple, clip: str, seed: int = 5) -> str:
    """The run's folder: e.g. st_lr-2e-4_1995_s5."""
    return f"{SHORT[config]}_{change[0][2:] + '-' + change[1] if change else 'base'}_{clip[11:15]}_s{seed}"


def write_record(root, config: str, change: tuple, clip: str, *, holds=(0.5, 0.5, 0.5), mpjpe: float = 0.07, stop: int = 6000, reason: str = "rule",
                 seed: int = 5, group: list | None = None, ckpt_hold: float = 0.5, evals: bool = True, eval_it: int | None = None,
                 grip: bool = True) -> str:  # fmt: skip
    """One run's records as the group step leaves them: stop.json (its checkpoints' hold share ``ckpt_hold``) and, unless
    it broke or ``evals`` is False, eval.json (an evaluation per hold share in ``holds``, with the MPJPE ``mpjpe``, of the
    checkpoint ``eval_it`` (default: the stop), with the grip's measures if ``grip``)."""
    name = name_of(config, change, clip, seed)
    run = os.path.join(str(root), name)
    os.makedirs(run)
    rec = {"run": {"config": config, "options": list(change), "clip": clip, "seed": seed}, "group": group or [name]}
    if reason == "broken":
        error = "RuntimeError: CUDA error: an illegal memory access was encountered"
        rec.update(stop=None, reason="broken", exit=1, last_checkpoint=3000, error=error)
    else:
        ckpts = {str(i): {"hold_share": ckpt_hold, "mpjpe_g": mpjpe, "pair_success": 1.0} for i in range(1000, 15001, 1000)}
        rec.update(stop=stop, reason=reason, checkpoints=ckpts)
        if evals:
            gripped = {"grip_share": 0.9} if grip else {}
            res = [{"pair_success": 1.0, "hold_share": h, "mpjpe_g": mpjpe, "n_failed": 0.0, "repeat": r, "iteration": eval_it or stop, **gripped}
                   for r, h in enumerate(holds)]  # fmt: skip
            json.dump(res, open(os.path.join(run, "eval.json"), "w"))
    json.dump(rec, open(os.path.join(run, "stop.json"), "w"))
    return run


def write_round(root, special: dict | None = None) -> None:
    """The round's 20 runs: hold share 0.5 and MPJPE 0.07 everywhere, stopped at 6,000 by the rule, except ``special``,
    each run's name → its write_record keywords."""
    for config, cands in summarize.CANDIDATES.items():
        for change in cands:
            for clip in summarize.CLIPS:
                write_record(root, config, change, clip, **(special or {}).get(name_of(config, change, clip), {}))


def test_the_round_table(tmp_path):
    write_round(tmp_path, {
        "st_lr-2e-4_1995_s5": {"holds": (0.92, 0.91, 0.913), "mpjpe": 0.061, "stop": 9000},
        "st_lr-2e-4_2255_s5": {"holds": (0.88, 0.88, 0.88), "mpjpe": 0.0616, "stop": 15000, "reason": "cap"},
        "st_st_fail_w-10_2255_s5": {"reason": "broken"},
    })  # fmt: skip
    table, picks = summarize.round_table(str(tmp_path))
    lines = table.splitlines()
    assert lines[0] == ("| algorithm | change | hold share, 1995 | hold share, 2255 | hold share, mean | global MPJPE (mm) | evaluations succeeded "
                        "| stops (1995, 2255) |")  # fmt: skip
    assert "| SuperTrack | `--lr 2e-4` | 91.4 % | 88.0 % | 89.7 % | 61.3 | 6 of 6 | 9,000 (rule), 15,000 (cap) |" in lines
    assert "| SuperTrack | `--st_fail_w 10` | 50.0 % | 0.0 % | 25.0 % | — | 3 of 6 | 6,000 (rule), broken |" in lines
    assert [ln.split(" | ")[:2] for ln in lines[2:]] == [["| " + a, c] for a, cs in (("SuperTrack", ["none", "`--st_fail_w 10`", "`--st_balance_w 2`",
        "`--lr 2e-4`", "`--imag_start_perturb 0.3`"]), ("SuperMimic", ["none", "`--reward_std_scale 0.5`", "`--action_noise 0.2`", "`--lr 2e-4`",
        "`--imag_start_perturb 0`"])) for c in cs]  # fmt: skip
    assert picks == {"two-g1-hold-supertrack": ("--lr", "2e-4"), "two-g1-hold-supermimic": ()}  # SuperMimic's five tie exactly


def test_the_table_reads_the_final_evaluations(tmp_path):
    write_round(tmp_path, {"sm_base_1995_s5": {"ckpt_hold": 0.99}})  # the rule's evaluations at 0.99, the final ones at 0.5
    table, _ = summarize.round_table(str(tmp_path))
    row = next(ln for ln in table.splitlines() if ln.startswith("| SuperMimic | none |"))
    assert row.split(" | ")[2] == "50.0 %"


def test_the_summary_prints_the_table_and_the_picks(tmp_path, capsys):
    write_round(tmp_path, {"sm_action_noise-0.2_1995_s5": {"holds": (0.6, 0.6, 0.6)}})
    summarize.main(["round", "--records", str(tmp_path)])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| algorithm | change |") and len(out) == 2 + 10 + 2
    assert out[-2:] == ["SuperTrack's pick: the configuration itself", "SuperMimic's pick: `--action_noise 0.2`"]


@pytest.mark.parametrize("case, run", [
    ("missing", "sm_lr-2e-4_2255_s5"),
    ("extra", "st_base_1995_s6"),
    ("group", "st_base_2255_s5"),
    ("no eval.json", "sm_action_noise-0.2_1995_s5"),
    ("two evaluations", "st_lr-2e-4_1995_s5"),
    ("another checkpoint's evaluations", "sm_base_2255_s5"),
    ("evaluations without the grip", "st_base_1995_s5"),
])  # fmt: skip
def test_the_summary_refuses(tmp_path, case, run):
    special = {"group": {"group": [run, "st_base_2255_s6"]}, "no eval.json": {"evals": False}, "two evaluations": {"holds": (0.5, 0.5)},
               "another checkpoint's evaluations": {"eval_it": 9000}, "evaluations without the grip": {"grip": False}}.get(case)  # fmt: skip
    special = {run: special} if special else None
    write_round(tmp_path, special)
    if case == "missing":
        shutil.rmtree(os.path.join(str(tmp_path), run))
    if case == "extra":
        write_record(tmp_path, "two-g1-hold-supertrack", (), "interhuman_1995.npz", seed=6)
    with pytest.raises(ValueError, match=re.escape(run)):
        summarize.round_table(str(tmp_path))
