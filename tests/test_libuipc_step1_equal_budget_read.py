"""``benchmarks/libuipc/step1_equal_budget_read.py`` on two made-up runs whose readings are worked out by hand (CPU, no data)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks.libuipc import step1_bunny_train as bunny, step1_equal_budget_read as reader, step1_train as train

# The validation errors at 32 frames, one evaluation every 250 steps, stopping with patience 4 and a minimum gain of 1 %. The MLP: 3 s per
# evaluation, 6 s of one-time work; it stops at step 2,000, after 24 s; best at 1,000. The RigidFormer: 9.6 s per evaluation, 12 s; it stops at
# step 4,000, after 153.6 s; best at 3,000.
MLP_CURVE = [10.0, 8.0, 6.0, 5.0, 5.0, 5.0, 5.0, 5.0]
RF_CURVE = [12.0, 9.0, 7.0, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.8, 2.7, 2.6, 2.6, 2.6, 2.6, 2.6]
RF_EARLY = [3.0, 3.1, 3.2, 3.3, 3.4]  # stops at step 1,250; best at 250
# The errors of the evaluations at given times, by (time, one-time work included); "pair": when the MLP stopped.
MLP_AT = {(10, False): 5.6, (20, False): 5.2, (10, True): 9.4, (20, True): 5.1}
RF_AT = {(10, False): 11.5, (20, False): 9.1, (40, False): 5.9, (80, False): 3.3, ("pair", False): 7.9}
RF_AT |= {(20, True): 13.0, (40, True): 7.2, (80, True): 4.2, (160, True): 2.5, ("pair", True): 9.3}
TIMES = (10, 20, 40, 80, 160, 320)
OPTIONS = {"no_sync": True, "fused_adamw": True, "amp": "bf16", "compile": True, "cuda_graph": True, "empty_compile_cache": True}
SIX = (10, 11, 12, 13, 14, 15)
WORDS = (" %, level)", " %, RF lower)", " %, MLP lower)", " %, mixed)")


def summary(net: str, seed: int, curve: list[float], secs: float, once: float, at: dict, scale: float, w: tuple | None = None) -> dict:
    """A run's record: ``secs`` of training per evaluation, ``once`` one-time seconds, the errors ``at`` the given times, each at the first step
    that ends at or after its place on the training clock, and ``w``, the two clocks at which its MLP stopped. The test errors are the
    validation errors times ``scale``; those at 8 and 16 frames are a quarter and a half of those at 32."""

    def errors(v: float) -> dict:
        return {kind: {f"pos_rmse_mm_{h}": v * h / 32 * f for h in (8, 16, 32)} for kind, f in (("val", 1.0), ("test", scale))}

    hist = [
        {"step": 250 * i, "train_loss": 0.1, "train_s": round(secs * i, 3), "val_s": 0.5 * i, "test_s": 0.4 * i} | errors(v)
        for i, v in enumerate(curve, 1)
    ]
    marks = []
    for name, *ats in [(t, t, t) for t in TIMES] + ([("pair", *w)] if w else []):
        for included, time_s in zip((False, True), ats, strict=True):
            m = {"of": "pair" if name == "pair" else "budget", "at": time_s, "one_time": included, "clock": time_s - once * included}
            if (name, included) in at:
                step = math.ceil(m["clock"] * 250 / secs - 1e-9)
                m |= {"step": step, "train_s": round(step * secs / 250, 3)} | errors(at[name, included])
            marks.append(m)
    best = hist[curve.index(min(curve))]
    return {
        "scene": "kirchhoff_rod_bending",
        "net": {"mlp": "mlp", "rf": "rigidformer"}[net],
        "size": {"mlp": 512, "rf": 128}[net],
        "seed": seed,
        "steps_run": hist[-1]["step"],
        "max_steps": 12000,
        "patience": 4,
        "min_gain": 0.01,
        "stop_reason": "plateau",
        "best_step": best["step"],
        "best_val_metric": {"pos_rmse_mm_32": min(curve)},
        "test": dict(best["test"]),
        "history": hist,
        "log_test_every_eval": True,
        "step_options": dict(OPTIONS),
        "one_time": {"steps": 5, "seconds": once},
        "clock_marks": {"seconds": 0.3, "marks": marks},
    }


def two_runs(seed: int, mlp_scale: float = 1.1, rf_scale: float = 1.2) -> dict[str, dict]:
    return {
        "mlp": summary("mlp", seed, MLP_CURVE, 3.0, 6.0, MLP_AT, mlp_scale),
        "rf": summary("rf", seed, RF_CURVE, 9.6, 12.0, RF_AT, rf_scale, w=(24.0, 30.0)),
    }


def write(folder: Path, pairs: dict[int, dict[str, dict | None]]) -> Path:
    """One folder per run; None: a run without a summary."""
    for seed, runs in pairs.items():
        for net, s in runs.items():
            (folder / f"{net}_s{seed}").mkdir(parents=True)
            if s is not None:
                (folder / f"{net}_s{seed}" / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    return folder


def read(folder: Path) -> dict:
    return reader.read_scene(folder, patience=4, min_gain=0.01)


def tables(folder: Path) -> str:
    return "\n".join(reader.scene_tables(read(folder), [32]))


def mark(s: dict, time_s: float | str, included: bool) -> dict:
    return next(m for m in s["clock_marks"]["marks"] if (m["of"] if time_s == "pair" else m["at"], m["one_time"]) == (time_s, included))


def test_both_networks_are_read_at_equal_steps_equal_time_and_given_times(tmp_path):
    (p,) = read(write(tmp_path, {10: two_runs(10)}))["pairs"]
    # time: (MLP's checkpoint, its error, RF's checkpoint, its error). Of the regular evaluations (MLP one every 3 s, RF every 9.6 s) only those up to
    # the time are read: at 10 s the MLP has 750 (6.0), the RF 250 (12.0); each made one at that time, at steps 834 (10.008 s) and 261 (10.0224 s).
    alone = {
        10: (834, 5.6, 261, 11.5),
        20: (1000, 5.0, 500, 9.0),  # both networks' evaluations at 20 s are worse than their best before it
        40: (1000, 5.0, 1042, 5.9),  # the MLP stopped at 24 s and keeps its best
        80: (1000, 5.0, 2084, 3.3),
        160: (1000, 5.0, 3000, 2.6),  # the RF stopped at 153.6 s
        320: (1000, 5.0, 3000, 2.6),
    }
    # With the one-time work included, the MLP's training clock stands 6 s earlier, the RF's 12 s.
    included = {
        10: (334, 9.4, None, None),  # 4 s of training; the RF's one-time work alone takes longer
        20: (1000, 5.0, 209, 13.0),  # 14 s; 8 s, before the RF's first regular evaluation
        40: (1000, 5.0, 730, 7.2),  # 28 s: the evaluation at 750 came at 28.8 s
        80: (1000, 5.0, 1750, 4.0),  # 68 s
        160: (1000, 5.0, 3855, 2.5),  # 148 s: this evaluation is lower than any the stopping rule saw
        320: (1000, 5.0, 3000, 2.6),
    }
    for tail, want in (("", alone), ("_one_time", included)):
        for t, (mlp_step, mlp, rf_step, rf) in want.items():
            r = p[f"at_{t}s{tail}"]
            assert (r["mlp"]["ckpt_step"], r["rf"]["ckpt_step"]) == (mlp_step, rf_step), (t, tail)
            assert r["mlp"]["val"][32] == mlp and r["mlp"]["val"][8] == mlp / 4 and r["mlp"]["test"][32] == pytest.approx(1.1 * mlp)
            assert r["mlp"]["stopped"] == (t >= 40) and r["rf"]["stopped"] == (t >= (320 if tail else 160))
            if rf is None:
                assert r["rf"]["val"] is None and r["rf"]["test"] is None and r["rf_vs_mlp_pct"] == {"val": None, "test": None}
            else:
                assert r["rf"]["val"][32] == rf and r["rf"]["test"][32] == pytest.approx(1.2 * rf)
                assert r["rf_vs_mlp_pct"]["val"][32] == round(100 * (rf - mlp) / mlp, 2)
    # W: the MLP stopped first. The RF is evaluated when it passes 24 s; with the one-time work included, 30 s, after 18 s of its own training.
    w, c = p["equal_time"], p["equal_time_one_time"]
    assert (w["clock_s"], w["W_s"], w["longer_run"], w["step_at_W"]) == ({"mlp": 24.0, "rf": 153.6}, 24.0, "rf", 625)
    assert (w["rf"]["ckpt_step"], w["rf"]["val"][32], w["mlp"]["val"][32], w["rf_vs_mlp_pct"]["val"][32]) == (625, 7.9, 5.0, 58.0)
    assert (c["clock_s"], c["W_s"], c["longer_run"], c["step_at_W"]) == ({"mlp": 30.0, "rf": 165.6}, 30.0, "rf", 469)
    assert (c["rf"]["ckpt_step"], c["rf"]["val"][32], c["rf_vs_mlp_pct"]["val"][32]) == (469, 9.3, 86.0)
    # The weaker network's best is 5.0: the MLP has it after 1,000 steps, the RF after 1,250. Equal steps: at 2,000, where the MLP stopped.
    t, u = p["time_to_target"], p["time_to_target_one_time"]
    assert (t["mlp"], t["rf"], t["rf_over_mlp_time"]) == ({"step": 1000, "seconds": 12.0}, {"step": 1250, "seconds": 48.0}, 4.0)
    assert (u["mlp"]["seconds"], u["rf"]["seconds"], u["rf_over_mlp_time"]) == (18.0, 60.0, 3.33)
    e = p["equal_steps"]
    assert (e["S"], e["stopped_first"], e["mlp"]["val"][32], e["rf"]["val"][32], e["rf"]["ckpt_step"]) == (2000, "mlp", 5.0, 3.5, 2000)
    assert p["runs"]["rf"] == {"steps_run": 4000, "best_step": 3000, "stop_reason": "plateau", "one_time_s": 12.0, "mark_delay_s": 0.032}


def test_the_mlp_is_read_at_its_regular_evaluations_when_the_rf_stops_first(tmp_path):
    # The RF stops at 1,250 steps, after 10 s; the MLP had 750 (6.0) by then, and 5.0 only from 12 s on. With the one-time work included: 22 s
    # against the MLP's 30 s. At 22 s, 16 s into its training, the MLP had 1,250 (5.0); at 20 s the RF, 8 s into its own, had 1,000 (3.3).
    rf = summary("rf", 10, RF_EARLY, 2.0, 12.0, {(10, False): 3.4, (20, True): 3.3}, 1.2, w=(24.0, 30.0))
    (p,) = read(write(tmp_path, {10: {"mlp": two_runs(10)["mlp"], "rf": rf}}))["pairs"]
    w, c = p["equal_time"], p["equal_time_one_time"]
    assert (w["W_s"], w["longer_run"], w["step_at_W"], w["mlp"]["ckpt_step"], w["mlp"]["val"][32]) == (10.0, "mlp", 750, 750, 6.0)
    assert (w["rf"]["ckpt_step"], w["rf"]["val"][32], w["rf_vs_mlp_pct"]["val"][32]) == (250, 3.0, -50.0)
    assert (c["W_s"], c["longer_run"], c["step_at_W"], c["mlp"]["ckpt_step"], c["mlp"]["val"][32]) == (22.0, "mlp", 1250, 1000, 5.0)
    assert (p["at_20s_one_time"]["rf"]["ckpt_step"], p["at_20s_one_time"]["rf"]["stopped"], p["at_40s"]["rf"]["stopped"]) == (250, False, True)
    text = tables(tmp_path)
    assert "| 10 | 1,250, RF | 1,000 / 250 | 5.00 / 3.00 (-40.0 %) | 5.50 / 3.60 (-34.5 %) |" in text
    assert "| 10 | 30.0 / 22.0 | 22.0 | MLP: 1,250 | 1,000 / 250 | 5.00 / 3.00 (-40.0 %) | 5.50 / 3.60 (-34.5 %) |" in text


def test_every_table_with_times_is_printed_twice_and_a_missing_value_says_none(tmp_path):
    pairs = {seed: two_runs(seed) for seed in SIX}
    # Seed 11's RF needs 9 s of one-time work: at 10 s it had trained for 1 s, to step 27, which ends at 1.037 s.
    pairs[11]["rf"] = summary("rf", 11, RF_CURVE, 9.6, 9.0, RF_AT | {(10, True): 14.0}, 1.2, w=(24.0, 30.0))
    assert mark(pairs[11]["rf"], 10, True)["step"] == 27
    text = tables(write(tmp_path, pairs))
    m56, m62, m94, m103 = (", ".join([v] * 6) for v in ("5.60", "6.16", "9.40", "10.34"))  # the MLP's errors by seed
    r115, r138 = (", ".join([v] * 6) for v in ("11.50", "13.80"))  # the RF's
    for row in (
        "| 10 | 2,000, MLP | 1,000 / 2,000 | 5.00 / 3.50 (-30.0 %) | 5.50 / 4.20 (-23.6 %) |",  # equal steps
        "| mean (6 of 6 pairs) |  |  | 5.00 / 3.50 (-30.0 %, RF lower) | 5.50 / 4.20 (-23.6 %, RF lower) |\n"
        "| pairs |  |  | 6 / 0 / 0 / 0 | 6 / 0 / 0 / 0 |",
        "| 10 | 24.0 / 153.6 | 24.0 | RF: 625 | 1,000 / 625 | 5.00 / 7.90 (+58.0 %) | 5.50 / 9.48 (+72.4 %) |",  # equal time
        "| mean (6 of 6 pairs) |  |  |  |  | 5.00 / 7.90 (+58.0 %, MLP lower) | 5.50 / 9.48 (+72.4 %, MLP lower) |\n"
        "| pairs |  |  |  |  | 0 / 6 / 0 / 0 | 0 / 6 / 0 / 0 |",
        "| 10 | 30.0 / 165.6 | 30.0 | RF: 469 | 1,000 / 469 | 5.00 / 9.30 (+86.0 %) | 5.50 / 11.16 (+102.9 %) |",
        "| 10 | 5.00 | 1,000 / 1,250 | 12.0 / 48.0 | 4.00 | 18.0 / 60.0 | 3.33 |",
        "| 10 | 0 of 6 / 0 of 6 | 5.60 / 11.50 (+105.4 %, MLP lower) | 6.16 / 13.80 (+124.0 %, MLP lower) |\n"
        f"| by seed |  | {m56} / {r115} | {m62} / {r138} |\n| pairs |  | 0 / 6 / 0 / 0 | 0 / 6 / 0 / 0 |",
        "| 10 | 0 of 6 / 0 of 6 | 9.40 / 14.00 [1 of 6] | 10.34 / 16.80 [1 of 6] |\n"
        f"| by seed |  | {m94} / none, 14.00, none, none, none, none | {m103} / none, 16.80, none, none, none, none |\n"
        "| pairs |  | 0 / 1 / 0 / 5 | 0 / 1 / 0 / 5 |",
        "| 160 | 6 of 6 / 0 of 6 | 5.00 / 2.50 (-50.0 %, RF lower) | 5.50 / 3.00 (-45.5 %, RF lower) |",
        "| 320 | 6 of 6 / 6 of 6 | 5.00 / 2.60 (-48.0 %, RF lower) | 5.50 / 3.12 (-43.3 %, RF lower) |",
    ):
        assert row in text, row
    for t in TIMES[1:]:
        assert text.count(f"\n| {t} | ") == 2, t  # no time is left out
    for table in ("Equal time", "Fixed times"):
        assert text.count(f"\n{table}, training time alone: ") == text.count(f"\n{table}, one-time work included: ") == 1
    assert "One-time work before the training clock: 6.0 / 11.5 s (MLP / RF, mean)." in text
    assert "time to the target, not engineered" in text and "began at most 0.037 s of training after it" in text
    assert "Options of the training step: no_sync, fused_adamw, amp bf16, compile, cuda_graph, empty_compile_cache." in text


@pytest.mark.parametrize(
    "mlp_scale, rf_scales, cell, pairs",
    [
        # Equal steps, S = 2,000: test errors MLP 5.0 and RF 3.5, times each run's scale. -23.6 % in the means and the RF lower in six of six ...
        (1.1, [1.2] * 6, "5.50 / 4.20 (-23.6 %, RF lower)", "6 / 0 / 0 / 0"),
        # ... and in five of six: seed 13's RF has 5.6. Mean RF: (5 x 4.2 + 5.6) / 6 = 4.433.
        (1.1, [1.2, 1.2, 1.2, 1.6, 1.2, 1.2], "5.50 / 4.43 (-19.4 %, mixed)", "5 / 1 / 0 / 0"),
        # 5.25 against 5.0 is 5 % exactly: level, although the MLP is lower in every pair. With 5.2605 it is not.
        (1.0, [1.5] * 6, "5.00 / 5.25 (+5.0 %, level)", "0 / 6 / 0 / 0"),
        (1.0, [1.503] * 6, "5.00 / 5.26 (+5.2 %, MLP lower)", "0 / 6 / 0 / 0"),
    ],
)
def test_the_word_beside_the_means_of_six_pairs(tmp_path, mlp_scale, rf_scales, cell, pairs):
    text = tables(write(tmp_path, {seed: two_runs(seed, mlp_scale, scale) for seed, scale in zip(SIX, rf_scales, strict=True)}))
    assert f"| mean (6 of 6 pairs) |  |  | 5.00 / 3.50 (-30.0 %, RF lower) | {cell} |\n| pairs |  |  | 6 / 0 / 0 / 0 | {pairs} |\n" in text


def test_the_words_limits():
    def word(pct: float, rf_lower: int, mlp_lower: int) -> str:
        return reader.word({"rf_vs_mlp_pct": pct, "rf_lower_pairs": rf_lower, "mlp_lower_pairs": mlp_lower}, 6)

    assert word(5.0, 0, 6) == word(-5.0, 6, 0) == word(0.4, 2, 4) == "level"  # up to 5 %, whatever the pairs say
    assert (word(-5.01, 6, 0), word(5.01, 0, 6)) == ("RF lower", "MLP lower")
    assert word(-30.0, 5, 1) == word(30.0, 1, 5) == word(-30.0, 5, 0) == word(-30.0, 3, 3) == "mixed"  # beyond it, but not in every pair


def test_incomplete_pairs_are_listed_and_fewer_than_six_have_no_word(tmp_path):
    text = tables(write(tmp_path / "five", {seed: two_runs(seed) for seed in SIX[:5]} | {15: two_runs(15) | {"rf": None}}))
    assert text.count("| 15 | no summary: rf | ") == 4 and text.count("| mean (5 of 6 pairs) |") == 4 and not any(w in text for w in WORDS)
    assert "| 80 | 5 of 5 / 0 of 5 | 5.00 / 3.30 (-34.0 %) | " in text
    text = tables(write(tmp_path / "three", {seed: two_runs(seed) for seed in SIX[:3]}))
    assert "| mean (3 of 3 pairs) |  |  | 5.00 / 3.50 (-30.0 %) | 5.50 / 4.20 (-23.6 %) |" in text and not any(w in text for w in WORDS)


def test_runs_without_one_time_work_have_one_clock(tmp_path):
    """Without --compile and --cuda-graph a run has no one-time work, and without --eval-at-seconds only the RF's evaluation at the MLP's time."""
    runs = two_runs(10)
    for s in runs.values():
        s["step_options"] = {"no_sync": True}
        del s["one_time"]
        s["clock_marks"]["marks"] = [m for m in s["clock_marks"]["marks"] if m["of"] == "pair" and not m["one_time"]]
    del runs["mlp"]["clock_marks"]
    text = tables(write(tmp_path, {10: runs}))
    assert "| 10 | 24.0 / 153.6 | 24.0 | RF: 625 | 1,000 / 625 | 5.00 / 7.90 (+58.0 %) | 5.50 / 9.48 (+72.4 %) |" in text
    assert "| 10 | 5.00 | 1,000 / 1,250 | 12.0 / 48.0 | 4.00 |\n" in text
    assert "one-time work included" not in text and "Fixed times" not in text and "Options of the training step: no_sync." in text


def strip(m: dict) -> None:
    for k in ("step", "train_s", "val", "test"):
        del m[k]


@pytest.mark.parametrize(
    "change, match",
    [
        # who trained it, for how long, and what it kept
        (lambda m, r: m.update(seed=11), "is a run of 'mlp' with seed 11"),
        (lambda m, r: r.update(net="mlp"), "is a run of 'mlp' with seed 10"),
        (lambda m, r: m.update(patience=5), r"patience 5 is not 4 \(--patience\)"),
        (lambda m, r: m.pop("log_test_every_eval"), "holds no test metrics and clocks per evaluation"),
        (lambda m, r: m["history"].pop(3), "are not every 250 steps up to steps_run 2000"),
        (lambda m, r: m.update(best_step=1250), "is not the first minimum of the history, step 1000"),
        (lambda m, r: m.update(stop_reason="max_steps"), "does not replay: the rule fires at evaluation 8 of 8"),
        (lambda m, r: m["test"].update(pos_rmse_mm_32=5.52), "the test logged at the best step differs from the final test"),
        (lambda m, r: r["history"][4].update(test_s=1.5), "the clock test_s runs backwards"),
        (lambda m, r: r["history"][7]["test"].update(pos_rmse_mm_32=math.nan), "that cannot be ordered"),
        # the evaluations at given times
        (lambda m, r: m.pop("one_time"), "lacks 'one_time'"),
        (lambda m, r: m["clock_marks"]["marks"].pop(), "holds evaluations at"),
        (lambda m, r: m["clock_marks"]["marks"].append({"of": "pair", "at": 24.0, "one_time": False, "clock": 24.0}), "holds evaluations at"),
        (lambda m, r: r["clock_marks"]["marks"].pop(), "holds evaluations at"),
        (lambda m, r: m["clock_marks"]["marks"].append(dict(mark(m, 40, False))), "is given twice"),
        (lambda m, r: mark(r, 80, True).update(clock=69.0), "does not follow from 12.0 s of one-time work"),
        (lambda m, r: strip(mark(m, 20, False)), "is missing, although the run trained for 24.0 s"),
        (lambda m, r: mark(m, 10, False).update(step=700), "is out of place"),  # after 9 s it was past step 750
        (lambda m, r: mark(m, 10, False).update(train_s=9.9), "is out of place"),  # more than one step early
        (lambda m, r: mark(m, 10, False).update(train_s=12.1), "is out of place"),  # after the regular evaluation at 1,000
        (lambda m, r: mark(r, 10, True).update(mark(r, 20, True) | {"at": 10, "clock": -2.0}), "is out of place"),  # before the start
        (lambda m, r: mark(m, 20, True).update(step=1250, train_s=15.0), "differs from the regular evaluation at the same step 1250"),
        (lambda m, r: [mark(r, "pair", c).update(at=t, clock=t - 12.0 * c) for c, t in ((0, 23.99), (1, 29.99))], "for the time of its MLP"),
        # the runs beside each other
        (lambda m, r: r["step_options"].pop("fused_adamw"), "is trained unlike the runs beside it: {'step_options'"),
        (lambda m, r: r.update(max_steps=8000), "is trained unlike the runs beside it: {'max_steps': '8000, not 12000'}"),
        (lambda m, r: [r["clock_marks"]["marks"].remove(mark(r, 320, c)) for c in (False, True)], "is trained unlike the runs beside it: {'times'"),
    ],
)
def test_a_record_that_cannot_be_of_these_trainers_stops_the_reader(tmp_path, change, match):
    runs = two_runs(10)
    change(runs["mlp"], runs["rf"])
    with pytest.raises(reader.RecordError, match=match):
        read(write(tmp_path, {10: runs}))


def test_the_runs_of_a_folder_belong_together(tmp_path, capsys):
    pairs = {10: two_runs(10), 11: two_runs(11)}
    pairs[11]["rf"]["size"] = 192
    with pytest.raises(reader.RecordError, match="rf_s11/summary.json: is trained unlike the runs beside it: {'size': '192, not 128'}"):
        read(write(tmp_path / "sizes", pairs))
    write(tmp_path / "names", {10: two_runs(10)})
    (tmp_path / "names" / "mlp_10").mkdir()
    with pytest.raises(reader.RecordError, match="a run's folder is named mlp_s<seed> or rf_s<seed>"):
        read(tmp_path / "names")
    # A folder without a pair stops the reader before a table of any folder is printed or written.
    whole, half, out = write(tmp_path / "whole", {10: two_runs(10)}), write(tmp_path / "half", {10: two_runs(10) | {"rf": None}}), tmp_path / "t.json"
    with pytest.raises(reader.RecordError, match="half: no seed with a summary.json of both networks"):
        reader.main(["--runs", str(whole), "--runs", str(half), "--out-json", str(out)])
    assert capsys.readouterr().out == "" and not out.exists()


def test_the_replayed_stopping_rule_is_the_trainers():
    for curve in (MLP_CURVE, RF_CURVE):
        assert [n for n in range(len(curve) + 1) if reader.plateaued(curve[:n], 4, 0.01)] == [len(curve)]
    seen = set()
    for curve in np.random.default_rng(0).uniform(0.9, 1.1, (50, 12)).tolist():
        for n, patience, min_gain in itertools.product(range(13), (0, 1, 2, 4), (0.0, 0.01, 0.1)):
            got = {rule(curve[:n], patience, min_gain) for rule in (reader.plateaued, train.plateaued, bunny._plateaued)}
            assert len(got) == 1, (curve[:n], patience, min_gain)
            seen |= got
    assert seen == {False, True}


def test_command_line(tmp_path, capsys):
    a, b, out = write(tmp_path / "a", {10: two_runs(10)}), write(tmp_path / "b", {11: two_runs(11)}), tmp_path / "tables.json"
    reader.main(["--runs", str(a), "--runs", str(b), "--out-json", str(out)])
    printed = capsys.readouterr().out
    assert printed.count("| val 8f | val 16f | val 32f | test 8f | test 16f | test 32f |") == 10  # each scene's five tables with errors
    scenes = json.loads(out.read_text(encoding="utf-8"))["scenes"]
    assert [sc["runs"] for sc in scenes] == [str(a), str(b)] and scenes[0]["training_times_s"] == [10, 20, 40, 80, 160, 320]
    assert scenes[0]["means"]["equal_time"]["val"]["32"]["rf_vs_mlp_pct"] == 58.0 and scenes[0]["step_options"] == OPTIONS
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        reader.main(["--runs", str(a), "--out-json", str(out)])
    reader.main(["--runs", str(a), "--horizons", "8", "32"])
    assert "| val 8f | val 32f | test 8f | test 32f |" in capsys.readouterr().out
    with pytest.raises(reader.RecordError, match="patience 4 is not 5"):
        reader.main(["--runs", str(a), "--patience", "5"])
