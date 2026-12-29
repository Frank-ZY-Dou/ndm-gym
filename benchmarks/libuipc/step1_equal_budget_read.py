"""Equal-steps and equal-time tables for the MLP and RigidFormer runs of ``step1_train.py`` and ``step1_bunny_train.py`` (``docs/libuipc.md``).

``--runs`` names one folder per scene. It holds one run per network and seed, ``mlp_s<seed>`` and ``rf_s<seed>``, all trained with
``--log-test-every-eval``, the same options and the same ``--eval-at-seconds``; the RigidFormer's run also with ``--eval-at-pair``, its MLP's
``summary.json``. Only the summaries are read, nothing is evaluated again. A network is always read at its best validation evaluation up to
the point in question, the checkpoint that a run stopped there would have kept:

- Equal steps: S is the step at which the first of a pair's two runs stopped. The learning-rate schedule spans the maximum number of steps
  wherever a run stops, so a run's first S steps do not depend on its stop.
- Equal time: W is the training clock of the run that stopped first. The RigidFormer trains after its MLP and is also evaluated when it passes
  the MLP's W. Should it stop first, the MLP is read at its regular evaluations up to W.
- Fixed times (``--eval-at-seconds``): both networks are also evaluated at these times. A run that has stopped keeps its last best.
- Time to the target: when each network first reaches the weaker one's best validation error, at the regular evaluations.

The clock holds the training steps and no evaluation. The one-time work before it, compiling and recording the step, is recorded apart: every
table with times comes once for the training time alone and once with each run's own one-time seconds added.

Every summary is checked against the trainer that wrote it: the evaluation steps, the best step, the stopping rule replayed on the logged
validation curve, and the place of each timed evaluation on the clock. A mismatch stops the reader. A seed without both runs is listed.

Example::

    python benchmarks/libuipc/step1_equal_budget_read.py --runs logs/libuipc/equal_time/bunny_cloth --out-json logs/libuipc/bunny_cloth.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

NETS = ("mlp", "rf")
NET_NAMES = {"mlp": "mlp", "rf": "rigidformer"}
HORIZONS = (8, 16, 32)
COLUMNS = tuple((kind, h) for kind in ("val", "test") for h in HORIZONS)
RUN_RE = re.compile(r"^(?P<net>mlp|rf)_s(?P<seed>0|[1-9]\d*)$")
# The settings that all runs of a folder share, and those that all runs of a network share, as far as their trainer records them.
SAME = ("scene", "floor_y", "floor_delta", "floor_mode", "k_patches", "n_modes", "max_steps", "batch", "window", "lr", "step_options")
SAME_NET = ("size", "layers", "heads", "use_token_id", "params")
CLOCKS = (("", "training time alone"), ("_one_time", "one-time work included"))  # the readings with times: suffix of the name, clock
LEVEL_PCT = 5.0  # the networks are level where their means differ by at most this much of the MLP's
WORD_PAIRS = 6  # a word needs this many pairs: all of them in one direction has a chance of 1 in 32 when neither network is better
EVAL_TOL_MM = 0.01  # two evaluations of the same weights agree to this
CLOCK_TOL_S = 0.002  # the trainers round their clocks to 1 ms
END_SLACK_S = 0.1  # a time without an evaluation lies after the run's end from 1.5 steps and this before its last evaluation on


class RecordError(ValueError):
    """A summary is missing, malformed or inconsistent with the trainer that wrote it."""


def plateaued(history: list[float], patience: int, min_gain: float) -> bool:
    """The trainers' stopping rule (``step1_train.plateaued``), repeated here so that reading needs no PyTorch."""
    if patience <= 0 or len(history) <= patience:
        return False
    return min(history[-patience:]) > (1.0 - min_gain) * min(history[:-patience])


def first_min(curve: list[float]) -> int:
    """Index of the checkpoint the trainers keep: the first minimum."""
    return curve.index(min(curve))


def check_run(s: dict, net: str, seed: int, patience: int, min_gain: float) -> dict:
    """What the tables need of a summary, checked against its trainer: identity, evaluation steps, best step, stopping rule and clocks."""
    if (s["net"], s["seed"]) != (NET_NAMES[net], seed):
        raise RecordError(f"is a run of {s['net']!r} with seed {s['seed']}")
    for key, want in (("patience", patience), ("min_gain", min_gain)):
        if s.get(key, want) != want:  # the cloth trainer does not record them
            raise RecordError(f"{key} {s[key]} is not {want} (--{key.replace('_', '-')})")
    if not s.get("log_test_every_eval"):
        raise RecordError("holds no test metrics and clocks per evaluation (--log-test-every-eval)")
    ((select_key, best_val),) = s["best_val" if "best_val" in s else "best_val_metric"].items()
    family = select_key[: select_key.index("_mm_")]
    hist, max_steps = s["history"], s["max_steps"]
    steps, curve = [e["step"] for e in hist], [e["val"][select_key] for e in hist]
    interval, n = steps[0], len(steps)
    if steps != [interval * i for i in range(1, n)] + [min(interval * n, max_steps)] or steps[-1] != s["steps_run"]:
        raise RecordError(f"the evaluation steps {steps} are not every {interval} steps up to steps_run {s['steps_run']}")
    best = first_min(curve)
    if (steps[best], curve[best]) != (s["best_step"], best_val):
        raise RecordError(f"best_step {s['best_step']} ({best_val}) is not the first minimum of the history, step {steps[best]} ({curve[best]})")
    fired = next((k for k in range(1, n + 1) if plateaued(curve[:k], patience, min_gain)), None)
    if (s["stop_reason"], fired) != ("plateau", n) and (s["stop_reason"], fired, steps[-1]) != ("max_steps", None, max_steps):
        raise RecordError(f"stop_reason {s['stop_reason']!r} at step {steps[-1]} does not replay: the rule fires at evaluation {fired} of {n}")
    val, test = ([{h: float(e[kind][f"{family}_mm_{h}"]) for h in HORIZONS} for e in hist] for kind in ("val", "test"))
    if any(abs(test[best][h] - s["test"][f"{family}_mm_{h}"]) > EVAL_TOL_MM for h in HORIZONS):
        raise RecordError(f"the test logged at the best step differs from the final test by more than {EVAL_TOL_MM} mm")
    for key in ("train_s", "val_s", "test_s"):
        clock = [0.0] + [e[key] for e in hist]
        if clock != sorted(clock):
            raise RecordError(f"the clock {key} runs backwards")
    return {
        "net": net,
        "steps_run": steps[-1],
        "best_step": s["best_step"],
        "stop_reason": s["stop_reason"],
        "family": family,
        "select_key": select_key,
        "steps": steps,
        "curve": curve,
        "val": val,
        "test": test,
        "train_s": [float(e["train_s"]) for e in hist],
        "same": {key: s.get(key) for key in SAME} | {"select_key": select_key, "interval": interval},
        "same_net": {key: s.get(key) for key in SAME_NET},
    }


def check_marks(s: dict, run: dict, net: str) -> dict:
    """The run's evaluations at given times, by (time or "pair", with the one-time work), each checked for its place on the run's clock."""
    steps, train_s = run["steps"], run["train_s"]
    options = s.get("step_options", {})
    once = float(s["one_time"]["seconds"]) if options.get("compile") or options.get("cuda_graph") else 0.0
    marks: dict[tuple, dict] = {}
    for m in s.get("clock_marks", {"marks": []})["marks"]:
        name = f"the evaluation at {m['at']} s ({m['of']}{', one-time work included' if m['one_time'] else ''})"
        key = ("pair" if m["of"] == "pair" else m["at"], m["one_time"])
        if key in marks or abs(m["at"] - (once if m["one_time"] else 0.0) - m["clock"]) > CLOCK_TOL_S:
            raise RecordError(f"{name} is given twice, or its clock {m['clock']} s does not follow from {once} s of one-time work")
        if "step" not in m:
            if 0.0 < m["clock"] < train_s[-1] * (1.0 - 1.5 / steps[-1]) - END_SLACK_S:
                raise RecordError(f"{name} is missing, although the run trained for {train_s[-1]} s")
        else:
            k = sum(st < m["step"] for st in steps)  # the regular evaluations before it; the next one is at its step or later
            early = m["clock"] * (1.0 - 1.0 / m["step"])  # it begins at the end of a step, which the trainers tell by the mean step
            if not (
                m["clock"] > 0.0
                and k < len(steps)
                and early - CLOCK_TOL_S <= m["train_s"] <= train_s[k] + CLOCK_TOL_S
                and (k == 0 or m["train_s"] >= train_s[k - 1])
            ):
                raise RecordError(f"{name} is out of place: step {m['step']}, {m['train_s']} s, for {m['clock']} s on the training clock")
            both = [(m[kind][f"{run['family']}_mm_{h}"], run[kind][k][h]) for kind, h in COLUMNS]
            if steps[k] == m["step"] and any(abs(a - b) > EVAL_TOL_MM for a, b in both):
                raise RecordError(f"{name} differs from the regular evaluation at the same step {m['step']} by more than {EVAL_TOL_MM} mm")
        marks[key] = m
    times = sorted({at for at, _ in marks if at != "pair"})
    want = {(at, o) for at in times + (["pair"] if net == "rf" else []) for o in ((False, True) if once else (False,))}
    if set(marks) != want:
        raise RecordError(f"holds evaluations at {sorted(map(str, marks))}, not at {sorted(map(str, want))} (--eval-at-seconds, --eval-at-pair)")
    delay = max((m["train_s"] - m["clock"] for m in marks.values() if "step" in m), default=0.0)
    return {"marks": marks, "times": times, "one_time_s": once, "mark_delay_s": round(max(delay, 0.0), 3)}


def load_run(path: Path, net: str, seed: int, patience: int, min_gain: float) -> dict:
    """One run's ``summary.json``, checked."""
    s = json.loads(path.read_text(encoding="utf-8"))
    try:
        run = check_run(s, net, seed, patience, min_gain)
        return run | check_marks(s, run, net) | {"path": str(path)}
    except KeyError as e:
        raise RecordError(f"{path}: lacks {e}") from e
    except RecordError as e:
        raise RecordError(f"{path}: {e}") from e


def read_point(run: dict, step_limit: int) -> dict:
    """The checkpoint a run stopped at ``step_limit`` would have kept: its best validation evaluation up to there."""
    n = sum(st <= step_limit for st in run["steps"])
    if n == 0:
        return {"ckpt_step": None, "select_val": None, "val": None, "test": None}
    i = first_min(run["curve"][:n])
    return {"ckpt_step": run["steps"][i], "select_val": run["curve"][i], "val": run["val"][i], "test": run["test"][i]}


def read_mark(run: dict, key: tuple) -> dict:
    """The same at one of the run's given times: the best of its regular evaluations up to then and the one made at that time. Those made at
    other times stay out, so that both networks are read from the same kinds of evaluations."""
    m = run["marks"][key]
    if m["clock"] <= 0.0:  # the one-time work alone takes longer
        return read_point(run, 0) | {"stopped": False}
    if "step" not in m:
        return read_point(run, run["steps_run"]) | {"stopped": True}
    point = read_point(run, max((st for st, t in zip(run["steps"], run["train_s"], strict=True) if t <= m["clock"]), default=0))
    if point["select_val"] is None or m["val"][run["select_key"]] < point["select_val"]:
        val, test = ({h: float(m[kind][f"{run['family']}_mm_{h}"]) for h in HORIZONS} for kind in ("val", "test"))
        point = {"ckpt_step": m["step"], "select_val": m["val"][run["select_key"]], "val": val, "test": test}
    return point | {"stopped": False}


def rel_pct(mlp: float, rf: float) -> float:
    """The RigidFormer relative to the MLP in percent (negative: the RigidFormer has the lower error)."""
    return round(100.0 * (rf - mlp) / mlp, 2)


def with_pct(reading: dict) -> dict:
    """``reading`` with the RigidFormer's errors relative to the MLP's, where both have a value."""
    pct = {}
    for kind in ("val", "test"):
        a, b = reading["mlp"][kind], reading["rf"][kind]
        pct[kind] = None if a is None or b is None else {h: rel_pct(a[h], b[h]) for h in HORIZONS}
    return reading | {"rf_vs_mlp_pct": pct}


def time_to_target(runs: dict[str, dict], once: dict[str, float]) -> dict:
    """The step and the time at which each network first reaches the weaker one's best validation error (the selection metric)."""
    target = max(min(r["curve"]) for r in runs.values())
    out: dict = {"target_val": target}
    for net, r in runs.items():
        k = next(i for i, v in enumerate(r["curve"]) if v <= target)
        out[net] = {"step": r["steps"][k], "seconds": round(r["train_s"][k] + once[net], 3)}
    return out | {"rf_over_mlp_time": round(out["rf"]["seconds"] / out["mlp"]["seconds"], 2)}


def compare_pair(runs: dict[str, dict]) -> dict:
    """All readings of one seed's two runs, by name (see the module's docstring)."""
    mlp, rf = runs["mlp"], runs["rf"]
    s_eq = min(r["steps_run"] for r in runs.values())
    first = "both" if mlp["steps_run"] == rf["steps_run"] else min(NETS, key=lambda n: runs[n]["steps_run"])
    out: dict = {"equal_steps": with_pct({"S": s_eq, "stopped_first": first} | {net: read_point(r, s_eq) for net, r in runs.items()})}
    for tail, _ in CLOCKS if mlp["one_time_s"] else CLOCKS[:1]:
        whole = bool(tail)
        once = {net: r["one_time_s"] if whole else 0.0 for net, r in runs.items()}
        clock_s = {net: round(r["train_s"][-1] + once[net], 3) for net, r in runs.items()}
        told = rf["marks"]["pair", whole]["at"]
        if abs(told - clock_s["mlp"]) > CLOCK_TOL_S:
            raise RecordError(f"{rf['path']}: was evaluated at {told} s for the time of its MLP, which is {clock_s['mlp']} s")
        w = min(clock_s.values())
        longer = None if clock_s["mlp"] == clock_s["rf"] else max(NETS, key=lambda n: clock_s[n])
        at_w = {net: read_point(r, r["steps_run"]) for net, r in runs.items()}
        step_at_w = None
        if longer == "rf":  # evaluated when it passed the MLP's W
            at_w["rf"] = read_mark(rf, ("pair", whole))
            step_at_w = rf["marks"]["pair", whole].get("step", None if at_w["rf"]["val"] is None else rf["steps_run"])
        elif longer == "mlp":  # it ran first and could not know the RigidFormer's W: its last regular evaluation up to there
            step_at_w = max((st for st, t in zip(mlp["steps"], mlp["train_s"], strict=True) if t + once["mlp"] <= w), default=0)
            at_w["mlp"] = read_point(mlp, step_at_w)
        out[f"equal_time{tail}"] = with_pct({"clock_s": clock_s, "W_s": w, "longer_run": longer, "step_at_W": step_at_w} | at_w)
        out[f"time_to_target{tail}"] = time_to_target(runs, once)
        for at in mlp["times"]:
            out[f"at_{at:g}s{tail}"] = with_pct({net: read_mark(r, (at, whole)) for net, r in runs.items()})
    return out


def scene_means(done: list[dict], reading: str) -> dict:
    """Per split and horizon of one reading over the complete pairs: the pairs with the lower RigidFormer error, the lower MLP error and equal
    errors and, where every pair has both errors, the two means and the RigidFormer's relative to the MLP's."""
    out: dict = {"val": {}, "test": {}}
    for kind, h in COLUMNS:
        errs = [(p[reading]["mlp"][kind][h], p[reading]["rf"][kind][h]) for p in done if p[reading]["rf_vs_mlp_pct"][kind] is not None]
        entry = {
            "pairs_with_value": len(errs),
            "rf_lower_pairs": sum(b < a for a, b in errs),
            "mlp_lower_pairs": sum(a < b for a, b in errs),
            "tied_pairs": sum(a == b for a, b in errs),
        }
        if entry["rf_lower_pairs"] + entry["mlp_lower_pairs"] + entry["tied_pairs"] != len(errs):  # a NaN is in no order
            raise RecordError(f"{reading}: {kind} errors at {h} frames that cannot be ordered: {errs}")
        if len(errs) == len(done):
            m_mlp, m_rf = (statistics.mean(e) for e in zip(*errs, strict=True))
            entry |= {"mlp_mean": round(m_mlp, 4), "rf_mean": round(m_rf, 4), "rf_vs_mlp_pct": rel_pct(m_mlp, m_rf)}
        out[kind][h] = entry
    return out


def check_alike(runs: list[dict]) -> None:
    """All runs of a folder have the same settings, options and times, and all runs of a network the same size."""
    for r in runs:
        like = next(x for x in runs if x["net"] == r["net"])
        got = r["same"] | {"times": r["times"]} | r["same_net"]
        want = runs[0]["same"] | {"times": runs[0]["times"]} | like["same_net"]
        differs = {key: f"{got[key]}, not {want[key]}" for key in want if got[key] != want[key]}
        if differs:
            raise RecordError(f"{r['path']}: is trained unlike the runs beside it: {differs}")


def read_scene(folder: Path, patience: int, min_gain: float) -> dict:
    """Every pair of one scene's folder and the means over the complete ones."""
    paths: dict[int, dict[str, Path]] = {}
    for d in (d for d in folder.iterdir() if d.is_dir()):
        m = RUN_RE.match(d.name)
        if m is None:
            raise RecordError(f"{d}: a run's folder is named mlp_s<seed> or rf_s<seed>")
        paths.setdefault(int(m["seed"]), {})[m["net"]] = d / "summary.json"
    pairs, all_runs = [], []
    for seed, found in sorted(paths.items()):
        runs = {net: load_run(found[net], net, seed, patience, min_gain) for net in NETS if net in found and found[net].is_file()}
        all_runs += runs.values()
        pair: dict = {"seed": seed, "complete": len(runs) == len(NETS), "missing": [net for net in NETS if net not in runs]}
        if pair["complete"]:
            keep = ("steps_run", "best_step", "stop_reason", "one_time_s", "mark_delay_s")
            pair["runs"] = {net: {key: r[key] for key in keep} for net, r in runs.items()}
            pair["compare"] = runs
        pairs.append(pair)
    if not any(p["complete"] for p in pairs):
        raise RecordError(f"{folder}: no seed with a summary.json of both networks")
    check_alike(all_runs)
    for p in pairs:
        p |= compare_pair(p.pop("compare")) if p["complete"] else {}
    done = [p for p in pairs if p["complete"]]
    same = all_runs[0]["same"]
    return {
        "runs": str(folder),
        **{key: same[key] for key in ("scene", "max_steps", "interval", "select_key")},
        "family": all_runs[0]["family"],
        "step_options": same["step_options"] or {},
        "training_times_s": all_runs[0]["times"],
        "pairs": pairs,
        "means": {k: scene_means(done, k) for k, v in done[0].items() if isinstance(v, dict) and "rf_vs_mlp_pct" in v},
    }


def word(entry: dict, pairs: int) -> str:
    """The word for two means over ``pairs`` pairs: level up to LEVEL_PCT apart; beyond it the lower network if it is lower in every pair, else
    mixed."""
    if abs(entry["rf_vs_mlp_pct"]) <= LEVEL_PCT:
        return "level"
    lower = "rf" if entry["rf_vs_mlp_pct"] < 0 else "mlp"
    return f"{lower.upper()} lower" if entry[f"{lower}_lower_pairs"] == pairs else "mixed"


def _errors(reading: dict, kind: str, h: int) -> str:
    a, b = (reading[net][kind] for net in NETS)
    cell = " / ".join("none" if e is None else f"{e[h]:.2f}" for e in (a, b))
    return cell if a is None or b is None else f"{cell} ({reading['rf_vs_mlp_pct'][kind][h]:+.1f} %)"


def _mean(sc: dict, reading: str, kind: str, h: int) -> str:
    """The means over the complete pairs, with the word where all pairs are complete and enough. Where a network lacks a value in some pair there
    is no comparison: its cell says how many it has."""
    done, e = [p[reading] for p in sc["pairs"] if p["complete"]], sc["means"][reading][kind][h]
    if "mlp_mean" not in e:
        vals = {net: [r[net][kind][h] for r in done if r[net][kind] is not None] for net in NETS}
        some = {net: "" if len(v) == len(done) else f" [{len(v)} of {len(done)}]" for net, v in vals.items()}
        return " / ".join(f"{statistics.mean(v):.2f}{some[net]}" if v else "none" for net, v in vals.items())
    tail = f", {word(e, len(done))}" if len(done) == len(sc["pairs"]) >= WORD_PAIRS else ""
    return f"{e['mlp_mean']:.2f} / {e['rf_mean']:.2f} ({e['rf_vs_mlp_pct']:+.1f} %{tail})"


def _lower(sc: dict, reading: str, kind: str, h: int) -> str:
    e, done = sc["means"][reading][kind][h], sum(p["complete"] for p in sc["pairs"])
    return f"{e['rf_lower_pairs']} / {e['mlp_lower_pairs']} / {e['tied_pairs']} / {done - e['pairs_with_value']}"


def _by_seed(sc: dict, reading: str, kind: str, h: int) -> str:
    done = [p[reading] for p in sc["pairs"] if p["complete"]]
    return " / ".join(", ".join("none" if r[net][kind] is None else f"{r[net][kind][h]:.2f}" for r in done) for net in NETS)


def _steps(*steps: int | None) -> str:
    return " / ".join("none" if st is None else f"{st:,}" for st in steps)


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1), *("| " + " | ".join(r) + " |" for r in rows), ""]


def scene_tables(sc: dict, horizons: list[int]) -> list[str]:
    """One scene's tables as Markdown lines."""
    pairs, done = sc["pairs"], [p for p in sc["pairs"] if p["complete"]]
    cols = [(kind, h) for kind in ("val", "test") for h in horizons]
    head = [f"{kind} {h}f" for kind, h in cols]
    mean_label = f"mean ({len(done)} of {len(pairs)} pairs)"
    clocks = [(tail, clock) for tail, clock in CLOCKS if f"equal_time{tail}" in done[0]]

    def of_pairs(reading: str, lead_head: list[str], lead) -> list[str]:
        """A reading's table: every pair, led by the cells ``lead`` makes of it, then the means and the pairs."""
        rows, blank = [], [""] * len(lead_head)
        for p in pairs:
            if p["complete"]:
                rows.append([str(p["seed"]), *lead(p[reading]), *(_errors(p[reading], kind, h) for kind, h in cols)])
            else:
                rows.append([str(p["seed"]), f"no summary: {', '.join(p['missing'])}", *blank[1:], *("" for _ in cols)])
        rows.append([mean_label, *blank, *(_mean(sc, reading, kind, h) for kind, h in cols)])
        rows.append(["pairs", *blank, *(_lower(sc, reading, kind, h) for kind, h in cols)])
        return _table(["seed", *lead_head, *head], rows)

    options = ", ".join(k if v is True else f"{k} {v}" for k, v in sc["step_options"].items())
    once = " / ".join(f"{statistics.mean(p['runs'][net]['one_time_s'] for p in done):.1f}" for net in NETS)
    delay = max(r["mark_delay_s"] for p in done for r in p["runs"].values())
    out = [
        f"### {sc['runs']} ({sc['scene']}): {sc['family']} in mm, MLP / RF (RF relative to the MLP)",
        "",
        f"Checkpoints: best validation {sc['select_key']}, evaluated every {sc['interval']:,} steps, at most {sc['max_steps']:,} steps. "
        f"Options of the training step: {options or 'none'}. One-time work before the training clock: {once} s (MLP / RF, mean).",
        "Pairs: RF lower / MLP lower / equal / without a value. none: no evaluation up to there."
        + (
            f" Beside the means of {len(pairs)} pairs: level, they differ by at most {LEVEL_PCT:g} % of the MLP's; RF or MLP lower, by more and in "
            "every pair; mixed, by more but not in every pair."
            if len(done) == len(pairs) >= WORD_PAIRS
            else ""
        ),
        "",
        "Equal steps: S is the step at which the first of a pair's two runs stopped.",
        "",
        *of_pairs(
            "equal_steps",
            ["S, first to stop", "checkpoint MLP / RF"],
            lambda r: [f"{r['S']:,}, {r['stopped_first'].replace('mlp', 'MLP').replace('rf', 'RF')}", _steps(*(r[net]["ckpt_step"] for net in NETS))],
        ),
        "Times: time to the target, not engineered. Evaluations are left out of every clock. The evaluation at a given time began at most "
        f"{delay:.3f} s of training after it.",
        "",
    ]
    for tail, clock in clocks:
        out += [f"Equal time, {clock}: W is the clock of the run that stopped first.", ""]
        out += of_pairs(
            f"equal_time{tail}",
            ["clock MLP / RF (s)", "W (s)", "longer run: step at W", "checkpoint MLP / RF"],
            lambda r: [
                f"{r['clock_s']['mlp']:.1f} / {r['clock_s']['rf']:.1f}",
                f"{r['W_s']:.1f}",
                "-" if r["longer_run"] is None else f"{r['longer_run'].upper()}: {_steps(r['step_at_W'])}",
                _steps(*(r[net]["ckpt_step"] for net in NETS)),
            ],
        )
    rows = []
    for p in pairs:
        if not p["complete"]:
            rows.append([str(p["seed"]), f"no summary: {', '.join(p['missing'])}", *[""] * (1 + 2 * len(clocks))])
            continue
        t = p["time_to_target"]
        rows.append([str(p["seed"]), f"{t['target_val']:.2f}", _steps(*(t[net]["step"] for net in NETS))])
        for c in (p[f"time_to_target{tail}"] for tail, _ in clocks):
            rows[-1] += [f"{c['mlp']['seconds']:.1f} / {c['rf']['seconds']:.1f}", f"{c['rf_over_mlp_time']:.2f}"]
    rows.append([mean_label, "", ""])
    for tail, _ in clocks:
        rows[-1] += ["", f"{statistics.mean(p[f'time_to_target{tail}']['rf_over_mlp_time'] for p in done):.2f}"]
    out += [f"Time to the weaker network's best validation {sc['select_key']}, at the regular evaluations.", ""]
    out += _table(["seed", "target (mm)", "step MLP / RF", *(c for _, clock in clocks for c in (f"{clock} MLP / RF (s)", "RF / MLP"))], rows)
    for tail, clock in clocks if sc["training_times_s"] else []:
        rows = []
        for at in sc["training_times_s"]:
            reading = f"at_{at:g}s{tail}"
            stopped = " / ".join(f"{sum(p[reading][net]['stopped'] for p in done)} of {len(done)}" for net in NETS)
            rows.append([f"{at:g}", stopped, *(_mean(sc, reading, kind, h) for kind, h in cols)])
            rows.append(["by seed", "", *(_by_seed(sc, reading, kind, h) for kind, h in cols)])
            rows.append(["pairs", "", *(_lower(sc, reading, kind, h) for kind, h in cols)])
        out += [f"Fixed times, {clock}: means over the complete pairs, their errors by seed (MLP / RF) and the pairs.", ""]
        out += _table(["time (s)", "stopped by then MLP / RF", *head], rows)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--runs", type=Path, action="append", required=True, help="Folder of one scene's runs, mlp_s<seed>/ and rf_s<seed>/ (repeatable)."
    )
    ap.add_argument("--patience", type=int, default=4, help="The runs' plateau rule, replayed on their curves (step1_train.py --patience).")
    ap.add_argument("--min-gain", type=float, default=0.01, help="The runs' plateau rule, replayed on their curves (step1_train.py --min-gain).")
    ap.add_argument("--horizons", type=int, nargs="+", choices=HORIZONS, default=HORIZONS, help="Horizons in the printed tables; the JSON has all.")
    ap.add_argument("--out-json", type=Path, default=None, help="Write the full reading here (refuses an existing file).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    a = parse_args(argv)
    if a.out_json is not None and a.out_json.exists():
        raise SystemExit(f"{a.out_json} exists; refusing to overwrite")
    report = {"patience": a.patience, "min_gain": a.min_gain, "scenes": [read_scene(folder, a.patience, a.min_gain) for folder in a.runs]}
    if a.out_json is not None:
        a.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n".join(line for sc in report["scenes"] for line in scene_tables(sc, a.horizons)))
    return report


if __name__ == "__main__":
    main()
