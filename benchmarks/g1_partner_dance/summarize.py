"""The partner dance's tables (README.md, "Rules"), from its runs' records.

``round``, the tuning round: one row per candidate, and each algorithm's pick. A candidate's evaluations are the six at
its two stop checkpoints, three per clip (eval.json); one succeeds when neither robot fails and its global MPJPE is
finite, and a broken run counts as three failed evaluations holding nothing. Among the candidates whose six all
succeed, the pick has the highest hold share, the mean of the two clips' means. Candidates within one point of it are
tied, and among them the pick has the lowest global MPJPE (the same mean, defined only when all six evaluations have
one; a candidate without one comes after those with one). If no candidate's six all succeed, the pick is among those
with the most that do, by the same rules. An exact tie goes to the earlier candidate in the rules' order, the
configuration itself first.

``results``, the 108 runs: two algorithms in four versions of the task (neither the grip nor the shared state, each one
alone, both), over seven dances or the two whose turns are measured, with three seeds each. A setup is one algorithm,
version and dance. A seed's value is the mean of its three final evaluations, and a setup's the mean ± sample SD of its
three seeds; over the seven dances, each seed's mean of the seven, then the mean ± sample SD of the seeds. A broken run is
three failed evaluations with every share 0 and no other value, and a mean is given only when every evaluation behind it
has a finite value: otherwise it is —. † marks the numbers of a setup that ended at the cap without the rule stopping it,
and ‡ those with a broken run in them. An evaluation has both robots up when neither fails and its global MPJPE is finite.
One value is higher or lower than another only where every seed of the one is beyond every seed of the other; otherwise the
two are level. The motion check's numbers (motion.py) are one recorded evaluation's per run; a broken run has none, and does
not pass.

    python benchmarks/g1_partner_dance/summarize.py round                    # the table and the picks, from a100_runs/round
    python benchmarks/g1_partner_dance/summarize.py results                  # the results' tables, from a100_runs/results
    python benchmarks/g1_partner_dance/summarize.py results --commands       # the 108 runs' run.sh commands, seed by seed
    python benchmarks/g1_partner_dance/summarize.py results --takes          # each video tile's runs, the first to try first
    python benchmarks/g1_partner_dance/summarize.py round --records <dir>    # from other records, one folder per run (results too)
"""

import argparse
import collections
import dataclasses
import json
import math
import os
import statistics
import sys

# each configuration's candidates in the rules' order (README.md, "Configurations"): itself, then its four single changes
CANDIDATES = {
    "two-g1-hold-supertrack": [(), ("--st_fail_w", "10"), ("--st_balance_w", "2"), ("--lr", "2e-4"), ("--imag_start_perturb", "0.3")],
    "two-g1-hold-supermimic": [(), ("--reward_std_scale", "0.5"), ("--action_noise", "0.2"), ("--lr", "2e-4"), ("--imag_start_perturb", "0")],
}  # fmt: skip
ALGOS = {"two-g1-hold-supertrack": "SuperTrack", "two-g1-hold-supermimic": "SuperMimic"}
SHORT = {"two-g1-hold-supertrack": "st", "two-g1-hold-supermimic": "sm"}  # the runs' folder names
CLIPS = ("interhuman_1995.npz", "interhuman_2255.npz")
SEED = 5
REPEATS = 3  # final evaluations of each run's stop checkpoint
TIE = 0.01  # hold shares within one point of the best are tied
MEASURES = ("pair_success", "hold_share", "mpjpe_g")
HEADER = ("| algorithm | change | hold share, 1995 | hold share, 2255 | hold share, mean | global MPJPE (mm) | evaluations succeeded "
          "| stops (1995, 2255) |")  # fmt: skip
RULE = "|---|---|---:|---:|---:|---:|---:|---|"


def run_name(config: str, change: tuple, clip: str, seed: int = SEED) -> str:
    """A run's folder: {st|sm}_{base|<option>-<value>}_{clip}_s{seed}, e.g. st_lr-2e-4_1995_s5."""
    what = f"{change[0].removeprefix('--')}-{change[1]}" if change else "base"
    return f"{SHORT[config]}_{what}_{clip.removeprefix('interhuman_').removesuffix('.npz')}_s{seed}"


def evaluations(stop: dict, evals: list[dict] | None) -> list[tuple[bool, float, float | None]]:
    """A run's three final evaluations as (succeeded, hold share, global MPJPE or None when not finite); a broken run's
    are three failures holding nothing."""
    if stop["reason"] == "broken":
        return [(False, 0.0, None)] * 3
    out = []
    for ev in evals:
        missing = [k for k in MEASURES if ev.get(k) is None]
        if missing:
            raise ValueError(f"an evaluation without {', '.join(missing)}")
        mpjpe = ev["mpjpe_g"] if math.isfinite(ev["mpjpe_g"]) else None
        out.append((ev["pair_success"] == 1 and mpjpe is not None, ev["hold_share"], mpjpe))
    return out


def score(by_clip: dict[str, list[tuple]]) -> dict:
    """A candidate's successes, hold share by clip and overall (the mean of the clips' means), and global MPJPE (the same
    mean, None unless every evaluation has one)."""
    hold_by_clip = {c: sum(h for _, h, _ in by_clip[c]) / len(by_clip[c]) for c in CLIPS}
    evs = [e for c in CLIPS for e in by_clip[c]]
    mpjpe = None
    if all(m is not None for _, _, m in evs):
        mpjpe = sum(sum(m for _, _, m in by_clip[c]) / len(by_clip[c]) for c in CLIPS) / len(CLIPS)
    return {"successes": sum(ok for ok, _, _ in evs), "hold_by_clip": hold_by_clip, "hold": sum(hold_by_clip.values()) / len(CLIPS), "mpjpe": mpjpe}


def pick(scores: list[dict]) -> int:
    """The pick's index among the candidates, in the rules' order (the module's docstring gives the rule)."""
    most = max(s["successes"] for s in scores)
    pool = [i for i, s in enumerate(scores) if s["successes"] == most]
    best = max(scores[i]["hold"] for i in pool)
    tied = [i for i in pool if best - scores[i]["hold"] <= TIE + 1e-9]  # exactly one point is tied, despite float rounding
    return min(tied, key=lambda i: (scores[i]["mpjpe"] is None, scores[i]["mpjpe"] or 0.0, i))


def change_text(change: tuple) -> str:
    return f"`{' '.join(change)}`" if change else "none"


def round_table(records: str) -> tuple[str, dict[str, tuple[str, ...]]]:
    """The round's Markdown table, one row per candidate, and each configuration's pick, from the records' folders (one
    per run). Refuses a run missing from, or extra to, the round's 20, a run in a group of more than itself, and a run
    that did not break but has no final evaluations, or other than three of its stop checkpoint with the grip."""
    want = {(config, change, clip): run_name(config, change, clip) for config, cands in CANDIDATES.items() for change in cands for clip in CLIPS}
    found = {}
    for name in sorted(os.listdir(records)):
        run = os.path.join(records, name)
        if not os.path.isdir(run):
            continue
        if not os.path.exists(os.path.join(run, "stop.json")):
            raise ValueError(f"{name}: no stop.json (stop_rule.py over its group)")
        stop = json.load(open(os.path.join(run, "stop.json")))
        if stop["group"] != [name]:
            raise ValueError(f"{name}: its group is {stop['group']}, not the run alone: the round's runs are one seed each")
        r = stop["run"]
        key = (r["config"], tuple(r["options"]), r["clip"])
        if key not in want or r["seed"] != SEED or key in found:
            raise ValueError(f"{name}: not one of the round's 20 runs, or a second of one: {r}")
        evals = None
        if stop["reason"] != "broken":
            if not os.path.exists(os.path.join(run, "eval.json")):
                raise ValueError(f"{name}: no eval.json, though its training did not break")
            evals = json.load(open(os.path.join(run, "eval.json")))
            if len(evals) != REPEATS:
                raise ValueError(f"{name}: eval.json holds {len(evals)} evaluations, not {REPEATS}")
            if any(res.get("iteration") != stop["stop"] for res in evals):
                raise ValueError(f"{name}: eval.json's evaluations are not of its stop checkpoint, {stop['stop']:,}")
            if any("grip_share" not in res for res in evals):
                raise ValueError(f"{name}: eval.json's evaluations have no grip measures: made without --grip")
        try:
            found[key] = (stop, evaluations(stop, evals))
        except ValueError as e:
            raise ValueError(f"{name}: {e}") from None
    missing = [n for k, n in want.items() if k not in found]
    if missing:
        raise ValueError(f"runs missing from the records: {', '.join(missing)}")
    rows, picks = [HEADER, RULE], {}
    for config, cands in CANDIDATES.items():
        scores = []
        for change in cands:
            runs = [found[(config, change, clip)] for clip in CLIPS]
            s = score({clip: evs for clip, (_, evs) in zip(CLIPS, runs)})
            scores.append(s)
            holds = [f"{100 * s['hold_by_clip'][c]:.1f} %" for c in CLIPS] + [f"{100 * s['hold']:.1f} %"]
            mpjpe = "—" if s["mpjpe"] is None else f"{1000 * s['mpjpe']:.1f}"
            n = sum(len(evs) for _, evs in runs)
            stops = ", ".join("broken" if st["reason"] == "broken" else f"{st['stop']:,} ({st['reason']})" for st, _ in runs)
            rows.append(f"| {ALGOS[config]} | {change_text(change)} | {' | '.join(holds)} | {mpjpe} | {s['successes']} of {n} | {stops} |")
        picks[config] = cands[pick(scores)]
    return "\n".join(rows), picks


# ---- the results: the 108 runs, their tables, the settings rows and the videos' runs

DANCES = {"1922": "interhuman_1922.npz", "2203": "interhuman_2203.npz", "2257": "interhuman_2257.npz", "6735": "interhuman_6735.npz",
          "1995": "interhuman_1995.npz", "2255": "interhuman_2255.npz", "2544": "interhuman_2544_11to26.npz"}  # fmt: skip
TURNING = ("1995", "2255")  # the dances whose turns are measured, on which every version runs
RESULT_SEEDS = (6, 7, 8)
NAMES = {"st": "SuperTrack", "sm": "SuperMimic"}
VERSIONS = {"neither": "neither", "state": "the shared state alone", "grip": "the grip alone", "hold": "both"}
GRIPPED = ("grip", "hold")  # the versions with the grip
COMPARED = (("state", "neither"), ("grip", "neither"), ("hold", "neither"), ("hold", "state"), ("hold", "grip"))  # one against another
CAP = ("--iterations", "15000")
RUNS = {
    ("st", "neither"): ("two-g1-supertrack", CAP),
    ("st", "state"): ("two-g1-supertrack", (*CAP, "--shared_state")),
    ("st", "grip"): ("two-g1-supertrack", (*CAP, "--grip")),
    ("st", "hold"): ("two-g1-hold-supertrack", ()),
    ("sm", "neither"): ("two-g1-supermimic", ("--lr", "2e-4", *CAP)),
    ("sm", "state"): ("two-g1-supermimic", ("--lr", "2e-4", *CAP, "--shared_state")),
    ("sm", "grip"): ("two-g1-supermimic", ("--lr", "2e-4", *CAP, "--grip")),
    ("sm", "hold"): ("two-g1-hold-supermimic", ()),
}  # an algorithm's version of the task -> its configuration and options, at the round's picks
# a measure: its title, its key in eval.json, and the factor to the title's unit
HOLD, TURN = ("hold share (%)", "hold_share", 100), ("in the turn (%)", "hold_share_turn", 100)
OFFSET = ("pair offset error (mm)", "offset_err", 1000)
GLOBAL, LOCAL = ("global MPJPE (mm)", "mpjpe_g", 1000), ("root-relative MPJPE (mm)", "mpjpe_l", 1000)
MEASURED = (HOLD, TURN, OFFSET, GLOBAL, LOCAL)
GRIP = (("share gripped (%)", "grip_share", 100), ("releases", "grip_releases", 1), ("force, median (N)", "grip_force_median", 1),
        ("force, 99th percentile (N)", "grip_force_p99", 1))  # fmt: skip
SHARES = ("hold_share", "hold_share_turn", "grip_share")  # 0 in a broken run, which has no other value
MINUTES = ("wall_time", 1 / 60)  # the training's seconds at the evaluated checkpoint, the stop
# of the motion check: a title, its part and key in motion.json, the factor to the title's unit, and the decimals
JERK, FAST = ("jerk (rad/s³)", ("policy", "jerk"), 1, 0), ("velocity power above 5 Hz (%)", ("policy", "high_share"), 100, 1)
JERK_X = ("jerk, × the reference's", ("ratio", "jerk"), 1, 3)
FAST_X = ("velocity power above 5 Hz, × the reference's", ("ratio", "high_share"), 1, 3)
LIMIT, SLIP = ("steps at a joint's limit (%)", ("policy", "limit"), 100, 2), ("foot slip (mm per step)", ("policy", "slip"), 1000, 2)
MOTION = (JERK, JERK_X, FAST, FAST_X, LIMIT, ("steps at a limit where the reference is not (%)", ("policy", "new_limit"), 100, 2), SLIP,
          ("feet on the floor (%)", ("policy", "contact"), 100, 1))  # fmt: skip
MAIN = [(algo, version) for algo in NAMES for version in ("neither", "hold")]  # the columns of the seven dances' tables
COLUMNS = " | ".join(f"{NAMES[algo]}, {'grip and shared state' if version == 'hold' else version}" for algo, version in MAIN)
PER_SETUP = REPEATS * len(RESULT_SEEDS)  # a setup's evaluations: 9


def result_name(algo: str, version: str, dance: str, seed: int) -> str:
    """A run's folder: {st|sm}_{version}_{dance}_s{seed}, e.g. st_grip_1995_s7."""
    return f"{algo}_{version}_{dance}_s{seed}"


def setups() -> list[tuple[str, str, str]]:
    """The 36 setups (algorithm, version, dance), dance by dance in the README's order, SuperTrack first."""
    every = [(algo, version, dance) for dance in DANCES for algo in NAMES for version in VERSIONS]
    return [(algo, version, dance) for algo, version, dance in every if (algo, version) in MAIN or dance in TURNING]


def commands() -> list[str]:
    """The 108 runs' commands, seed by seed, as run.sh takes them."""
    out = []
    for seed in RESULT_SEEDS:
        for algo, version, dance in setups():
            config, options = RUNS[algo, version]
            words = ["bash benchmarks/g1_partner_dance/run.sh", config, f"data/interhuman_hold/{DANCES[dance]}", str(seed),
                     f"logs/results/{result_name(algo, version, dance, seed)}", *options]  # fmt: skip
            out.append(" ".join(words))
    return out


@dataclasses.dataclass
class Setup:
    """One setup's three runs: the group's stop and its reason ("rule" or "cap"; both None when every training broke) and,
    per seed, the three final evaluations and the motion numbers (None for a broken run) and the time per iteration in ms
    (None without one)."""

    stop: int | None
    reason: str | None
    evals: dict[int, list[dict] | None]
    motion: dict[int, dict | None]
    ms: dict[int, float | None]

    def values(self, key: str | tuple[str, str]) -> list[float | None]:
        """Per seed, the mean of its three evaluations, None when one of them has no finite value; or, for a part and a key, the
        motion check's number."""
        if isinstance(key, tuple):
            return [None if m is None else m[key[0]][key[1]] for m in self.motion.values()]
        out = []
        for evs in self.evals.values():
            vals = [ev[key] for ev in evs] if evs else [0.0 if key in SHARES else None]
            out.append(statistics.mean(vals) if all(v is not None and math.isfinite(v) for v in vals) else None)
        return out

    def up(self) -> list[int]:
        """Per seed, the evaluations with both robots up."""
        return [sum(ok for ok, _, _ in evaluations({"reason": self.reason}, evs)) if evs else 0 for evs in self.evals.values()]

    def passed(self) -> int:
        """Its runs that pass the motion check."""
        return sum(m is not None and m["passes"] for m in self.motion.values())

    def stop_text(self) -> str:
        stop = [] if self.stop is None else [f"{self.stop:,} ({self.reason}){' †' if self.reason == 'cap' else ''}"]
        return "; ".join(stop + [f"seed {seed} broke" for seed in self.broken()])

    def broken(self) -> list[int]:
        """The seeds whose training broke."""
        return [seed for seed, evs in self.evals.items() if evs is None]


def marked(text: str, *of: Setup) -> str:
    """A number that comes from these setups, or —, with its marks: † on a number when one of them ended at the cap, ‡ when
    a run of one broke."""
    cap = "†" if text != "—" and any(s.reason == "cap" for s in of) else ""
    broke = "‡" if any(s.broken() for s in of) else ""
    return " ".join(part for part in (text, cap, broke) if part)


def read_record(run: str, file: str):
    """One of a run's records, refused by the run's name when it is missing or cut short."""
    name = os.path.basename(run)
    try:
        return json.load(open(os.path.join(run, file)))
    except FileNotFoundError:
        raise ValueError(f"{name}: no {file}") from None
    except ValueError as e:
        raise ValueError(f"{name}: {file} is not complete JSON ({e})") from None


def read_evals(run: str, stop: int, version: str, dance: str) -> list[dict]:
    """A run's three final evaluations. Refuses another number of them, another checkpoint's, a measure that is missing,
    and the turn's share or the grip's measures where the run should have none."""
    name, evals = os.path.basename(run), read_record(run, "eval.json")
    if len(evals) != REPEATS:
        raise ValueError(f"{name}: eval.json holds {len(evals)} evaluations, not {REPEATS}")
    if any(ev.get("iteration") != stop for ev in evals):
        raise ValueError(f"{name}: eval.json's evaluations are not of its stop checkpoint, {stop:,}")
    grip = [key for _, key, _ in GRIP]
    for ev in evals:
        missing = [k for k in (*MEASURES, "mpjpe_l", "offset_err", "wall_time") if ev.get(k) is None]
        if missing:
            raise ValueError(f"{name}: an evaluation without {', '.join(missing)}")
        if dance in TURNING and "hold_share_turn" not in ev:
            raise ValueError(f"{name}: an evaluation without hold_share_turn: made without --turn")
        if dance not in TURNING and "hold_share_turn" in ev:
            raise ValueError(f"{name}: an evaluation with hold_share_turn, but {dance} has no turn")
        if version in GRIPPED and any(k not in ev for k in grip):
            raise ValueError(f"{name}: an evaluation without {', '.join(k for k in grip if k not in ev)}: made without --grip")
        if version not in GRIPPED and any(k in ev for k in grip):
            raise ValueError(f"{name}: an evaluation with the grip's measures, but the run trained without the grip")
    return evals


def read_motion(run: str, stop: int) -> dict:
    """A run's motion numbers (motion.py). Refuses another checkpoint's, a number that is missing, and a recording in which a robot is down
    too soon to be measured: its numbers would be the other robot's alone."""
    name, rec = os.path.basename(run), read_record(run, "motion.json")
    if rec.get("iteration") != stop:
        raise ValueError(f"{name}: motion.json is not of its stop checkpoint, {stop:,}")
    wanted = [key for _, key, _, _ in MOTION]
    wanted += [("reference", key) for part, key in wanted if part == "policy" and key != "new_limit"]
    missing = [f"{part} {key}" for part, key in wanted if rec.get(part, {}).get(key) is None]
    missing += [key for key in ("passes", "short") if key not in rec]
    if missing:
        raise ValueError(f"{name}: motion.json without {', '.join(missing)}")
    if rec["short"]:
        raise ValueError(f"{name}: motion.json leaves out {', '.join(rec['short'])}, down within 2 s")
    return rec


def read_results(records: str) -> tuple[dict[tuple[str, str, str], Setup], str]:
    """The 36 setups from the records' folders (one per run), and the GPU type of every run. Refuses, by its name, a run
    missing from the 108 or extra to them, one with another configuration, option, clip or seed than its name says, a
    group that is not its setup's three seeds or whose runs have different stops, evaluations and motion numbers that are not
    its run's (read_evals, read_motion), a missing or cut record, and a second GPU type."""
    if not os.path.isdir(records):
        raise ValueError(f"{records}: no such folder")
    names = {setup: [result_name(*setup, seed) for seed in RESULT_SEEDS] for setup in setups()}
    want = [name for group in names.values() for name in group]
    found = {f for f in os.listdir(records) if os.path.isdir(os.path.join(records, f))}
    if found - set(want):
        raise ValueError(f"{', '.join(sorted(found - set(want)))}: not one of the {len(want)} runs")
    if set(want) - found:
        raise ValueError(f"{', '.join(n for n in want if n not in found)}: missing from the records")
    out, gpus = {}, {}
    for (algo, version, dance), group in names.items():
        config, options = RUNS[algo, version]
        stops, evals, motion, ms = {}, {}, {}, {}
        for seed, name in zip(RESULT_SEEDS, group):
            run = os.path.join(records, name)
            rec = read_record(run, "stop.json")
            run_of = {"config": config, "options": list(options), "clip": DANCES[dance], "seed": seed}
            if rec["run"] != run_of:
                raise ValueError(f"{name}: its record is of {rec['run']}, not of {run_of}")
            if sorted(rec["group"]) != group:
                raise ValueError(f"{name}: its group is {', '.join(rec['group'])}, not its setup's three seeds")
            broken = rec["reason"] == "broken"
            if not broken:
                stops[name] = (rec["stop"], rec["reason"])
            evals[seed] = None if broken else read_evals(run, rec["stop"], version, dance)
            motion[seed] = None if broken else read_motion(run, rec["stop"])
            ms[seed] = None
            if broken and not os.path.exists(os.path.join(run, "train.json")):  # it broke before its log's first row
                continue
            train = read_record(run, "train.json")
            missing = [k for k in ("ms_per_iteration", "gpu") if k not in train]
            if missing:
                raise ValueError(f"{name}: train.json without {', '.join(missing)}")
            ms[seed], gpus[name] = train["ms_per_iteration"], train["gpu"]
        if len(set(stops.values())) > 1:
            raise ValueError(f"one group, but different stops: {', '.join(f'{n} {s:,} ({r})' for n, (s, r) in stops.items())}")
        stop, reason = next(iter(stops.values()), (None, None))
        out[algo, version, dance] = Setup(stop, reason, evals, motion, ms)
    (gpu, _), *others = collections.Counter(gpus.values()).most_common()
    if others:
        raise ValueError(f"{', '.join(f'{n} ({g})' for n, g in gpus.items() if g != gpu)}: on another GPU type than the others' {gpu}")
    return out, gpu


def table(header: str, rows: list[list[str]], left: int) -> str:
    """A Markdown table with this header (its cells separated by |), its first ``left`` columns aligned left, the others right."""
    lines = [f"| {header} |", "|" + "---|" * left + "---:|" * (len(rows[0]) - left)]
    return "\n".join(lines + [f"| {' | '.join(row)} |" for row in rows])


def mean_sd(values: list[float | None], factor: float = 1, digits: int = 1) -> str:
    """The values' mean ± sample SD, or — when one is missing."""
    if None in values:
        return "—"
    return f"{factor * statistics.mean(values):,.{digits}f} ± {factor * statistics.stdev(values):,.{digits}f}"


def cell(setup: Setup, key: str | tuple, factor: float, digits: int = 1) -> str:
    return marked(mean_sd(setup.values(key), factor, digits), setup)


def seeds_cell(values: list[float | None], factor: float, digits: int = 1) -> str:
    """Each seed's value."""
    return " / ".join("—" if v is None else f"{factor * v:.{digits}f}" for v in values)


def seven(of: list[Setup], key: str | tuple) -> list[float | None]:
    """Per seed, the mean over the dances' setups; None when one of them has no value."""
    return [None if None in vals else statistics.mean(vals) for vals in zip(*(s.values(key) for s in of))]


def ahead(values: dict[str, list[float]], highest: bool) -> list[str]:
    """The one, of two algorithms or versions, whose every seed is above (or, not ``highest``, below) every seed of the other; both when
    neither is."""
    sign = 1 if highest else -1
    for algo, vals in values.items():
        if all(min(sign * v for v in vals) > max(sign * v for v in other) for a, other in values.items() if a != algo):
            return [algo]
    return list(values)


def settings_row(goal: str, key: str, factor: float, unit: str, highest: bool, results: dict, gpu: str) -> list[str]:
    """One settings row: which of the task's two configurations is ahead over the seven dances, both numbers beside each
    other. The lowest error is taken among those with the most evaluations with both robots up, as a fall can lower it."""
    of = {algo: [results[algo, "hold", dance] for dance in DANCES] for algo in NAMES}
    values = {algo: seven(rows, key) for algo, rows in of.items()}
    up = {algo: sum(sum(s.up()) for s in rows) for algo, rows in of.items()}
    ranked = [algo for algo in NAMES if highest or up[algo] == max(up.values())]
    best = ahead({algo: values[algo] for algo in ranked if None not in values[algo]}, highest)
    config = ", ".join(f"`--config {RUNS[algo, 'hold'][0]}`" for algo in best) + (" (level)" if len(best) > 1 else "")
    texts = []
    for algo, rows in of.items():
        runs = [(result_name(algo, "hold", dance, seed), v) for dance, s in zip(DANCES, rows) for seed, v in zip(RESULT_SEEDS, s.values(key))]
        lost = [name for name, v in runs if v is None]
        broken = [result_name(algo, "hold", dance, seed) for dance, s in zip(DANCES, rows) for seed in s.broken()]
        if lost:
            texts.append(f"{NAMES[algo]} — (no value: {', '.join(lost)})")
        else:
            note = f" (broken, counted as 0: {', '.join(broken)})" if broken else ""
            note += "" if algo in ranked else " (not ranked: fewer evaluations with both robots up)"
            texts.append(marked(f"{NAMES[algo]} {mean_sd(values[algo], factor)} {unit}", *rows) + note)
    n = PER_SETUP * len(DANCES)
    cap = "; within 15,000 iterations" if any("†" in text for text in texts) else ""
    result = (f"mean of the seven dances: {', '.join(texts)}; both robots up in {' / '.join(str(up[algo]) for algo in NAMES)} of {n} evaluations"
              f"{cap} (seeds {RESULT_SEEDS[0]}-{RESULT_SEEDS[-1]}, {gpu})")  # fmt: skip
    return [goal, config or "—", result]


def by_dance(results: dict, key: str | tuple, factor: float, digits: int = 1) -> list[list[str]]:
    """A measure's cells for the columns of MAIN: a row per dance, then the mean of the seven."""
    rows = [[cell(results[algo, version, dance], key, factor, digits) for algo, version in MAIN] for dance in DANCES]
    last = []
    for algo, version in MAIN:
        of = [results[algo, version, dance] for dance in DANCES]
        last.append(marked(mean_sd(seven(of, key), factor, digits), *of))
    return [*rows, last]


def dances_table(results: dict, key: str, factor: float) -> str:
    rows = zip([*DANCES, "mean of the seven"], by_dance(results, key, factor))
    return table(f"dance | {COLUMNS}", [[dance, *cells] for dance, cells in rows], 1)


def other_table(results: dict) -> str:
    """The seven dances' other measures: the evaluations with both robots up, the root-relative MPJPE, the pair offset error."""
    rows = []
    groups = [*((dance, dance, [dance]) for dance in DANCES), ("all seven", "mean of the seven", DANCES)]
    for (total, mean, dances), local, offset in zip(groups, by_dance(results, *LOCAL[1:]), by_dance(results, *OFFSET[1:])):
        of = [[results[algo, version, dance] for dance in dances] for algo, version in MAIN]
        rows.append([total, f"both stay up (of {PER_SETUP * len(dances)})", *(marked(str(sum(sum(s.up()) for s in ss)), *ss) for ss in of)])
        rows.append([mean, LOCAL[0], *local])
        rows.append([mean, OFFSET[0], *offset])
    return table(f"dance | measure | {COLUMNS}", rows, 2)


def versions_table(results: dict) -> str:
    """What the grip and the shared state add: every measure of the four versions on the two dances whose turns are measured."""
    rows = []
    for algo, dance, version in ((a, d, v) for a in NAMES for d in TURNING for v in VERSIONS):
        s = results[algo, version, dance]
        up = marked(f"{sum(s.up())} of {PER_SETUP}", s)
        rows.append([NAMES[algo], dance, VERSIONS[version], *(cell(s, key, factor) for _, key, factor in MEASURED), up])
    return table(f"algorithm | dance | version | {titles(MEASURED)} | both stay up", rows, 3)


def compared(one: Setup, other: Setup) -> str:
    """The measures that are higher or lower in one version than in the other: every seed beyond every seed (``ahead``). A measure that a
    broken run leaves without a value is named too; the others are level."""
    words = {"higher": [], "lower": [], "no value": []}
    for title, key, _ in MEASURED:
        x, y = one.values(key), other.values(key)
        first = ["no value"] if None in x + y else ahead({"higher": x, "lower": y}, highest=True)
        if len(first) == 1:
            words[first[0]].append(title.split(" (")[0])
    return marked("; ".join(f"{word}: {', '.join(measures)}" for word, measures in words.items() if measures) or "level", one, other)


def compared_table(results: dict) -> str:
    """Each part against neither, and both against neither and against each part alone, on the dances on which every version runs."""
    columns = [(algo, dance) for algo in NAMES for dance in TURNING]
    rows = [[f"{VERSIONS[one]}, against {VERSIONS[other]}", *(compared(results[a, one, d], results[a, other, d]) for a, d in columns)]
            for one, other in COMPARED]  # fmt: skip
    return table(f"versions | {' | '.join(f'{NAMES[algo]}, {dance}' for algo, dance in columns)}", rows, 5)


def of_reference(results: dict, dance: str, measure: tuple) -> float | None:
    """A motion number of the reference: the mean over the dance's runs in the columns of MAIN, each over its robots' own
    frames, which are the whole clip's where both stay up; None when every one of these runs broke."""
    motions = [m for algo, version in MAIN for m in results[algo, version, dance].motion.values() if m is not None]
    return statistics.mean(m["reference"][measure[1][1]] for m in motions) if motions else None


def motion_tables(results: dict) -> tuple[str, str]:
    """The motion check over the seven dances, one row per measure, and three of its measures dance by dance: the reference's
    numbers beside the robots'."""
    rows, dances = [], []
    for measure in MOTION:
        (part, key), factor, digits = measure[1:]
        cells = by_dance(results, *measure[1:])
        theirs = [of_reference(results, dance, measure) if part == "policy" and key != "new_limit" else None for dance in DANCES]
        reference = "—" if None in theirs else f"{factor * statistics.mean(theirs):,.{digits}f}"
        rows.append([measure[0], "1" if part == "ratio" else "" if key == "new_limit" else reference, *cells[-1]])
        if measure in (JERK, FAST, SLIP):
            shown = ["—" if v is None else f"{factor * v:,.{digits}f}" for v in theirs]
            dances += [[dance, measure[0], v, *row] for dance, v, row in zip(DANCES, shown, cells)]
    of = [[results[algo, version, dance] for dance in DANCES] for algo, version in MAIN]
    rows.append([f"runs that pass (of {len(RESULT_SEEDS) * len(DANCES)})", "", *(marked(str(sum(s.passed() for s in ss)), *ss) for ss in of)])
    dances.sort(key=lambda row: list(DANCES).index(row[0]))  # a stable sort: a dance's measures stay in their order
    return (table(f"over the seven dances | the reference | {COLUMNS}", rows, 1),
            table(f"dance | measure | the reference | {COLUMNS}", dances, 2))  # fmt: skip


def time_table(results: dict, gpu: str) -> str:
    """The four versions' time per iteration, each the mean ± sample SD of its six runs on 1995 and 2255."""
    rows = []
    for algo in NAMES:
        ms = {version: [v for dance in TURNING for v in results[algo, version, dance].ms.values()] for version in VERSIONS}
        for version, label in VERSIONS.items():
            difference = "" if version == "neither" else "—"
            if version != "neither" and None not in ms[version] + ms["neither"]:
                base = statistics.mean(ms["neither"])
                more = statistics.mean(ms[version]) - base
                difference = f"{more:+.1f} ({100 * more / base:+.1f} %)"
            rows.append([NAMES[algo], label, mean_sd(ms[version]), difference])
    return table(f"algorithm | version | ms per iteration, {gpu} | difference from neither", rows, 2)


def minutes_table(results: dict) -> str:
    """The training's minutes at each setup's stop; an empty cell where a version doesn't run on the dance."""
    columns = [(algo, version) for algo in NAMES for version in VERSIONS]
    rows = [[dance, *(cell(results[a, v, dance], *MINUTES) if (a, v, dance) in results else "" for a, v in columns)] for dance in DANCES]
    return table("dance | " + " | ".join(f"{NAMES[algo]}: {' | '.join(VERSIONS.values())}" for algo in NAMES), rows, 1)


def titles(measures: tuple) -> str:
    return " | ".join(measure[0] for measure in measures)


def by_version(results: dict, versions) -> list[tuple[list[str], str, Setup]]:
    """The setups of these versions, algorithm by algorithm and version by version: a row's first cells, the dance, the setup."""
    every = [(algo, version, dance) for algo in NAMES for version in versions for dance in DANCES]
    return [([NAMES[a], VERSIONS[v], d], d, results[a, v, d]) for a, v, d in every if (a, v, d) in results]


def seeds_tables(results: dict) -> tuple[str, str, str]:
    """Every seed's values: the measures of the 36 setups, with the means over the seven dances where a version runs on all
    of them (what the settings rows compare), the grip's measures of the 18 setups with it, and the motion check's."""
    rows, moves, check = [], [], (JERK_X, (*FAST[:3], 2), FAST_X, LIMIT, SLIP)
    for algo, version in RUNS:
        of = {dance: results[algo, version, dance] for dance in DANCES if (algo, version, dance) in results}
        for dance, s in of.items():
            cells = ["" if m == TURN and dance not in TURNING else seeds_cell(s.values(m[1]), m[2]) for m in MEASURED]
            head = [NAMES[algo], VERSIONS[version], dance, s.stop_text()]
            rows.append([*head, *cells, " / ".join(map(str, s.up()))])
            moves.append([*head, *(seeds_cell(s.values(m[1]), *m[2:]) for m in check), str(s.passed())])
        if len(of) == len(DANCES):
            cells = ["" if m == TURN else seeds_cell(seven(list(of.values()), m[1]), m[2]) for m in MEASURED]
            up = " / ".join(str(sum(n)) for n in zip(*(s.up() for s in of.values())))
            head = [NAMES[algo], VERSIONS[version], "mean of the seven", marked("", *of.values())]
            rows.append([*head, *cells, f"{up} of {REPEATS * len(DANCES)}"])
            passed = f"{sum(s.passed() for s in of.values())} of {len(RESULT_SEEDS) * len(DANCES)}"
            moves.append([*head, *(seeds_cell(seven(list(of.values()), m[1]), *m[2:]) for m in check), passed])
    grips = [[*head, s.stop_text(), *(seeds_cell(s.values(m[1]), m[2]) for m in GRIP)] for head, _, s in by_version(results, GRIPPED)]
    return (table(f"algorithm | version | dance | stop | {titles(MEASURED)} | both stay up (of {REPEATS})", rows, 4),
            table(f"algorithm | version | dance | stop | {titles(GRIP)}", grips, 4),
            table(f"algorithm | version | dance | stop | {titles(check)} | runs that pass (of {len(RESULT_SEEDS)})", moves, 4))  # fmt: skip


def results_tables(records: str) -> dict[str, str]:
    """The results' tables in the page's order: a title -> its Markdown table."""
    results, gpu = read_results(records)
    settings = [settings_row("highest hold share", "hold_share", 100, "%", True, results, gpu),
                settings_row("lowest global MPJPE", "mpjpe_g", 1000, "mm", False, results, gpu)]  # fmt: skip
    grips = [[*head, *(cell(s, *m[1:]) for m in GRIP)] for head, _, s in by_version(results, GRIPPED)]
    motion, motion_dances = motion_tables(results)
    seeds, grip_seeds, motion_seeds = seeds_tables(results)
    return {
        "Settings": table("goal | configuration | result", settings, 3),
        "Hold share (%)": dances_table(results, *HOLD[1:]),
        "Global MPJPE (mm)": dances_table(results, *GLOBAL[1:]),
        "Other measures": other_table(results),
        "What the grip and the shared state add": versions_table(results),
        "The versions compared": compared_table(results),
        "The grip": table(f"algorithm | version | dance | {titles(GRIP)}", grips, 3),
        "The motion check": motion,
        "The motion check, by dance": motion_dances,
        "Time per iteration": time_table(results, gpu),
        "Training time to the stop (min)": minutes_table(results),
        "Every seed": seeds,
        "Every seed, the grip": grip_seeds,
        "Every seed, the motion check": motion_seeds,
    }


def takes(records: str) -> dict[str, list[str]]:
    """Each video tile's runs, in the order they are tried: the most final evaluations with both robots up, then the lowest
    global MPJPE, then SuperTrack and the lower seed. A broken run has no checkpoint at the stop, so it is left out. The
    tiles are the seven dances, from the runs with the grip and the shared state, then 2255's four versions per algorithm."""
    results, _ = read_results(records)

    def order(of: list[tuple[str, str, str]]) -> list[str]:
        runs = []
        for algo, version, dance in of:
            s = results[algo, version, dance]
            for seed, up, error in zip(RESULT_SEEDS, s.up(), s.values("mpjpe_g")):
                if s.evals[seed] is not None:
                    runs.append(((-up, error is None, error or 0.0), result_name(algo, version, dance, seed)))
        return [name for _, name in sorted(runs, key=lambda r: r[0])]  # a stable sort: a tie keeps SuperTrack and the lower seed first

    tiles = {dance: order([(algo, "hold", dance) for algo in NAMES]) for dance in DANCES}
    return tiles | {f"2255, {NAMES[algo]}, {label}": order([(algo, version, "2255")]) for algo in NAMES for version, label in VERSIONS.items()}


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="The partner dance's tables from its runs' records: the tuning round's, with the picks, or the results'.")
    p.add_argument("what", choices=["round", "results"])
    p.add_argument("--records", help="the records, one folder per run (default: a100_runs/round or a100_runs/results beside this script)")
    instead = p.add_mutually_exclusive_group()
    instead.add_argument("--commands", action="store_true", help="results: print the 108 runs' commands instead, without the records")
    instead.add_argument("--takes", action="store_true", help="results: print each video tile's runs instead, the first to try first")
    a = p.parse_args(argv)
    if a.what == "round" and (a.commands or a.takes):
        p.error(f"{'--commands' if a.commands else '--takes'} is for the results")
    if a.commands and a.records:
        p.error("--commands reads no records (--records)")
    records = a.records or os.path.join(os.path.dirname(os.path.abspath(__file__)), "a100_runs", a.what)
    try:
        if a.commands:
            print("\n".join(commands()))
        elif a.takes:
            print("\n".join(f"{tile}: {' '.join(runs)}" for tile, runs in takes(records).items()))
        elif a.what == "results":
            print("\n".join(f"{title}\n\n{text}\n" for title, text in results_tables(records).items()))
        else:
            text, picks = round_table(records)
            print(text)
            for config, change in picks.items():
                print(f"{ALGOS[config]}'s pick: {change_text(change) if change else 'the configuration itself'}")
    except ValueError as e:
        sys.exit(f"summarize.py: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
