"""The partner dance's tuning round (README.md, "Rules"), from its records: one row per candidate, and each algorithm's
pick. A candidate's evaluations are the six at its two stop checkpoints, three per clip (eval.json); one succeeds when
neither robot fails and its global MPJPE is finite, and a broken run counts as three failed evaluations holding
nothing. Among the candidates whose six all succeed, the pick has the highest hold share, the mean of the two clips'
means. Candidates within one point of it are tied, and among them the pick has the lowest global MPJPE (the same mean,
defined only when all six evaluations have one; a candidate without one comes after those with one). If no candidate's
six all succeed, the pick is among those with the most that do, by the same rules. An exact tie goes to the earlier
candidate in the rules' order, the configuration itself first.

    python benchmarks/g1_partner_dance/summarize.py round                    # the table and the picks, from a100_runs/round
    python benchmarks/g1_partner_dance/summarize.py round --records <dir>    # from other records, one folder per run
"""

import argparse
import json
import math
import os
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


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="The partner dance's tuning round: its table and each algorithm's pick.")
    p.add_argument("what", choices=["round"])
    p.add_argument("--records", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "a100_runs", "round"),
                   help="the round's records, one folder per run (default: a100_runs/round beside this script)")  # fmt: skip
    a = p.parse_args(argv)
    try:
        table, picks = round_table(a.records)
    except ValueError as e:
        sys.exit(f"summarize.py: {e}")
    print(table)
    for config, change in picks.items():
        print(f"{ALGOS[config]}'s pick: {change_text(change) if change else 'the configuration itself'}")


if __name__ == "__main__":
    main(sys.argv[1:])
