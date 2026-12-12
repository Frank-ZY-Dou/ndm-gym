"""Tables of dexhand runs from their own files: table.py [--protocol dexhand_nominal] [--target-success 0.99]
[--target-mm 10] <run directory>...

Per run, from log.jsonl (the training clock wall_s per update and the seconds per update) and eval_<protocol>.json (the
evaluation inside training, one record per evaluated checkpoint):

- seconds per update: the median from update 50 on;
- the target (a success of at least --target-success with the object within --target-mm over the clip): the first
  evaluated checkpoint at it (update / minutes on the training clock), the first of three evaluations in a row at it,
  and the first from which every later evaluation is at it (the time to the target of ndm-gym's
  benchmarks/xhand_tracking/results.md);
- evaluations below --target-success among those after the first one at the target, with the lowest success among them;
- the last evaluation: success, the object's error over the clip and at its last frame, the fingertips', the lift.

Then per arm (the run's name without _s<seed>) the seeds' mean and sample standard deviation. The training clock starts
at the first update: the compilation before it and the evaluations are outside it. A run's whole training time is the
later of its log's last row and its last evaluation: the log has a row every few updates, and a run stopped on the clock
writes its last evaluation at the stop. A run without an evaluation, or with a log whose last line is cut, is reported
as such, not skipped.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

FROM = 50  # seconds per update are the median from this update on


def read_log(run):
    """({update: record} of log.jsonl's rows that carry an update's time, whether its last line is cut)."""
    out, cut = {}, False
    path = Path(run) / "log.jsonl"
    if not path.exists():
        return out, cut
    lines = path.read_text().splitlines()
    for n, line in enumerate(lines, 1):
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            if n != len(lines):
                raise SystemExit(f"{path}:{n}: not a JSON record")
            cut = True
            continue
        if "update" in x and "update_s" in x:
            out[int(x["update"])] = x
    return out, cut


def read_eval(run, protocol):
    """[(update, wall_s, record)] of eval_<protocol>.json by update; [] without the file."""
    path = Path(run) / f"eval_{protocol}.json"
    if not path.exists():
        return []
    res = json.loads(path.read_text())["results"]
    rows = []
    for key, rec in res.items():
        for k in ("wall_s", "success_rate", "object_pos_mm"):
            if k not in rec:
                raise SystemExit(f"{path}: the record of update {key} has no {k}")
        rows.append((int(key), float(rec["wall_s"]), rec))
    return sorted(rows, key=lambda r: r[0])


def first_at(ev, ok):
    """(update, wall_s) of the first evaluation that satisfies ok, else None."""
    return next(((u, w) for u, w, r in ev if ok(r)), None)


def held(ev, ok, n=3):
    """(update, wall_s) of the first of n evaluations in a row that satisfy ok, else None."""
    good = [ok(r) for _, _, r in ev]
    return next(((ev[i][0], ev[i][1]) for i in range(len(ev) - n + 1) if all(good[i:i + n])), None)


def steady(ev, ok):
    """(update, wall_s) of the first evaluation from which every later one satisfies ok, else None."""
    found = None
    for u, w, r in ev:
        if ok(r):
            found = found if found is not None else (u, w)
        else:
            found = None
    return found


def read_run(run, protocol, success, mm):
    log, cut = read_log(run)
    ev = read_eval(run, protocol)
    ok = lambda r: r["success_rate"] >= success and r["object_pos_mm"] <= mm  # noqa: E731
    secs = [x["update_s"] for u, x in sorted(log.items()) if u >= FROM]
    first = first_at(ev, ok)
    after = [r["success_rate"] for u, _, r in ev if first and u > first[0]]
    below = [x for x in after if x < success]
    clocks = [x["wall_s"] for x in log.values()] + [w for _, w, _ in ev]
    notes = []
    if cut:
        notes.append("the log's last line is cut")
    if not (Path(run) / "DONE").exists():
        notes.append("not finished")
    return {"run": Path(run).name, "s_per_update": statistics.median(secs) if secs else None,
            "updates": max(log) if log else None, "train_s": max(clocks, default=None),
            "evals": len(ev), "first": first, "held": held(ev, ok),
            "steady": steady(ev, ok), "below": (len(below), min(below) if below else None, len(after)),
            "last": ev[-1] if ev else None, "notes": notes}


def at(x):
    return f"{x[0]:,} / {x[1] / 60:.2f}" if x else "not reached"


def row(r):
    if not r["evals"]:
        return f"| `{r['run']}` | | no evaluation | | | | | | | | | {'; '.join(r['notes'])} |"
    u, _, x = r["last"]
    n, low, after = r["below"]
    below = f"{n} of {after}" + (f" (lowest {100 * low:.1f} %)" if n else "") if r["first"] else "not reached"
    spu = f"{r['s_per_update']:.3f}" if r["s_per_update"] is not None else ""
    return (f"| `{r['run']}` | {spu} | {at(r['first'])} | {at(r['held'])} | {at(r['steady'])} | {below} | "
            f"{100 * x['success_rate']:.1f} % ({u:,}) | {x['object_pos_mm']:.1f} | {x['object_pos_final_mm']:.1f} | "
            f"{x['fingertip_mm']:.1f} | {100 * x['object_lift_m']:.1f} | {'; '.join(r['notes'])} |")


def mean_sd(xs, fmt):
    if not xs:
        return ""
    if len(xs) == 1:
        return fmt.format(xs[0])
    return f"{fmt.format(statistics.mean(xs))} ± {fmt.format(statistics.stdev(xs))}"


def arm_row(arm, rows):
    def minutes(key):  # a run that does not reach it counts at its whole training time, as this page's time rows do
        missed = sum(1 for r in rows if not r[key])
        for r in rows:
            if not r[key] and r["train_s"] is None:
                raise SystemExit(f"{r['run']}: not at the target and no training clock (no log.jsonl row, no evaluation)")
        got = [(r[key][1] if r[key] else r["train_s"]) / 60 for r in rows]
        return mean_sd(got, "{:.2f}") + (f" ({missed} of {len(rows)} not reached, at the whole training time)" if missed else "")

    last = [r["last"][2] for r in rows if r["last"]]
    col = lambda k, s=1.0: mean_sd([s * x[k] for x in last], "{:.1f}")  # noqa: E731
    spu = mean_sd([r["s_per_update"] for r in rows if r["s_per_update"] is not None], "{:.3f}")
    return (f"| {arm}: mean ± sd of {len(rows)} | {spu} | {minutes('first')} | {minutes('held')} | {minutes('steady')} | | "
            f"{col('success_rate', 100.0)} % | {col('object_pos_mm')} | {col('object_pos_final_mm')} | "
            f"{col('fingertip_mm')} | {col('object_lift_m', 100.0)} | minutes only |")


HEAD = ("| run | s per update | first at the target: update / min | 3 in a row at the target: update / min | "
        "at the target from then on: update / min | below the success target after the first | last evaluation: "
        "success (update) | object, mm | object at the last frame, mm | fingertips, mm | lift, cm | notes |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--protocol", default="dexhand_nominal")
    ap.add_argument("--target-success", type=float, default=0.99)
    ap.add_argument("--target-mm", type=float, default=10.0)
    args = ap.parse_args(argv)
    rows = [read_run(r, args.protocol, args.target_success, args.target_mm) for r in args.runs]
    print(HEAD)
    print("|" + "---|" * (HEAD.count("|") - 1))
    arms = {}
    for r in rows:
        print(row(r))
        arms.setdefault(re.sub(r"_s\d+$", "", r["run"]), []).append(r)
    for arm, rs in arms.items():
        if len(rs) > 1:
            print(arm_row(arm, rs))
    return rows


if __name__ == "__main__":
    main()
