"""The partner dance's stop rule (README.md, "Rules"), the same for both algorithms, and its two steps. Each kept
checkpoint of a run (every 1,000 iterations) is evaluated three times from the clip's first frame. With H(i) and E(i)
the hold share and the global MPJPE averaged over the group's runs (one algorithm, condition and clip: the seeds) and
over the checkpoints i, i - 1,000 and i - 2,000, the runs stop at the first i from 6,000 on where H(i) < H(i - 3,000) +
3 points and E(i) > 0.97 E(i - 3,000); otherwise at the cap. A window with a non-finite value stops nothing: a plateau
can't be confirmed there. Each run trains to the cap and the rule is applied afterwards: it picks the checkpoint at
which stopping would have ended the run. The stop checkpoint, evaluated three more times, is each run's result.

The two steps:
- per run, after its training (run.sh calls it): --evaluate evaluates the run's kept checkpoints three times each, with
  the run's own options (the grip if it trained with it, and the clip's turn), as ckpt_<i>_eval.json;
- per group, once its runs are evaluated: the rule over the runs, each run's stop evaluated three more times, and the
  records, free of paths, in each run's folder: stop.json (the run, its group, the stop and its reason, and the rule's
  means at each kept checkpoint), eval.json (the three final evaluations) and train.json (the training's length, time,
  time per iteration and GPU, and its episodes ended for a diverged simulation). A group step cut short can be called
  again: a run whose final evaluations are complete (final.json: three, of the group's stop) keeps them, and only the
  missing ones are made, so no result is replaced.

A run whose training stops with an error before the cap is broken: it counts as failing, nothing of it is evaluated, and
its stop.json gives its exit, its last checkpoint and its error (the exception that ended it, else its output's last
lines). A run without run.sh's train_end.json was stopped by the cluster: it is refused here, and starts over in a new
folder. ndm-eval runs in the repository, whatever the caller's folder, so that it is this checkout's.

    python benchmarks/g1_partner_dance/stop_rule.py --evaluate <run directory>   # a run's kept checkpoints, evaluated
    python benchmarks/g1_partner_dance/stop_rule.py <run directory> [...]        # a group's stop, final evaluations, records
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys

EVERY, START, GAP, RISE, FALL = 1000, 6000, 3000, 0.03, 0.97
WINDOW = (0, EVERY, 2 * EVERY)  # each mean's checkpoints: i, i - 1,000 and i - 2,000
MEASURES = ("hold_share", "mpjpe_g", "pair_success")  # what the rule reads of each evaluation, and stop.json keeps
DIVERGED = re.compile(r"^it \d+: episodes ended for a diverged simulation so far: (\d+)$", re.M)  # train.py's line, when the count grew
TURNS = {"interhuman_1995.npz": ("4.1", "6.3"), "interhuman_2255.npz": ("3.46",)}  # ndm-eval --turn, by clip (the README)
REPEATS = "3"  # evaluations of each checkpoint
PER_RUN = ("seed", "log_dir")  # all a group's runs may differ in
TIMED_FROM = 1000  # the time per iteration leaves out the first iterations, up to this one
ABS_PATH = re.compile(r"(?<![\w.~-])(?:~[\w.-]*)?/[^\s'\"<>(),;:]+")  # an absolute path (from / or ~) in an error line, cut to its file name
ERROR_LINES = 5  # a broken run's error: at most this many lines
REPORTED = ("Exception ignored", "Exception in thread")  # before the traceback of an exception that did not end the program
CHAINED = ("During handling of the above exception", "The above exception was the direct cause")  # before one more traceback of an exception
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository, where ndm-eval runs


def kept(args: dict) -> list[int]:
    """The run's kept checkpoints, 1,000 to its cap (args.json's --iterations), every 1,000 as the rule reads them."""
    if args["ckpt_every"] != EVERY:
        raise ValueError(f"--ckpt_every {args['ckpt_every']}: the stop rule needs a checkpoint every {EVERY:,} iterations")
    if args["iterations"] < EVERY or args["iterations"] % EVERY:
        raise ValueError(f"--iterations {args['iterations']}: the cap must be a kept checkpoint, a multiple of {EVERY:,}")
    return list(range(EVERY, args["iterations"] + 1, EVERY))


def read_json(path: str):
    """The file's JSON. Refuses a missing or cut file by its path, which names the run."""
    try:
        return json.load(open(path))
    except (FileNotFoundError, ValueError) as e:
        raise ValueError(f"{path}: {'missing' if isinstance(e, FileNotFoundError) else f'not complete JSON ({e})'}") from None


def check_options(path: str, ev: dict, grip: bool, turn: bool) -> None:
    """Refuses an evaluation (of the file ``path``) made with other options than its run's: without the turn's share where
    its clip has a turn (``turn``), without the grip's measures of a run trained with it (``grip``), or with those of a
    run trained without."""
    if turn and ev.get("hold_share_turn") is None:
        raise ValueError(f"{path}: no hold_share_turn, on a clip with a turn: made without --turn")
    if grip and "grip_share" not in ev:
        raise ValueError(f"{path}: a grip run's evaluation without the grip's measures, made without --grip")
    if not grip and "grip_share" in ev:
        raise ValueError(f"{path}: the grip's measures, but the run trained without --grip")


def read_evals(run: str, its: list[int], grip: bool, turn: bool) -> dict[int, dict]:
    """The rule's means of the run at the checkpoints ``its``, from ndm-eval's ckpt_<i>_eval.json. Refuses a missing file
    or value, the means of a number of evaluations other than three, and an evaluation made with other options than the
    run's (check_options)."""
    out = {}
    for i in its:
        path = os.path.join(run, f"ckpt_{i:06d}_eval.json")
        if not os.path.exists(path):
            raise ValueError(f"{path}: no evaluation of the kept checkpoint {i:,} (stop_rule.py --evaluate {run})")
        ev = read_json(path)
        missing = [k for k in MEASURES if ev.get(k) is None]
        if missing:
            raise ValueError(f"{path}: no {', '.join(missing)}")
        if len(ev.get("repeats") or []) != int(REPEATS):
            raise ValueError(f"{path}: {len(ev.get('repeats') or [])} evaluations, not three")
        check_options(path, ev, grip, turn)
        out[i] = {k: ev[k] for k in MEASURES}
    return out


def final_evals(run: str, stop: int) -> list[dict] | None:
    """The run's final evaluations (final.json) when they are complete: three, each of the checkpoint ``stop``. None when
    they are not: missing, cut short, too few, or another checkpoint's."""
    try:
        results = json.load(open(os.path.join(run, "final.json")))
    except (FileNotFoundError, ValueError):
        return None
    return results if len(results) == int(REPEATS) and all(r.get("iteration") == stop for r in results) else None


def stop_of(runs: list[dict[int, dict]], cap: int) -> tuple[int, str]:
    """The group's stop and its reason, "rule" or "cap", from its runs' means at their kept checkpoints."""

    def mean(key: str, i: int) -> float:
        return sum(r[i - d][key] for r in runs for d in WINDOW) / (len(runs) * len(WINDOW))

    for i in range(START, cap + 1, EVERY):
        window = [r[j - d][k] for r in runs for j in (i, i - GAP) for d in WINDOW for k in ("hold_share", "mpjpe_g")]
        if not all(math.isfinite(v) for v in window):
            continue
        if mean("hold_share", i) < mean("hold_share", i - GAP) + RISE and mean("mpjpe_g", i) > FALL * mean("mpjpe_g", i - GAP):
            return i, "rule"
    return cap, "cap"


def has_turn(args: dict) -> bool:
    """Whether the run's clip has a turn, whose share its evaluations then give."""
    return os.path.basename(args["motion_dir"]) in TURNS


def eval_options(args: dict) -> list[str]:
    """ndm-eval's options for the run: its clip in the two-robot scene, the grip if it trained with it, the clip's turn."""
    if not args.get("paired"):
        raise ValueError("a run without --paired: the partner dance's runs are in the two-robot scene")
    turn = TURNS.get(os.path.basename(args["motion_dir"]), ())
    grip = ["--grip"] if args.get("grip") else []
    return ["--motions", args["motions"], "--paired", *grip, "--motion_dir", args["motion_dir"], *(["--turn", *turn] if turn else [])]


def run_eval(cmd: list[str]) -> None:
    """Runs one ndm-eval command in the repository, so that ``-m`` imports this checkout's ndm_gym (the tests replace it)."""
    subprocess.run(cmd, check=True, cwd=ROOT)


def python() -> str:
    """The interpreter that runs ndm-eval: $PY, as run.sh's, else this one."""
    return os.environ.get("PY") or sys.executable


def run_args(run: str) -> dict:
    """The run's args.json. Refuses, by the run's path, one that is missing, cut short, or not a run of the benchmark's
    (kept, eval_options)."""
    path = os.path.join(run, "args.json")
    args = read_json(path)
    try:
        kept(args)
        eval_options(args)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    return args


def error_lines(run: str) -> str:
    """A broken run's error, from its train.out: the exception that ended the training (the last traceback's first
    unindented line on, at most five lines; not one of an exception that Python only reports), else the output's last five
    lines; each absolute path cut to its file name."""
    path = os.path.join(run, "train.out")
    lines = [ln.rstrip() for ln in open(path, errors="replace")] if os.path.exists(path) else []
    head, before, reported = len(lines), "", False
    for i, ln in enumerate(lines):
        if ln.startswith("Traceback (most recent call last):"):
            reported = before.startswith(REPORTED) or (reported and before.startswith(CHAINED))
            head = head if reported else i
        before = ln or before  # the last line that is not empty
    rest = lines[head + 1 :]
    rest = rest[: next((i for i, ln in enumerate(rest) if ln.startswith(REPORTED)), None)]
    start = next((i for i, ln in enumerate(rest) if ln and not ln[0].isspace()), None)
    if start is None:
        picked = [ln for ln in lines if ln.strip()][-ERROR_LINES:]
    else:
        picked = [ln for ln in rest[start:] if ln.strip()][:ERROR_LINES]
    return "\n".join(ABS_PATH.sub(lambda m: os.path.basename(m.group(0).rstrip("/")), ln.strip()) for ln in picked)


def training_end(run: str, args: dict) -> dict:
    """How the run's training ended, from run.sh's train_end.json: its exit, its last checkpoint and, when it broke, its
    error. Refuses a run without that record (stopped by the cluster: it starts over in a new folder), and one neither
    complete nor broken: an exit of 0 before the cap, or an error after it."""
    path = os.path.join(run, "train_end.json")
    if not os.path.exists(path):
        raise ValueError(f"{run}: no train_end.json, so not known how its training ended (a run stopped by the cluster starts over)")
    code = read_json(path)["exit"]
    its = sorted(int(m.group(1)) for f in os.listdir(run) if (m := re.fullmatch(r"ckpt_(\d+)\.pt", f)))
    end = {"exit": code, "last_checkpoint": its[-1] if its else None}
    cap = args["iterations"]
    if code == 0 and cap not in its:
        raise ValueError(f"{run}: the training exited 0 before the cap: no ckpt_{cap:06d}.pt")
    if code != 0 and cap in its:
        raise ValueError(f"{run}: the training exited {code} after its cap's checkpoint, neither complete nor broken: see train.out")
    if code != 0:
        end["error"] = error_lines(run)
    return end


def ms_per_iteration(rows: list[dict]) -> float | None:
    """The run's time per iteration, in ms: the median over train_log.csv's rows (each the speed over 50 iterations) after
    the first 1,000 iterations; None without such a row."""
    ms = [1000 / float(r["it_per_s"]) for r in rows if int(r["iteration"]) > TIMED_FROM]
    return round(statistics.median(ms), 2) if ms else None


def diverged_episodes(out: str) -> int:
    """The episodes that a training ended for a diverged simulation, from its output."""
    return int((DIVERGED.findall(out) or [0])[-1])


def train_record(run: str) -> dict | None:
    """train.json: the training's length, time and speed from train_log.csv's last full row, its time per iteration, the
    GPU (run.sh's gpu.txt) and its episodes ended for a diverged simulation (train.out); None when the log has no row."""
    path = os.path.join(run, "train_log.csv")
    rows = [r for r in csv.DictReader(open(path)) if all(r.values())] if os.path.exists(path) else []
    if not rows:
        return None
    row = rows[-1]
    gpu, out = (open(os.path.join(run, f), errors="replace").read() for f in ("gpu.txt", "train.out"))
    return {"iteration": int(row["iteration"]), "minutes": round(float(row["wall_h"]) * 60, 1), "sim_steps": int(float(row["sim_steps"])),
            "it_per_s": float(row["it_per_s"]), "ms_per_iteration": ms_per_iteration(rows), "gpu": gpu.strip(),
            "diverged": diverged_episodes(out)}  # fmt: skip


def write(path: str, obj) -> None:
    """Writes a record whole, under another name first: a step cut short leaves no cut record."""
    with open(f"{path}.part", "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(f"{path}.part", path)


def evaluate(run: str) -> None:
    """The per-run step, after the training: the kept checkpoints, evaluated three times each with the run's own options.
    A broken run is left as it is."""
    run = os.path.abspath(run)
    args = run_args(run)
    its = kept(args)
    end = training_end(run, args)
    if "error" in end:
        print(f"{run}: its training broke (exit {end['exit']}, last checkpoint {end['last_checkpoint']}): {end['error']}")
        return
    run_eval([python(), "-m", "ndm_gym.evaluate", "--run_dir", run, *eval_options(args), "--repeats", REPEATS])
    read_evals(run, its, args["grip"], has_turn(args))


def group(runs: list[str]) -> None:
    """The group step: the rule over the runs that trained to the cap, each one's stop evaluated three more times unless
    those evaluations are complete already, and every run's records, stop.json last: a group step cut short leaves no stop
    that its evaluations don't match, and can be called again."""
    runs = [os.path.abspath(r) for r in runs]
    names = [os.path.basename(r) for r in runs]
    twice = sorted({r for r in runs if runs.count(r) > 1})
    if twice:
        raise ValueError(f"{', '.join(twice)}: given twice")
    argss = [run_args(r) for r in runs]
    seeds = [a["seed"] for a in argss]
    same = [i for i, s in enumerate(seeds) if seeds.count(s) > 1]
    if same:
        raise ValueError(f"{', '.join(names[i] for i in same)}: more than one run of seed {seeds[same[0]]}")
    differ = sorted({k for a in argss for k in a if k not in PER_RUN and any(b.get(k) != a.get(k) for b in argss)})
    if differ:
        raise ValueError(f"{', '.join(names)}: the runs differ in {', '.join(differ)}, but a group is one configuration on one clip, only its seeds "
                         "differing")  # fmt: skip
    for r in runs:
        path = os.path.join(r, "stop.json")
        if os.path.exists(path) and set(read_json(path)["group"]) != set(names):
            raise ValueError(f"{path}: a record of another group ({', '.join(read_json(path)['group'])}), not of {', '.join(names)}")
    its, cap, grip, turn = kept(argss[0]), argss[0]["iterations"], argss[0]["grip"], has_turn(argss[0])
    ends = [training_end(r, a) for r, a in zip(runs, argss)]
    done = [r for r, end in zip(runs, ends) if "error" not in end]
    evals = {r: read_evals(r, its, grip, turn) for r in done}
    stop, reason = stop_of([evals[r] for r in done], cap) if done else (None, None)  # every run broke: no rule to apply
    for r, a, end in zip(runs, argss, ends):
        if r in done:
            path = f"{r}/final.json"
            final = final_evals(r, stop)
            if final is None:
                run_eval([python(), "-m", "ndm_gym.evaluate", "--run_dir", r, "--ckpt", f"{r}/ckpt_{stop:06d}.pt", *eval_options(a),
                          "--repeats", REPEATS, "--out_json", path])  # fmt: skip
                final = final_evals(r, stop)
            if final is None:
                raise ValueError(f"{path}: not three evaluations of the stop's checkpoint {stop:,}")
            for res in final:
                check_options(path, res, grip, turn)
            write(os.path.join(r, "eval.json"), [{k: v for k, v in res.items() if k not in ("per_clip", "per_clip_err")} for res in final])
        trained = train_record(r)
        if trained is not None:
            write(os.path.join(r, "train.json"), trained)
        options = open(os.path.join(r, "run.args")).read().splitlines()[3:]
        rec = {"run": {"config": a["config"], "options": options, "clip": os.path.basename(a["motion_dir"]), "seed": a["seed"]}, "group": names}
        if "error" in end:
            rec.update(stop=None, reason="broken", **end)
        else:
            rec.update(stop=stop, reason=reason, checkpoints={str(i): evals[r][i] for i in its})
        write(os.path.join(r, "stop.json"), rec)


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="The partner dance's stop rule: a run's evaluations, or a group's stop and records.")
    p.add_argument("--evaluate", metavar="RUN", help="evaluate the run's kept checkpoints, once its training has ended")
    p.add_argument("runs", nargs="*", metavar="RUN", help="the group's runs: the rule, the stop's evaluations, the records")
    a = p.parse_args(argv)
    if bool(a.evaluate) == bool(a.runs):
        p.error("give --evaluate RUN, or the runs of one group")
    try:
        evaluate(a.evaluate) if a.evaluate else group(a.runs)
    except ValueError as e:
        sys.exit(f"stop_rule.py: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
