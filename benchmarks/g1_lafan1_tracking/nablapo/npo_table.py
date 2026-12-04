"""NablaPO's own runs (run.sh): npo_table.py [--target 0.82] [--protocol lafan1_nominal_origin] <run directory>... prints, per run,
what its own files say: config.json (its version, configuration files and the values of its options), run.jsonl (its GPU and physics,
one record per start), log.jsonl (its training clock wall_s per update, seconds per update, GPU memory) and eval_<protocol>.json of
its nablapo-eval (per evaluated checkpoint its full-clip normalized return and the clips with a fall). The columns are nm_table.py's:
seconds per update (the median from update 50 on); the first evaluated checkpoint at or above the target (update / minutes on its
clock / minutes from update 50, as this study counts from iteration 50); that crossing interpolated linearly between the two
evaluations around it (its results' rule, here per seed); the first of three evaluations in a row at or above the target without a
fall (this study's stable); the best and the last evaluation. Then per arm (the run's name without _s<seed>) the seeds' mean and sample
standard deviation. NablaPO's evaluator, simulator and G1 model score these runs, not this library's: the rows stand beside this
library's, not in one ranking (docs/algorithms/nablapo.md, section 4)."""

import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nablamimic"))
from nm_table import crossing, first_at, held  # noqa: E402  the same rules on the same rows (update, wall_s, return, falls)

FROM = 50  # minutes are also counted from this update (this study's iteration 50); its own clock starts after its compilation
MEM = ("peak_bytes_in_use", "bytes_limit")  # of log.jsonl's gpu_mem_gb (JAX's allocator, GB)
SHOWN = ("task.physics", "task.engine", "learner.num_envs", "learner.window.horizon", "learner.window.remat",
         "learner.window.hoist_encoder", "learner.actor.precision", "learner.collector.replay_steps")  # fmt: skip


def read_log(run):
    """{update: record} of log.jsonl (one record per run.log_every updates; a resumed run repeats updates, the later record counts;
    its memory snapshots have no update and are left out), and whether its last line is cut (a run killed while writing)."""
    out, cut = {}, False
    path = os.path.join(run, "log.jsonl")
    if not os.path.exists(path):
        return out, cut
    lines = open(path).read().splitlines()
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
    """[(update, wall_s, full_norm_return, clips with a fall)] of eval_<protocol>.json by update, its number of clips, the GPU of
    nablapo-eval and the actor it scored."""
    path = os.path.join(run, f"eval_{protocol}.json")
    if not os.path.exists(path):
        return [], 0, None, None
    ev = json.load(open(path))
    if ev["protocol"]["name"] != protocol:
        raise SystemExit(f"{path}: its protocol is {ev['protocol']['name']}")
    n_clips = len(ev["clips"])
    rows, gpus, actors = [], set(), set()
    for key, rec in ev["results"].items():
        if int(key) != int(rec["update"]):
            raise SystemExit(f"{path}: result {key} is of update {rec['update']}")
        if len(rec["per_clip"]) != n_clips:
            raise SystemExit(f"{path}: update {key} has {len(rec['per_clip'])} clips, the file names {n_clips}")
        falls = sum(c["fall_s"] is not None for c in rec["per_clip"])
        if falls != rec["failed_clips"]:
            raise SystemExit(f"{path}: update {key} has {falls} clips with a fall and failed_clips {rec['failed_clips']}")
        rows.append((int(rec["update"]), float(rec["wall_s"]), float(rec["full_norm_return"]), falls))
        gpus.add(rec.get("provenance", {}).get("gpu"))
        actors.add(rec.get("actor"))
    rows.sort()
    return rows, n_clips, ", ".join(sorted(g for g in gpus if g)) or None, ", ".join(sorted(a for a in actors if a)) or None


def run_state(run, log):
    """Its end marker and what the marker holds (DONE: the last update; DIVERGED: the update of the non-finite loss; HALTED: the
    guard's record), or how far the log of a run without one goes."""
    for name in ("DIVERGED", "HALTED", "DONE"):
        path = os.path.join(run, name)
        if os.path.exists(path):
            return f"{name} {open(path).read().strip()[:60]}"
    return "not finished" + (f", log to update {max(log)}" if log else "")


def read_run(run, protocol="lafan1_nominal_origin"):
    cfg_path, seg_path = os.path.join(run, "config.json"), os.path.join(run, "run.jsonl")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"{run}: no config.json (not a run directory of nablapo-train)")
    cfg = json.load(open(cfg_path))
    vals = cfg["values"]
    segments = [json.loads(line) for line in open(seg_path).read().splitlines()] if os.path.exists(seg_path) else []
    log, cut = read_log(run)
    ev, n_clips, eval_gpu, actor = read_eval(run, protocol)
    gpu = segments[0]["gpu"] if segments else None
    notes = []
    if gpu is not None and "cpu" in gpu.lower():
        notes.append("ran on the CPU: a test, not a result")
    if len(segments) > 1 or any(s.get("resume") for s in segments):
        notes.append(f"resumed ({len(segments)} starts): not one timed run")
    launch = os.path.normpath(run) + ".launch.txt"  # run.sh's record, beside the run directory
    commit = "no record"
    if os.path.exists(launch):
        rec = dict(line.split(" ", 1) for line in open(launch).read().splitlines() if " " in line)
        commit = rec.get("commit", commit)[:7]
        if rec.get("pin") and rec.get("commit") != rec["pin"]:
            notes.append(f"its commit is not the pinned {rec['pin'][:7]}")
    else:
        notes.append("not started by run.sh: its commit and checks are not recorded")
    if cut:
        notes.append("the log's last line is cut")
    backend = segments[0]["task"]["physics"].get("backend") if segments else vals.get("task.physics")
    steady = [x["update_s"] for it, x in log.items() if it >= FROM]
    mem = [x["gpu_mem_gb"] for x in log.values() if x.get("gpu_mem_gb")]
    return {
        "name": os.path.basename(os.path.normpath(run)),
        "conf": f"{' < '.join(cfg['files'])}; " + ", ".join(f"{k.split('.', 1)[1]} {json.dumps(vals[k])}" for k in SHOWN if k in vals),
        "code": f"{cfg['nablapo']} ({commit})",
        "gpu": str(gpu) + (f" (evaluated on {eval_gpu})" if eval_gpu not in (None, gpu) else ""),
        "physics": backend,
        "actor": actor,
        "state": run_state(run, log),
        "notes": notes,
        "ev": ev,
        "n_clips": n_clips,
        "w_from": log[FROM]["wall_s"] if FROM in log else None,
        "s_update": statistics.median(steady) if steady else None,
        "mem": {k: max(m[k] for m in mem) for k in MEM if mem and all(k in m for m in mem)},
    }


def cells(r, target):
    """The run's evaluation columns: first at the target, interpolated crossing, held, best, last."""
    ev, w0 = r["ev"], r["w_from"]
    if not ev:
        return ["not evaluated"] * 5
    from_update = lambda w: "–" if w0 is None or w < w0 else f"{(w - w0) / 60:.2f}"  # noqa: E731
    both = lambda t: "–" if t is None else f"{t[0]} / {t[1] / 60:.2f} / {from_update(t[1])}"  # noqa: E731
    x = crossing(ev, target)
    best, last = max(ev, key=lambda e: e[2]), ev[-1]
    return [
        both(first_at(ev, target)),
        "–" if x is None else f"{x / 60:.2f}",
        both(held(ev, target)),
        f"{best[2]:.3f} ({best[0]})",
        f"{last[2]:.3f}, {last[3]} of {r['n_clips']}, {last[1] / 3600:.2f} h ({last[0]})",
    ]


def main(argv):
    target, protocol = 0.82, "lafan1_nominal_origin"
    while argv[:1] in (["--target"], ["--protocol"]):
        if len(argv) < 2:
            raise SystemExit(f"{argv[0]} needs a value")
        if argv[0] == "--target":
            target = float(argv[1])
        else:
            protocol = argv[1]
        argv = argv[2:]
    if not argv:
        raise SystemExit(__doc__)
    runs = [read_run(run, protocol) for run in argv]
    print(f"NablaPO's own code and evaluation (its protocol {protocol}: MuJoCo Warp, its G1 model; the full-clip normalized return of the "
          "actor it evaluates).")  # fmt: skip
    print(f"first ≥ {target:g} and held: update / minutes on its clock / minutes from update {FROM}.\n")
    print(f"| run | configuration | code | GPU | s per update | first ≥ {target:g} | crossing, min (interpolated) "
          f"| ≥ {target:g} without a fall, 3 in a row | best return (update) "
          "| last evaluation: return, clips with a fall, training time (update) | peak GPU memory | state |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    arms = {}
    for r in runs:
        mem = " of ".join(f"{r['mem'][k]:.1f}" for k in MEM if k in r["mem"])
        s = "–" if r["s_update"] is None else f"{r['s_update']:.3f}"
        row = [r["name"], r["conf"], r["code"], r["gpu"], s, *cells(r, target), mem + " GB" if mem else "–", "; ".join([r["state"]] + r["notes"])]
        print("| " + " | ".join(row) + " |")
        arms.setdefault(re.sub(r"_s\d+$", "", r["name"]), []).append(r)
    pm = lambda v: f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"  # noqa: E731
    pm3 = lambda v: f"{statistics.mean(v):.3f} ± {statistics.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"  # noqa: E731

    def every(v, n):  # the seeds' values and their mean ± std, when every seed has one
        if len(v) < n:
            return f"{len(v)} of {n} seeds" if v else "not reached"
        return ", ".join(f"{x:.2f}" for x in v) + (f" ({pm(v)})" if n > 1 else "")

    print(f"\n| arm | seeds | s per update | first ≥ {target:g}: updates | minutes on its clock | minutes from update {FROM} "
          "| crossing, min (interpolated) | clips with a fall at the last evaluation |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for arm, rs in arms.items():
        firsts = [first_at(r["ev"], target) for r in rs]
        ups = ", ".join("–" if f is None else str(f[0]) for f in firsts)
        clock = [f[1] / 60 for f in firsts if f]
        from50 = [(f[1] - r["w_from"]) / 60 for f, r in zip(firsts, rs) if f and r["w_from"] is not None and f[1] >= r["w_from"]]
        cross = [x / 60 for x in (crossing(r["ev"], target) for r in rs) if x is not None]
        su = [r["s_update"] for r in rs if r["s_update"] is not None]
        falls = ", ".join(str(r["ev"][-1][3]) if r["ev"] else "–" for r in rs)
        f50 = every(from50, len(rs)) if len(from50) == len(clock) else "–"  # –: a run without that update's record, or at the target before it
        row = [arm, str(len(rs)), pm3(su) if su else "–", ups, every(clock, len(rs)), f50, every(cross, len(rs)), falls]
        print("| " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
