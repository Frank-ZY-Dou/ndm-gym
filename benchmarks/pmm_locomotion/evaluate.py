"""Falls and route following of PMM's released model on the CPU: the paper's whole-system routes and PMM's joystick scripts,
in physics and with the learned world model.

    python -m benchmarks.pmm_locomotion.evaluate --out pmm/evaluation.json

Cells (fixed before the runs): PMM's three benchmark routes of its whole-system table (``eval/routes/bench_s2000-2002``,
one minute each) and its eight built-in joystick scripts (tour, walk, run, sprint, turns, stop, idle, sharp; 10-40 s),
each with G's noise seeds 0-2 (the paper's evaluation seeds), in ``--modes`` (default physics and wm). One character per
cell, starting from PMM's standing start; routes with ``--anchor demo``, the paper's.

Routes are scored with PMM's own metrics (``eval/metrics/task.py``) up to the first fall: Fall (per minute), Deliv. (the
commanded progress delivered), Cover. (the share of the route passed within one stature), Path (cm, over 0.33 s windows),
Dist. (statures) and Latency (s); a mode's row is the plain mean of its nine cells, as PMM's ``eval/summarize.py``
averages its cells. Scripts report the falls of the whole script (the character stands up 1.5 s after a fall).

This is not the paper's protocol: the paper runs 64 characters per cell on MuJoCo Warp from walking starts in the
training library, with PyTorch; this runs the ONNX export on MuJoCo CPU, one character per cell from standing.
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from benchmarks.pmm_locomotion import pmm

ROUTES = ("bench_s2000", "bench_s2001", "bench_s2002")
SCRIPTS = ("tour", "walk", "run", "sprint", "turns", "stop", "idle", "sharp")
SEEDS = (0, 1, 2)
COLS = (("fall", "Fall ↓ /min", 1, 3), ("t1_A_wu", "Deliv. ↑ %", 100, 1), ("t4_A", "Cover. ↑ %", 100, 1),
        ("win_cm_geno", "Path ↓ cm", 1, 1), ("t2_A_eH", "Dist. ↓ ℓ", 1, 2), ("latency_s", "Latency s", 1, 3))  # fmt: skip

_demos = {}


def run_cell(cell: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    mode, seed = cell["mode"], cell["seed"]
    if mode not in _demos:
        _demos[mode] = pmm.Demo((mode,), threads=1)
    demo = _demos[mode]
    if "route" in cell:
        source = pmm.RouteInput(os.path.join(pmm.ROUTES, cell["route"] + ".npz"), demo, "demo")
        rec = pmm.rollout(demo, mode, source, 60.0, seed=seed)
        out = {**cell, **pmm.route_metrics(rec, source)}
    else:
        source = pmm.ScriptInput(cell["script"])
        rec = pmm.rollout(demo, mode, source, source.end, seed=seed)
        out = dict(cell)
    out.update(seconds=float(rec["seconds"]), falls=[float(t) for t in rec["falls"]], wall_s=float(rec["wall_s"]))
    return out


def fmt(v, scale, digits):
    return "n/a" if v is None or not np.isfinite(v) else f"{scale * v:.{digits}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])  # fmt: skip
    ap.add_argument("--out", required=True, help="every cell and the rows (.json)")
    ap.add_argument("--modes", nargs="+", default=["physics", "wm"], choices=pmm.MODES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--routes", nargs="*", default=list(ROUTES), help="routes in third_party/pmm/eval/routes")
    ap.add_argument("--scripts", nargs="*", default=list(SCRIPTS))
    ap.add_argument("--workers", type=int, default=8, help="processes, one onnxruntime thread each")
    args = ap.parse_args(argv)
    for r in args.routes:
        if not os.path.isfile(os.path.join(pmm.ROUTES, r + ".npz")):
            ap.error(f"no route {r} in {pmm.ROUTES}")
    for s in args.scripts:
        pmm.ScriptInput(s)  # refuses an unknown script
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    cells = [{"mode": m, "route": r, "seed": s} for m in args.modes for r in args.routes for s in args.seeds]
    cells += [{"mode": m, "script": c, "seed": s} for m in args.modes for c in args.scripts for s in args.seeds]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(cells))) as pool:
        results = pool.map(run_cell, cells, chunksize=1)
    wall = time.time() - t0

    rows, lines = {}, []
    if args.routes:
        lines += ["| mode | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for m in args.modes:
            mine = [r for r in results if r["mode"] == m and "route" in r]
            rows[m] = pmm.system_summary(mine)
            lines.append(f"| {m} | " + " | ".join(fmt(rows[m][k], s, d) for k, _, s, d in COLS) + " |")
    if args.scripts:
        lines += ["", "| mode | " + " | ".join(args.scripts) + " | falls |", "|---" * (len(args.scripts) + 2) + "|"]
        for m in args.modes:
            n = [sum(len(r["falls"]) for r in results if r["mode"] == m and r.get("script") == c) for c in args.scripts]
            lines.append(f"| {m} | " + " | ".join(str(x) for x in n) + f" | {sum(n)} |")
    print("\n".join(lines))
    print(f"{len(cells)} cells in {wall / 60:.1f} min on {args.workers} processes")
    out = {
        "settings": {**vars(args), "anchor": "demo", "start": "standing", "characters_per_cell": 1},
        "rows": rows,
        "cells": results,
        "wall_min": wall / 60,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()
