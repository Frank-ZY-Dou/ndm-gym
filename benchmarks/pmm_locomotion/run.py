"""Drive PMM's Geno character with a joystick script, scripted events or a route, and write the rollout.

    python -m benchmarks.pmm_locomotion.run --script tour --mode physics --out pmm/tour.npz
    python -m benchmarks.pmm_locomotion.run --input events.json --mode wm --out pmm/events.npz
    python -m benchmarks.pmm_locomotion.run --route third_party/pmm/eval/routes/bench_s2000.npz --mode physics --out pmm/bench.npz

Modes: physics (G plans, pi executes the plan in MuJoCo), wm (pi with the learned world model W), kinematic (G alone).
Models: ours (PMM's model) or baseline (G trained alone on motion capture; kinematic only). Scripts: PMM's built-in ones
(tour, walk, run, sprint, turns, stop, idle, sharp). Events: a JSON list in PMM's format, e.g.
``[{"t": 0, "stick": [0, 1], "gait": "walk"}, {"t": 3, "stick": [1, 0], "gait": "run"}, {"t": 8, "end": true}]``
(stick x = right, y = forward; gait walk, run or sprint; facing in degrees of yaw, null = face the movement).

The npz has PMM's offline output's keys at 60 Hz, frame 0 the start: qpos (MuJoCo, 76), plan_qpos (G's plan),
body_pos / body_quat (24 bodies, MuJoCo world), fell (PMM's rule), falls (their times), stick, gait, and the run's
settings; PMM's own viewer (third_party/pmm/demo/viewer) opens it, and ``render.py plain`` renders it.
"""

import argparse
import json
import os

import numpy as np

from benchmarks.pmm_locomotion import pmm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])  # fmt: skip
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--script", help="one of PMM's scripts")
    src.add_argument("--input", help="scripted joystick events (JSON)")
    src.add_argument("--route", help="a route npz (third_party/pmm/eval/routes, third_party/pmm/inference/routes)")
    ap.add_argument("--mode", default="physics", choices=pmm.MODES)
    ap.add_argument("--model", default="ours", choices=("ours", "baseline"))
    ap.add_argument("--anchor", default="demo", choices=("demo", "world"),
                    help="routes: demo = the route relative to its own pivot row (the paper's evaluation); world = relative to "
                         "the character's actual pivot")  # fmt: skip
    ap.add_argument("--seconds", type=float, default=0.0, help="0: the whole script or route")
    ap.add_argument("--seed", type=int, default=0, help="G's noise seed (the web demo's: 0)")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads")
    ap.add_argument("--out", required=True, help="the rollout (.npz)")
    args = ap.parse_args(argv)
    if args.anchor != "demo" and not args.route:
        ap.error("--anchor applies to --route")
    if args.seconds < 0:
        ap.error("--seconds must be positive, or 0 for the whole input")
    char = pmm.session_char(args.mode, args.model)
    demo = pmm.Demo((char,), threads=args.threads)
    if args.route:
        source = pmm.RouteInput(args.route, demo, args.anchor)
        desc = {"route": source.name, "anchor": args.anchor}
    elif args.input:
        with open(args.input) as f:
            events = json.load(f)
        source = pmm.ScriptInput(events, os.path.basename(args.input))
        desc = {"input": source.name, "events": events}
    else:
        source = pmm.ScriptInput(args.script)
        desc = {"script": args.script}
    seconds = args.seconds or source.end
    rec = pmm.rollout(demo, char, source, seconds, seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, mode=args.mode, model=args.model, seed=args.seed, input=json.dumps(desc), **rec)
    print(f"{args.model} / {args.mode}: {rec['seconds']:.1f} s in {rec['wall_s']:.1f} s wall ({rec['seconds'] / rec['wall_s']:.2f}x real "
          f"time), falls {len(rec['falls'])} -> {args.out}")  # fmt: skip


if __name__ == "__main__":
    main()
