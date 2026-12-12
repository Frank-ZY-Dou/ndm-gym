# Pass criteria adapted from newton-neural (Copyright (c) 2026 The Newton Developers, Apache-2.0,
# https://github.com/newton-physics/newton-neural/pull/8 @ 64911417bcb9b3fcd5105087c52ba47da4ac3733,
# examples/example_nedo_grasp.py, example_nedo_box_on_soft.py, example_nedo_cloth_on_boxes.py test_final checks).
# Changed: unified into a multi-scene timing and pass-check runner supporting both Newton SolverVBD and SolverNeDO,
# added grasp_cloth, JSON export, and optional run-order alternation.

"""Side-by-side runner for Newton ``SolverVBD`` and unmodified ``SolverNeDO`` on robot-soft-body and cloth scenes.

Runs both solvers on identically constructed Newton models with the same ``substeps``, ``iterations``, and
``CollisionPipeline``, reporting per-frame wall time and pass checks: upstream ``test_final`` criteria for ``grasp_soft``,
``box_on_soft`` and ``cloth_on_boxes``, and new criteria for ``grasp_cloth``.

Usage (inside the isolated SolverNeDO venv):
    $NEDO_WS/venv_newton/bin/python benchmarks/nedo_interaction/bench_nedo_vbd.py \\
        --scenes grasp_soft grasp_cloth box_on_soft cloth_on_boxes --solvers nedo vbd \\
        --device cuda:0 --out logs/nedo_vbd_bench.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ndm_gym.sim.nedo import NEWTON_SCENES, NedoNewtonConfig, NedoNewtonEnv, NedoStepMetrics


def evaluate_pass(scene: str, last: NedoStepMetrics) -> tuple[bool, str]:
    """Check scene pass criteria (from upstream ``newton-neural`` ``test_final`` checks, plus ``grasp_cloth``)."""
    if scene not in NEWTON_SCENES:
        raise ValueError(f"Unknown scene {scene!r}; expected one of {NEWTON_SCENES}")
    if not last.finite:
        return False, "non-finite state"
    if scene == "grasp_soft":
        lift = 0.0 if last.soft_lift_m is None else last.soft_lift_m
        return lift > 0.10, f"lift={lift:.3f} m (>0.10)"
    if scene == "grasp_cloth":
        lo = float("nan") if last.soft_min_z is None else last.soft_min_z
        hi = float("nan") if last.soft_max_z is None else last.soft_max_z
        ok = (lo > -0.01) and (hi > 0.08)
        return ok, f"cloth=[{lo:.3f}, {hi:.3f}] m (max>0.08)"
    if scene == "box_on_soft":
        h = last.body_heights_m[0] if last.body_heights_m else float("nan")
        spd = float("inf") if last.body_max_speed is None else last.body_max_speed
        ok = (0.09 < h < 0.14) and (spd < 0.10)
        return ok, f"height={h:.3f} m, max_vel_comp={spd:.3f} m/s"
    if scene == "cloth_on_boxes":
        lo = float("nan") if last.soft_min_z is None else last.soft_min_z
        hi = float("nan") if last.soft_max_z is None else last.soft_max_z
        h0 = last.body_heights_m[0] if len(last.body_heights_m) >= 2 else float("nan")
        h1 = last.body_heights_m[1] if len(last.body_heights_m) >= 2 else float("nan")
        ok = (lo > -0.005) and (abs(h0 - 0.06) < 0.01) and (abs(h1 - 0.09) < 0.01) and (hi > 0.12)
        return ok, f"cloth=[{lo:.3f}, {hi:.3f}] m, boxes=({h0:.3f}, {h1:.3f}) m"
    raise ValueError(f"Unhandled scene: {scene!r}")


def run_one(
    scene: str,
    solver: str,
    *,
    iterations: int,
    frames: int | None,
    device: str | None,
    use_cuda_graph: bool,
    save_npz_dir: Path | None,
) -> dict[str, Any]:
    cfg = NedoNewtonConfig(
        scene=scene,  # type: ignore[arg-type]
        solver=solver,  # type: ignore[arg-type]
        iterations=iterations,
        device=device,
        use_cuda_graph=use_cuda_graph,
    )
    env = NedoNewtonEnv(cfg)
    n_frames = env.default_frames if frames is None else frames
    save_path = None if save_npz_dir is None else save_npz_dir / f"{scene}_{solver}.npz"
    _, metrics = env.record_episode(num_frames=n_frames, save_path=save_path)

    times = np.array([m.step_ms for m in metrics], dtype=np.float64)
    steady = times[2:] if len(times) > 2 else times  # exclude first two JIT/capture warmup frames
    passed, detail = evaluate_pass(scene, metrics[-1])
    return {
        "scene": scene,
        "solver": solver,
        "device": str(env.model.device),
        "iterations": iterations,
        "frames": n_frames,
        "particles": int(env.model.particle_count),
        "bodies": int(env.model.body_count),
        "first_frame_ms": float(times[0]),
        "steady_median_ms": float(np.median(steady)),
        "steady_mean_ms": float(np.mean(steady)),
        "passed": bool(passed),
        "detail": detail,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Newton SolverNeDO and SolverVBD side by side")
    ap.add_argument("--scenes", nargs="+", default=list(NEWTON_SCENES), choices=list(NEWTON_SCENES))
    ap.add_argument("--solvers", nargs="+", default=["nedo", "vbd"], choices=["nedo", "vbd"])
    ap.add_argument("--alternate-order", action="store_true", help="Alternate solver order across scenes")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--frames", type=int, default=None, help="Override per-scene default frame count")
    ap.add_argument("--device", type=str, default=None, help="e.g. 'cpu' or 'cuda:0'")
    ap.add_argument("--cuda-graph", action="store_true", help="Capture steady-state frame into a CUDA graph")
    ap.add_argument("--save-npz-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    rows = []
    for scene_idx, scene in enumerate(args.scenes):
        solvers = list(reversed(args.solvers)) if (args.alternate_order and scene_idx % 2 == 1) else list(args.solvers)
        for solver in solvers:
            row = run_one(
                scene,
                solver,
                iterations=args.iterations,
                frames=args.frames,
                device=args.device,
                use_cuda_graph=args.cuda_graph,
                save_npz_dir=args.save_npz_dir,
            )
            rows.append(row)
            status = "PASS" if row["passed"] else "FAIL"
            print(
                f"[{status}] {scene:14s} | {solver:4s} | {row['device']:6s} | "
                f"median {row['steady_median_ms']:7.2f} ms/f (mean {row['steady_mean_ms']:7.2f}) | {row['detail']}"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"Saved results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
