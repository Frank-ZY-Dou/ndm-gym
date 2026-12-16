"""Quality-threshold benchmark for Newton ``SolverNeDO`` beside ``SolverVBD`` on 4K–10K-vertex stiff scenes.

The sweep varies substeps and iterations on identical scenes. Each solver must pass the penetration, edge strain,
stability and layer inversion checks on every repeat. The table reports the lowest steady median time per frame
among passing settings. The four repeats use AB, BA, BA, AB solver order (``--order abba``).
The published sweep uses no reference trajectory.

For optional distance measurements, run VBD separately with
``--solvers vbd --cells 20x40 --repeats 1 --save-npz-dir <ref_dir>``, then add
``--ref-npz-dir <ref_dir> --ref-cell 20x40`` to the sweep. These distances do not affect the quality checks.

Example (inside the isolated SolverNeDO environment that ``scripts/install_nedo.sh`` builds):
    $NEDO_WS/venv_newton/bin/python -B -m benchmarks.nedo_interaction.bench_highres_nedo_vbd \\
        --scenes cloth_drape_10k_stiff --cells 10x20 --repeats 2 --solvers nedo vbd \\
        --device cuda:0 --cuda-graph --out logs/nedo_highres_smoke.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import ndm_gym
from benchmarks.nedo_interaction import bench_nedo_vbd as _base_bench
from benchmarks.nedo_interaction.bench_nedo_vbd import (
    _NDM_GYM_PROVENANCE_PATHS,
    _REPO_ROOT,
    UPSTREAM_DEFAULTS_NOTE,
    _compute_cpu_busy_pct,
    _git_info,
    _physical_gpu_index,
    _read_cpu_stat_for_cores,
    _sha256_file,
    _utc_now,
    _vcs_commit_from_direct_url,
    collect_package_versions,
    query_gpu_telemetry,
    solver_order_for_repeat,
)
from ndm_gym.sim.nedo import highres_scenes as _highres_mod
from ndm_gym.sim.nedo.highres_scenes import (
    HIGHRES_DEFAULT_FRAMES,
    HIGHRES_PARTICLE_COUNTS,
    HIGHRES_SCENES,
    HighResNedoNewtonEnv,
    HighResSceneName,
    evaluate_highres_quality,
)

HIGHRES_PROVENANCE_PATHS: tuple[str, ...] = _NDM_GYM_PROVENANCE_PATHS + (
    "ndm_gym/sim/__init__.py",
    "benchmarks/nedo_interaction/bench_highres_nedo_vbd.py",
    "ndm_gym/sim/nedo/highres_scenes.py",
)

EXPECTED_FRAME_DT = 1.0 / 60.0
REST_PARTICLES_ATOL = 1e-5


def _count_tracked_files(repo_dir: Path, pathspec: str) -> int | None:
    if not (repo_dir / ".git").exists():
        return None
    git_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files", "--", pathspec],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
        env=git_env,
    )
    if res.returncode != 0:
        return None
    return len([ln for ln in res.stdout.splitlines() if ln.strip()])


def collect_highres_provenance(
    *,
    require_newton_neural: bool,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Collect full provenance once per repo: all high-res ndm_gym paths, whole ``newton_neural`` package, weights, and ``module_files``."""
    root = _REPO_ROOT if repo_root is None else Path(repo_root).resolve()
    commits: dict[str, str] = {}
    git_dirty: dict[str, bool] = {}
    git_dirty_paths: dict[str, list[str]] = {}
    provenance_notes: dict[str, str] = {}
    weights_sha256: dict[str, str] = {}
    nn_tracked_files: int | None = None

    ndm_git = _git_info(root, HIGHRES_PROVENANCE_PATHS)
    if ndm_git is not None:
        commits["ndm_gym"], git_dirty["ndm_gym"], git_dirty_paths["ndm_gym"] = ndm_git
    else:
        provenance_notes["ndm_gym_commit"] = "unavailable (not a .git checkout)"

    mod_files: dict[str, str] = {
        "ndm_gym": str(Path(ndm_gym.__file__).resolve()),
        "highres_scenes": str(Path(_highres_mod.__file__).resolve()),
        "bench_highres_nedo_vbd": str(Path(__file__).resolve()),
        "bench_nedo_vbd": str(Path(_base_bench.__file__).resolve()),
    }

    # Check the WHOLE newton_neural package (not only 3 paths) and record its tracked file count and __file__.
    try:
        import newton_neural  # type: ignore[import-not-found]
    except ImportError:
        if require_newton_neural:
            raise
        newton_neural = None
    if newton_neural is not None:
        nn_file = getattr(newton_neural, "__file__", None)
        if not nn_file:
            raise RuntimeError("Imported newton_neural has no __file__; cannot inspect upstream commit or weights")
        nn_path = Path(nn_file).resolve()
        mod_files["newton_neural"] = str(nn_path)
        pkg_dir = nn_path.parent
        nn_repo = pkg_dir.parent
        nn_git = _git_info(nn_repo, ("newton_neural",))
        if nn_git is not None:
            commits["newton_neural"], git_dirty["newton_neural"], git_dirty_paths["newton_neural"] = nn_git
            nn_tracked_files = _count_tracked_files(nn_repo, "newton_neural")
        else:
            vcs_info = _vcs_commit_from_direct_url(("newton-neural", "newton_neural"), nn_path)
            if vcs_info is not None:
                commits["newton_neural"], provenance_notes["newton_neural_commit"] = vcs_info
            else:
                provenance_notes["newton_neural_commit"] = "unavailable (not a .git checkout and no owning VCS direct_url.json)"
        weights_dir = pkg_dir / "_src" / "nedo" / "weights"
        pt_files = sorted(weights_dir.glob("*.pt")) if weights_dir.is_dir() else []
        if require_newton_neural and not pt_files:
            raise FileNotFoundError(f"SolverNeDO weights directory missing or empty: {weights_dir}")
        for pt in pt_files:
            weights_sha256[pt.name] = _sha256_file(pt)

    prov: dict[str, Any] = {}
    if commits:
        prov["commits"] = commits
    if git_dirty:
        prov["git_dirty"] = git_dirty
        prov["git_dirty_paths"] = git_dirty_paths
    if nn_tracked_files is not None:
        prov["newton_neural_tracked_files"] = nn_tracked_files
    if weights_sha256:
        prov["solver_nedo_weights_sha256"] = weights_sha256
    if provenance_notes:
        prov["provenance_notes"] = provenance_notes
    prov["module_files"] = mod_files
    return prov


def parse_cell(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Expected cell format '<substeps>x<iterations>' (e.g. '5x10'), got {spec!r}")
    sub, it = int(parts[0]), int(parts[1])
    if sub < 1 or it < 1:
        raise ValueError(f"Substeps and iterations must be >= 1, got {spec!r}")
    return sub, it


def load_reference_trajectories(
    scenes: list[str],
    ref_npz_dir: Path,
    ref_cell: str,
    *,
    expected_frames: int | None = None,
    expected_frame_dt: float = EXPECTED_FRAME_DT,
    strict_scene_dims: bool = True,
) -> dict[str, dict[str, Any]]:
    """Load & validate VBD reference trajectories upfront before any run starts.

    Refuses missing files, any non-finite ``particle_q`` or ``rest_particles``, missing/mismatched ``frame_dt``,
    and mismatched frame or particle counts before running any simulation.
    """
    parse_cell(ref_cell)
    refs: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        cand = ref_npz_dir / f"{scene}_vbd_{ref_cell}.npz"
        if not cand.is_file():
            raise FileNotFoundError(
                f"Missing VBD reference for scene {scene!r} at {cand} "
                f"(generate Pass 1 first with --solvers vbd --cells {ref_cell} --repeats 1 --save-npz-dir {ref_npz_dir})."
            )
        sha = _sha256_file(cand)
        with np.load(cand) as rd:
            if "particle_q" not in rd:
                raise ValueError(f"Reference {cand} missing 'particle_q'")
            pq = np.asarray(rd["particle_q"], dtype=np.float64)
            if pq.ndim != 3 or pq.shape[0] < 2 or pq.shape[2] != 3:
                raise ValueError(f"Reference {cand} has invalid particle_q shape {pq.shape}")
            if not np.isfinite(pq).all():
                raise ValueError(f"Reference {cand} contains non-finite values in particle_q")

            if "rest_particles" not in rd:
                raise ValueError(f"Reference {cand} missing 'rest_particles'")
            rest_p = np.asarray(rd["rest_particles"], dtype=np.float64)
            if rest_p.shape != pq.shape[1:]:
                raise ValueError(f"Reference {cand} rest_particles shape {rest_p.shape} != particle_q frame shape {pq.shape[1:]}")
            if not np.isfinite(rest_p).all():
                raise ValueError(f"Reference {cand} contains non-finite values in rest_particles")

            if "frame_dt" not in rd:
                raise ValueError(f"Reference {cand} missing 'frame_dt'")
            ref_dt = float(np.asarray(rd["frame_dt"]).reshape(-1)[0])
            if not np.isfinite(ref_dt) or abs(ref_dt - expected_frame_dt) > 1e-6:
                raise ValueError(f"Reference {cand} frame_dt={ref_dt} != expected {expected_frame_dt}")

            exp_n_frames = expected_frames
            if exp_n_frames is None and strict_scene_dims:
                exp_n_frames = HIGHRES_DEFAULT_FRAMES[scene]  # type: ignore[index]
            if exp_n_frames is not None and pq.shape[0] != exp_n_frames + 1:
                raise ValueError(
                    f"Reference {cand} has {pq.shape[0] - 1} frames, expected {exp_n_frames} frames"
                )
            if strict_scene_dims and pq.shape[1] != HIGHRES_PARTICLE_COUNTS[scene]:  # type: ignore[index]
                raise ValueError(
                    f"Reference {cand} has {pq.shape[1]} particles, expected {HIGHRES_PARTICLE_COUNTS[scene]} for {scene!r}"  # type: ignore[index]
                )

        refs[scene] = {
            "path": str(cand.resolve()),
            "cell": ref_cell,
            "sha256": sha,
            "frames": int(pq.shape[0] - 1),
            "particles": int(pq.shape[1]),
            "frame_dt": ref_dt,
            "finite": True,
            "particle_q": pq,
            "rest_particles": rest_p,
        }
    return refs


def summarize_highres_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["scene"]), str(r["solver"]), int(r["substeps"]), int(r["iterations"]))
        groups.setdefault(key, []).append(r)

    cells: list[dict[str, Any]] = []
    for (scene, solver, sub, it), grp in groups.items():
        meds = np.array([float(g["steady_median_ms"]) for g in grp], dtype=np.float64)
        pens = [float(g["max_penetration_mm"]) for g in grp if g.get("max_penetration_mm") is not None]
        strains = [float(g["edge_strain_p99"]) for g in grp if g.get("edge_strain_p99") is not None]
        q25, q75 = np.percentile(meds, [25.0, 75.0])
        n_pass = sum(1 for g in grp if g["passed_equal_quality"])
        ref_rmses = [float(g["ref_rmse_mm"]) for g in grp if g.get("ref_rmse_mm") is not None]
        cells.append(
            {
                "scene": scene,
                "solver": solver,
                "substeps": sub,
                "iterations": it,
                "n_repeats": len(grp),
                "steady_median_ms_median": float(np.median(meds)),
                "steady_median_ms_iqr": float(q75 - q25),
                "max_penetration_mm_max": float(np.max(pens)) if pens else None,
                "edge_strain_p99_max": float(np.max(strains)) if strains else None,
                "ref_rmse_mm_median": float(np.median(ref_rmses)) if ref_rmses else None,
                "pass_count": n_pass,
                "all_passed": n_pass == len(grp),
            }
        )

    best_per_scene: dict[str, dict[str, Any]] = {}
    for scene in sorted({c["scene"] for c in cells}):
        rec: dict[str, Any] = {}
        for solver in ("nedo", "vbd"):
            passing = [c for c in cells if c["scene"] == scene and c["solver"] == solver and c["all_passed"]]
            if passing:
                best = min(passing, key=lambda c: c["steady_median_ms_median"])
                rec[solver] = {
                    "cell": f"{best['substeps']}x{best['iterations']}",
                    "steady_median_ms": best["steady_median_ms_median"],
                    "max_penetration_mm": best["max_penetration_mm_max"],
                    "edge_strain_p99": best["edge_strain_p99_max"],
                    "ref_rmse_mm_median": best["ref_rmse_mm_median"],
                }
            else:
                rec[solver] = None
        if rec.get("nedo") and rec.get("vbd"):
            rec["vbd_over_nedo_ratio_at_threshold"] = float(
                rec["vbd"]["steady_median_ms"] / max(rec["nedo"]["steady_median_ms"], 1e-9)
            )
        best_per_scene[scene] = rec
    return {"cells": cells, "best_at_quality_threshold": best_per_scene}


def _validate_ref_against_rest(ref_entry: dict[str, Any], rest_particles: np.ndarray, n_frames: int) -> float:
    """Validate reference shape and ``rest_particles`` against the built model before scoring."""
    ref_pq = ref_entry["particle_q"]
    ref_rest = ref_entry["rest_particles"]
    if ref_pq.shape[0] != n_frames + 1:
        raise ValueError(f"Reference {ref_entry['path']} has {ref_pq.shape[0] - 1} frames != run frames {n_frames}")
    model_rest = np.asarray(rest_particles, dtype=np.float64)
    if ref_rest.shape != model_rest.shape:
        raise ValueError(f"Reference {ref_entry['path']} rest_particles shape {ref_rest.shape} != model {model_rest.shape}")
    max_diff = float(np.max(np.abs(ref_rest - model_rest)))
    if max_diff > REST_PARTICLES_ATOL:
        raise ValueError(
            f"Reference {ref_entry['path']} rest_particles differ from built model by {max_diff:.3e} m "
            f"(tolerance {REST_PARTICLES_ATOL:.1e} m)"
        )
    return max_diff


def run_highres_one(
    scene: HighResSceneName,
    solver: str,
    *,
    substeps: int,
    iterations: int,
    frames: int | None,
    device: str | None,
    use_cuda_graph: bool,
    save_npz_dir: Path | None,
    ref_entry: dict[str, Any] | None,
    repeat_idx: int = 0,
    order_tag: str = "AB",
    provenance: dict[str, Any] | None = None,
    packages: dict[str, Any] | None = None,
    env_cls: Callable[..., Any] = HighResNedoNewtonEnv,
) -> dict[str, Any]:
    frame_dt = EXPECTED_FRAME_DT
    sim_dt = frame_dt / substeps
    gpu_idx = _physical_gpu_index(device)
    pinned_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

    t_wall0 = time.perf_counter()
    utc_start = _utc_now()
    gpu_start = query_gpu_telemetry(gpu_idx)
    cpu_before = _read_cpu_stat_for_cores(pinned_cpus) if pinned_cpus else None

    t_init0 = time.perf_counter()
    env = env_cls(
        scene,
        solver=solver,
        iterations=iterations,
        sim_dt=sim_dt,
        frame_dt=frame_dt,
        device=device,
        use_cuda_graph=use_cuda_graph,
    )
    init_ms = (time.perf_counter() - t_init0) * 1e3

    n_frames = env.default_frames if frames is None else frames
    # Validate reference rest geometry & frame count against the built model BEFORE stepping simulation!
    ref_rest_max_diff_m: float | None = None
    if ref_entry is not None:
        if getattr(env, "rest_particles", None) is not None:
            ref_rest_max_diff_m = _validate_ref_against_rest(ref_entry, env.rest_particles, n_frames)
        elif getattr(env.model, "particle_q", None) is not None:
            ref_rest_max_diff_m = _validate_ref_against_rest(ref_entry, env.model.particle_q.numpy(), n_frames)

    save_path = None if save_npz_dir is None else save_npz_dir / f"{scene}_{solver}_{substeps}x{iterations}.npz"
    if save_path is not None and save_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing NPZ trajectory: {save_path}")
    traj, metrics = env.record_episode(num_frames=n_frames, save_path=save_path)

    if ref_entry is not None:
        ref_rest_max_diff_m = _validate_ref_against_rest(ref_entry, traj["rest_particles"], n_frames)

    cpu_after = _read_cpu_stat_for_cores(pinned_cpus) if pinned_cpus else None
    gpu_end = query_gpu_telemetry(gpu_idx)
    utc_end = _utc_now()
    wall_s = time.perf_counter() - t_wall0

    times = np.array([m.step_ms for m in metrics], dtype=np.float64)
    steady_unwarmed = len(times) <= 2
    steady = times[2:] if not steady_unwarmed else times
    all_finite = all(bool(m.finite) for m in metrics)
    qual = evaluate_highres_quality(
        scene,
        traj["rest_particles"],
        traj["particle_q"],
        traj["surface_faces"],
        env.colliders,
        finite=all_finite,
        ref_q=None if ref_entry is None else ref_entry["particle_q"],
        body_q=traj.get("body_q"),
        body_box_extents=traj.get("body_box_extents", env.body_box_extents),
    )
    s_info = env.solver_info()
    return {
        "utc_start": utc_start,
        "utc_end": utc_end,
        "wall_s": wall_s,
        "init_ms": init_ms,
        "scene": scene,
        "solver": solver,
        "substeps": substeps,
        "iterations": iterations,
        "repeat_idx": repeat_idx,
        "order_tag": order_tag,
        "device": str(env.model.device),
        "frames": n_frames,
        "particles": int(env.model.particle_count),
        "bodies": int(env.model.body_count),
        "first_frame_ms": float(times[0]),
        "capture_frame_ms": float(times[1]) if len(times) > 1 else None,
        "steady_median_ms": float(np.median(steady)),
        "steady_mean_ms": float(np.mean(steady)),
        "steady_unwarmed": steady_unwarmed,
        "finite": qual.finite,
        "max_penetration_mm": qual.max_penetration_mm,
        "penetrating_pct": qual.penetrating_pct,
        "max_penetration_frame": qual.max_penetration_frame,
        "edge_strain_p99": qual.edge_strain_p99,
        "max_edge_ratio": qual.max_edge_ratio,
        "interlayer_min_gap_mm": qual.interlayer_min_gap_mm,
        "interlayer_inverted_pct": qual.interlayer_inverted_pct,
        "traj_min_z": qual.traj_min_z,
        "ref_rmse_mm": qual.ref_rmse_mm,
        "ref_traj_rmse_mm": qual.ref_traj_rmse_mm,
        "ref_cell": None if ref_entry is None else ref_entry["cell"],
        "ref_path": None if ref_entry is None else ref_entry["path"],
        "ref_sha256": None if ref_entry is None else ref_entry["sha256"],
        "ref_rest_max_diff_m": ref_rest_max_diff_m,
        "passed_equal_quality": qual.passed_equal_quality,
        "detail": qual.detail,
        "solver_info": s_info,
        "cuda_graph_used": bool(s_info.get("cuda_graph_used", env.cuda_graph_captured)),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "pinned_cpus": pinned_cpus,
        "pinned_cpus_busy_pct": _compute_cpu_busy_pct(cpu_before, cpu_after),
        "packages": packages,
        "provenance": provenance,
        "saved_npz": str(save_path) if save_path is not None else None,
    }


def _check_out_not_exists(out_path: Path) -> None:
    jsonl = out_path.with_suffix(out_path.suffix + ".jsonl")
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output JSON: {out_path}")
    if jsonl.exists():
        raise FileExistsError(f"Refusing to overwrite existing output JSONL: {jsonl}")


def _check_npz_targets_not_exist(
    save_npz_dir: Path,
    scenes: list[str],
    solvers: list[str],
    cell_pairs: list[tuple[int, int]],
) -> None:
    """Refuse any existing target NPZ file upfront before running any scene."""
    for scene in scenes:
        for sub, it in cell_pairs:
            for solver in solvers:
                cand = save_npz_dir / f"{scene}_{solver}_{sub}x{it}.npz"
                if cand.exists():
                    raise FileExistsError(f"Refusing to overwrite existing NPZ trajectory: {cand}")


def _write_out(out_path: Path, row: dict[str, Any], rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl = out_path.with_suffix(out_path.suffix + ".jsonl")
    with open(jsonl, "w" if len(rows) == 1 else "a", encoding="utf-8") as fj:
        fj.write(json.dumps(row, allow_nan=False) + "\n")
        fj.flush()
        os.fsync(fj.fileno())
    payload = {
        "meta": {**meta, "utc_updated": _utc_now(), "completed_rows": len(rows)},
        "summary": summarize_highres_rows(rows),
        "rows": rows,
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as ft:
        json.dump(payload, ft, indent=2, allow_nan=False)
        ft.flush()
        os.fsync(ft.fileno())
    os.replace(tmp, out_path)


def main(argv: list[str] | None = None, *, env_cls: Callable[..., Any] = HighResNedoNewtonEnv) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", nargs="+", default=list(HIGHRES_SCENES), choices=list(HIGHRES_SCENES))
    ap.add_argument("--solvers", nargs="+", default=["nedo", "vbd"], choices=["nedo", "vbd"])
    ap.add_argument("--cells", nargs="+", default=["2x5", "2x10", "5x5", "5x10", "5x20", "10x10", "10x20"])
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--order", choices=["fixed", "alternate", "abba"], default="abba")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--cuda-graph", action="store_true")
    ap.add_argument("--save-npz-dir", type=Path, default=None)
    ap.add_argument("--ref-npz-dir", type=Path, default=None, help="Dir containing <scene>_vbd_<ref-cell>.npz refs")
    ap.add_argument("--ref-cell", type=str, default="20x40", help="Non-grid VBD reference cell (default 20x40)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.frames is not None and args.frames < 1:
        raise ValueError(f"--frames must be >= 1, got {args.frames}")
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.out is not None:
        _check_out_not_exists(args.out)

    cell_pairs = [parse_cell(c) for c in args.cells]
    if args.save_npz_dir is not None:
        _check_npz_targets_not_exist(args.save_npz_dir, list(args.scenes), list(args.solvers), cell_pairs)

    refs: dict[str, dict[str, Any]] = {}
    if args.ref_npz_dir is not None:
        ref_pair = parse_cell(args.ref_cell)
        if ref_pair in cell_pairs:
            raise ValueError(
                f"--ref-cell {args.ref_cell!r} must be outside the --cells sweep grid {args.cells}"
            )
        refs = load_reference_trajectories(
            list(args.scenes),
            args.ref_npz_dir,
            args.ref_cell,
            expected_frames=args.frames,
            expected_frame_dt=EXPECTED_FRAME_DT,
            strict_scene_dims=(env_cls is HighResNedoNewtonEnv),
        )

    packages = collect_package_versions()
    provenance = collect_highres_provenance(
        require_newton_neural=("nedo" in args.solvers) and (env_cls is HighResNedoNewtonEnv)
    )
    meta = {
        "utc_start": _utc_now(),
        "scenes": list(args.scenes),
        "solvers": list(args.solvers),
        "cells": list(args.cells),
        "repeats": args.repeats,
        "order": args.order,
        "frames": args.frames,
        "device": args.device,
        "cuda_graph_requested": bool(args.cuda_graph),
        "ref_cell": args.ref_cell if args.ref_npz_dir is not None else None,
        "references": {
            s: {
                "path": r["path"],
                "cell": r["cell"],
                "sha256": r["sha256"],
                "frames": r["frames"],
                "particles": r["particles"],
                "frame_dt": r["frame_dt"],
                "finite": r["finite"],
                "rest_particles_verified": False,
                "rest_particles_max_diff_m": None,
                "checked": ["finite_particle_q", "finite_rest_particles", "rest_particles_atol_1e-5", "frames", "particles", "frame_dt"],
            }
            for s, r in refs.items()
        },
        "timing_label": "time to the target, not engineered",
        "upstream_defaults_note": UPSTREAM_DEFAULTS_NOTE,
        "packages": packages,
        "provenance": provenance,
    }

    rows: list[dict[str, Any]] = []
    cell_idx = 0
    for scene in args.scenes:
        ref_entry = refs.get(scene)
        for sub, it in cell_pairs:
            for rep in range(args.repeats):
                ordered, order_tag = solver_order_for_repeat(args.solvers, rep, args.order, cell_idx=cell_idx)
                for solver in ordered:
                    row = run_highres_one(
                        scene,  # type: ignore[arg-type]
                        solver,
                        substeps=sub,
                        iterations=it,
                        frames=args.frames,
                        device=args.device,
                        use_cuda_graph=args.cuda_graph,
                        save_npz_dir=args.save_npz_dir if rep == 0 else None,
                        ref_entry=ref_entry,
                        repeat_idx=rep,
                        order_tag=order_tag,
                        provenance=provenance,
                        packages=packages,
                        env_cls=env_cls,
                    )
                    rows.append(row)
                    if ref_entry is not None and scene in meta["references"]:
                        meta["references"][scene]["rest_particles_verified"] = True
                        meta["references"][scene]["rest_particles_max_diff_m"] = row["ref_rest_max_diff_m"]
                    if args.out is not None:
                        _write_out(args.out, row, rows, meta)
                    st = "PASS" if row["passed_equal_quality"] else "FAIL"
                    print(
                        f"{row['utc_end']} [{st}] {scene:22s} | {solver:4s} | {sub:2d}x{it:<2d} "
                        f"rep {rep + 1}/{args.repeats}({order_tag}) | V={row['particles']:5d} | "
                        f"f0={row['first_frame_ms']:7.1f}ms med={row['steady_median_ms']:7.2f}ms/f | {row['detail']}",
                        flush=True,
                    )
            cell_idx += 1

    if args.out is not None:
        print(f"Saved {len(rows)} rows to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
