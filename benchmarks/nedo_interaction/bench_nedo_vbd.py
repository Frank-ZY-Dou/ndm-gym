# Pass criteria adapted from newton-neural (Copyright (c) 2026 The Newton Developers, Apache-2.0,
# https://github.com/newton-physics/newton-neural/pull/8 @ 64911417bcb9b3fcd5105087c52ba47da4ac3733,
# newton_neural/examples/example_nedo_grasp.py, example_nedo_box_on_soft.py, example_nedo_cloth_on_boxes.py test_final checks).
# Changed: unified into a multi-scene timing and pass-check runner supporting both Newton SolverVBD and SolverNeDO,
# added grasp_cloth, equal-grid iteration/substep sweeps, ABBA repeats, full per-row provenance, and incremental JSON/JSONL writes.

"""Side-by-side runner for Newton ``SolverVBD`` and unmodified ``SolverNeDO`` on robot-soft-body and cloth scenes.

Runs both solvers on identically built Newton models with the same ``substeps``, ``iterations``, and
``CollisionPipeline`` — each solver with its upstream defaults beyond the shared scene options (``SolverVBD``:
compliant-ALM rigid model, fp32; ``SolverNeDO``: ``rigid_compliant_alm=False``, ``rigid_contact_history=False``,
``use_particle_tile_solve=False``, inertia-adaptive initialization, cubic contact penalties, and TF32 networks with
``torch.compile`` on CUDA / FP32 without compile on CPU) — reporting per-frame wall time, spread across ABBA repeats,
and full hardware/software provenance. Pass criteria follow upstream ``newton-neural`` ``test_final`` checks for
``grasp_soft``, ``box_on_soft``, and ``cloth_on_boxes`` (plus an added lift/height check for ``grasp_cloth``).

Usage (inside the isolated SolverNeDO venv):
    $NEDO_WS/venv_newton/bin/python benchmarks/nedo_interaction/bench_nedo_vbd.py \\
        --scenes grasp_soft grasp_cloth box_on_soft cloth_on_boxes --solvers nedo vbd \\
        --repeats 4 --order abba --device cuda:0 --cuda-graph --out logs/nedo_vbd_bench.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ndm_gym.sim.nedo import NEWTON_SCENES, NedoNewtonConfig, NedoNewtonEnv, NedoStepMetrics

SMI_BIN = "/usr/bin/nvidia-smi"
_REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_DEFAULTS_NOTE = (
    "each solver with its upstream defaults beyond the shared scene options "
    "(SolverVBD: compliant-ALM rigid model, fp32; "
    "SolverNeDO: rigid_compliant_alm=False, rigid_contact_history=False, "
    "use_particle_tile_solve=False, inertia-adaptive init, cubic contact penalties, "
    "TF32 networks with torch.compile on CUDA / FP32 without compile on CPU)"
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_NDM_GYM_PROVENANCE_PATHS = (
    "benchmarks/nedo_interaction/bench_nedo_vbd.py",
    "tools/render_nedo_rollout.py",
    "ndm_gym/__init__.py",
    "ndm_gym/sim/nedo/__init__.py",
    "ndm_gym/sim/nedo/newton_env.py",
    "ndm_gym/sim/nedo/standalone.py",
)
_NEWTON_NEURAL_PROVENANCE_PATHS = (
    "newton_neural/_src/nedo",
    "newton_neural/_src/solvers/solver_nedo.py",
    "newton_neural/nedo.py",
)


def _git_info(repo_dir: Path, paths: tuple[str, ...]) -> tuple[str, bool, list[str]] | None:
    """Return ``(HEAD_sha, is_dirty, checked_paths)`` via plumbing ``git diff-index`` + blob hash check.

    Plumbing ``diff-index`` never refreshes or rewrites ``.git/index``; content is verified via blob hash
    (so stat-dirty touches and mode-only changes with identical bytes read clean).
    """
    if not (repo_dir / ".git").exists():
        return None
    git_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    head = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=True,
        env=git_env,
    )
    sha = head.stdout.strip()
    if not sha:
        raise RuntimeError(f"git rev-parse HEAD returned empty output for {repo_dir}")
    diff = subprocess.run(
        ["git", "-C", str(repo_dir), "diff-index", "--quiet", "HEAD", "--", *paths],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
        env=git_env,
    )
    if diff.returncode not in (0, 1):
        raise RuntimeError(f"git diff-index failed (rc={diff.returncode}) for {repo_dir}: {diff.stderr.strip()}")
    if diff.returncode == 0:
        return sha, False, list(paths)

    # diff-index --quiet returns 1 for stat-dirty files with unchanged bytes; verify by blob hash without refreshing index.
    names = subprocess.run(
        ["git", "-C", str(repo_dir), "diff-index", "--name-only", "-z", "HEAD", "--", *paths],
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
        env=git_env,
    )
    if names.returncode != 0:
        raise RuntimeError(f"git diff-index --name-only failed (rc={names.returncode}) for {repo_dir}: {names.stderr.strip()}")
    changed = [entry for entry in names.stdout.split("\0") if entry]
    if not changed:
        return sha, True, list(paths)
    for rel in changed:
        target = repo_dir / rel
        if not target.is_file():
            return sha, True, list(paths)
        head_oid = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--verify", "--quiet", f"HEAD:{rel}"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            env=git_env,
        )
        if head_oid.returncode != 0 or not head_oid.stdout.strip():
            return sha, True, list(paths)
        work_oid = subprocess.run(
            ["git", "-C", str(repo_dir), "hash-object", "--", rel],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            env=git_env,
        )
        if work_oid.returncode != 0:
            raise RuntimeError(f"git hash-object failed (rc={work_oid.returncode}) for {repo_dir}/{rel}: {work_oid.stderr.strip()}")
        if head_oid.stdout.strip() != work_oid.stdout.strip():
            return sha, True, list(paths)
    return sha, False, list(paths)


def _vcs_commit_from_direct_url(
    dist_names: tuple[str, ...],
    module_file: Path,
    package_relpath: str = "newton_neural/__init__.py",
) -> tuple[str, str] | None:
    """Read ``(commit_id, source_note)`` from ``direct_url.json`` only if the distribution owns ``module_file``."""
    wanted = {n.lower().replace("_", "-") for n in dist_names}
    target = module_file.resolve()
    for dist in importlib.metadata.distributions():
        meta = dist.metadata
        raw_name = (meta["Name"] if meta is not None and "Name" in meta else None) or getattr(dist, "name", "")
        if not raw_name or raw_name.lower().replace("_", "-") not in wanted:
            continue
        located = dist.locate_file(package_relpath)
        if located is None:
            continue
        try:
            if Path(str(located)).resolve() != target:
                continue
        except OSError:
            continue
        raw = dist.read_text("direct_url.json")
        if not raw:
            continue
        data = json.loads(raw)
        commit_id = (data.get("vcs_info") or {}).get("commit_id")
        if isinstance(commit_id, str) and commit_id.strip():
            dist_loc = getattr(dist, "_path", None)
            loc_str = str(dist_loc) if dist_loc is not None else str(Path(str(located)).resolve().parent)
            return commit_id.strip(), f"direct_url.json of {raw_name} at {loc_str}; dirty state unknown"
    return None


def _resolve_standalone_ckpt_sha256(prov: dict[str, Any]) -> str | None:
    """Resolve standalone checkpoint hash across canonical and legacy keys, raising on disagreement."""
    canonical = prov.get("standalone_nedo_ckpt_sha256")
    legacy = prov.get("nedo_ckpt_sha256")
    if canonical and legacy and canonical != legacy:
        raise ValueError(
            f"Conflicting standalone checkpoint hashes: standalone_nedo_ckpt_sha256={canonical!r} != nedo_ckpt_sha256={legacy!r}"
        )
    return canonical or legacy


def collect_auto_provenance(*, require_newton_neural: bool = False) -> dict[str, Any]:
    """Collect local repo/upstream commits, named-path dirty flags, and SolverNeDO weight SHA-256 hashes.

    Only ``ImportError`` for ``newton_neural`` is tolerated when ``require_newton_neural`` is False (e.g. VBD-only
    runs). Git failures, missing weight files, and hashing errors raise loudly.
    """
    commits: dict[str, str] = {}
    git_dirty: dict[str, bool] = {}
    git_dirty_paths: dict[str, list[str]] = {}
    provenance_notes: dict[str, str] = {}

    ndm_git = _git_info(_REPO_ROOT, _NDM_GYM_PROVENANCE_PATHS)
    if ndm_git is not None:
        commits["ndm_gym"], git_dirty["ndm_gym"], git_dirty_paths["ndm_gym"] = ndm_git
    else:
        provenance_notes["ndm_gym_commit"] = "unavailable (not a .git checkout)"

    weights_sha256: dict[str, str] = {}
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
        pkg_dir = nn_path.parent
        nn_git = _git_info(pkg_dir.parent, _NEWTON_NEURAL_PROVENANCE_PATHS)
        if nn_git is not None:
            commits["newton_neural"], git_dirty["newton_neural"], git_dirty_paths["newton_neural"] = nn_git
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

    out: dict[str, Any] = {}
    if commits:
        out["commits"] = commits
    if git_dirty:
        out["git_dirty"] = git_dirty
        out["git_dirty_paths"] = git_dirty_paths
    if weights_sha256:
        out["solver_nedo_weights_sha256"] = weights_sha256
    if provenance_notes:
        out["provenance_notes"] = provenance_notes
    return out


def merge_provenance(detected: dict[str, Any], supplied: dict[str, Any]) -> dict[str, Any]:
    """Merge user-supplied provenance into auto-detected provenance, raising on any conflicting value."""
    detected_commits = dict(detected.get("commits") or {}) if isinstance(detected.get("commits"), dict) else {}
    merged: dict[str, Any] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in detected.items()}
    for key, val in supplied.items():
        if key not in merged:
            merged[key] = dict(val) if isinstance(val, dict) else val
            continue
        det_val = merged[key]
        if isinstance(det_val, dict) and isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if sub_k in det_val and det_val[sub_k] != sub_v:
                    raise ValueError(
                        f"--provenance-json conflicts with detected {key}.{sub_k}: "
                        f"detected={det_val[sub_k]!r} != supplied={sub_v!r}"
                    )
                det_val[sub_k] = sub_v
        elif det_val != val:
            raise ValueError(
                f"--provenance-json conflicts with detected {key}: detected={det_val!r} != supplied={val!r}"
            )
    # Check canonical vs legacy standalone checkpoint hash agreement immediately at merge time.
    _resolve_standalone_ckpt_sha256(merged)
    # Record explicit unverified notes for every supplied commit key that was not auto-detected (e.g. ndm_gym, newton_neural, nedo).
    sup_commits = supplied.get("commits")
    if isinstance(sup_commits, dict):
        notes = dict(merged.get("provenance_notes") or {})
        for repo_key in sup_commits:
            if repo_key not in detected_commits:
                note_key = f"{repo_key}_commit"
                prev = notes.get(note_key) or "not auto-detected"
                if prev.startswith("unavailable (") and prev.endswith(")"):
                    reason = prev[len("unavailable (") : -1]
                else:
                    reason = prev
                notes[note_key] = f"supplied via --provenance-json; could not be verified ({reason})"
        if notes:
            merged["provenance_notes"] = notes
    return merged


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_package_versions() -> dict[str, Any]:
    """Collect runtime package versions for provenance (safe on CPU and CUDA)."""
    torch_cuda = None
    try:
        import torch

        torch_ver: str | None = getattr(torch, "__version__", None)
        torch_cuda = getattr(torch.version, "cuda", None)
    except Exception:
        torch_ver = _pkg_version("torch")
    return {
        "python": platform.python_version(),
        "torch": torch_ver,
        "torch_cuda": torch_cuda,
        "warp": _pkg_version("warp-lang"),
        "newton": _pkg_version("newton"),
        "newton_neural": _pkg_version("newton-neural"),
        "mujoco_warp": _pkg_version("mujoco-warp"),
        "numpy": getattr(np, "__version__", None),
    }


def _physical_gpu_index(device: str | None) -> int | None:
    if not device or not str(device).startswith("cuda"):
        return None
    logical = 0
    if ":" in str(device):
        try:
            logical = int(str(device).split(":", 1)[1])
        except ValueError:
            return None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if logical < len(parts) and parts[logical].isdigit():
            return int(parts[logical])
    return logical


def query_gpu_telemetry(gpu_idx: int | None, *, timeout_s: float = 10.0) -> dict[str, Any] | None:
    """Query GPU identity, SM clock, temperature, VRAM, and compute apps with a strict timeout."""
    if gpu_idx is None or not Path(SMI_BIN).is_file():
        return None
    try:
        res = subprocess.run(
            [
                SMI_BIN,
                "-i",
                str(gpu_idx),
                "--query-gpu=name,uuid,driver_version,clocks.current.sm,temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"gpu_index": gpu_idx, "error": f"nvidia-smi rc={res.returncode}"}
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        info: dict[str, Any] = {
            "gpu_index": gpu_idx,
            "name": parts[0] if len(parts) > 0 else None,
            "uuid": parts[1] if len(parts) > 1 else None,
            "driver_version": parts[2] if len(parts) > 2 else None,
            "sm_clock_mhz": int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None,
            "temp_c": int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else None,
            "memory_used_mib": int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else None,
        }
        apps = subprocess.run(
            [
                SMI_BIN,
                "-i",
                str(gpu_idx),
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if apps.returncode != 0:
            info["compute_apps"] = None
            info["exclusive_to_self"] = None
            info["compute_apps_error"] = f"nvidia-smi rc={apps.returncode}"
            return info
        app_rows = []
        for ln in apps.stdout.strip().splitlines():
            if ln.strip():
                ap = [x.strip() for x in ln.split(",")]
                app_rows.append(
                    {
                        "pid": int(ap[0]) if len(ap) > 0 and ap[0].isdigit() else ap[0],
                        "process_name": ap[1] if len(ap) > 1 else None,
                        "used_memory_mib": int(ap[2]) if len(ap) > 2 and ap[2].isdigit() else None,
                    }
                )
        info["compute_apps"] = app_rows
        info["exclusive_to_self"] = all(a["pid"] == os.getpid() for a in app_rows) if app_rows else True
        return info
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"gpu_index": gpu_idx, "error": str(exc)}


def _read_cpu_stat_for_cores(cores: list[int]) -> dict[int, tuple[int, int]] | None:
    """Read per-core ``(busy, total)`` jiffies from ``/proc/stat`` for the requested logical CPU indices."""
    stat_path = Path("/proc/stat")
    if not stat_path.is_file():
        return None
    wanted = {f"cpu{c}": c for c in cores}
    out: dict[int, tuple[int, int]] = {}
    for ln in stat_path.read_text(encoding="utf-8").splitlines():
        cols = ln.split()
        if not cols or cols[0] not in wanted:
            continue
        vals = [int(x) for x in cols[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        out[wanted[cols[0]]] = (total - idle, total)
    return out


def _compute_cpu_busy_pct(
    before: dict[int, tuple[int, int]] | None, after: dict[int, tuple[int, int]] | None
) -> float | None:
    if not before or not after:
        return None
    d_busy = 0
    d_total = 0
    for c, (b0, t0) in before.items():
        if c in after:
            b1, t1 = after[c]
            d_busy += max(0, b1 - b0)
            d_total += max(0, t1 - t0)
    return round(100.0 * d_busy / d_total, 2) if d_total > 0 else None


def solver_order_for_repeat(solvers: list[str], repeat_idx: int, order: str, cell_idx: int = 0) -> tuple[list[str], str]:
    """Return ``(ordered_solvers, order_tag)`` for one repeat.

    - ``abba``: repeats 0, 1, 2, 3 run ``AB, BA, BA, AB`` (repeating every 4), independent of ``cell_idx``.
    - ``alternate``: flips per ``(cell_idx + repeat_idx)``.
    - ``fixed``: always runs ``solvers`` as supplied.
    """
    base = list(solvers)
    if order == "abba":
        rev = (repeat_idx % 4) in (1, 2)
        return (list(reversed(base)), "BA") if rev else (base, "AB")
    if order == "alternate":
        rev = ((cell_idx + repeat_idx) % 2) == 1
        return (list(reversed(base)), "BA") if rev else (base, "AB")
    if order == "fixed":
        return base, "AB"
    raise ValueError(f"Unknown order {order!r}; expected one of ('fixed', 'alternate', 'abba')")


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-cell median and spread across repeats."""
    groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["scene"]), str(r["solver"]), int(r["substeps"]), int(r["iterations"]))
        groups.setdefault(key, []).append(r)

    summary: list[dict[str, Any]] = []
    for (scene, solver, substeps, iterations), grp in groups.items():
        meds = np.array([float(g["steady_median_ms"]) for g in grp], dtype=np.float64)
        means = np.array([float(g["steady_mean_ms"]) for g in grp], dtype=np.float64)
        q25, q75 = np.percentile(meds, [25.0, 75.0])
        n_pass = sum(1 for g in grp if g["passed"])
        sample = grp[-1]
        summary.append(
            {
                "scene": scene,
                "solver": solver,
                "substeps": substeps,
                "iterations": iterations,
                "n_repeats": len(grp),
                "orders": [g.get("order_tag") for g in grp],
                "steady_median_ms_median": float(np.median(meds)),
                "steady_median_ms_iqr": float(q75 - q25),
                "steady_median_ms_min": float(np.min(meds)),
                "steady_median_ms_max": float(np.max(meds)),
                "steady_median_ms_std": float(np.std(meds, ddof=1)) if len(meds) > 1 else 0.0,
                "steady_mean_ms_median": float(np.median(means)),
                "pass_count": n_pass,
                "all_passed": n_pass == len(grp),
                "precision": sample.get("precision"),
                "compiled": sample.get("compiled"),
                "rigid_compliant_alm": sample.get("rigid_compliant_alm"),
                "cuda_graph_used_all": all(bool(g.get("cuda_graph_used")) for g in grp),
                "upstream_defaults_note": UPSTREAM_DEFAULTS_NOTE,
            }
        )
    return summary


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


def _write_incremental(out_path: Path, row: dict[str, Any], rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    """Append one row to ``<out>.jsonl`` (fsynced) and atomically rewrite ``<out>``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(out_path.suffix + ".jsonl")
    mode = "w" if len(rows) == 1 else "a"
    with open(jsonl_path, mode, encoding="utf-8") as fj:
        fj.write(json.dumps(row) + "\n")
        fj.flush()
        os.fsync(fj.fileno())

    payload = {
        "meta": {**meta, "utc_updated": _utc_now(), "completed_rows": len(rows)},
        "summary": summarize_rows(rows),
        "rows": rows,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as ft:
        json.dump(payload, ft, indent=2)
        ft.flush()
        os.fsync(ft.fileno())
    os.replace(tmp_path, out_path)


def run_one(
    scene: str,
    solver: str,
    *,
    iterations: int,
    substeps: int,
    frames: int | None,
    device: str | None,
    use_cuda_graph: bool,
    save_npz_dir: Path | None,
    tag: str = "",
    repeat_idx: int = 0,
    order_tag: str = "AB",
    cell_run_order: list[str] | None = None,
    provenance: dict[str, Any] | None = None,
    packages: dict[str, Any] | None = None,
) -> dict[str, Any]:
    frame_dt = 1.0 / 60.0
    sim_dt = frame_dt / substeps
    gpu_idx = _physical_gpu_index(device)
    pinned_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

    utc_start = _utc_now()
    gpu_start = query_gpu_telemetry(gpu_idx)
    cpu_before = _read_cpu_stat_for_cores(pinned_cpus) if pinned_cpus else None

    cfg = NedoNewtonConfig(
        scene=scene,  # type: ignore[arg-type]
        solver=solver,  # type: ignore[arg-type]
        iterations=iterations,
        sim_dt=sim_dt,
        frame_dt=frame_dt,
        device=device,
        use_cuda_graph=use_cuda_graph,
    )
    env = NedoNewtonEnv(cfg)
    n_frames = env.default_frames if frames is None else frames
    suffix = f"_{tag}" if tag else ""
    save_path = None if save_npz_dir is None else save_npz_dir / f"{scene}_{solver}{suffix}.npz"
    _, metrics = env.record_episode(num_frames=n_frames, save_path=save_path)

    cpu_after = _read_cpu_stat_for_cores(pinned_cpus) if pinned_cpus else None
    gpu_end = query_gpu_telemetry(gpu_idx)
    utc_end = _utc_now()
    sinfo = env.solver_info()

    times = np.array([m.step_ms for m in metrics], dtype=np.float64)
    steady = times[2:] if len(times) > 2 else times  # exclude first two JIT/capture warmup frames
    passed, detail = evaluate_pass(scene, metrics[-1])
    prov = dict(provenance or {})
    return {
        "utc_start": utc_start,
        "utc_end": utc_end,
        "scene": scene,
        "solver": solver,
        "repeat_idx": repeat_idx,
        "order_tag": order_tag,
        "cell_run_order": list(cell_run_order) if cell_run_order is not None else [solver],
        "device": str(env.model.device),
        "iterations": iterations,
        "substeps": substeps,
        "sim_dt": sim_dt,
        "frames": n_frames,
        "particles": int(env.model.particle_count),
        "bodies": int(env.model.body_count),
        "first_frame_ms": float(times[0]),
        "steady_median_ms": float(np.median(steady)),
        "steady_mean_ms": float(np.mean(steady)),
        "frame_ms": [round(float(x), 4) for x in times.tolist()],
        "passed": bool(passed),
        "detail": detail,
        "solver_class": sinfo["solver_class"],
        "rigid_compliant_alm": sinfo["rigid_compliant_alm"],
        "rigid_contact_history": sinfo["rigid_contact_history"],
        "use_particle_tile_solve": sinfo["use_particle_tile_solve"],
        "initialization": sinfo["initialization"],
        "contact_penalty": sinfo["contact_penalty"],
        "precision": sinfo["precision"],
        "compiled": sinfo["compiled"],
        "cuda_graph_requested": sinfo["cuda_graph_requested"],
        "cuda_graph_used": sinfo["cuda_graph_used"],
        "upstream_defaults_note": sinfo["upstream_defaults_note"],
        "gpu_model": (gpu_end or gpu_start or {}).get("name"),
        "gpu_uuid": (gpu_end or gpu_start or {}).get("uuid"),
        "gpu_driver": (gpu_end or gpu_start or {}).get("driver_version"),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "pinned_cpus": pinned_cpus,
        "pinned_cpus_busy_pct": _compute_cpu_busy_pct(cpu_before, cpu_after),
        "packages": packages if packages is not None else collect_package_versions(),
        "commits": prov.get("commits"),
        "git_dirty": prov.get("git_dirty"),
        "git_dirty_paths": prov.get("git_dirty_paths"),
        "provenance_notes": prov.get("provenance_notes"),
        "solver_nedo_weights_sha256": prov.get("solver_nedo_weights_sha256"),
        "standalone_nedo_ckpt_sha256": _resolve_standalone_ckpt_sha256(prov),
        "saved_npz": str(save_path) if save_path is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Newton SolverNeDO and SolverVBD side by side")
    ap.add_argument("--scenes", nargs="+", default=list(NEWTON_SCENES), choices=list(NEWTON_SCENES))
    ap.add_argument("--solvers", nargs="+", default=["nedo", "vbd"], choices=["nedo", "vbd"])
    ap.add_argument("--repeats", type=int, default=1, help="Number of paired repeats per (scene, iterations) cell")
    ap.add_argument(
        "--order",
        choices=["fixed", "alternate", "abba"],
        default=None,
        help="Solver execution order across repeats (abba = AB, BA, BA, AB per cell, independent of iteration index)",
    )
    ap.add_argument("--alternate-order", action="store_true", help="Alias for --order alternate (if --order is unset)")
    ap.add_argument("--iterations", type=int, default=10, help="Default solver iterations per substep")
    ap.add_argument(
        "--iterations-list",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of iteration counts applied identically to every selected solver",
    )
    ap.add_argument("--substeps", type=int, default=5, help="Substeps per 60 Hz frame (default 5 -> sim_dt=1/300 s)")
    ap.add_argument("--frames", type=int, default=None, help="Override per-scene default frame count")
    ap.add_argument("--device", type=str, default=None, help="e.g. 'cpu' or 'cuda:0'")
    ap.add_argument("--cuda-graph", action="store_true", help="Capture steady-state frame into a CUDA graph (CUDA only)")
    ap.add_argument("--save-npz-dir", type=Path, default=None, help="Save rollout .npz on repeat 0 into this directory")
    ap.add_argument("--provenance-json", type=Path, default=None, help="Optional meta.json merged into row provenance")
    ap.add_argument(
        "--allow-criteria-fail",
        action="store_true",
        help="Return exit code 0 even when a scene pass criterion fails (for coarse-dt stability sweeps)",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.substeps < 1:
        raise ValueError(f"--substeps must be >= 1, got {args.substeps}")
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.frames is not None and args.frames < 1:
        raise ValueError(f"--frames must be >= 1, got {args.frames}")
    if args.cuda_graph and args.device is not None and not str(args.device).startswith("cuda"):
        raise ValueError(f"--cuda-graph requires a CUDA device, got --device={args.device!r}")

    order = args.order if args.order is not None else ("alternate" if args.alternate_order else "fixed")
    iter_grid = [args.iterations] if args.iterations_list is None else list(args.iterations_list)
    multi_iter = len(iter_grid) > 1
    packages = collect_package_versions()

    provenance: dict[str, Any] = collect_auto_provenance(require_newton_neural="nedo" in args.solvers)
    if args.provenance_json is not None:
        if not args.provenance_json.is_file():
            raise FileNotFoundError(f"--provenance-json not found: {args.provenance_json}")
        user_prov = json.loads(args.provenance_json.read_text(encoding="utf-8"))
        if not isinstance(user_prov, dict):
            raise ValueError(f"--provenance-json must contain a JSON object, got {type(user_prov).__name__}")
        provenance = merge_provenance(provenance, user_prov)

    meta: dict[str, Any] = {
        "utc_start": _utc_now(),
        "scenes": list(args.scenes),
        "solvers": list(args.solvers),
        "iterations_list": iter_grid,
        "substeps": args.substeps,
        "repeats": args.repeats,
        "order": order,
        "device": args.device,
        "cuda_graph_requested": bool(args.cuda_graph),
        "upstream_defaults_note": UPSTREAM_DEFAULTS_NOTE,
        "packages": packages,
        "provenance": provenance,
    }

    rows: list[dict[str, Any]] = []
    cell_idx = 0
    for scene in args.scenes:
        for iters in iter_grid:
            for rep in range(args.repeats):
                solvers, order_tag = solver_order_for_repeat(args.solvers, rep, order, cell_idx=cell_idx)
                for solver in solvers:
                    row = run_one(
                        scene,
                        solver,
                        iterations=iters,
                        substeps=args.substeps,
                        frames=args.frames,
                        device=args.device,
                        use_cuda_graph=args.cuda_graph,
                        save_npz_dir=args.save_npz_dir if rep == 0 else None,
                        tag=f"it{iters}" if multi_iter else "",
                        repeat_idx=rep,
                        order_tag=order_tag,
                        cell_run_order=solvers,
                        provenance=provenance,
                        packages=packages,
                    )
                    rows.append(row)
                    if args.out is not None:
                        _write_incremental(args.out, row, rows, meta)
                    status = "PASS" if row["passed"] else "FAIL"
                    print(
                        f"{row['utc_end']} [{status}] {scene:14s} | {solver:4s} | it={iters:2d} sub={args.substeps} "
                        f"rep={rep + 1}/{args.repeats}({order_tag}) | {row['device']:6s} graph={int(row['cuda_graph_used'])} | "
                        f"median {row['steady_median_ms']:7.2f} ms/f (mean {row['steady_mean_ms']:7.2f}) | {row['detail']}",
                        flush=True,
                    )
            cell_idx += 1

    if args.out is not None:
        print(f"{_utc_now()} Saved {len(rows)} rows + summary to {args.out}", flush=True)
    if not args.allow_criteria_fail and any(not r["passed"] for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
