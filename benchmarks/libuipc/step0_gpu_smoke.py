"""Headless smoke, physical validation, and baseline timing runner for ``libuipc`` scenes (see ``docs/libuipc.md``).

Enforces single-card ``CUDA_VISIBLE_DEVICES`` validation, declared frame upper bounds, non-overwrite output
directory checks, per-process peak VRAM tracking, explicit per-scene pass/fail checks with non-zero exit on
failure, and strict JSON serialization.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from ndm_gym.sim.uipc import UIPC_SCENES, build_uipc_scene, require_single_cuda_device, step_and_record

# Metadata keys intentionally holding large NumPy arrays that are excluded from JSON summaries (saved in NPZ/metadata).
ARRAY_METADATA_KEYS = frozenset({"fixed_mask", "rest_by_case", "cloth_rest", "cloth_faces", "bunny_surface_verts", "abd_rest_centroids"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=list(UIPC_SCENES),
        choices=sorted(UIPC_SCENES),
        help="Starter libuipc scenes to run.",
    )
    parser.add_argument("--backend", default="cuda", choices=("cuda", "none"))
    parser.add_argument("--frames", type=int, default=None, help="Override frame count (must be <= scene default_frames).")
    parser.add_argument("--samples-root", type=Path, default=None, help="Path to spiriMirror/libuipc-samples.")
    parser.add_argument("--out-dir", type=Path, required=True, help="New output directory (refused if existing unless --scene-worker).")
    parser.add_argument("--scene-worker", action="store_true", help="Internal flag for launcher per-scene subprocesses into a newly created dir.")
    parser.add_argument("--save-npz", action="store_true", help="Also write recorded state arrays to <scene>_traj.npz.")
    return parser.parse_args(argv)


def query_process_vram_mib(pid: int) -> int:
    """Read current GPU VRAM (MiB) for ``pid`` via ``nvidia-smi``; raise loudly if unavailable or absent."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    peak = 0
    found = False
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid and parts[1].isdigit():
            peak = max(peak, int(parts[1]))
            found = True
    if not found or peak <= 0:
        raise RuntimeError(f"Per-process VRAM readout failed: PID {pid} not found with positive used_memory in nvidia-smi output.")
    return peak


def _serialize_metadata(meta: dict) -> dict:
    """Serialize scalar/list metadata strictly; only explicitly listed array keys are omitted."""
    out = {}
    for k, v in meta.items():
        if k in ARRAY_METADATA_KEYS:
            continue
        if isinstance(v, np.generic):
            out[k] = v.item()
        elif isinstance(v, (int, float, str, bool, list, dict)) or v is None:
            json.dumps(v)  # Validate JSON-serializability loudly.
            out[k] = v
        else:
            raise TypeError(f"Unexpected non-JSON metadata key {k!r} of type {type(v).__name__}")
    return out


def compute_observables_and_checks(name: str, rec: dict, *, full_horizon: bool) -> tuple[dict, dict[str, bool]]:
    """Compute scene-specific physical verification observables and pass/fail booleans."""
    obs: dict = {}
    checks: dict[str, bool] = {}

    if name == "kirchhoff_rod_bending":
        pos = rec["vertex_positions"]
        n_rods = int(rec["metadata"]["num_rods"])
        n_v = int(rec["metadata"]["num_verts_per_rod"])
        r = pos.reshape(pos.shape[0], n_rods, n_v, 3)
        tip_dy = (r[-1, :, -1, 1] - r[0, :, -1, 1]).tolist()
        pin_err = float(np.max(np.linalg.norm(r[-1, :, :2, :] - r[0, :, :2, :], axis=-1)))
        min_y = float(pos[:, :, 1].min())
        monotonic = bool(all(tip_dy[i] <= tip_dy[i + 1] + 1e-4 for i in range(len(tip_dy) - 1)))
        obs = {"tip_dy_by_rod": [round(float(x), 6) for x in tip_dy], "max_pin_error_m": pin_err, "min_y_m": min_y}
        checks = {
            "pin_error_lt_1e-8": pin_err < 1e-8,
            "above_ground": min_y > -0.1,
            "stiffness_sag_monotonic": monotonic,
            "sagged_under_gravity": (not full_horizon) or (tip_dy[0] < -0.05),
        }
    elif name == "anisotropic_cloth":
        pos = rec["vertex_positions"]
        res = int(rec["metadata"]["resolution"])
        per_sheet = (res + 1) ** 2
        fixed = np.asarray(rec["metadata"]["fixed_mask"], dtype=bool)
        sheet_stats = {}
        for idx, cname in enumerate(("shared", "a_stiff", "b_stiff")):
            p0 = pos[0, idx * per_sheet : (idx + 1) * per_sheet]
            p1 = pos[-1, idx * per_sheet : (idx + 1) * per_sheet]
            rows = p1.reshape(res + 1, res + 1, 3)
            a_stretch = np.linalg.norm(np.diff(rows, axis=1), axis=2) * res
            b_stretch = np.linalg.norm(np.diff(rows, axis=0), axis=2) * res
            pin_err = float(np.max(np.linalg.norm(p1[fixed] - p0[fixed], axis=1)))
            sheet_stats[cname] = {
                "mean_strain_a": float(a_stretch.mean() - 1.0),
                "mean_strain_b": float(b_stretch.mean() - 1.0),
                "max_pin_error_m": pin_err,
            }
        s_sh = sheet_stats["shared"]
        ratio_a = sheet_stats["a_stiff"]["mean_strain_a"] / s_sh["mean_strain_a"] if abs(s_sh["mean_strain_a"]) > 1e-9 else None
        ratio_b = sheet_stats["b_stiff"]["mean_strain_b"] / s_sh["mean_strain_b"] if abs(s_sh["mean_strain_b"]) > 1e-9 else None
        max_pin = max(v["max_pin_error_m"] for v in sheet_stats.values())
        obs = {"sheets": sheet_stats, "anisotropy_ratio_a": ratio_a, "anisotropy_ratio_b": ratio_b, "max_pin_error_m": max_pin}
        checks = {
            "pin_error_lt_1e-8": max_pin < 1e-8,
            "shared_stretched": (not full_horizon) or (min(s_sh["mean_strain_a"], s_sh["mean_strain_b"]) > 0.005),
            "anisotropy_a_lt_0.75": (not full_horizon) or (ratio_a is not None and ratio_a < 0.75),
            "anisotropy_b_lt_0.75": (not full_horizon) or (ratio_b is not None and ratio_b < 0.75),
        }
    elif name == "bunny_cloth":
        pos = rec["vertex_positions"]
        drop = float(pos[0, :, 1].mean() - pos[-1, :, 1].mean())
        obs = {
            "cloth_init_y_mean_m": float(pos[0, :, 1].mean()),
            "cloth_final_y_mean_m": float(pos[-1, :, 1].mean()),
            "cloth_mean_drop_m": drop,
            "cloth_final_y_min_m": float(pos[-1, :, 1].min()),
            "cloth_final_y_max_m": float(pos[-1, :, 1].max()),
        }
        checks = {"cloth_draped_downward": (not full_horizon) or (drop > 0.30)}
    elif name == "screw_and_nut":
        t_arr = rec["abd_transforms"]
        screw_t = t_arr[:, 0, :3, 3]
        nut_t = t_arr[:, 1, :3, 3]
        dy = float(screw_t[-1, 1] - screw_t[0, 1])
        nut_drift = float(np.max(np.linalg.norm(nut_t - nut_t[0], axis=1)))
        det_a = float(np.linalg.det(t_arr[-1, 0, :3, :3]))
        obs = {"screw_axial_dy": dy, "nut_max_drift": nut_drift, "screw_final_detA": det_a}
        checks = {
            "nut_fixed": nut_drift < 1e-8,
            "detA_near_1": abs(det_a - 1.0) < 0.05,
            "screw_engaged_thread": (not full_horizon) or (abs(dy) > 0.30),
        }
    elif name == "abd_fem_cube_stack":
        pos = rec["vertex_positions"]
        abd_t = rec["abd_transforms"][:, :, :3, 3]
        fem_min_y = float(pos[:, :, 1].min())
        fem_drop = float(pos[0, :, 1].mean() - pos[-1, :, 1].mean())
        obs = {
            "fem_init_y_mean_m": float(pos[0, :, 1].mean()),
            "fem_final_y_mean_m": float(pos[-1, :, 1].mean()),
            "fem_min_y_m": fem_min_y,
            "abd_final_y_mean_m": float(abd_t[-1, :, 1].mean()),
        }
        checks = {
            "above_floor": fem_min_y > -1.0,
            "stack_fell": (not full_horizon) or (fem_drop > 0.50),
        }
    elif name == "robot_hand_grasp_apple":
        # Sample 52 validation criteria (using frame index 0 = frame 1, index f-1 = output frame f):
        # lift = y(250) - y(150) > 0.15; transport = |x(325) - x(150)| > 0.35; |x_end - 0.45| < 0.05;
        # surface_min_y(end) in (0, 0.01); RMS speed over last 15 frames < 0.01 m/s.
        apple_t = rec["abd_transforms"][:, -1, :3, 3]
        apple_r = float(rec["metadata"]["apple_radii"][1])
        dt_f = float(rec["dt"]) * int(rec["substeps_per_frame"])
        speeds = np.linalg.norm(np.diff(apple_t, axis=0), axis=1) / dt_f if len(apple_t) > 1 else np.zeros(1)
        rms_last15 = float(np.sqrt(np.mean(speeds[-15:] ** 2)))
        end_surf_min_y = float(apple_t[-1, 1] - apple_r)
        obs = {
            "apple_start_xyz_m": [round(float(x), 5) for x in apple_t[0]],
            "apple_end_xyz_m": [round(float(x), 5) for x in apple_t[-1]],
            "apple_max_lift_m": float(apple_t[:, 1].max() - apple_t[0, 1]),
            "apple_min_y_m": float(apple_t[:, 1].min()),
            "apple_end_surface_min_y_m": round(end_surf_min_y, 6),
            "apple_rms_speed_last15_mps": rms_last15,
        }
        if full_horizon and len(apple_t) >= 325:
            lift_250 = float(apple_t[249, 1] - apple_t[149, 1])
            trans_325 = float(abs(apple_t[324, 0] - apple_t[149, 0]))
            x_dest_err = float(abs(apple_t[-1, 0] - 0.45))
            obs["lift_250_minus_150_m"] = lift_250
            obs["transport_325_minus_150_m"] = trans_325
            obs["final_x_dest_err_m"] = x_dest_err
            checks = {
                "above_table": float(apple_t[:, 1].min()) > 0.0,
                "lift_gt_0.15": lift_250 > 0.15,
                "transport_gt_0.35": trans_325 > 0.35,
                "dest_x_within_0.05": x_dest_err < 0.05,
                "settled_on_table": 0.0 < end_surf_min_y < 0.01,
                "rms_speed_last15_lt_0.01": rms_last15 < 0.01,
            }
        else:
            checks = {"above_table": float(apple_t[:, 1].min()) > 0.0}
    return obs, checks


def run_smoke(args: argparse.Namespace) -> tuple[dict[str, dict], bool]:
    cuda_card = None
    if args.backend == "cuda":
        cuda_card = require_single_cuda_device("step0_gpu_smoke.py --backend cuda")
    if not args.scene_worker and args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory {args.out_dir} already exists and is non-empty; refusing to overwrite.")
    for name in args.scenes:
        spec = UIPC_SCENES[name]
        if args.frames is not None and (args.frames < 1 or args.frames > spec.default_frames):
            raise ValueError(f"--frames ({args.frames}) must be in 1..{spec.default_frames} for scene {name!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict] = {}
    all_passed = True

    for name in args.scenes:
        spec = UIPC_SCENES[name]
        n_frames = spec.default_frames if args.frames is None else args.frames
        full_horizon = n_frames == spec.default_frames
        ws = args.out_dir / "workspaces" / name

        t_build0 = time.perf_counter()
        handle = build_uipc_scene(name, workspace=ws, backend=args.backend, samples_root=args.samples_root)
        build_s = time.perf_counter() - t_build0
        rec = step_and_record(handle, frames=n_frames)
        # Single post-step query before destroying handle avoids fork perturbation inside timed frames.
        process_vram_mib = query_process_vram_mib(os.getpid()) if args.backend == "cuda" else None

        ms = rec["frame_ms"].tolist()
        obs, checks = compute_observables_and_checks(name, rec, full_horizon=full_horizon)
        passed = True if args.backend == "none" else all(checks.values())
        all_passed = all_passed and passed
        summary = {
            "scene": name,
            "sample_id": spec.sample_id,
            "backend": args.backend,
            "cuda_visible_devices": cuda_card,
            "frames": n_frames,
            "full_horizon": full_horizon,
            "dt": spec.dt,
            "substeps_per_frame": spec.substeps_per_frame,
            "build_s": round(build_s, 3),
            "total_step_s": round(float(np.sum(rec["frame_ms"]) / 1e3), 3),
            "mean_ms": round(float(statistics.mean(ms)), 3),
            "median_ms": round(float(statistics.median(ms)), 3),
            "p95_ms": round(float(np.percentile(rec["frame_ms"], 95)), 3),
            "max_ms": round(float(np.max(rec["frame_ms"])), 3),
            "process_vram_mib": process_vram_mib,
            "shapes": {k: list(rec[k].shape) for k in ("abd_q12", "abd_transforms", "vertex_positions") if k in rec},
            "observables": obs,
            "checks": checks,
            "passed": passed,
            "metadata": _serialize_metadata(rec["metadata"]),
        }
        summaries[name] = summary
        (args.out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.save_npz:
            arrays = {k: rec[k] for k in ("frame_ms", "abd_q12", "abd_transforms", "vertex_positions") if k in rec}
            np.savez_compressed(args.out_dir / f"{name}_traj.npz", **arrays)
        del handle, rec

    if not args.scene_worker:
        (args.out_dir / "step0_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries, all_passed


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summaries, all_passed = run_smoke(args)
    for name, s in summaries.items():
        print(
            f"{name} ({s['backend']}, gpu={s['cuda_visible_devices']}, {s['frames']}f, passed={s['passed']}): "
            f"build={s['build_s']:.2f}s total={s['total_step_s']:.2f}s "
            f"mean={s['mean_ms']:.2f}ms median={s['median_ms']:.2f}ms p95={s['p95_ms']:.2f}ms "
            f"vram={s['process_vram_mib']}MiB checks={s['checks']}",
            flush=True,
        )
    if not all_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
