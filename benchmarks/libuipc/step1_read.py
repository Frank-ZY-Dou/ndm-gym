"""Aggregate and summarize multi-seed MLP and RigidFormer results for ``libuipc`` (see ``docs/libuipc.md``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def _data_scene_for(arm_name: str) -> str:
    for suffix in ("_base", "_floor"):
        if arm_name.endswith(suffix):
            return arm_name[: -len(suffix)]
    return arm_name


def summarize_scene(step1_root: Path, scene: str, *, allow_legacy: bool = False) -> dict:
    run_dir = step1_root / f"runs_{scene}"
    data_scene = _data_scene_for(scene)
    data_manifest = json.loads((step1_root / f"data_{data_scene}" / "manifest.json").read_text(encoding="utf-8"))
    sim_mean_ms = statistics.mean(r["mean_ms"] for r in data_manifest["records"])
    by_net: dict[str, list[dict]] = {}
    for p in sorted(run_dir.glob("*/summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        by_net.setdefault(d["net"], []).append(d)

    out: dict = {
        "scene": scene,
        "episodes": data_manifest["episodes"],
        "frames": data_manifest["frames"],
        "sim_mean_ms_per_frame": round(sim_mean_ms, 3),
        "sim_fps_1world": round(1000.0 / sim_mean_ms, 1),
        "models": {},
    }
    for net, rows in sorted(by_net.items()):
        rows = sorted(rows, key=lambda r: r["seed"])
        metrics = {}
        for key in sorted(rows[0]["test"]):
            if key == "windows":
                continue
            vals = [float(r["test"][key]) for r in rows]
            metrics[key] = {
                "mean": round(statistics.mean(vals), 4),
                "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "per_seed": {str(r["seed"]): r["test"][key] for r in rows},
            }
        tp = {}
        if "throughput" in rows[0] and rows[0]["throughput"]:
            for bs in sorted(rows[0]["throughput"], key=int):
                step_ms = [float(r["throughput"][bs]["step_ms"]) for r in rows]
                wps = [float(r["throughput"][bs]["worlds_per_sec"]) for r in rows]
                tp[bs] = {
                    "step_ms_mean": round(statistics.mean(step_ms), 4),
                    "worlds_per_sec_mean": round(statistics.mean(wps), 1),
                }
        hand_ro = {}
        if rows[0].get("hand_rollout"):
            for key in sorted(rows[0]["hand_rollout"]):
                if key == "from_frame":
                    hand_ro[key] = rows[0]["hand_rollout"][key]
                    continue
                vals = [float(r["hand_rollout"][key]) for r in rows]
                hand_ro[key] = {
                    "mean": round(statistics.mean(vals), 3),
                    "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
                }
        vram_res = [r["peak_vram_reserved_mib"] for r in rows if r.get("peak_vram_reserved_mib") is not None]
        stop_reasons = [r.get("stop_reason", "legacy_fixed") if allow_legacy else r["stop_reason"] for r in rows]
        out["models"][net] = {
            "params": rows[0]["params"],
            "size": rows[0]["size"],
            "seeds": [r["seed"] for r in rows],
            "stop_reasons": stop_reasons,
            "peak_vram_reserved_mib_max": max(vram_res) if vram_res else None,
            "encoding_floor_rmse_mm": rows[0].get("encoding_floor_rmse_mm"),
            "train_seconds_mean": round(statistics.mean(r["train_seconds"] for r in rows), 2),
            "test": metrics,
            "hand_rollout": hand_ro,
            "throughput": tp,
        }
    return out


def format_markdown(report: dict[str, dict]) -> str:
    lines = []
    for scene, s in report.items():
        lines.append(
            f"### {scene} ({s['episodes']} eps x {s['frames']} f; "
            f"libuipc A100 = {s['sim_mean_ms_per_frame']:.2f} ms/f = {s['sim_fps_1world']:.1f} worlds/s)"
        )
        lines.append("")
        sample_test = next(iter(s["models"].values()))["test"]
        prefix = "vertex" if "vertex_rmse_mm_8" in sample_test else "pos"
        lines.append(
            f"| model | params | {prefix} RMSE 8f (mm) | {prefix} RMSE 16f (mm) | {prefix} RMSE 32f (mm) "
            "| p95 32f (mm) | peak VRAM (MiB) | 512w throughput (worlds/s) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for net, m in s["models"].items():
            t = m["test"]
            r8 = f"{t[f'{prefix}_rmse_mm_8']['mean']:.2f} +/- {t[f'{prefix}_rmse_mm_8']['std']:.2f}"
            r16 = f"{t[f'{prefix}_rmse_mm_16']['mean']:.2f} +/- {t[f'{prefix}_rmse_mm_16']['std']:.2f}"
            r32 = f"{t[f'{prefix}_rmse_mm_32']['mean']:.2f} +/- {t[f'{prefix}_rmse_mm_32']['std']:.2f}"
            p32 = f"{t[f'{prefix}_p95_mm_32']['mean']:.2f} +/- {t[f'{prefix}_p95_mm_32']['std']:.2f}"
            vram = f"{m['peak_vram_reserved_mib_max']:.0f}" if m["peak_vram_reserved_mib_max"] is not None else "-"
            wps512 = f"{m['throughput']['512']['worlds_per_sec_mean']:,.0f}" if "512" in m["throughput"] else "-"
            lines.append(f"| {net} (size={m['size']}) | {m['params']:,} | {r8} | {r16} | {r32} | {p32} | {vram} | {wps512} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Explicit Step 1 run directory (e.g. step1_counted_<sha>_<UTC>).")
    ap.add_argument(
        "--scenes",
        nargs="+",
        default=[
            "kirchhoff_rod_bending",
            "abd_fem_cube_stack",
            "abd_fem_cube_stack_base",
            "abd_fem_cube_stack_floor",
            "robot_hand_grasp_apple",
            "bunny_cloth",
        ],
    )
    ap.add_argument("--allow-legacy", action="store_true", help="Allow reading older dev summaries missing stop_reason.")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    report = {
        sc: summarize_scene(args.root, sc, allow_legacy=args.allow_legacy)
        for sc in args.scenes
        if (args.root / f"runs_{sc}").is_dir()
    }
    if not report:
        raise FileNotFoundError(f"No Step 1 run directories found under {args.root}")
    if args.out_json is not None:
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(report))


if __name__ == "__main__":
    main()
