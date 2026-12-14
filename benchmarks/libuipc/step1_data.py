"""Randomized offline trajectory collector for ``libuipc`` world-model benchmarks (see ``docs/libuipc.md``).

Samples physically valid per-episode initial-condition and material variations, runs each episode headlessly via
``ndm_gym.sim.uipc``, encodes tokens/meshes via ``ndm_gym.sim.uipc.specs.UIPC_ENCODERS``, and writes compact NumPy
``.npz`` episode shards + a ``manifest.json`` split file (``train`` / ``val`` / ``test``) under a new ``--out-dir``.
Runs inside the isolated ``libuipc`` venv (pure NumPy, no PyTorch required). Enforces single-card
``CUDA_VISIBLE_DEVICES`` and non-overwrite output directory checks.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from ndm_gym.sim.uipc import UIPC_SCENES, build_uipc_scene, require_single_cuda_device, step_and_record
from ndm_gym.sim.uipc.specs import UIPC_ENCODERS as ENCODERS


def _query_pid_vram_mib(pid: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    peak = 0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid and parts[1].isdigit():
            peak = max(peak, int(parts[1]))
    if peak <= 0:
        raise RuntimeError(f"Per-process VRAM readout failed: PID {pid} absent or 0 MiB in nvidia-smi.")
    return peak


def sample_episode_overrides(scene: str, rng: np.random.Generator, episode_idx: int) -> dict:
    """Draw deterministic, physically valid domain-randomization parameters for one episode."""
    if episode_idx == 0:
        return {}
    if scene == "kirchhoff_rod_bending":
        stiff = (10.0 ** rng.uniform(np.log10(5e4), np.log10(8e5), size=6)).tolist()
        pitch = rng.uniform(-0.30, 0.35, size=6).tolist()
        return {"bending_stiffnesses": stiff, "initial_pitch_rad": pitch}
    if scene == "abd_fem_cube_stack":
        n_cubes = 2 * 4 * 4 * 4
        jitter = np.zeros((n_cubes, 3), dtype=np.float64)
        jitter[:, [0, 2]] = rng.uniform(-0.014, 0.014, size=(n_cubes, 2))
        jitter[:, 1] = rng.uniform(-0.010, 0.010, size=n_cubes)
        fem_young = float(10.0 ** rng.uniform(np.log10(5e3), np.log10(3e4)))
        friction = float(rng.uniform(0.1, 0.5))
        drop_offset = float(rng.uniform(-0.08, 0.12))
        return {
            "cube_jitter_xyz": jitter,
            "fem_young": fem_young,
            "friction": friction,
            "drop_height_offset": drop_offset,
        }
    if scene == "robot_hand_grasp_apple":
        apple_offset = [float(rng.uniform(-0.03, 0.03)), 0.0, float(rng.uniform(-0.03, 0.03))]
        hand_root_offset = [float(rng.uniform(-0.005, 0.005)), float(rng.uniform(-0.005, 0.005)), 0.0]
        hand_friction = float(rng.uniform(0.6, 1.0))
        apple_radii_scale = float(rng.uniform(0.92, 1.08))
        apple_density = float(rng.uniform(650.0, 1000.0))
        return {
            "apple_offset": apple_offset,
            "hand_root_offset": hand_root_offset,
            "hand_friction": hand_friction,
            "apple_radii_scale": apple_radii_scale,
            "apple_density": apple_density,
        }
    if scene == "bunny_cloth":
        stretch_young = float(10.0 ** rng.uniform(np.log10(3e3), np.log10(3e4)))
        bending_young = float(10.0 ** rng.uniform(np.log10(3e3), np.log10(3e4)))
        cloth_offset = [
            float(1.0 + rng.uniform(-0.08, 0.08)),
            float(1.0 + rng.uniform(-0.06, 0.10)),
            float(1.0 + rng.uniform(-0.08, 0.08)),
        ]
        return {"stretch_young": stretch_young, "bending_young": bending_young, "cloth_offset": cloth_offset}
    raise ValueError(f"Step 1 episode randomization not defined for scene {scene!r}; supported: {sorted(ENCODERS)}")


def assign_splits(n_episodes: int, val_frac: float = 0.15, test_frac: float = 0.15) -> list[str]:
    if n_episodes < 3:
        raise ValueError(f"Need at least 3 episodes for train/val/test splits, got {n_episodes}")
    n_test = max(1, int(round(n_episodes * test_frac)))
    n_val = max(1, int(round(n_episodes * val_frac)))
    n_train = n_episodes - n_val - n_test
    if n_train < 1:
        raise ValueError(f"Split fractions leave no training episodes for n_episodes={n_episodes}")
    return ["train"] * n_train + ["val"] * n_val + ["test"] * n_test


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--frames", type=int, default=None, help="Override frame count (<= scene default_frames).")
    ap.add_argument("--seed", type=int, default=1209)
    ap.add_argument("--backend", default="cuda", choices=("cuda", "none"))
    ap.add_argument("--samples-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def collect_dataset(args: argparse.Namespace) -> dict:
    cuda_card = None
    if args.backend == "cuda":
        cuda_card = require_single_cuda_device(f"step1_data.py --scene {args.scene} --backend cuda")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Output directory {args.out_dir} already exists and is non-empty; refusing to overwrite.")

    spec = UIPC_SCENES[args.scene]
    encoder = ENCODERS[args.scene]
    n_frames = spec.default_frames if args.frames is None else int(args.frames)
    if n_frames < 1 or n_frames > spec.default_frames:
        raise ValueError(f"--frames ({n_frames}) must be in 1..{spec.default_frames} for scene {args.scene!r}")
    splits = assign_splits(args.episodes)
    rng = np.random.default_rng(args.seed)

    ep_dir = args.out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    records = []
    peak_vram_mib = 0 if args.backend == "cuda" else None
    t_all = time.perf_counter()

    for idx, split in enumerate(splits):
        overrides = sample_episode_overrides(args.scene, rng, idx)
        ws = args.out_dir / "workspaces" / f"ep_{idx:04d}"
        handle = build_uipc_scene(
            args.scene,
            workspace=ws,
            backend=args.backend,
            samples_root=args.samples_root,
            **overrides,
        )
        rec = step_and_record(handle, frames=n_frames)
        if args.backend == "cuda":
            peak_vram_mib = max(peak_vram_mib, _query_pid_vram_mib(os.getpid()))
        enc = encoder(rec)
        ep_path = ep_dir / f"ep_{idx:04d}.npz"
        save_kwargs = {k: np.asarray(v) for k, v in enc.items()}
        save_kwargs["frame_ms"] = rec["frame_ms"].astype(np.float32)
        np.savez_compressed(ep_path, **save_kwargs)
        mean_ms = float(np.mean(rec["frame_ms"]))
        rec_entry = {"episode": idx, "split": split, "file": f"episodes/{ep_path.name}", "frames": n_frames, "mean_ms": round(mean_ms, 3)}
        if "q" in enc:
            rec_entry["q_shape"] = list(enc["q"].shape)
            rec_entry["cond_shape"] = list(enc["cond"].shape)
        elif "x" in enc:
            rec_entry["x_shape"] = list(enc["x"].shape)
        records.append(rec_entry)
        del handle, rec, enc
        if (idx + 1) % 5 == 0 or idx + 1 == args.episodes:
            print(
                f"[{args.scene}] {idx + 1}/{args.episodes} ({split}) mean={mean_ms:.2f}ms/f elapsed={time.perf_counter() - t_all:.1f}s",
                flush=True,
            )

    manifest = {
        "scene": args.scene,
        "sample_id": spec.sample_id,
        "backend": args.backend,
        "cuda_visible_devices": cuda_card,
        "peak_process_vram_mib": peak_vram_mib,
        "seed": args.seed,
        "episodes": args.episodes,
        "frames": n_frames,
        "dt": spec.frame_dt,
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "records": records,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    collect_dataset(parse_args(argv))


if __name__ == "__main__":
    main()
