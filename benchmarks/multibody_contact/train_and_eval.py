"""Equal-budget RigidFormer and MLP trainer, zero-shot N-scaling evaluator, and closed-loop CEM MPC runner.

Runs side-by-side comparisons on real MuJoCo multi-body scenes (``domino_cascade``, ``rigid_pile``,
``clutter_push_mpc``) with:
- Identical dataset, episode splits, minibatch sequence (dedicated RNG generator per seed), boundary features,
  optimizer (AdamW + cosine LR), batch size, rollout window, steps, and evaluation code;
- Explicit ``--ordered-slots`` arm alongside the default permuted-slot arm (attribution control);
- Explicit per-model LR / net selection and ``--skip-test`` / ``--skip-mpc`` support for equal validation-only tuning;
- Zero-shot variable-``N`` evaluation and ``--train-n`` in-distribution large-``N`` reference support;
- Closed-loop receding-horizon CEM planning on real MuJoCo ``ClutterPushEnv`` with both no-model ``heuristic`` and
  MuJoCo ``true_sim`` reference rows, per-episode outcomes, and Wilson 95% confidence intervals;
- Full run records, per-(scene, net) checkpoints, atomic per-scene JSON writes, no-overwrite checks, and strict
  single-GPU visibility enforcement when ``--device cuda``;
- Options for training to convergence, all off by default (then every number and JSON key is the default path's): a
  stable-then-anneal schedule stopped by a validation plateau rule (``--plateau-patience``, ``--plateau-min-gain``,
  ``--plateau-min-steps``, ``--anneal-steps``), per-evaluation curves with wall time, evaluation time and test metrics
  (``--record-curves``), and RF zero-shot open loop / MPC at several body counts (``--zs-n``, ``--mpc-zs-n``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from benchmarks.multibody_contact.mj_scenes import (
    ClutterPushEnv,
    _body_q9,
    collect_clutter_push_episode,
    collect_domino_cascade_episode,
    collect_rigid_pile_episode,
)
from ndm_gym.worldmodels.multibody_rf import DEFAULT_CONTACT_DELTAS, MultiBodyWorldModel
from ndm_gym.worldmodels.uipc_wm import compute_dataset_scales, count_parameters

SCENE_DEFAULTS: dict[str, tuple[int, int]] = {
    "domino_cascade": (8, 14),
    "rigid_pile": (8, 14),
    "clutter_push_mpc": (6, 10),
}
REPORTABLE_SEED_MIN = 13000


def _parse_optional_positive_float(raw: str) -> float | None:
    text = raw.strip().lower()
    if text in ("none", "null", "off"):
        return None
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected positive float or 'none', got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"Expected positive finite float or 'none', got {raw!r}")
    return val


def _git_metadata(*, require_clean: bool = False) -> dict[str, Any]:
    repo = str(Path(__file__).resolve().parents[2])
    try:
        top = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "--show-toplevel"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if os.path.realpath(top) != os.path.realpath(repo):
            if require_clean:
                raise RuntimeError(
                    f"Reportable run refuses enclosing git repository ({top!r} != {repo!r}); run from a clean checkout."
                )
            return {"git_sha": "unknown", "git_dirty": None, "git_status_sha256": None}
        sha = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        status_out = subprocess.check_output(
            ["git", "-C", repo, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError) as exc:
        if require_clean:
            raise RuntimeError("Reportable run requires a valid git checkout (cannot resolve git HEAD/status).") from exc
        return {"git_sha": "unknown", "git_dirty": None, "git_status_sha256": None}
    dirty = bool(status_out.strip())
    if require_clean and dirty:
        raise RuntimeError("Reportable run refuses a dirty git worktree (commit or export a clean checkout first).")
    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "git_status_sha256": hashlib.sha256(status_out.encode("utf-8")).hexdigest(),
    }


def _script_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def _library_versions() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": str(np.__version__),
        "mujoco": str(mujoco.__version__),
    }


def _require_single_cuda_device(context: str) -> str:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(tokens) != 1:
        raise RuntimeError(
            f"{context}: require exactly one GPU in CUDA_VISIBLE_DEVICES (got {raw!r}); "
            "refusing to touch multiple or default GPUs."
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            f"{context}: expected torch.cuda.device_count() == 1 with CUDA_VISIBLE_DEVICES={raw!r}, "
            f"got available={torch.cuda.is_available()}, count={torch.cuda.device_count()}"
        )
    return tokens[0]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.tmp.{os.getpid()}"
    text = json.dumps(payload, indent=2) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _validate_disjoint_seed_ranges(ranges: list[tuple[str, int, int]]) -> None:
    active = [(name, start, start + count) for name, start, count in ranges if count > 0]
    for i, (n1, a1, b1) in enumerate(active):
        for n2, a2, b2 in active[i + 1 :]:
            if a1 < b2 and a2 < b1:
                raise ValueError(f"Overlapping episode seed ranges: {n1}=[{a1}, {b1}) and {n2}=[{a2}, {b2})")


def _validate_reportable_seed_gate(
    ranges: list[tuple[str, int, int]],
    *,
    reportable: bool,
    reportable_min: int = REPORTABLE_SEED_MIN,
) -> None:
    """Seed bands: train/val stay < 13000 always; eval offsets >= 13000 require ``--reportable``, which refuses dev eval offsets."""
    eval_names = {"test", "zero_shot", "mpc"}
    for name, start, count in ranges:
        if count <= 0:
            continue
        end = start + count
        if name not in eval_names and end > reportable_min:
            raise ValueError(
                f"Training/validation seed range {name}=[{start}, {end}) enters reportable seed band (>= {reportable_min}); "
                "train/val ranges must remain below 13000 even under --reportable."
            )
        if end > reportable_min and not reportable:
            raise ValueError(
                f"Seed range {name}=[{start}, {end}) enters reportable seed band (>= {reportable_min}); "
                "pass --reportable explicitly for reportable runs, or use dev offsets (3000/4000/5000)."
            )
        if reportable and name in eval_names and start < reportable_min:
            raise ValueError(
                f"--reportable requires evaluation seed range {name}=[{start}, {end}) to start at >= {reportable_min}"
            )


def wilson_ci_95(successes: int, total: int) -> list[float]:
    """Return 95% Wilson score interval ``[low, high]`` for binomial proportion ``successes / total``."""
    if total <= 0:
        raise ValueError(f"wilson_ci_95 requires total >= 1, got total={total}")
    if successes < 0 or successes > total:
        raise ValueError(f"wilson_ci_95 requires 0 <= successes <= total, got successes={successes}, total={total}")
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact_p(succ_a: list[int], succ_b: list[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary episode outcomes."""
    if len(succ_a) != len(succ_b) or not succ_a:
        raise ValueError(f"mcnemar_exact_p requires non-empty equal-length lists, got {len(succ_a)} and {len(succ_b)}")
    n10 = 0
    n01 = 0
    for a, b in zip(succ_a, succ_b, strict=True):
        if a not in (0, 1) or b not in (0, 1):
            raise ValueError(f"mcnemar_exact_p expects binary 0/1 outcomes, got ({a!r}, {b!r})")
        if a == 1 and b == 0:
            n10 += 1
        elif a == 0 and b == 1:
            n01 += 1
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5**n_disc)
        p_val = min(1.0, 2.0 * tail)
    return {"n": len(succ_a), "n10": n10, "n01": n01, "p_value": round(float(p_val), 6)}


def paired_bootstrap_diff_ci95(
    vals_a: list[float],
    vals_b: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired percentile bootstrap 95% CI for mean(vals_a - vals_b) on shared episodes."""
    if len(vals_a) != len(vals_b) or not vals_a:
        raise ValueError(f"paired_bootstrap_diff_ci95 requires non-empty equal-length lists, got {len(vals_a)} and {len(vals_b)}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {"n": len(diffs), "mean_diff": round(float(diffs.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def plateaued(history: list[float], patience: int, min_gain: float) -> bool:
    """Stop when the best of the last ``patience`` evals is not ``min_gain`` (relative) below the prior best.

    The same rule as ``benchmarks/libuipc/step1_train.py``.
    """
    if patience <= 0 or len(history) <= patience:
        return False
    return min(history[-patience:]) > (1.0 - min_gain) * min(history[:-patience])


def anneal_lr(lr: float, k: int, anneal_steps: int, *, floor_frac: float = 0.05) -> float:
    """LR of anneal step ``k`` (1-based): cosine from ``lr`` to ``floor_frac * lr`` over ``anneal_steps`` steps."""
    if anneal_steps < 1 or not 1 <= k <= anneal_steps:
        raise ValueError(f"anneal step k={k} must satisfy 1 <= k <= anneal_steps={anneal_steps}")
    eta_min = lr * floor_frac
    return eta_min + (lr - eta_min) * (1.0 + math.cos(math.pi * (k - 1) / anneal_steps)) / 2.0


def collect_scene_episodes(
    scene: str,
    n_episodes: int,
    *,
    seed_offset: int,
    n_bodies: int,
    permute_slots: bool = True,
) -> list[dict[str, Any]]:
    eps = []
    for i in range(n_episodes):
        s = seed_offset + i
        if scene == "domino_cascade":
            eps.append(collect_domino_cascade_episode(s, n_bodies=n_bodies, permute_slots=permute_slots))
        elif scene == "rigid_pile":
            eps.append(collect_rigid_pile_episode(s, n_bodies=n_bodies, permute_slots=permute_slots))
        elif scene == "clutter_push_mpc":
            eps.append(collect_clutter_push_episode(s, n_blocks=n_bodies, permute_slots=permute_slots))
        else:
            raise ValueError(f"Unknown scene {scene!r}")
    return eps


def stack_episodes(episodes: list[dict[str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    if not episodes:
        raise ValueError("stack_episodes requires at least one episode")
    return {
        "q": torch.from_numpy(np.stack([e["q"] for e in episodes], axis=0)).to(device),
        "v": torch.from_numpy(np.stack([e["v"] for e in episodes], axis=0)).to(device),
        "cond": torch.from_numpy(np.stack([e["cond"] for e in episodes], axis=0)).to(device),
        "dynamic_mask": torch.from_numpy(episodes[0]["dynamic_mask"]).to(device),
        "dt": float(episodes[0]["dt"]),
    }


def episode_set_record(episodes: list[dict[str, Any]], *, n_bodies: int, seed_offset: int) -> dict[str, Any]:
    """Identify an evaluation set (body count, first seed, episode count, sha256 of its stacked float32 q, v and cond)."""
    h = hashlib.sha256()
    for key in ("q", "v", "cond"):
        h.update(np.ascontiguousarray(np.stack([e[key] for e in episodes], axis=0), dtype=np.float32).tobytes())
    return {"n_bodies": int(n_bodies), "seed_offset": int(seed_offset), "episodes": len(episodes), "sha256": h.hexdigest()}


@torch.no_grad()
def eval_open_loop(
    model: MultiBodyWorldModel,
    data: dict[str, torch.Tensor],
    horizons: tuple[int, ...] = (8, 16, 32),
    stride: int = 8,
    chunk: int = 64,
) -> dict[str, float]:
    if not horizons or any(int(h) < 1 for h in horizons):
        raise ValueError(f"horizons must be positive integers, got {horizons!r}")
    model.eval()
    q_all, v_all, c_all, dyn = data["q"], data["v"], data["cond"], data["dynamic_mask"]
    n_ep, t_len = int(q_all.shape[0]), int(q_all.shape[1])
    max_h = max(int(h) for h in horizons)
    if max_h > t_len - 2:
        raise ValueError(
            f"Requested max horizon {max_h} exceeds episode length allowance t_len - 2 = {t_len - 2} "
            "(refusing to drop horizons silently)"
        )
    valid_h = [int(h) for h in horizons]
    starts = torch.arange(1, t_len - max_h, stride, device=q_all.device)
    if len(starts) == 0:
        raise ValueError(f"No evaluation windows for t_len={t_len}, max_h={max_h}, stride={stride}")
    e_all, t_all = torch.meshgrid(torch.arange(n_ep, device=q_all.device), starts, indexing="ij")
    e_all, t_all = e_all.flatten(), t_all.flatten()
    acc: dict[int, list[torch.Tensor]] = {h: [] for h in valid_h}

    for i in range(0, len(e_all), chunk):
        e = e_all[i : i + chunk]
        t = t_all[i : i + chunk]
        q = q_all[e, t]
        v = v_all[e, t]
        dyn_b = dyn.unsqueeze(0).expand(len(e), -1)
        for step_idx in range(1, max_h + 1):
            c = c_all[e, t + step_idx - 1]
            q_gt = q_all[e, t + step_idx]
            v_gt = v_all[e, t + step_idx]
            q, v = model.step(q, v, c, dyn_b, q_gt, v_gt, update_norms=False)
            if step_idx in acc:
                dp = torch.linalg.norm(q[:, dyn, :3] - q_gt[:, dyn, :3], dim=-1)
                acc[step_idx].append(dp.pow(2).mean(dim=-1))

    out: dict[str, float] = {"windows": float(len(e_all))}
    for h in valid_h:
        out[f"pos_rmse_mm_{h}"] = round(float(1e3 * torch.cat(acc[h]).mean().sqrt()), 3)
    return out


@torch.no_grad()
def probe_trained_cutoff(
    model: MultiBodyWorldModel,
    data: dict[str, torch.Tensor],
    *,
    seed: int = 0,
    max_probes: int = 256,
) -> dict[str, Any]:
    """Batched probe of trained-RF acceleration jump and slope steepness near ``r_cut``."""
    if model.kind != "rigidformer" or model.net.contact_radius is None:
        return {"enabled": False}
    model.eval()
    rc = float(model.net.contact_radius)
    q_all, v_all, c_all = data["q"], data["v"], data["cond"]
    dev = q_all.device
    n_ep, t_len, n_tok = int(q_all.shape[0]), int(q_all.shape[1]), int(q_all.shape[2])
    rng = np.random.default_rng(seed)
    lo_d, hi_d = 0.72 * rc, 1.28 * rc

    probes_q: list[torch.Tensor] = []
    probes_v: list[torch.Tensor] = []
    probes_c: list[torch.Tensor] = []
    probes_pi: list[torch.Tensor] = []
    probes_u: list[torch.Tensor] = []
    probes_j: list[int] = []
    for e in range(n_ep):
        for t in range(2, t_len - 1, 4):
            q = q_all[e, t]
            p = q[:, :3]
            dist = torch.cdist(p, p)
            cand = [
                (i, j) for i in range(n_tok) for j in range(n_tok) if i != j and lo_d < float(dist[i, j]) < hi_d
            ]
            if not cand:
                continue
            i, j = cand[int(rng.integers(len(cand)))]
            u_vec = (p[j] - p[i]) / dist[i, j].clamp_min(1e-8)
            probes_q.append(q)
            probes_v.append(v_all[e, t])
            probes_c.append(c_all[e, t])
            probes_pi.append(p[i])
            probes_u.append(u_vec)
            probes_j.append(j)
            if len(probes_j) >= max_probes:
                break
        if len(probes_j) >= max_probes:
            break

    n_p = len(probes_j)
    if n_p == 0:
        return {"enabled": True, "r_cut": rc, "probes": 0, "steep_ramp_flag": False}

    qb = torch.stack(probes_q, dim=0)
    vb = torch.stack(probes_v, dim=0)
    cb = torch.stack(probes_c, dim=0)
    pi_b = torch.stack(probes_pi, dim=0)
    u_b = torch.stack(probes_u, dim=0)
    idx_b = torch.arange(n_p, device=dev)
    j_b = torch.tensor(probes_j, device=dev, dtype=torch.long)

    def acc_at(r_val: float) -> torch.Tensor:
        qq = qb.clone()
        qq[idx_b, j_b, :3] = pi_b + u_b * max(float(r_val), 1e-4)
        return model.predict_acc(qq, vb, cb)[..., :3]

    def stats(arr: torch.Tensor) -> dict[str, float]:
        a = arr.detach().cpu().numpy()
        return {
            "median": round(float(np.median(a)), 6),
            "p90": round(float(np.percentile(a, 90)), 6),
            "max": round(float(a.max()), 6),
        }

    deep_r = 0.55 * rc
    centers = {
        "straddle_rcut": rc,
        "inside_1e4": max(rc - 1e-4, 2e-5),
        "inside_1e3": max(rc - 1e-3, 2e-5),
        "inside_3e3": max(rc - 3e-3, 2e-5),
        "inside_1e2": max(rc - 1e-2, 2e-5),
        "deep": deep_r,
    }
    step_2e5 = {
        name: stats((acc_at(ctr + 1e-5) - acc_at(ctr - 1e-5)).norm(dim=-1).amax(dim=-1))
        for name, ctr in centers.items()
    }
    last_1cm = stats((acc_at(rc + 1e-5) - acc_at(max(rc - 1e-2, 1e-4))).norm(dim=-1).amax(dim=-1))
    deep_1cm = stats((acc_at(deep_r + 1e-2) - acc_at(deep_r)).norm(dim=-1).amax(dim=-1))
    med_1mm = step_2e5["inside_1e3"]["median"]
    near_keys = ("straddle_rcut", "inside_1e4", "inside_1e3", "inside_3e3", "inside_1e2")
    med_near_max = max(step_2e5[k]["median"] for k in near_keys)
    med_deep = step_2e5["deep"]["median"]
    ramp_ratio = round(med_1mm / max(med_deep, 1e-9), 3)
    ramp_ratio_near = round(med_near_max / max(med_deep, 1e-9), 3)
    return {
        "enabled": True,
        "r_cut": rc,
        "probes": n_p,
        "step_2e5_m_s2": step_2e5,
        "last_1cm_m_s2": last_1cm,
        "deep_1cm_m_s2": deep_1cm,
        "ramp_ratio_1mm_to_deep": ramp_ratio,
        "ramp_ratio_near_to_deep": ramp_ratio_near,
        "steep_ramp_flag": bool(med_near_max > 1e-3 and ramp_ratio_near > 5.0),
    }


def build_fair_model(
    net: str,
    scene: str,
    n_tokens: int,
    q_dim: int,
    cond_dim: int,
    dt: float,
    acc_scale: torch.Tensor,
    *,
    rf_dim: int = 96,
    rf_layers: int = 3,
    rf_heads: int = 4,
    rf_contact_radius: float | None = 0.55,
    rf_pos_scale: float = 0.20,
    rf_vel_scale: float = 1.0,
    rf_edge_hidden: int = 48,
    rf_ffn_mult: float = 2.5,
    rf_rope_max_freq: float = 10.0,
    rf_deltas: tuple[float, ...] = DEFAULT_CONTACT_DELTAS,
    mlp_hidden: tuple[int, ...] = (512, 512, 512),
) -> MultiBodyWorldModel:
    arena_half_xy = (0.45, 0.45) if scene in ("rigid_pile", "clutter_push_mpc") else None
    if net == "rigidformer":
        return MultiBodyWorldModel(
            q_dim,
            cond_dim,
            dt,
            acc_scale,
            net="rigidformer",
            translation_mode="xy",
            floor_z=0.0,
            arena_half_xy=arena_half_xy,
            dim=rf_dim,
            layers=rf_layers,
            heads=rf_heads,
            ffn_mult=rf_ffn_mult,
            rope_max_freq=rf_rope_max_freq,
            pos_scale=rf_pos_scale,
            vel_scale=rf_vel_scale,
            deltas=tuple(float(d) for d in rf_deltas),
            edge_hidden=rf_edge_hidden,
            contact_radius=rf_contact_radius,
        )
    if net == "mlp":
        return MultiBodyWorldModel(
            q_dim,
            cond_dim,
            dt,
            acc_scale,
            net="mlp",
            n_tokens=n_tokens,
            translation_mode="none",
            floor_z=0.0,
            arena_half_xy=arena_half_xy,
            hidden=mlp_hidden,
        )
    raise ValueError(f"Unsupported net {net!r}")


def describe_model_config(model: MultiBodyWorldModel) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "net": model.kind,
        "q_dim": model.q_dim,
        "cond_dim": model.cond_dim,
        "dt": model.dt,
        "translation_mode": model.translation_mode,
        "floor_z": model.floor_z,
        "floor_deltas": list(model.floor_deltas),
        "arena_half_xy": list(model.arena_half_xy) if model.arena_half_xy is not None else None,
        "wall_delta": model.wall_delta,
    }
    if model.kind == "rigidformer":
        net = model.net
        cfg.update(
            dim=int(net.embed.out_features),
            layers=len(net.blocks),
            heads=int(net.blocks[0].n_heads),
            ffn_mult=round(float(net.blocks[0].w3.in_features) / float(net.embed.out_features), 4),
            rope_max_freq=float(net.rope_max_freq),
            pos_scale=float(net.pos_scale),
            vel_scale=float(net.vel_scale),
            deltas=list(net.deltas),
            edge_hidden=int(net.geo_enc.trunk[0].out_features),
            use_edge_values=bool(net.use_edge_values),
            contact_radius=net.contact_radius,
            use_token_id=net.token_id is not None,
        )
    else:
        net = model.net
        hidden = [int(m.out_features) for m in net.net if isinstance(m, torch.nn.Linear)][:-1]
        cfg.update(n_tokens=int(net.n_tokens), hidden=hidden)
    return cfg


def train_world_model(
    net: str,
    scene: str,
    train_eps: list[dict[str, Any]],
    val_eps: list[dict[str, Any]],
    *,
    seed: int = 0,
    steps: int = 600,
    batch: int = 32,
    window: int = 8,
    lr: float = 2e-3,
    eval_every: int = 100,
    eval_horizons: tuple[int, ...] = (8, 16, 32),
    select_horizon: int = 16,
    rf_dim: int = 96,
    rf_layers: int = 3,
    rf_heads: int = 4,
    rf_contact_radius: float | None = 0.55,
    rf_pos_scale: float = 0.20,
    rf_vel_scale: float = 1.0,
    rf_edge_hidden: int = 48,
    rf_ffn_mult: float = 2.5,
    rf_rope_max_freq: float = 10.0,
    rf_deltas: tuple[float, ...] = DEFAULT_CONTACT_DELTAS,
    mlp_hidden: tuple[int, ...] = (512, 512, 512),
    device: torch.device | None = None,
    record_batch_sample: list[tuple[int, int]] | None = None,
    plateau_patience: int = 0,
    plateau_min_gain: float = 0.01,
    anneal_steps: int = 0,
    record_curves: bool = False,
    curve_test_data: dict[str, torch.Tensor] | None = None,
    plateau_min_steps: int = 0,
) -> tuple[MultiBodyWorldModel, dict[str, Any]]:
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if eval_every < 1:
        raise ValueError(f"eval_every must be >= 1, got {eval_every}")
    if select_horizon not in eval_horizons:
        raise ValueError(f"select_horizon={select_horizon} must be included in eval_horizons={eval_horizons}")
    if plateau_patience < 0:
        raise ValueError(f"plateau_patience must be >= 0, got {plateau_patience}")
    wsd = plateau_patience > 0
    if wsd and anneal_steps < 1:
        raise ValueError(f"plateau_patience > 0 requires anneal_steps >= 1, got {anneal_steps}")
    if not wsd and anneal_steps != 0:
        raise ValueError(f"anneal_steps={anneal_steps} requires plateau_patience > 0")
    if wsd and not (math.isfinite(plateau_min_gain) and 0.0 <= plateau_min_gain < 1.0):
        raise ValueError(f"plateau_min_gain must be finite and in [0, 1), got {plateau_min_gain}")
    if curve_test_data is not None and not record_curves:
        raise ValueError("curve_test_data requires record_curves=True")
    if plateau_min_steps < 0:
        raise ValueError(f"plateau_min_steps must be >= 0, got {plateau_min_steps}")
    if plateau_min_steps > 0 and not wsd:
        raise ValueError(f"plateau_min_steps={plateau_min_steps} requires plateau_patience > 0")
    if plateau_min_steps > steps:
        raise ValueError(f"plateau_min_steps={plateau_min_steps} exceeds the stable-phase cap steps={steps}")
    dev = torch.device("cpu") if device is None else device
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_d = stack_episodes(train_eps, dev)
    val_d = stack_episodes(val_eps, dev)
    acc_scale, q_scale = compute_dataset_scales(train_eps)
    acc_scale = acc_scale.to(dev)
    q_scale = q_scale.to(dev).reshape(1, 1, -1)

    n_tokens, q_dim = int(train_d["q"].shape[2]), int(train_d["q"].shape[3])
    cond_dim = int(train_d["cond"].shape[3])
    model = build_fair_model(
        net,
        scene,
        n_tokens,
        q_dim,
        cond_dim,
        train_d["dt"],
        acc_scale,
        rf_dim=rf_dim,
        rf_layers=rf_layers,
        rf_heads=rf_heads,
        rf_contact_radius=rf_contact_radius,
        rf_pos_scale=rf_pos_scale,
        rf_vel_scale=rf_vel_scale,
        rf_edge_hidden=rf_edge_hidden,
        rf_ffn_mult=rf_ffn_mult,
        rf_rope_max_freq=rf_rope_max_freq,
        rf_deltas=rf_deltas,
        mlp_hidden=mlp_hidden,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # Default: cosine to 0.05 * lr over ``steps``. With plateau_patience > 0: constant lr until the plateau rule or the
    # ``steps`` cap ends the stable phase, then ``anneal_lr`` to the same floor over ``anneal_steps``; no scheduler object then.
    sched = None if wsd else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    # Dedicated minibatch RNG so RF and MLP see identical (e_idx, t_idx) sequences for the same seed.
    batch_gen = torch.Generator(device=dev).manual_seed(seed * 1009 + 17)

    dyn = train_d["dynamic_mask"]
    n_ep, t_len = int(train_d["q"].shape[0]), int(train_d["q"].shape[1])
    max_start = t_len - window - 1
    if max_start < 1:
        raise ValueError(f"Episode length t_len={t_len} too short for rollout window={window}")
    select_key = f"pos_rmse_mm_{select_horizon}"
    best_val = float("inf")
    best_step = 0
    best_sd = None
    val_history: list[dict[str, Any]] = []
    phase = "stable" if wsd else "cosine"
    stable_curve: list[float] = []
    plateau_step: int | None = None
    stop_reason: str | None = None
    anneal_k = 0
    lr_used = float(lr)
    if record_curves and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for step in range(1, steps + anneal_steps + 1):
        if phase == "anneal":
            anneal_k += 1
            for group in opt.param_groups:
                group["lr"] = anneal_lr(lr, anneal_k, anneal_steps)
        model.train()
        e_idx = torch.randint(0, n_ep, (batch,), device=dev, generator=batch_gen)
        t_idx = torch.randint(1, max_start + 1, (batch,), device=dev, generator=batch_gen)
        if record_batch_sample is not None and step == 1:
            record_batch_sample.extend(zip(e_idx.cpu().tolist(), t_idx.cpu().tolist(), strict=True))
        q = train_d["q"][e_idx, t_idx]
        v = train_d["v"][e_idx, t_idx]
        dyn_b = dyn.unsqueeze(0).expand(batch, -1)

        loss_total = torch.zeros((), device=dev)
        for k in range(1, window + 1):
            c = train_d["cond"][e_idx, t_idx + k - 1]
            q_gt = train_d["q"][e_idx, t_idx + k]
            v_gt = train_d["v"][e_idx, t_idx + k]
            q, v = model.step(q, v, c, dyn_b, q_gt, v_gt, update_norms=(k == 1))
            dq = (q[:, dyn, :] - q_gt[:, dyn, :]) / q_scale
            dv = (v[:, dyn, :] - v_gt[:, dyn, :]) * (train_d["dt"] / q_scale)
            loss_total = loss_total + dq.pow(2).mean() + 0.3 * dv.pow(2).mean()
        loss = loss_total / window
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite training loss at step {step} for {scene}/{net} seed={seed}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if record_curves:
            lr_used = float(opt.param_groups[0]["lr"])
        opt.step()
        if sched is not None:
            sched.step()

        at_stable_cap = wsd and phase == "stable" and step == steps
        at_end = (step == plateau_step + anneal_steps) if (wsd and plateau_step is not None) else (not wsd and step == steps)
        if step % eval_every == 0 or at_stable_cap or at_end:
            if record_curves:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_eval0 = time.perf_counter()
            vm = eval_open_loop(model, val_d, horizons=eval_horizons)
            metric_val = float(vm[select_key])
            if wsd and not math.isfinite(metric_val):
                # A non-finite validation value stops the run loudly (the plateau rule cannot order it).
                raise FloatingPointError(
                    f"Non-finite validation {select_key}={metric_val!r} at step {step} ({phase} phase) for {scene}/{net} seed={seed}"
                )
            rec: dict[str, Any] = {"step": step, "train_loss": round(float(loss.detach()), 6), "val": vm}
            if record_curves:
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_val1 = time.perf_counter()
                # Recorded only: the test set never selects a checkpoint or stops a run.
                if curve_test_data is not None:
                    rec["test"] = eval_open_loop(model, curve_test_data, horizons=(8, 16, 32))
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_now = time.perf_counter()
                rec.update(
                    wall_s=round(t_now - t0, 4),
                    eval_s=round(t_now - t_eval0, 4),
                    val_s=round(t_val1 - t_eval0, 4),
                    test_s=round(t_now - t_val1, 4) if curve_test_data is not None else 0.0,
                    lr=lr_used,
                    phase=phase,
                )
            val_history.append(rec)
            if metric_val < best_val:
                best_val = metric_val
                best_step = step
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            if wsd and phase == "stable":
                stable_curve.append(metric_val)
                # the rule is checked only from plateau_min_steps on; every stable evaluation still enters the curve
                if step >= plateau_min_steps and plateaued(stable_curve, plateau_patience, plateau_min_gain):
                    stop_reason = "plateau"
                elif step == steps:
                    stop_reason = "stable_cap"
                if stop_reason is not None:
                    plateau_step = step
                    phase = "anneal"
        if at_end:
            break

    if best_sd is not None:
        model.load_state_dict({k: val.to(dev) for k, val in best_sd.items()})
    model.eval()
    wall_s = time.perf_counter() - t0
    if wsd and plateau_step is None:
        raise RuntimeError("stable-then-anneal schedule ended without a plateau step (internal error)")
    steps_run = plateau_step + anneal_steps if (wsd and plateau_step is not None) else steps
    prior_vals = [float(rec["val"][select_key]) for rec in val_history if int(rec["step"]) <= steps_run - 500]
    if steps_run >= 500 and prior_vals:
        best_prior = min(prior_vals)
        last_500_val_gain_pct: float | None = round(100.0 * (best_prior - best_val) / max(best_prior, 1e-9), 3)
    else:
        last_500_val_gain_pct = None
    late_improvement_flag = bool(
        steps_run >= 500 and best_step >= steps_run - 100 and last_500_val_gain_pct is not None and last_500_val_gain_pct > 1.0
    )
    info: dict[str, Any] = {
        "net": net,
        "lr": float(lr),
        "params": count_parameters(model),
        "model_config": describe_model_config(model),
        "select_metric": select_key,
        "best_step": best_step,
        f"best_val_{select_key}": best_val,
        "best_val_rmse_mm_16": best_val if select_horizon == 16 else None,
        "last_500_val_gain_pct": last_500_val_gain_pct,
        "late_improvement_flag": late_improvement_flag,
        "train_wall_s": round(wall_s, 2),
        "ms_per_step": round(1e3 * wall_s / steps_run, 3),
        "val_history": val_history,
    }
    if wsd:
        info.update(
            schedule="wsd_plateau",
            plateau_patience=int(plateau_patience),
            plateau_min_gain=float(plateau_min_gain),
            plateau_min_steps=int(plateau_min_steps),
            anneal_steps=int(anneal_steps),
            stable_cap=int(steps),
            plateau_step=plateau_step,
            stop_reason=stop_reason,
            steps_run=int(steps_run),
            converged=stop_reason == "plateau",
        )
    return model, info


def heuristic_push_action(q_cur: np.ndarray, target_slot: int, goal_xy: np.ndarray, max_speed: float) -> np.ndarray:
    """No-model warm-start pushing policy: move behind target relative to goal, then push straight toward goal."""
    p_push = q_cur[0, :2]
    p_tgt = q_cur[target_slot, :2]
    to_goal = goal_xy - p_tgt
    g_norm = max(float(np.linalg.norm(to_goal)), 1e-6)
    g_dir = to_goal / g_norm
    standoff = p_tgt - g_dir * 0.105
    to_standoff = standoff - p_push
    if float(np.linalg.norm(to_standoff)) > 0.055:
        init_dir = to_standoff / max(float(np.linalg.norm(to_standoff)), 1e-6)
    else:
        init_dir = g_dir
    return (init_dir * max_speed * 0.7).astype(np.float64)


def _expand_knots(knots: np.ndarray, horizon: int) -> np.ndarray:
    """Linearly interpolate ``(M, K, 2)`` control knots to smooth ``(M, horizon, 2)`` action sequences."""
    k = int(knots.shape[1])
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if k < 1 or k > horizon:
        raise ValueError(f"n_knots ({k}) must satisfy 1 <= n_knots <= horizon ({horizon})")
    if k == horizon:
        return knots.copy()
    if k == 1:
        return np.broadcast_to(knots, (knots.shape[0], horizon, knots.shape[2])).copy()
    t_src = np.linspace(0.0, 1.0, k, dtype=np.float32)
    t_dst = np.linspace(0.0, 1.0, horizon, dtype=np.float32)
    idx_hi = np.clip(np.searchsorted(t_src, t_dst, side="right"), 1, k - 1)
    idx_lo = idx_hi - 1
    alpha = ((t_dst - t_src[idx_lo]) / np.maximum(t_src[idx_hi] - t_src[idx_lo], 1e-6))[None, :, None]
    return (1.0 - alpha) * knots[:, idx_lo, :] + alpha * knots[:, idx_hi, :]


class SimDynamicsModel:
    """True MuJoCo dynamics stand-in for :func:`plan_cem_action` (perfect-model upper-bound reference)."""

    def __init__(self, env: ClutterPushEnv, n_candidates: int, horizon: int) -> None:
        assert env.model is not None and env.data is not None
        self.env = env
        self.horizon = int(horizon)
        self._step_k = 0
        self.datas = [mujoco.MjData(env.model) for _ in range(n_candidates)]
        self._prev: list[np.ndarray] = []

    def eval(self) -> SimDynamicsModel:
        return self

    def step(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        c: torch.Tensor,
        dyn: torch.Tensor,
        *,
        update_norms: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del q, v, dyn, update_norms
        env = self.env
        assert env.model is not None and env.data is not None
        if self._step_k % self.horizon == 0:
            for d in self.datas:
                mujoco.mj_copyData(d, env.model, env.data)
            self._prev = [_body_q9(d, env.body_ids) for d in self.datas]
        acts = c[:, 0, 6:8].detach().cpu().numpy()
        qs, vs = [], []
        for i, d in enumerate(self.datas):
            d.ctrl[0] = float(np.clip(acts[i, 0], -env.max_speed, env.max_speed))
            d.ctrl[1] = float(np.clip(acts[i, 1], -env.max_speed, env.max_speed))
            for _ in range(env.substeps):
                mujoco.mj_step(env.model, d)
            qn = _body_q9(d, env.body_ids)
            qs.append(qn)
            vs.append((qn - self._prev[i]) / env.dt)
            self._prev[i] = qn
        self._step_k += 1
        return torch.from_numpy(np.stack(qs)), torch.from_numpy(np.stack(vs))


@torch.no_grad()
def plan_cem_action(
    model: MultiBodyWorldModel | SimDynamicsModel,
    q_cur: np.ndarray,
    v_cur: np.ndarray,
    cond_static: np.ndarray,
    dynamic_mask: np.ndarray,
    target_slot: int,
    goal_xy: np.ndarray,
    *,
    max_speed: float,
    horizon: int = 16,
    n_knots: int = 4,
    n_candidates: int = 64,
    n_elites: int | None = None,
    cem_iters: int = 3,
    warm_state: dict[str, np.ndarray] | None = None,
    rng: np.random.Generator,
    device: torch.device | None = None,
) -> np.ndarray:
    """Receding-horizon smooth-knot CEM planner scoring batched candidate pusher plans on ``model``."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if n_knots < 1 or n_knots > horizon:
        raise ValueError(f"n_knots ({n_knots}) must satisfy 1 <= n_knots <= horizon ({horizon})")
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
    if cem_iters < 1:
        raise ValueError(f"cem_iters must be >= 1, got {cem_iters}")
    model.eval()
    dev = torch.device("cpu") if device is None else device
    k_knots = int(n_knots)
    k_elites = max(1, min(n_elites if n_elites is not None else max(8, n_candidates // 6), n_candidates))

    q0 = torch.from_numpy(q_cur).to(dev).unsqueeze(0).expand(n_candidates, -1, -1)
    v0 = torch.from_numpy(v_cur).to(dev).unsqueeze(0).expand(n_candidates, -1, -1)
    c0 = torch.from_numpy(cond_static).to(dev).unsqueeze(0).expand(n_candidates, -1, -1)
    dyn_b = torch.from_numpy(dynamic_mask).to(dev).unsqueeze(0).expand(n_candidates, -1)
    goal_t = torch.from_numpy(goal_xy.astype(np.float32)).to(dev).view(1, 2)

    heur = heuristic_push_action(q_cur, target_slot, goal_xy, max_speed).astype(np.float32)
    base_mean = np.broadcast_to(heur, (k_knots, 2)).copy()
    if warm_state is not None and "mean" in warm_state and warm_state["mean"].shape == (k_knots, 2):
        prev = warm_state["mean"]
        shifted = np.vstack([prev[1:], prev[-1:]]) if k_knots > 1 else prev.copy()
        mean = 0.7 * shifted + 0.3 * base_mean
    else:
        mean = base_mean.copy()
    std = np.full((k_knots, 2), max_speed * 0.85, dtype=np.float32)

    best_act = mean[0].copy()
    best_cost = float("inf")
    for _ in range(cem_iters):
        knots_np = mean[None, :, :] + rng.normal(0.0, 1.0, size=(n_candidates, k_knots, 2)).astype(np.float32) * std[None, :, :]
        knots_np[0] = mean
        if n_candidates > 1:
            knots_np[1] = base_mean
        knots_np = np.clip(knots_np, -max_speed, max_speed)
        acts_np = _expand_knots(knots_np, horizon)
        acts_t = torch.from_numpy(acts_np).to(dev)

        q = q0.clone()
        v = v0.clone()
        cost = torch.zeros((n_candidates,), device=dev)
        for h in range(horizon):
            a_h = acts_t[:, h, :]  # (M, 2)
            c_h = c0.clone()
            c_h[:, 0, 6:8] = a_h
            q, v = model.step(q, v, c_h, dyn_b, update_norms=False)
            p_t = q[:, target_slot, :2]
            p_p = q[:, 0, :2]
            to_g = goal_t - p_t
            tgt_err = torch.linalg.norm(to_g, dim=-1)
            g_dir = to_g / torch.clamp(tgt_err.unsqueeze(-1), min=1e-4)
            standoff_pt = p_t - 0.105 * g_dir
            standoff_err = torch.linalg.norm(p_p - standoff_pt, dim=-1)
            w_t = 12.0 if h == horizon - 1 else 0.8
            w_s = 1.5 if h == horizon - 1 else 0.35
            cost = cost + w_t * tgt_err + w_s * standoff_err + 0.005 * a_h.pow(2).sum(dim=-1)

        c_np = cost.detach().cpu().numpy()
        idx_min = int(np.argmin(c_np))
        if float(c_np[idx_min]) < best_cost:
            best_cost = float(c_np[idx_min])
            best_act = acts_np[idx_min, 0].copy()
        elite_idx = np.argpartition(c_np, k_elites - 1)[:k_elites]
        elites = knots_np[elite_idx]
        mean = 0.7 * elites.mean(axis=0) + 0.3 * mean
        std = np.maximum(0.7 * elites.std(axis=0) + 0.3 * std, 0.06)

    if warm_state is not None:
        warm_state["mean"] = mean
    return best_act.astype(np.float64)


def eval_clutter_push_mpc(
    model: MultiBodyWorldModel | str,
    *,
    n_blocks: int,
    eval_seeds: list[int],
    permute_slots: bool = True,
    max_steps: int = 65,
    horizon: int = 16,
    n_knots: int = 4,
    n_candidates: int = 64,
    cem_iters: int = 3,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run closed-loop CEM MPC (or ``'heuristic'`` / ``'true_sim'`` reference) on real MuJoCo ``ClutterPushEnv``."""
    if isinstance(model, str) and model not in ("heuristic", "true_sim"):
        raise ValueError(f"Unknown string MPC reference {model!r}; expected 'heuristic' or 'true_sim'")
    if not eval_seeds:
        raise ValueError("eval_clutter_push_mpc requires at least one episode seed (eval_seeds is empty)")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if n_knots < 1 or n_knots > horizon:
        raise ValueError(f"n_knots ({n_knots}) must satisfy 1 <= n_knots <= horizon ({horizon})")
    if n_candidates < 1 or cem_iters < 1:
        raise ValueError(f"n_candidates ({n_candidates}) and cem_iters ({cem_iters}) must be >= 1")
    dev = torch.device("cpu") if device is None else device
    env = ClutterPushEnv(n_blocks=n_blocks)
    init_dists_mm: list[float] = []
    final_dists_mm: list[float] = []
    best_dists_mm: list[float] = []
    successes: list[int] = []
    t0 = time.perf_counter()
    for s in eval_seeds:
        q, v = env.reset(s, permute_slots=permute_slots)
        rng = np.random.default_rng(s * 31 + 7)
        d0 = env.target_dist()
        d_best = d0
        sim_model = SimDynamicsModel(env, n_candidates, horizon) if model == "true_sim" else None
        plan_device = torch.device("cpu") if model == "true_sim" else dev
        warm_state: dict[str, np.ndarray] = {}
        for _ in range(max_steps):
            if env.success():
                break
            if model == "heuristic":
                act = heuristic_push_action(q, env.target_slot, env.goal_xy, env.max_speed)
            else:
                planner_model = sim_model if sim_model is not None else model
                assert not isinstance(planner_model, str)
                act = plan_cem_action(
                    planner_model,
                    q,
                    v,
                    env.cond_static,
                    env.dynamic_mask,
                    env.target_slot,
                    env.goal_xy,
                    max_speed=env.max_speed,
                    horizon=horizon,
                    n_knots=n_knots,
                    n_candidates=n_candidates,
                    cem_iters=cem_iters,
                    warm_state=warm_state,
                    rng=rng,
                    device=plan_device,
                )
            q, v = env.step(act)
            d_best = min(d_best, env.target_dist())
        df = env.target_dist()
        init_dists_mm.append(round(1e3 * d0, 2))
        final_dists_mm.append(round(1e3 * df, 2))
        best_dists_mm.append(round(1e3 * d_best, 2))
        successes.append(int(env.success()))

    n_ep = len(eval_seeds)
    n_succ = int(sum(successes))
    return {
        "n_blocks": n_blocks,
        "permute_slots": bool(permute_slots),
        "episodes": n_ep,
        "success_count": n_succ,
        "success_rate": round(n_succ / n_ep, 4),
        "success_ci95_wilson": wilson_ci_95(n_succ, n_ep),
        "mean_final_dist_mm": round(float(np.mean(final_dists_mm)), 2),
        "mean_init_dist_mm": round(float(np.mean(init_dists_mm)), 2),
        "mean_best_dist_mm": round(float(np.mean(best_dists_mm)), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
        "seeds": [int(s) for s in eval_seeds],
        "successes": successes,
        "init_dists_mm": init_dists_mm,
        "final_dists_mm": final_dists_mm,
        "best_dists_mm": best_dists_mm,
    }


def _paired_mpc_summary(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if a["seeds"] != b["seeds"]:
        raise ValueError("Paired MPC comparison requires identical episode seeds")
    return {
        "mcnemar_success": mcnemar_exact_p(a["successes"], b["successes"]),
        "bootstrap_final_dist_mm_diff": paired_bootstrap_diff_ci95(a["final_dists_mm"], b["final_dists_mm"]),
    }


def _validate_convergence_args(args: argparse.Namespace) -> None:
    """Refuse unsupported combinations of the plateau, curve and zero-shot options loudly, before any data collection."""
    patience = int(args.plateau_patience)
    if patience < 0:
        raise ValueError(f"--plateau-patience must be >= 0, got {patience}")
    if patience > 0:
        if args.anneal_steps < 1:
            raise ValueError(f"--plateau-patience > 0 requires --anneal-steps >= 1, got {args.anneal_steps}")
        gain = 0.01 if args.plateau_min_gain is None else float(args.plateau_min_gain)
        if not (math.isfinite(gain) and 0.0 <= gain < 1.0):
            raise ValueError(f"--plateau-min-gain must be finite and in [0, 1), got {args.plateau_min_gain}")
    else:
        if args.anneal_steps != 0:
            raise ValueError(f"--anneal-steps {args.anneal_steps} requires --plateau-patience > 0")
        if args.plateau_min_gain is not None:
            raise ValueError("--plateau-min-gain requires --plateau-patience > 0")
    if args.plateau_min_steps < 0:
        raise ValueError(f"--plateau-min-steps must be >= 0, got {args.plateau_min_steps}")
    if args.plateau_min_steps > 0 and patience <= 0:
        raise ValueError("--plateau-min-steps requires --plateau-patience > 0")
    if args.plateau_min_steps > args.steps:
        raise ValueError(f"--plateau-min-steps {args.plateau_min_steps} exceeds the stable-phase cap --steps {args.steps}")
    if args.mpc_refs_only and (patience > 0 or args.record_curves or args.zs_n is not None or args.mpc_zs_n is not None):
        raise ValueError("--mpc-refs-only trains nothing: refusing --plateau-patience, --record-curves, --zs-n and --mpc-zs-n with it")
    for flag, n_list in (("--zs-n", args.zs_n), ("--mpc-zs-n", args.mpc_zs_n)):
        if n_list is None:
            continue
        if len(args.scenes) != 1:
            raise ValueError(f"{flag} needs exactly one scene in --scenes, got {list(args.scenes)}")
        if "rigidformer" not in args.nets:
            raise ValueError(f"{flag} evaluates the RF zero-shot; --nets {list(args.nets)} has no rigidformer")
        if args.skip_zero_shot or args.skip_test:
            raise ValueError(f"{flag} cannot be combined with --skip-zero-shot or --skip-test")
        scene = args.scenes[0]
        n_train = int(args.train_n) if args.train_n is not None else SCENE_DEFAULTS[scene][0]
        if any(int(n) < 1 for n in n_list):
            raise ValueError(f"{flag} body counts must be >= 1, got {list(n_list)}")
        if len(set(n_list)) != len(n_list):
            raise ValueError(f"{flag} repeats a body count: {list(n_list)}")
        if n_train in n_list:
            raise ValueError(f"{flag} {list(n_list)} includes the training count N={n_train} (zero-shot means another N)")
    if args.mpc_zs_n is not None:
        if list(args.scenes) != ["clutter_push_mpc"]:
            raise ValueError(f"--mpc-zs-n needs --scenes clutter_push_mpc, got {list(args.scenes)}")
        if args.skip_mpc:
            raise ValueError("--mpc-zs-n cannot be combined with --skip-mpc")
        if args.run_mpc_refs:
            raise ValueError("--mpc-zs-n with --run-mpc-refs: run the references at each N as separate --mpc-refs-only --train-n N runs")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json)
    if not args.overwrite and out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output {out_path} (pass --overwrite to replace)")
    ckpt_dir = out_path.parent / "checkpoints"

    for scene in args.scenes:
        if scene not in SCENE_DEFAULTS:
            raise ValueError(f"Unknown scene {scene!r}; expected one of {sorted(SCENE_DEFAULTS)}")

    if args.mpc_refs_only and "clutter_push_mpc" not in args.scenes:
        raise ValueError("--mpc-refs-only requires 'clutter_push_mpc' in --scenes")
    _validate_convergence_args(args)

    if not args.mpc_refs_only:
        if args.steps < 1:
            raise ValueError(f"--steps must be >= 1, got {args.steps}")
        if args.batch < 1 or args.window < 1 or args.eval_every < 1:
            raise ValueError(
                f"--batch ({args.batch}), --window ({args.window}), and --eval-every ({args.eval_every}) must be >= 1"
            )
        if args.train_eps < 1 or args.val_eps < 1:
            raise ValueError(f"--train-eps ({args.train_eps}) and --val-eps ({args.val_eps}) must be >= 1")
        if not args.skip_test and args.test_eps < 1:
            raise ValueError(f"--test-eps must be >= 1 when test evaluation is enabled, got {args.test_eps}")

    mpc_requested = ("clutter_push_mpc" in args.scenes) and (args.mpc_refs_only or args.run_mpc_refs or not args.skip_mpc)
    if mpc_requested:
        if args.mpc_episodes < 1:
            raise ValueError(f"--mpc-episodes must be >= 1 when MPC is requested, got {args.mpc_episodes}")
        if args.mpc_steps < 1 or args.mpc_horizon < 1 or args.mpc_candidates < 1 or args.mpc_cem_iters < 1:
            raise ValueError("MPC steps, horizon, candidates, and cem_iters must all be >= 1")
        if args.mpc_knots < 1 or args.mpc_knots > args.mpc_horizon:
            raise ValueError(
                f"--mpc-knots ({args.mpc_knots}) must satisfy 1 <= --mpc-knots <= --mpc-horizon ({args.mpc_horizon})"
            )

    cuda_visible = None
    device_name = "cpu"
    if str(args.device).startswith("cuda"):
        cuda_visible = _require_single_cuda_device("benchmarks.multibody_contact.train_and_eval --device cuda")
        device_name = torch.cuda.get_device_name(0)
    device = torch.device(args.device)
    permute_slots = not args.ordered_slots
    reportable = bool(args.reportable)
    git_meta = _git_metadata(require_clean=reportable)
    git_sha = str(git_meta["git_sha"])
    script_sha256 = _script_sha256()
    versions = _library_versions()

    mpc_needed = bool(args.mpc_refs_only or args.run_mpc_refs or not args.skip_mpc)
    seed_ranges = [
        ("train", args.train_seed_offset, 0 if args.mpc_refs_only else args.train_eps),
        ("val", args.val_seed_offset, 0 if args.mpc_refs_only else args.val_eps),
        ("test", args.test_seed_offset, 0 if (args.mpc_refs_only or args.skip_test) else args.test_eps),
        ("zero_shot", args.zs_seed_offset, 0 if (args.mpc_refs_only or args.skip_test or args.skip_zero_shot) else args.test_eps),
        ("mpc", args.mpc_seed_offset, args.mpc_episodes if mpc_needed else 0),
    ]
    _validate_disjoint_seed_ranges(seed_ranges)
    _validate_reportable_seed_gate(seed_ranges, reportable=reportable)

    if not args.mpc_refs_only and not args.overwrite:
        for scene in args.scenes:
            for net in args.nets:
                cp = ckpt_dir / f"best_{scene}_{net}.pt"
                if cp.exists():
                    raise FileExistsError(f"Refusing to overwrite existing checkpoint {cp} (pass --overwrite to replace)")

    results: dict[str, Any] = {
        "argv": list(sys.argv),
        "reportable": reportable,
        "git_sha": git_sha,
        "git_dirty": git_meta["git_dirty"],
        "git_status_sha256": git_meta["git_status_sha256"],
        "script_sha256": script_sha256,
        "versions": versions,
        "seed": int(args.seed),
        "permute_slots": permute_slots,
        "device": str(args.device),
        "device_name": device_name,
        "cuda_visible_devices": cuda_visible,
        "hyperparams": {
            "scenes": list(args.scenes),
            "nets": list(args.nets),
            "reportable": reportable,
            "train_eps": int(args.train_eps),
            "val_eps": int(args.val_eps),
            "test_eps": int(args.test_eps),
            "train_n_override": args.train_n,
            "train_seed_offset": int(args.train_seed_offset),
            "val_seed_offset": int(args.val_seed_offset),
            "test_seed_offset": int(args.test_seed_offset),
            "zs_seed_offset": int(args.zs_seed_offset),
            "mpc_seed_offset": int(args.mpc_seed_offset),
            "steps": int(args.steps),
            "batch": int(args.batch),
            "window": int(args.window),
            "lr": float(args.lr),
            "rf_lr": float(args.rf_lr) if args.rf_lr is not None else float(args.lr),
            "mlp_lr": float(args.mlp_lr) if args.mlp_lr is not None else float(args.lr),
            "eval_every": int(args.eval_every),
            "rf_dim": int(args.rf_dim),
            "rf_layers": int(args.rf_layers),
            "rf_heads": int(args.rf_heads),
            "rf_contact_radius": None if args.rf_contact_radius is None else float(args.rf_contact_radius),
            "rf_pos_scale": float(args.rf_pos_scale),
            "rf_vel_scale": float(args.rf_vel_scale),
            "rf_edge_hidden": int(args.rf_edge_hidden),
            "rf_ffn_mult": float(args.rf_ffn_mult),
            "rf_rope_max_freq": float(args.rf_rope_max_freq),
            "rf_deltas": [float(d) for d in args.rf_deltas],
            "mlp_hidden": [int(h) for h in args.mlp_hidden],
            "mpc_episodes": int(args.mpc_episodes),
            "mpc_steps": int(args.mpc_steps),
            "mpc_horizon": int(args.mpc_horizon),
            "mpc_knots": int(args.mpc_knots),
            "mpc_candidates": int(args.mpc_candidates),
            "mpc_cem_iters": int(args.mpc_cem_iters),
            "skip_test": bool(args.skip_test),
            "skip_zero_shot": bool(args.skip_zero_shot),
            "skip_mpc": bool(args.skip_mpc),
            "run_mpc_refs": bool(args.run_mpc_refs or args.mpc_refs_only),
            "mpc_refs_only": bool(args.mpc_refs_only),
        },
        "scenes": {},
    }
    opt_in = (
        args.plateau_patience != 0
        or args.anneal_steps != 0
        or args.plateau_min_gain is not None
        or args.plateau_min_steps != 0
        or args.record_curves
        or args.zs_n is not None
        or args.mpc_zs_n is not None
    )
    if opt_in:
        results["hyperparams"].update(
            plateau_patience=int(args.plateau_patience),
            plateau_min_gain=(0.01 if args.plateau_min_gain is None else float(args.plateau_min_gain)) if args.plateau_patience > 0 else None,
            plateau_min_steps=int(args.plateau_min_steps),
            anneal_steps=int(args.anneal_steps),
            record_curves=bool(args.record_curves),
            zs_n=None if args.zs_n is None else [int(n) for n in args.zs_n],
            mpc_zs_n=None if args.mpc_zs_n is None else [int(n) for n in args.mpc_zs_n],
        )

    for scene in args.scenes:
        default_train_n, n_zs = SCENE_DEFAULTS[scene]
        n_train = int(args.train_n) if args.train_n is not None else default_train_n
        # --zs-n / --mpc-zs-n replace the scene's single zero-shot N (open loop / MPC); without them both run as before.
        run_zs = (not args.skip_zero_shot) and (not args.skip_test) and (n_train != n_zs) and args.zs_n is None
        run_mpc_zs = run_zs and args.mpc_zs_n is None
        eval_seeds = [args.mpc_seed_offset + i for i in range(args.mpc_episodes)]

        scene_out: dict[str, Any] = {
            "n_train": n_train,
            "n_zero_shot": n_zs if run_zs else None,
            "permute_slots": permute_slots,
            "models": {},
        }
        if args.zs_n is not None:
            scene_out["n_zero_shot_list"] = [int(n) for n in args.zs_n]
        if args.mpc_zs_n is not None:
            scene_out["n_mpc_zero_shot_list"] = [int(n) for n in args.mpc_zs_n]
        results["scenes"][scene] = scene_out

        if scene == "clutter_push_mpc" and (args.run_mpc_refs or args.mpc_refs_only):
            refs: dict[str, Any] = {}
            for ref_name in ("heuristic", "true_sim"):
                refs[f"{ref_name}_in_dist"] = eval_clutter_push_mpc(
                    ref_name,
                    n_blocks=n_train,
                    eval_seeds=eval_seeds,
                    permute_slots=permute_slots,
                    max_steps=args.mpc_steps,
                    horizon=args.mpc_horizon,
                    n_knots=args.mpc_knots,
                    n_candidates=args.mpc_candidates,
                    cem_iters=args.mpc_cem_iters,
                    device=torch.device("cpu"),
                )
                print(
                    f"[{scene} | ref:{ref_name}] N={n_train}: succ={refs[f'{ref_name}_in_dist']['success_rate']:.2f} "
                    f"CI95={refs[f'{ref_name}_in_dist']['success_ci95_wilson']} "
                    f"final={refs[f'{ref_name}_in_dist']['mean_final_dist_mm']:.1f}mm",
                    flush=True,
                )
                if run_zs:
                    refs[f"{ref_name}_zero_shot_N"] = eval_clutter_push_mpc(
                        ref_name,
                        n_blocks=n_zs,
                        eval_seeds=eval_seeds,
                        permute_slots=permute_slots,
                        max_steps=args.mpc_steps,
                        horizon=args.mpc_horizon,
                        n_knots=args.mpc_knots,
                        n_candidates=args.mpc_candidates,
                        cem_iters=args.mpc_cem_iters,
                        device=torch.device("cpu"),
                    )
                    print(
                        f"[{scene} | ref:{ref_name}] N={n_zs}: succ={refs[f'{ref_name}_zero_shot_N']['success_rate']:.2f} "
                        f"CI95={refs[f'{ref_name}_zero_shot_N']['success_ci95_wilson']} "
                        f"final={refs[f'{ref_name}_zero_shot_N']['mean_final_dist_mm']:.1f}mm",
                        flush=True,
                    )
            refs["paired_true_sim_vs_heuristic_in_dist"] = _paired_mpc_summary(
                refs["true_sim_in_dist"], refs["heuristic_in_dist"]
            )
            if run_zs:
                refs["paired_true_sim_vs_heuristic_zero_shot_N"] = _paired_mpc_summary(
                    refs["true_sim_zero_shot_N"], refs["heuristic_zero_shot_N"]
                )
            scene_out["mpc_references"] = refs
            _atomic_write_json(out_path, results)

        if not args.mpc_refs_only:
            t_c0 = time.perf_counter()
            train_eps = collect_scene_episodes(
                scene, args.train_eps, seed_offset=args.train_seed_offset, n_bodies=n_train, permute_slots=permute_slots
            )
            val_eps = collect_scene_episodes(
                scene, args.val_eps, seed_offset=args.val_seed_offset, n_bodies=n_train, permute_slots=permute_slots
            )
            val_d = stack_episodes(val_eps, device)
            test_np = (
                None
                if args.skip_test
                else collect_scene_episodes(
                    scene, args.test_eps, seed_offset=args.test_seed_offset, n_bodies=n_train, permute_slots=permute_slots
                )
            )
            test_d = None if test_np is None else stack_episodes(test_np, device)
            zs_np = (
                collect_scene_episodes(scene, args.test_eps, seed_offset=args.zs_seed_offset, n_bodies=n_zs, permute_slots=permute_slots)
                if run_zs
                else None
            )
            zs_d = None if zs_np is None else stack_episodes(zs_np, device)
            zs_by_n: dict[int, dict[str, Any]] = {}
            zs_by_n_rec: dict[str, dict[str, Any]] = {}
            for n_z in args.zs_n or []:
                zs_n_np = collect_scene_episodes(
                    scene, args.test_eps, seed_offset=args.zs_seed_offset, n_bodies=int(n_z), permute_slots=permute_slots
                )
                zs_by_n[int(n_z)] = stack_episodes(zs_n_np, device)
                zs_by_n_rec[str(int(n_z))] = episode_set_record(zs_n_np, n_bodies=int(n_z), seed_offset=args.zs_seed_offset)
            if opt_in:
                # which episodes each open-loop set holds, so sets can be matched across runs (test at N against zero-shot at N)
                scene_out["eval_sets"] = {
                    "test": None
                    if test_np is None
                    else episode_set_record(test_np, n_bodies=n_train, seed_offset=args.test_seed_offset),
                    "zero_shot_by_n": zs_by_n_rec,
                }
                if zs_np is not None:
                    scene_out["eval_sets"]["zero_shot_N"] = episode_set_record(zs_np, n_bodies=n_zs, seed_offset=args.zs_seed_offset)
            scene_out["collect_s"] = round(time.perf_counter() - t_c0, 2)

            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for net in args.nets:
                net_lr = (args.rf_lr if args.rf_lr is not None else args.lr) if net == "rigidformer" else (
                    args.mlp_lr if args.mlp_lr is not None else args.lr
                )
                model, tr_info = train_world_model(
                    net,
                    scene,
                    train_eps,
                    val_eps,
                    seed=args.seed,
                    steps=args.steps,
                    batch=args.batch,
                    window=args.window,
                    lr=net_lr,
                    eval_every=args.eval_every,
                    rf_dim=args.rf_dim,
                    rf_layers=args.rf_layers,
                    rf_heads=args.rf_heads,
                    rf_contact_radius=args.rf_contact_radius,
                    rf_pos_scale=args.rf_pos_scale,
                    rf_vel_scale=args.rf_vel_scale,
                    rf_edge_hidden=args.rf_edge_hidden,
                    rf_ffn_mult=args.rf_ffn_mult,
                    rf_rope_max_freq=args.rf_rope_max_freq,
                    rf_deltas=tuple(args.rf_deltas),
                    mlp_hidden=tuple(args.mlp_hidden),
                    device=device,
                    plateau_patience=int(args.plateau_patience),
                    plateau_min_gain=0.01 if args.plateau_min_gain is None else float(args.plateau_min_gain),
                    anneal_steps=int(args.anneal_steps),
                    record_curves=bool(args.record_curves),
                    curve_test_data=test_d if args.record_curves else None,
                    plateau_min_steps=int(args.plateau_min_steps),
                )
                cp_path = ckpt_dir / f"best_{scene}_{net}.pt"
                tmp_cp = ckpt_dir / f"best_{scene}_{net}.pt.tmp.{os.getpid()}"
                torch.save(
                    {
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "net": net,
                        "scene": scene,
                        "seed": int(args.seed),
                        "reportable": reportable,
                        "permute_slots": permute_slots,
                        "n_train": n_train,
                        "git_sha": git_sha,
                        "git_dirty": git_meta["git_dirty"],
                        "script_sha256": script_sha256,
                        "model_config": tr_info["model_config"],
                        "train_info": tr_info,
                    },
                    tmp_cp,
                )
                os.replace(tmp_cp, cp_path)

                entry: dict[str, Any] = {**tr_info, "checkpoint_path": str(cp_path)}
                if net == "rigidformer":
                    entry["cutoff_probe"] = probe_trained_cutoff(model, val_d, seed=args.seed)
                if test_d is not None:
                    entry["test_in_dist"] = eval_open_loop(model, test_d, horizons=(8, 16, 32))
                if net == "rigidformer" and zs_d is not None:
                    entry["test_zero_shot_N"] = eval_open_loop(model, zs_d, horizons=(8, 16, 32))
                if net == "rigidformer" and zs_by_n:
                    entry["test_zero_shot_by_n"] = {str(n_z): eval_open_loop(model, d, horizons=(8, 16, 32)) for n_z, d in zs_by_n.items()}
                if scene == "clutter_push_mpc" and not args.skip_mpc:
                    entry["mpc_in_dist"] = eval_clutter_push_mpc(
                        model,
                        n_blocks=n_train,
                        eval_seeds=eval_seeds,
                        permute_slots=permute_slots,
                        max_steps=args.mpc_steps,
                        horizon=args.mpc_horizon,
                        n_knots=args.mpc_knots,
                        n_candidates=args.mpc_candidates,
                        cem_iters=args.mpc_cem_iters,
                        device=device,
                    )
                    if net == "rigidformer" and args.mpc_zs_n is not None:
                        entry["mpc_zero_shot_by_n"] = {
                            str(int(n_z)): eval_clutter_push_mpc(
                                model,
                                n_blocks=int(n_z),
                                eval_seeds=eval_seeds,
                                permute_slots=permute_slots,
                                max_steps=args.mpc_steps,
                                horizon=args.mpc_horizon,
                                n_knots=args.mpc_knots,
                                n_candidates=args.mpc_candidates,
                                cem_iters=args.mpc_cem_iters,
                                device=device,
                            )
                            for n_z in args.mpc_zs_n
                        }
                    if net == "rigidformer" and run_mpc_zs:
                        entry["mpc_zero_shot_N"] = eval_clutter_push_mpc(
                            model,
                            n_blocks=n_zs,
                            eval_seeds=eval_seeds,
                            permute_slots=permute_slots,
                            max_steps=args.mpc_steps,
                            horizon=args.mpc_horizon,
                            n_knots=args.mpc_knots,
                            n_candidates=args.mpc_candidates,
                            cem_iters=args.mpc_cem_iters,
                            device=device,
                        )
                scene_out["models"][net] = entry
                if (
                    scene == "clutter_push_mpc"
                    and "rigidformer" in scene_out["models"]
                    and "mlp" in scene_out["models"]
                    and "mpc_in_dist" in scene_out["models"]["rigidformer"]
                    and "mpc_in_dist" in scene_out["models"]["mlp"]
                ):
                    paired: dict[str, Any] = {
                        "rf_vs_mlp_in_dist": _paired_mpc_summary(
                            scene_out["models"]["rigidformer"]["mpc_in_dist"],
                            scene_out["models"]["mlp"]["mpc_in_dist"],
                        )
                    }
                    refs_cur = scene_out.get("mpc_references", {})
                    for m_name in ("rigidformer", "mlp"):
                        for ref_k in ("heuristic_in_dist", "true_sim_in_dist"):
                            if ref_k in refs_cur:
                                paired[f"{m_name}_vs_{ref_k}"] = _paired_mpc_summary(
                                    scene_out["models"][m_name]["mpc_in_dist"], refs_cur[ref_k]
                                )
                    scene_out["mpc_paired"] = paired
                _atomic_write_json(out_path, results)
                print(
                    f"[{scene} | {net}] params={entry['params']:,} lr={net_lr} best_val16={entry['best_val_rmse_mm_16']} "
                    f"(best_step={entry['best_step']}, {entry['ms_per_step']} ms/step) test_in_dist={entry.get('test_in_dist')}",
                    flush=True,
                )
                if "test_zero_shot_N" in entry:
                    print(f"[{scene} | {net}] zero_shot N={n_zs}: {entry['test_zero_shot_N']}", flush=True)
                for n_key, zs_m in entry.get("test_zero_shot_by_n", {}).items():
                    print(f"[{scene} | {net}] zero_shot N={n_key}: {zs_m}", flush=True)
                for n_key, mpc_m in entry.get("mpc_zero_shot_by_n", {}).items():
                    print(
                        f"[{scene} | {net}] MPC zero-shot N={n_key}: succ={mpc_m['success_rate']:.2f} "
                        f"CI95={mpc_m['success_ci95_wilson']} final={mpc_m['mean_final_dist_mm']:.1f}mm",
                        flush=True,
                    )
                if "mpc_in_dist" in entry:
                    print(
                        f"[{scene} | {net}] MPC N={n_train}: succ={entry['mpc_in_dist']['success_rate']:.2f} "
                        f"CI95={entry['mpc_in_dist']['success_ci95_wilson']} "
                        f"final={entry['mpc_in_dist']['mean_final_dist_mm']:.1f}mm",
                        flush=True,
                    )
                if "mpc_zero_shot_N" in entry:
                    print(
                        f"[{scene} | {net}] MPC zero-shot N={n_zs}: succ={entry['mpc_zero_shot_N']['success_rate']:.2f} "
                        f"CI95={entry['mpc_zero_shot_N']['success_ci95_wilson']} "
                        f"final={entry['mpc_zero_shot_N']['mean_final_dist_mm']:.1f}mm",
                        flush=True,
                    )

        _atomic_write_json(out_path, results)

    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-body RigidFormer and MLP contact benchmark (MuJoCo)")
    p.add_argument("--scenes", nargs="+", choices=tuple(SCENE_DEFAULTS), default=list(SCENE_DEFAULTS))
    p.add_argument("--nets", nargs="+", choices=("rigidformer", "mlp"), default=["rigidformer", "mlp"])
    p.add_argument("--ordered-slots", action="store_true", help="Disable per-episode slot permutation (ordered control arm).")
    p.add_argument("--train-n", type=int, default=None, help="Override training body/block count (e.g. N=14 or N=10 reference).")
    p.add_argument("--train-eps", type=int, default=96)
    p.add_argument("--val-eps", type=int, default=16)
    p.add_argument("--test-eps", type=int, default=24)
    p.add_argument("--train-seed-offset", type=int, default=1000)
    p.add_argument("--val-seed-offset", type=int, default=2000)
    p.add_argument("--test-seed-offset", type=int, default=3000)
    p.add_argument("--zs-seed-offset", type=int, default=4000)
    p.add_argument("--mpc-seed-offset", type=int, default=5000)
    p.add_argument(
        "--reportable",
        action="store_true",
        help="Required for reportable seed offsets (>= 13000); refuses dirty/unknown git trees and dev eval offsets.",
    )
    p.add_argument("--steps", type=int, default=2000, help="Training steps; with --plateau-patience > 0, the stable-phase cap.")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--rf-lr", type=float, default=None)
    p.add_argument("--mlp-lr", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rf-dim", type=int, default=96)
    p.add_argument("--rf-layers", type=int, default=3)
    p.add_argument("--rf-heads", type=int, default=4)
    p.add_argument(
        "--rf-contact-radius",
        type=_parse_optional_positive_float,
        default=0.55,
        help="Compact-support C^1 cutoff radius in metres, or 'none' to disable cutoff (ablation).",
    )
    p.add_argument("--rf-pos-scale", type=float, default=0.20)
    p.add_argument("--rf-vel-scale", type=float, default=1.0)
    p.add_argument("--rf-edge-hidden", type=int, default=48)
    p.add_argument("--rf-ffn-mult", type=float, default=2.5)
    p.add_argument("--rf-rope-max-freq", type=float, default=10.0)
    p.add_argument("--rf-deltas", type=float, nargs="+", default=list(DEFAULT_CONTACT_DELTAS))
    p.add_argument("--mlp-hidden", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--mpc-episodes", type=int, default=20)
    p.add_argument("--mpc-steps", type=int, default=65)
    p.add_argument("--mpc-horizon", type=int, default=16)
    p.add_argument("--mpc-knots", type=int, default=4)
    p.add_argument("--mpc-candidates", type=int, default=64)
    p.add_argument("--mpc-cem-iters", type=int, default=3)
    p.add_argument("--skip-test", action="store_true", help="Validation-only mode (tuning grid; never evaluates test/zero-shot).")
    p.add_argument("--skip-zero-shot", action="store_true", help="Skip larger-N zero-shot evaluation.")
    p.add_argument("--skip-mpc", action="store_true", help="Skip closed-loop MPC evaluation.")
    p.add_argument("--run-mpc-refs", action="store_true", help="Run CPU heuristic & true_sim_cem reference rows on clutter_push_mpc.")
    p.add_argument("--mpc-refs-only", action="store_true", help="Run ONLY the CPU heuristic & true_sim_cem reference rows (no training).")
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--plateau-patience",
        type=int,
        default=0,
        help="End the constant-LR stable phase when the best of the last P validation evaluations is not "
        "--plateau-min-gain below the best before them, then anneal (0 = off: cosine over --steps).",
    )
    p.add_argument("--plateau-min-gain", type=float, default=None, help="Relative gain of the plateau rule (0.01 when not given).")
    p.add_argument(
        "--plateau-min-steps",
        type=int,
        default=0,
        help="The plateau rule is checked only at evaluations from this step on (needs --plateau-patience; <= --steps).",
    )
    p.add_argument(
        "--anneal-steps", type=int, default=0, help="Cosine anneal to 0.05 * lr after the stable phase (needs --plateau-patience)."
    )
    p.add_argument(
        "--record-curves",
        action="store_true",
        help="Record wall_s, eval_s, val_s, test_s, lr, phase and the in-distribution test metrics at every evaluation (never used to select).",
    )
    p.add_argument("--zs-n", type=int, nargs="+", default=None, help="RF zero-shot open-loop body counts (replace the scene's single N).")
    p.add_argument("--mpc-zs-n", type=int, nargs="+", default=None, help="RF zero-shot MPC block counts on clutter_push_mpc.")
    p.add_argument("--out-json", required=True, help="Output JSON path (written atomically per scene; refuses to overwrite).")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output JSON and checkpoints.")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_benchmark(parse_args())
