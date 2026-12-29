"""Patch-NDM trainer & evaluator for ``libuipc`` ``bunny_cloth`` (MLP and RigidFormer, equal budgets; see ``docs/libuipc.md``).

Consumes ``step1_data.py --scene bunny_cloth`` episodes, builds geodesic patches and PCA modes via
:mod:`ndm_gym.worldmodels.uipc_cloth_patches` (reusing ``ndm_gym.worldmodels.shell_patches``), trains MLP and
RigidFormer under identical open-loop windows and plateau convergence stopping, and evaluates decoded 400-vertex
open-loop RMSE/p95 (mm) and edge strain on the held-out test split. ``--log-test-every-eval`` also records, at every evaluation,
the test metrics and the clocks ``train_s``, ``val_s`` and ``test_s``; ``--eval-at-seconds`` and ``--eval-at-pair`` add evaluations at given
times of ``train_s``. ``--no-sync``, ``--fused-adamw``, ``--amp``, ``--compile`` and ``--cuda-graph`` make the training step faster
(``ndm_gym/worldmodels/uipc_accel.py``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import time

import numpy as np
import torch

from ndm_gym.core.normalizer import RunningNorm
from ndm_gym.sim.uipc.scenes import require_single_cuda_device
from ndm_gym.worldmodels.shell_patches import PatchState
from ndm_gym.worldmodels.uipc_accel import (
    ClockMarks,
    GraphedStep,
    StepOptions,
    add_mark_arguments,
    add_step_arguments,
    compiled,
    make_optimizer,
    read_pair,
    step_options,
    synced_clock,
    warm_up,
)
from ndm_gym.worldmodels.uipc_cloth_patches import (
    BunnyClothWorldModel,
    build_bunny_patch_encoding,
    edge_strain_stats,
    encode_cloth_sequence,
)
from ndm_gym.worldmodels.uipc_wm import count_parameters


def _plateaued(history: list[float], patience: int, min_gain: float) -> bool:
    if patience <= 0 or len(history) <= patience:
        return False
    return min(history[-patience:]) > (1.0 - min_gain) * min(history[:-patience])


def _index_patch(s: PatchState, e: torch.Tensor, t: torch.Tensor) -> PatchState:
    return PatchState(s.c[e, t], s.r[e, t], s.v[e, t], s.w[e, t], s.q[e, t], s.qd[e, t])


def _load_split(data_dir: Path, split: str) -> tuple[list[dict], dict]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    eps = []
    for rec in manifest["records"]:
        if rec["split"] != split:
            continue
        z = np.load(data_dir / rec["file"])
        eps.append({k: z[k] for k in z.files})
    if not eps:
        raise ValueError(f"No {split!r} episodes found in {data_dir}")
    return eps, manifest


def _stack_patch_states(states: list[PatchState], device: torch.device) -> PatchState:
    return PatchState(
        torch.stack([s.c for s in states], dim=0).to(device),
        torch.stack([s.r for s in states], dim=0).to(device),
        torch.stack([s.v for s in states], dim=0).to(device),
        torch.stack([s.w for s in states], dim=0).to(device),
        torch.stack([s.q for s in states], dim=0).to(device),
        torch.stack([s.qd for s in states], dim=0).to(device),
    )


def _materials(eps: list[dict], device: torch.device) -> torch.Tensor:
    rows = []
    for ep in eps:
        sy = float(np.asarray(ep["stretch_young"]).flat[0])
        by = float(np.asarray(ep["bending_young"]).flat[0])
        rows.append([np.log10(max(sy, 1.0)) - 4.0, np.log10(max(by, 1.0)) - 4.0])
    return torch.tensor(rows, dtype=torch.float32, device=device)


@torch.no_grad()
def eval_bunny_open_loop(
    model: BunnyClothWorldModel,
    states: PatchState,
    x_gt: torch.Tensor,
    mats: torch.Tensor,
    rest_np: np.ndarray,
    faces_np: np.ndarray,
    horizons: tuple[int, ...] = (8, 16, 32),
    stride: int = 8,
    chunk: int = 128,
) -> dict:
    model.eval()
    n_ep, t_len = states.c.shape[:2]
    max_h = min(max(horizons), t_len - 2)
    valid_h = [h for h in horizons if h <= max_h]
    starts = torch.arange(1, t_len - max_h, stride, device=x_gt.device)
    e_all, t_all = torch.meshgrid(torch.arange(n_ep, device=x_gt.device), starts, indexing="ij")
    e_all, t_all = e_all.flatten(), t_all.flatten()
    acc = {h: {"sq": [], "p95": []} for h in valid_h}
    strain_p99_all: list[float] = []
    strain_max_all: list[float] = []

    for i in range(0, len(e_all), chunk):
        e = e_all[i : i + chunk]
        t = t_all[i : i + chunk]
        s = _index_patch(states, e, t)
        m_b = mats[e]
        for step_idx in range(1, max_h + 1):
            s = model.step(s, m_b, update_norms=False)
            if step_idx in acc:
                xd = model.decode_vertices(s)
                err = torch.linalg.norm(xd - x_gt[e, t + step_idx], dim=-1)
                acc[step_idx]["sq"].append(err.pow(2).mean(dim=-1))
                acc[step_idx]["p95"].append(torch.quantile(err, 0.95, dim=-1))
                if step_idx == max_h:
                    xd_np = xd.detach().cpu().numpy()
                    for w_idx in range(len(xd_np)):
                        p99, smax = edge_strain_stats(xd_np[w_idx], rest_np, faces_np)
                        strain_p99_all.append(p99)
                        strain_max_all.append(smax)

    out: dict = {"windows": int(len(e_all))}
    for h in valid_h:
        out[f"vertex_rmse_mm_{h}"] = round(float(1e3 * torch.cat(acc[h]["sq"]).mean().sqrt()), 4)
        out[f"vertex_p95_mm_{h}"] = round(float(1e3 * torch.cat(acc[h]["p95"]).mean()), 4)
    if strain_p99_all:
        out["edge_strain_p99_median"] = round(float(np.median(strain_p99_all)), 5)
        out["edge_strain_max"] = round(float(np.max(strain_max_all)), 5)
    return out


def train_bunny_patch_ndm(
    data_dir: Path,
    out_dir: Path,
    *,
    net: str,
    size: int,
    k_patches: int = 32,
    n_modes: int = 6,
    max_steps: int = 4000,
    patience: int = 4,
    min_gain: float = 0.01,
    batch: int = 64,
    window: int = 8,
    lr: float = 1e-3,
    seed: int = 7,
    eval_every: int = 250,
    layers: int = 3,
    heads: int = 4,
    log_test_every_eval: bool = False,
    eval_at_seconds: Sequence[float] = (),
    eval_at_pair: Path | None = None,
    opts: StepOptions = StepOptions(),
    device_str: str = "cuda",
) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory {out_dir} already exists and is non-empty; refusing to overwrite.")
    if (eval_at_seconds or eval_at_pair) and not log_test_every_eval:
        raise ValueError("--eval-at-seconds and --eval-at-pair need --log-test-every-eval, which keeps the training clock")
    cuda_card = None
    if device_str.startswith("cuda"):
        cuda_card = require_single_cuda_device("step1_bunny_train.py --device cuda")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    opts.check(device)
    RunningNorm.no_sync = opts.no_sync
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tr_eps, manifest = _load_split(data_dir, "train")
    va_eps, _ = _load_split(data_dir, "val")
    te_eps, _ = _load_split(data_dir, "test")
    pair = read_pair(eval_at_pair, net, {"scene": "bunny_cloth", "seed": seed, "max_steps": max_steps}, opts) if eval_at_pair else None
    dt = float(manifest["dt"])

    rest_np = np.asarray(tr_eps[0]["cloth_rest"], dtype=np.float64)
    faces_np = np.asarray(tr_eps[0]["cloth_faces"], dtype=np.int32)
    bunny_pts = torch.from_numpy(np.asarray(tr_eps[0]["bunny_surface_verts"], dtype=np.float32)).to(device)
    train_x_all = torch.from_numpy(np.concatenate([ep["x"] for ep in tr_eps], axis=0)).to(device)
    layout, basis, _ = build_bunny_patch_encoding(rest_np, faces_np, train_x_all, k=k_patches, m=n_modes)

    def encode_split(eps: list[dict]) -> tuple[PatchState, torch.Tensor, torch.Tensor]:
        xs = torch.from_numpy(np.stack([ep["x"] for ep in eps], axis=0)).to(device)
        ps = [encode_cloth_sequence(xs[i], layout, basis, dt) for i in range(len(eps))]
        return _stack_patch_states(ps, device), xs, _materials(eps, device)

    tr_s, tr_x, tr_m = encode_split(tr_eps)
    va_s, va_x, va_m = encode_split(va_eps)
    te_s, te_x, te_m = encode_split(te_eps)

    # Acceleration scale from training finite differences (skipping t=0->1 zero-init velocity jump).
    a_c = ((tr_s.v[:, 2:] - tr_s.v[:, 1:-1]) / dt).reshape(-1, 3).std(dim=0).clamp(min=1e-3)
    a_w = ((tr_s.w[:, 2:] - tr_s.w[:, 1:-1]) / dt).reshape(-1, 3).std(dim=0).clamp(min=1e-3)
    a_q = ((tr_s.qd[:, 2:] - tr_s.qd[:, 1:-1]) / dt).reshape(-1, n_modes).std(dim=0).clamp(min=1e-3)
    out_scale = torch.cat((a_c, a_w, a_q), dim=0)

    kw = {"hidden": (size, size, size)} if net == "mlp" else {"dim": size, "layers": layers, "heads": heads}
    model = BunnyClothWorldModel(layout, basis, bunny_pts, dt, out_scale, net=net, **kw).to(device)
    opt, sched = make_optimizer(model.parameters(), lr, max_steps, opts, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    n_ep, t_len = tr_s.c.shape[:2]
    max_start = t_len - window - 1
    if max_start < 1:
        raise ValueError(f"Episode length {t_len} too short for window {window}")
    select_h = min(32, va_s.c.shape[1] - 2)
    select_key = f"vertex_rmse_mm_{select_h}" if select_h in (8, 16, 32) else "vertex_rmse_mm_8"

    def rollout_step(s, m_b, loss_total, e_idx, t_next, update_norms):
        """One step of the training rollout: the patch states (their six tensors) after it and the loss with this step's term added."""
        s = model.step(PatchState(*s), m_b, update_norms=update_norms, amp=opts.amp_dtype)
        xd = model.decode_vertices(s)
        return (s.c, s.r, s.v, s.w, s.q, s.qd), loss_total + (xd - tr_x[e_idx, t_next]).pow(2).mean()

    t_once = time.perf_counter()
    advance = rollout_step
    if opts.compile:
        model.decode_vertices(_index_patch(tr_s, 0, 0))  # finds the layout's scatter index, which is kept: its size is data
        advance = compiled(rollout_step, model)

    def train_step(e_idx, t_idx):
        """One training step on the windows that start at frames ``t_idx`` of episodes ``e_idx``; returns its loss."""
        s = _index_patch(tr_s, e_idx, t_idx)
        s = (s.c, s.r, s.v, s.w, s.q, s.qd)
        m_b = tr_m[e_idx]
        loss_total = torch.zeros((), device=device)
        if opts.compile:  # one graph for all rollout steps: the first differs in the normalizer's update and in inputs without gradients
            model.update_norms(PatchState(*s), m_b)
            for x in (*s, loss_total):
                x.requires_grad_()
        for k_step in range(1, window + 1):
            s, loss_total = advance(s, m_b, loss_total, e_idx, t_idx + k_step, k_step == 1 and not opts.compile)
        loss = loss_total / window

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss

    if opts.cuda_graph:
        train_step = GraphedStep(train_step)
    one_time_s = 0.0
    if opts.prepare_steps:
        warm_up(train_step, model, opt, opts.prepare_steps, batch)
        one_time_s = synced_clock(device) - t_once
    marks = ClockMarks(eval_at_seconds, pair, one_time_s, device)

    best_val = float("inf")
    best_step = 0
    best_state = None
    val_curve: list[float] = []
    history = []
    stop_reason = "max_steps"
    t0 = time.perf_counter()
    val_s = test_s = 0.0

    for step in range(1, max_steps + 1):
        model.train()
        e_idx = torch.randint(0, n_ep, (batch,), device=device)
        t_idx = torch.randint(1, max_start + 1, (batch,), device=device)
        loss = train_step(e_idx, t_idx)
        sched.step()
        marks.after_step(
            step,
            t0 + val_s + test_s,
            lambda: {
                "val": eval_bunny_open_loop(model, va_s, va_x, va_m, rest_np, faces_np),
                "test": eval_bunny_open_loop(model, te_s, te_x, te_m, rest_np, faces_np),
            },
        )

        if step % eval_every == 0 or step == max_steps:
            if log_test_every_eval:
                t_eval = synced_clock(device)
                train_s = t_eval - t0 - val_s - test_s - marks.seconds
            val_m = eval_bunny_open_loop(model, va_s, va_x, va_m, rest_np, faces_np)
            metric_val = val_m[select_key]
            val_curve.append(metric_val)
            history.append({"step": step, "train_loss": round(float(loss.item()), 8), "val": val_m})
            if log_test_every_eval:
                # Test metrics at every evaluation, for equal-steps readings; never used for selection or stopping. Clocks: train_s,
                # the seconds of training before this evaluation (evaluations excluded; bookkeeping between evaluations counts as
                # training); val_s and test_s, the seconds of validation and test evaluations so far, this one included. A run
                # without the flag has spent about train_s + val_s at this point.
                t_test = synced_clock(device)
                val_s += t_test - t_eval
                history[-1]["test"] = eval_bunny_open_loop(model, te_s, te_x, te_m, rest_np, faces_np)
                test_s += synced_clock(device) - t_test
                history[-1].update(train_s=round(train_s, 3), val_s=round(val_s, 3), test_s=round(test_s, 3))
            if metric_val < best_val:
                best_val = metric_val
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if _plateaued(val_curve, patience, min_gain):
                stop_reason = "plateau"
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = eval_bunny_open_loop(model, te_s, te_x, te_m, rest_np, faces_np)
    # Encoding reconstruction floor on test frames
    enc_err = torch.linalg.norm(model.decode_vertices(te_s) - te_x, dim=-1)
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else None
    peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if device.type == "cuda" else None
    summary = {
        "scene": "bunny_cloth",
        "net": net,
        "size": size,
        "k_patches": k_patches,
        "n_modes": n_modes,
        "params": count_parameters(model),
        "seed": seed,
        "steps_run": history[-1]["step"] if history else 0,
        "max_steps": max_steps,
        "stop_reason": stop_reason,
        "best_step": best_step,
        "best_val": {select_key: best_val},
        "encoding_floor_rmse_mm": round(float(1e3 * enc_err.pow(2).mean().sqrt()), 4),
        "test": test_m,
        "cuda_visible_devices": cuda_card,
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_res_mib,
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    if log_test_every_eval:
        summary["log_test_every_eval"] = True
    if opts.record():
        summary["step_options"] = opts.record()
    if opts.prepare_steps:
        summary["one_time"] = {"steps": opts.prepare_steps, "seconds": round(one_time_s, 3)}  # before the training clock started, in no train_s
    if marks.marks:
        summary["clock_marks"] = marks.record()
    torch.save({"model": model.state_dict(), "summary": summary}, out_dir / "best.pt")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--net", required=True, choices=("mlp", "rigidformer"))
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--k-patches", type=int, default=32)
    ap.add_argument("--n-modes", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument(
        "--log-test-every-eval",
        action="store_true",
        help=(
            "At every evaluation also record the test metrics ('test'; never used for selection or stopping) and three clocks: "
            "'train_s', the seconds of training before this evaluation (evaluations excluded), and 'val_s' and 'test_s', the seconds "
            "spent in validation and test evaluations so far, this one included."
        ),
    )
    add_mark_arguments(ap)
    add_step_arguments(ap)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    s = train_bunny_patch_ndm(
        a.data_dir,
        a.out_dir,
        net=a.net,
        size=a.size,
        k_patches=a.k_patches,
        n_modes=a.n_modes,
        max_steps=a.max_steps,
        patience=a.patience,
        min_gain=a.min_gain,
        batch=a.batch,
        window=a.window,
        lr=a.lr,
        seed=a.seed,
        eval_every=a.eval_every,
        layers=a.layers,
        heads=a.heads,
        log_test_every_eval=a.log_test_every_eval,
        eval_at_seconds=a.eval_at_seconds,
        eval_at_pair=a.eval_at_pair,
        opts=step_options(a),
        device_str=a.device,
    )
    print(
        f"bunny_cloth {s['net']}(size={s['size']}, params={s['params']:,}, seed={s['seed']}): "
        f"stop={s['stop_reason']}@{s['steps_run']} best={s['best_step']} "
        f"enc_floor={s['encoding_floor_rmse_mm']:.2f}mm test={s['test']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
