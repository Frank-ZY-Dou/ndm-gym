"""MLP and RigidFormer offline world-model trainer & evaluator for ``libuipc`` scenes (see ``docs/libuipc.md``).

Trains ``UipcWorldModel(net="mlp")`` and ``UipcWorldModel(net="rigidformer")`` on the exact same ``step1_data.py``
dataset, multi-step rollout windows, optional non-affine IPC floor-proximity channel (``--floor-y``, ``--floor-delta``,
``--floor-mode``), optimizer, learning rate, batch size, plateau convergence stopping rule (``--patience``, ``--min-gain``,
``--steps``), and seeds. Enforces single-card ``CUDA_VISIBLE_DEVICES`` and non-overwrite output directory checks.
``--log-test-every-eval`` also records, at every evaluation, the test metrics and the clocks ``train_s``, ``val_s`` and ``test_s``;
``--eval-at-seconds`` and ``--eval-at-pair`` add evaluations at given times of ``train_s``.
``--no-sync``, ``--fused-adamw``, ``--amp``, ``--compile`` and ``--cuda-graph`` make the training step faster (``ndm_gym/worldmodels/uipc_accel.py``).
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
from ndm_gym.worldmodels.uipc_wm import UipcWorldModel, compute_dataset_scales, count_parameters


def plateaued(history: list[float], patience: int, min_gain: float) -> bool:
    """Stop when the best of the last ``patience`` evals is not ``min_gain`` (relative) below the prior best."""
    if patience <= 0 or len(history) <= patience:
        return False
    return min(history[-patience:]) > (1.0 - min_gain) * min(history[:-patience])


class EpisodeDataset:
    """Loaded split of ``step1_data.py`` episodes on a target PyTorch device."""

    def __init__(self, data_dir: Path, split: str, device: torch.device) -> None:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        self.scene = manifest["scene"]
        self.dt = float(manifest["dt"])
        qs, vs, conds = [], [], []
        dyn = None
        for rec in manifest["records"]:
            if rec["split"] != split:
                continue
            z = np.load(data_dir / rec["file"])
            qs.append(z["q"].astype(np.float32))
            vs.append(z["v"].astype(np.float32))
            conds.append(z["cond"].astype(np.float32))
            if dyn is None:
                dyn = z["dynamic_mask"].astype(bool)
        if not qs:
            raise ValueError(f"No {split!r} episodes found in {data_dir}")
        self.raw_episodes = [
            {"q": q, "v": v, "cond": c, "dynamic_mask": dyn, "dt": np.float32(self.dt)} for q, v, c in zip(qs, vs, conds, strict=True)
        ]
        self.q = torch.from_numpy(np.stack(qs, axis=0)).to(device)
        self.v = torch.from_numpy(np.stack(vs, axis=0)).to(device)
        self.cond = torch.from_numpy(np.stack(conds, axis=0)).to(device)
        self.dynamic_mask = torch.from_numpy(dyn).to(device)
        self.n_episodes, self.t_len, self.n_tokens, self.q_dim = self.q.shape
        self.cond_dim = self.cond.shape[-1]


@torch.no_grad()
def evaluate_open_loop(
    model: UipcWorldModel,
    ds: EpisodeDataset,
    q_scale: torch.Tensor,
    horizons: tuple[int, ...] = (8, 16, 32),
    stride: int = 8,
    chunk: int = 256,
) -> dict:
    """Evaluate open-loop multi-step rollout accuracy on all strided windows of ``ds``."""
    model.eval()
    max_h = min(max(horizons), ds.t_len - 2)
    valid_horizons = [h for h in horizons if h <= max_h]
    starts = torch.arange(1, ds.t_len - max_h, stride, device=ds.q.device)
    e_all, t_all = torch.meshgrid(torch.arange(ds.n_episodes, device=ds.q.device), starts, indexing="ij")
    e_all, t_all = e_all.flatten(), t_all.flatten()
    dyn = ds.dynamic_mask
    acc = {h: {"pos_sq": [], "pos_p95": [], "state_sq": []} for h in valid_horizons}

    for i in range(0, len(e_all), chunk):
        e = e_all[i : i + chunk]
        t = t_all[i : i + chunk]
        q = ds.q[e, t]
        v = ds.v[e, t]
        dyn_b = dyn.unsqueeze(0).expand(len(e), -1)
        for step_idx in range(1, max_h + 1):
            c = ds.cond[e, t + step_idx - 1]
            q_gt = ds.q[e, t + step_idx]
            v_gt = ds.v[e, t + step_idx]
            q, v = model.step(q, v, c, dyn_b, q_gt, v_gt, update_norms=False)
            if step_idx in acc:
                dp = torch.linalg.norm(q[:, dyn, :3] - q_gt[:, dyn, :3], dim=-1)
                acc[step_idx]["pos_sq"].append(dp.pow(2).mean(dim=-1))
                acc[step_idx]["pos_p95"].append(torch.quantile(dp, 0.95, dim=-1))
                dq_norm = ((q[:, dyn, :] - q_gt[:, dyn, :]) / q_scale).pow(2).mean(dim=(-1, -2))
                acc[step_idx]["state_sq"].append(dq_norm)

    out: dict = {"windows": int(len(e_all))}
    for h in valid_horizons:
        out[f"pos_rmse_mm_{h}"] = round(float(1e3 * torch.cat(acc[h]["pos_sq"]).mean().sqrt()), 4)
        out[f"pos_p95_mm_{h}"] = round(float(1e3 * torch.cat(acc[h]["pos_p95"]).mean()), 4)
        out[f"state_nrmse_{h}"] = round(float(torch.cat(acc[h]["state_sq"]).mean().sqrt()), 5)
    return out


@torch.no_grad()
def evaluate_hand_full_rollout(model: UipcWorldModel, ds: EpisodeDataset, start_frame: int = 149) -> dict:
    """For ``robot_hand_grasp_apple``: roll out open-loop from grasp onset to episode end and compare apple lift/transport."""
    if ds.scene != "robot_hand_grasp_apple" or ds.t_len <= start_frame + 10:
        return {}
    model.eval()
    e = torch.arange(ds.n_episodes, device=ds.q.device)
    q = ds.q[e, start_frame].clone()
    v = ds.v[e, start_frame].clone()
    dyn_b = ds.dynamic_mask.unsqueeze(0).expand(ds.n_episodes, -1)
    pred_apple = [q[:, -1, :3].detach().cpu().numpy()]
    for t in range(start_frame, ds.t_len - 1):
        q, v = model.step(q, v, ds.cond[e, t], dyn_b, ds.q[e, t + 1], ds.v[e, t + 1], update_norms=False)
        pred_apple.append(q[:, -1, :3].detach().cpu().numpy())
    pred_xyz = np.stack(pred_apple, axis=1)  # (E, H, 3)
    gt_xyz = ds.q[:, start_frame:, -1, :3].detach().cpu().numpy()
    err_mm = 1e3 * np.linalg.norm(pred_xyz - gt_xyz, axis=-1)
    pred_lift = pred_xyz[:, :, 1].max(axis=1) - pred_xyz[:, 0, 1]
    gt_lift = gt_xyz[:, :, 1].max(axis=1) - gt_xyz[:, 0, 1]
    pred_trans = np.abs(pred_xyz[:, -1, 0] - pred_xyz[:, 0, 0])
    gt_trans = np.abs(gt_xyz[:, -1, 0] - gt_xyz[:, 0, 0])
    return {
        "from_frame": start_frame,
        "full_rollout_apple_rmse_mm": round(float(np.sqrt(np.mean(err_mm**2))), 3),
        "final_apple_pos_err_mm": round(float(np.mean(err_mm[:, -1])), 3),
        "lift_err_mm_mean": round(float(1e3 * np.mean(np.abs(pred_lift - gt_lift))), 3),
        "transport_err_mm_mean": round(float(1e3 * np.mean(np.abs(pred_trans - gt_trans))), 3),
    }


@torch.no_grad()
def measure_throughput(model: UipcWorldModel, ds: EpisodeDataset, batch_sizes: tuple[int, ...] = (1, 64, 512), iters: int = 30) -> dict:
    """Measure batched single-step inference wall time (ms) and throughput (worlds/s)."""
    model.eval()
    device = ds.q.device
    results = {}
    for bs in batch_sizes:
        idx = torch.arange(bs, device=device) % ds.n_episodes
        q = ds.q[idx, 1].clone()
        v = ds.v[idx, 1].clone()
        c = ds.cond[idx, 1].clone()
        dyn_b = ds.dynamic_mask.unsqueeze(0).expand(bs, -1)
        for _ in range(5):
            q, v = model.step(q, v, c, dyn_b, q, v, update_norms=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            q, v = model.step(q, v, c, dyn_b, q, v, update_norms=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1e3 / iters
        results[str(bs)] = {"step_ms": round(ms, 4), "worlds_per_sec": round(bs / (ms * 1e-3), 1)}
    return results


def build_model(
    net: str,
    size: int,
    n_tokens: int,
    q_dim: int,
    cond_dim: int,
    dt: float,
    acc_scale: torch.Tensor,
    *,
    layers: int = 3,
    heads: int = 4,
    use_token_id: bool = False,
    pos_scale: float = 0.25,
    floor_y: float | None = None,
    floor_delta: float = 0.10,
    floor_mode: str = "exp_min_y",
) -> UipcWorldModel:
    if net == "mlp":
        return UipcWorldModel(
            n_tokens,
            q_dim,
            cond_dim,
            dt,
            acc_scale,
            net="mlp",
            floor_y=floor_y,
            floor_delta=floor_delta,
            floor_mode=floor_mode,
            hidden=(size, size, size),
        )
    if net == "rigidformer":
        return UipcWorldModel(
            n_tokens,
            q_dim,
            cond_dim,
            dt,
            acc_scale,
            net="rigidformer",
            floor_y=floor_y,
            floor_delta=floor_delta,
            floor_mode=floor_mode,
            dim=size,
            layers=layers,
            heads=heads,
            use_token_id=use_token_id,
            pos_scale=pos_scale,
        )
    raise ValueError(f"Unsupported net {net!r}")


def train_one(
    data_dir: Path,
    out_dir: Path,
    *,
    net: str,
    size: int,
    steps: int = 4000,
    patience: int = 4,
    min_gain: float = 0.01,
    batch: int = 128,
    window: int = 8,
    lr: float = 1e-3,
    seed: int = 7,
    eval_every: int = 250,
    layers: int = 3,
    heads: int = 4,
    use_token_id: bool = False,
    floor_y: float | None = None,
    floor_delta: float = 0.10,
    floor_mode: str = "exp_min_y",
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
        cuda_card = require_single_cuda_device("step1_train.py --device cuda")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    opts.check(device)
    RunningNorm.no_sync = opts.no_sync
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_ds = EpisodeDataset(data_dir, "train", device)
    val_ds = EpisodeDataset(data_dir, "val", device)
    test_ds = EpisodeDataset(data_dir, "test", device)
    pair = None
    if eval_at_pair:
        pair = read_pair(eval_at_pair, net, {"scene": train_ds.scene, "floor_y": floor_y, "seed": seed, "max_steps": steps}, opts)

    acc_scale, q_scale = compute_dataset_scales(train_ds.raw_episodes)
    acc_scale = acc_scale.to(device)
    q_scale = q_scale.to(device).reshape(1, 1, train_ds.q_dim)

    model = build_model(
        net,
        size,
        train_ds.n_tokens,
        train_ds.q_dim,
        train_ds.cond_dim,
        train_ds.dt,
        acc_scale,
        layers=layers,
        heads=heads,
        use_token_id=use_token_id,
        floor_y=floor_y,
        floor_delta=floor_delta,
        floor_mode=floor_mode,
    ).to(device)
    opt, sched = make_optimizer(model.parameters(), lr, steps, opts, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    dyn = train_ds.dynamic_mask
    dyn_b = dyn.unsqueeze(0).expand(batch, -1)
    sel = torch.nonzero(dyn).flatten() if opts.no_sync else dyn  # the tokens in the loss
    max_start = train_ds.t_len - window - 1
    if max_start < 1:
        raise ValueError(f"Episode length {train_ds.t_len} too short for rollout window {window}")
    select_h = min(32, val_ds.t_len - 2)
    select_key = f"pos_rmse_mm_{select_h}" if select_h in (8, 16, 32) else "pos_rmse_mm_8"

    def rollout_step(q, v, loss_total, e_idx, t_now, t_next, update_norms):
        """One step of the training rollout: ``(q, v)`` after it and the loss with this step's terms added."""
        c = train_ds.cond[e_idx, t_now]
        q_gt = train_ds.q[e_idx, t_next]
        v_gt = train_ds.v[e_idx, t_next]
        q, v = model.step(q, v, c, dyn_b, q_gt, v_gt, update_norms=update_norms, amp=opts.amp_dtype)
        dq = (q[:, sel, :] - q_gt[:, sel, :]) / q_scale
        dv = (v[:, sel, :] - v_gt[:, sel, :]) * (train_ds.dt / q_scale)
        return q, v, loss_total + dq.pow(2).mean() + 0.5 * dv.pow(2).mean()

    t_once = time.perf_counter()
    advance = compiled(rollout_step, model) if opts.compile else rollout_step

    def train_step(e_idx, t_idx):
        """One training step on the windows that start at frames ``t_idx`` of episodes ``e_idx``; returns its loss."""
        q = train_ds.q[e_idx, t_idx]
        v = train_ds.v[e_idx, t_idx]
        loss_total = torch.zeros((), device=device)
        if opts.compile:  # one graph for all rollout steps: the first differs in the normalizer's update and in inputs without gradients
            model.update_norms(q, v, train_ds.cond[e_idx, t_idx])
            for x in (q, v, loss_total):
                x.requires_grad_()
        for k in range(1, window + 1):
            q, v, loss_total = advance(q, v, loss_total, e_idx, t_idx + k - 1, t_idx + k, k == 1 and not opts.compile)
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

    for step in range(1, steps + 1):
        model.train()
        e_idx = torch.randint(0, train_ds.n_episodes, (batch,), device=device)
        t_idx = torch.randint(1, max_start + 1, (batch,), device=device)
        loss = train_step(e_idx, t_idx)
        sched.step()
        marks.after_step(
            step,
            t0 + val_s + test_s,
            lambda: {"val": evaluate_open_loop(model, val_ds, q_scale), "test": evaluate_open_loop(model, test_ds, q_scale)},
        )

        if step % eval_every == 0 or step == steps:
            if log_test_every_eval:
                t_eval = synced_clock(device)
                train_s = t_eval - t0 - val_s - test_s - marks.seconds
            val_m = evaluate_open_loop(model, val_ds, q_scale)
            metric_val = val_m[select_key]
            val_curve.append(metric_val)
            history.append({"step": step, "train_loss": round(float(loss.item()), 6), "val": val_m})
            if log_test_every_eval:
                # Test metrics at every evaluation, for equal-steps readings; never used for selection or stopping. Clocks: train_s,
                # the seconds of training before this evaluation (evaluations excluded; bookkeeping between evaluations counts as
                # training); val_s and test_s, the seconds of validation and test evaluations so far, this one included. A run
                # without the flag has spent about train_s + val_s at this point.
                t_test = synced_clock(device)
                val_s += t_test - t_eval
                history[-1]["test"] = evaluate_open_loop(model, test_ds, q_scale)
                test_s += synced_clock(device) - t_test
                history[-1].update(train_s=round(train_s, 3), val_s=round(val_s, 3), test_s=round(test_s, 3))
            if metric_val < best_val:
                best_val = metric_val
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if plateaued(val_curve, patience, min_gain):
                stop_reason = "plateau"
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = evaluate_open_loop(model, test_ds, q_scale)
    hand_m = evaluate_hand_full_rollout(model, test_ds)
    tp = measure_throughput(model, test_ds, batch_sizes=(1, 64) if device.type == "cpu" else (1, 64, 512))
    elapsed = time.perf_counter() - t0
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else None
    peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if device.type == "cuda" else None

    summary = {
        "scene": train_ds.scene,
        "net": net,
        "size": size,
        "layers": layers if net == "rigidformer" else 3,
        "heads": heads if net == "rigidformer" else None,
        "use_token_id": use_token_id if net == "rigidformer" else None,
        "floor_y": floor_y,
        "floor_delta": floor_delta if floor_y is not None else None,
        "floor_mode": floor_mode if floor_y is not None else None,
        "params": count_parameters(model),
        "seed": seed,
        "steps_run": history[-1]["step"] if history else 0,
        "max_steps": steps,
        "patience": patience,
        "min_gain": min_gain,
        "stop_reason": stop_reason,
        "batch": batch,
        "window": window,
        "lr": lr,
        "best_step": best_step,
        "best_val_metric": {select_key: best_val},
        "test": test_m,
        "hand_rollout": hand_m,
        "throughput": tp,
        "cuda_visible_devices": cuda_card,
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_res_mib,
        "train_seconds": round(elapsed, 2),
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
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--use-token-id", action="store_true")
    ap.add_argument(
        "--floor-y",
        type=float,
        default=None,
        help="If set, append live non-affine IPC floor-proximity exp(-max(h, 0) / floor_delta) to every token.",
    )
    ap.add_argument("--floor-delta", type=float, default=0.10, help="Decay length scale delta (m) for --floor-y.")
    ap.add_argument(
        "--floor-mode",
        choices=("exp_min_y", "exp_y"),
        default="exp_min_y",
        help="Clearance definition: 'exp_min_y' (lowest of 8 cube corners, 27-D tokens) or 'exp_y' (centroid y).",
    )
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
    s = train_one(
        a.data_dir,
        a.out_dir,
        net=a.net,
        size=a.size,
        steps=a.steps,
        patience=a.patience,
        min_gain=a.min_gain,
        batch=a.batch,
        window=a.window,
        lr=a.lr,
        seed=a.seed,
        eval_every=a.eval_every,
        layers=a.layers,
        heads=a.heads,
        use_token_id=a.use_token_id,
        floor_y=a.floor_y,
        floor_delta=a.floor_delta,
        floor_mode=a.floor_mode,
        log_test_every_eval=a.log_test_every_eval,
        eval_at_seconds=a.eval_at_seconds,
        eval_at_pair=a.eval_at_pair,
        opts=step_options(a),
        device_str=a.device,
    )
    print(
        f"{s['scene']} {s['net']}(size={s['size']}, params={s['params']:,}, seed={s['seed']}): "
        f"stop={s['stop_reason']}@{s['steps_run']} best={s['best_step']} test={s['test']} time={s['train_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
