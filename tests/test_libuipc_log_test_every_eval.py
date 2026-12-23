"""``--log-test-every-eval`` in ``benchmarks/libuipc/step1_train.py`` and ``step1_bunny_train.py`` (CPU, made-up episodes).

Off, a run writes nothing new. On, it trains identically: the same weights, validation curve, plateau stop, and torch and NumPy random states
after training; it adds per-evaluation test metrics and the clocks ``train_s``, ``val_s`` and ``test_s``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.libuipc import step1_bunny_train as bunny, step1_train as train

LOGGED_KEYS = {"step", "train_loss", "val", "test", "train_s", "val_s", "test_s"}
PLATEAU = {"patience": 2, "min_gain": 0.05, "eval_every": 10}  # fires within a few hundred steps on these episodes


def token_dataset(tmp: Path, n_eps: int = 10, t_len: int = 41, n_tok: int = 4) -> Path:
    """Smooth made-up 3-D token trajectories in step1_data.py's layout (6 train, 2 val, 2 test episodes)."""
    rng = np.random.default_rng(0)
    d = tmp / "data"
    (d / "episodes").mkdir(parents=True)
    dt = 0.01
    t = np.arange(t_len, dtype=np.float64)[:, None, None] * dt
    records = []
    for i in range(n_eps):
        amp, w, ph = rng.uniform(0.05, 0.2, (1, n_tok, 3)), rng.uniform(2.0, 6.0, (1, n_tok, 3)), rng.uniform(0, 6.28, (1, n_tok, 3))
        q = (amp * np.sin(w * t + ph)).astype(np.float32)
        v = np.zeros_like(q)
        v[1:] = (q[1:] - q[:-1]) / dt
        cond = np.broadcast_to(rng.uniform(-1, 1, (1, n_tok, 1)), (t_len, n_tok, 1)).astype(np.float32)
        np.savez(d / "episodes" / f"ep_{i:04d}.npz", q=q, v=v, cond=cond, dynamic_mask=np.ones(n_tok, bool))
        split = "train" if i < 6 else ("val" if i < 8 else "test")
        records.append({"episode": i, "split": split, "file": f"episodes/ep_{i:04d}.npz", "frames": t_len - 1, "mean_ms": 1.0})
    (d / "manifest.json").write_text(json.dumps({"scene": "kirchhoff_rod_bending", "dt": dt, "records": records}), encoding="utf-8")
    return d


def cloth_dataset(tmp: Path, n_eps: int = 8, t_len: int = 41, res: int = 20, seed: int = 4) -> Path:
    """A made-up 20 x 20 cloth waving above a few fixed points, in step1_data.py's bunny_cloth layout (6/1/1 episodes)."""
    rng = np.random.default_rng(seed)
    d = tmp / "cloth"
    (d / "episodes").mkdir(parents=True)
    g = np.linspace(-0.5, 0.5, res)
    gx, gz = np.meshgrid(g, g, indexing="ij")
    rest = np.stack([gx.ravel(), np.zeros(res * res), gz.ravel()], axis=-1)
    faces = []
    for i in range(res - 1):
        for j in range(res - 1):
            a, b, c, e = i * res + j, i * res + j + 1, (i + 1) * res + j, (i + 1) * res + j + 1
            faces += [[a, b, c], [b, e, c]]
    faces = np.asarray(faces, dtype=np.int32)
    bunny_pts = rng.uniform(-0.3, 0.3, (50, 3)) - np.array([0.0, 0.5, 0.0])
    t = np.arange(t_len)[:, None] * 0.01
    records = []
    for i in range(n_eps):
        k, w, ph = rng.uniform(2.0, 4.0), rng.uniform(3.0, 6.0), rng.uniform(0.0, 6.28)
        x = np.repeat(rest[None], t_len, axis=0)
        x[:, :, 1] = 0.05 * np.sin(k * rest[None, :, 0] + w * t + ph) - 0.2 * t
        np.savez(
            d / "episodes" / f"ep_{i:04d}.npz",
            x=x.astype(np.float32),
            cloth_rest=rest,
            cloth_faces=faces,
            bunny_surface_verts=bunny_pts,
            stretch_young=np.float64(10 ** rng.uniform(3.5, 4.5)),
            bending_young=np.float64(10 ** rng.uniform(3.5, 4.5)),
        )
        split = "train" if i < 6 else ("val" if i < 7 else "test")
        records.append({"episode": i, "split": split, "file": f"episodes/ep_{i:04d}.npz", "frames": t_len - 1, "mean_ms": 1.0})
    (d / "manifest.json").write_text(json.dumps({"scene": "bunny_cloth", "dt": 0.01, "records": records}), encoding="utf-8")
    return d


def _run(kind: str, data: Path, out: Path, net: str, flag: bool) -> dict:
    """Train once and return the summary with the weights kept and the random states right after training."""
    kw = {"net": net, "size": 32, "window": 4, "seed": 7, "device_str": "cpu", "log_test_every_eval": flag} | PLATEAU
    kw |= {"layers": 2, "heads": 4} if net == "rigidformer" else {}
    if kind == "token":
        s = train.train_one(data, out, steps=300, batch=8, **kw)
    else:
        s = bunny.train_bunny_patch_ndm(data, out, k_patches=8, n_modes=3, max_steps=200, batch=4, **kw)
    s["_torch_rng"] = torch.get_rng_state().clone()
    s["_numpy_rng"] = np.random.get_state()[1].copy()
    s["_weights"] = torch.load(out / "best.pt", weights_only=False)["model"]
    return s


@pytest.mark.parametrize("kind, net", [("token", "mlp"), ("cloth", "rigidformer")])
def test_flag_off_adds_nothing_and_flag_on_trains_identically(tmp_path, kind, net):
    torch.set_num_threads(1)
    data = (token_dataset if kind == "token" else cloth_dataset)(tmp_path)
    off = _run(kind, data, tmp_path / "off", net, False)
    on = _run(kind, data, tmp_path / "on", net, True)
    # The plateau rule fires before the maximum number of steps and keeps an earlier checkpoint, in both runs alike.
    assert off["stop_reason"] == on["stop_reason"] == "plateau"
    assert off["best_step"] == on["best_step"] < on["steps_run"] == off["steps_run"]
    assert "log_test_every_eval" not in off and on["log_test_every_eval"] is True
    assert all(set(h) == {"step", "train_loss", "val"} for h in off["history"])
    assert [(h["step"], h["train_loss"], h["val"]) for h in off["history"]] == [(h["step"], h["train_loss"], h["val"]) for h in on["history"]]
    assert off["test"] == on["test"]
    assert torch.equal(off["_torch_rng"], on["_torch_rng"]) and np.array_equal(off["_numpy_rng"], on["_numpy_rng"])
    w_off, w_on = off["_weights"], on["_weights"]
    assert w_off.keys() == w_on.keys() and all(torch.equal(w_off[k], w_on[k]) for k in w_off)
    assert all(set(h) == LOGGED_KEYS for h in on["history"])
    tr, vs, ts = ([h[k] for h in on["history"]] for k in ("train_s", "val_s", "test_s"))
    assert tr == sorted(tr) and all(b > a for a, b in zip(vs, vs[1:])) and all(b > a for a, b in zip(ts, ts[1:])) and vs[0] > 0 and ts[0] > 0
    best = [h["step"] for h in on["history"]].index(on["best_step"])
    assert on["history"][best]["test"] == on["test"]  # the same weights evaluated on the same windows


def test_the_flag_is_off_by_default():
    for mod in (train, bunny):
        base = ["--data-dir", "d", "--out-dir", "o", "--net", "mlp", "--size", "8"]
        assert mod.parse_args(base).log_test_every_eval is False and mod.parse_args([*base, "--log-test-every-eval"]).log_test_every_eval is True
