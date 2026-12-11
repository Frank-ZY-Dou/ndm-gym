"""benchmarks/xhand_tracking/nablapo/warp_eval.py: an actor file in the layout of NablaPO's trainer read back, and the torch forward
against the network written out in numpy from NablaPO's definition (input normaliser clipped at 10, ln1p before SiLU, tanh). No GPU, no data."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("dexhand_warp_eval", Path(__file__).parent.parent / "benchmarks" / "xhand_tracking" / "nablapo" / "warp_eval.py")
warp_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(warp_eval)


def write_actor(path, sizes, rng, norm=True):
    arrays = {}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layer = [rng.standard_normal((a, b)) / np.sqrt(a), 0.1 * rng.standard_normal(b)]
        if i < len(sizes) - 2:
            layer += [1 + 0.1 * rng.standard_normal(b), 0.1 * rng.standard_normal(b)]
        for j, x in enumerate(layer):
            arrays[f"actor/['net'][{i}][{j}]"] = x.astype(np.float32)
    if norm:
        arrays["actor/['obs_norm'][0]"] = rng.standard_normal(sizes[0]).astype(np.float32)
        arrays["actor/['obs_norm'][1]"] = rng.uniform(0.5, 2.0, sizes[0]).astype(np.float32)
    np.savez(path, __meta__=np.frombuffer(b"{}", np.uint8), **arrays)
    return arrays


def reference(arrays, sizes, x, eps):
    if "actor/['obs_norm'][0]" in arrays:
        x = np.clip((x - arrays["actor/['obs_norm'][0]"]) / np.sqrt(arrays["actor/['obs_norm'][1]"] + eps), -10, 10)
    n = len(sizes) - 1
    for i in range(n):
        g = lambda j: arrays[f"actor/['net'][{i}][{j}]"].astype(np.float64)  # noqa: E731
        x = x @ g(0) + g(1)
        if i < n - 1:
            mu = x.mean(-1, keepdims=True)
            var = np.maximum((x**2).mean(-1, keepdims=True) - mu**2, 0)
            x = (x - mu) / np.sqrt(var + 1e-5) * g(2) + g(3)
            x = x / (1 + np.exp(-x))
    return np.tanh(x)


@pytest.mark.parametrize("norm", [True, False])
def test_actor_file_and_forward(tmp_path, norm):
    rng = np.random.default_rng(0)
    sizes = [23, 32, 16, 5]
    arrays = write_actor(tmp_path / "actor_000010.npz", sizes, rng, norm)
    layers, obs_norm = warp_eval.read_actor(tmp_path / "actor_000010.npz")
    assert [tuple(a.shape for a in layer) for layer in layers] == [((23, 32), (32,), (32,), (32,)), ((32, 16), (16,), (16,), (16,)), ((16, 5), (5,))]
    assert (obs_norm is not None) == norm
    x = (30 * rng.standard_normal((7, 23))).astype(np.float32)  # some inputs beyond the clip
    t = lambda a: torch.as_tensor(a)  # noqa: E731
    y = warp_eval.forward([tuple(t(a) for a in layer) for layer in layers], None if obs_norm is None else tuple(t(a) for a in obs_norm), t(x),
                          input_norm_eps=1e-5).numpy()  # fmt: skip
    np.testing.assert_allclose(y, reference(arrays, sizes, x.astype(np.float64), 1e-5), atol=2e-5)


def test_refusals(tmp_path):
    np.savez(tmp_path / "actor_000001.npz", **{"actor/['enc'][0][0]": np.zeros((2, 2), np.float32)})
    with pytest.raises(ValueError, match="not of an mlp actor"):
        warp_eval.read_actor(tmp_path / "actor_000001.npz")
    with pytest.raises(ValueError, match="only silu"):
        warp_eval.forward([], None, torch.zeros(1, 2), activation="elu")
    with pytest.raises(FileNotFoundError):
        warp_eval.last_update(tmp_path / "none")
    (tmp_path / "run" / "ckpt").mkdir(parents=True)
    for u in (0, 250, 2695):
        (tmp_path / "run" / "ckpt" / f"actor_{u:06d}.npz").write_bytes(b"")
    (tmp_path / "run" / "ckpt" / "full_002695.npz").write_bytes(b"")
    assert warp_eval.last_update(tmp_path / "run") == 2695
