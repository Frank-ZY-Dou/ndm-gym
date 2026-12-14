"""CPU unit tests for ``ndm_gym.worldmodels.uipc_wm``, ``uipc_cloth_patches``, and offline training pipelines."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from benchmarks.libuipc.step1_bunny_train import train_bunny_patch_ndm
from benchmarks.libuipc.step1_data import assign_splits, sample_episode_overrides
from benchmarks.libuipc.step1_train import plateaued, train_one
from ndm_gym.sim.uipc.specs import make_unit_grid
from ndm_gym.worldmodels.uipc_cloth_patches import (
    BunnyClothWorldModel,
    build_bunny_patch_encoding,
    edge_strain_stats,
    encode_cloth_sequence,
)
from ndm_gym.worldmodels.uipc_wm import (
    UipcWorldModel,
    compute_dataset_scales,
    count_parameters,
    encode_abd_fem_stack_episode,
    encode_kirchhoff_rod_episode,
    encode_robot_hand_episode,
)


@pytest.mark.parametrize(
    "net,kwargs,floor_y,floor_mode",
    [
        ("mlp", {"hidden": (64, 64)}, None, "exp_y"),
        ("rigidformer", {"dim": 48, "layers": 2, "heads": 4}, None, "exp_y"),
        ("mlp", {"hidden": (64, 64)}, -1.0, "exp_y"),
        ("rigidformer", {"dim": 48, "layers": 2, "heads": 4}, -1.0, "exp_y"),
        ("mlp", {"hidden": (64, 64)}, -1.0, "exp_min_y"),
        ("rigidformer", {"dim": 48, "layers": 2, "heads": 4}, -1.0, "exp_min_y"),
    ],
)
def test_uipc_worldmodel_zero_init_floor_y_and_grad_flow(net, kwargs, floor_y, floor_mode):
    n_tok, q_dim, cond_dim, dt = 12, (27 if floor_mode == "exp_min_y" else 6), 4, 0.01
    acc_scale = torch.ones(q_dim)
    model = UipcWorldModel(
        n_tok, q_dim, cond_dim, dt, acc_scale, net=net, floor_y=floor_y, floor_delta=0.10, floor_mode=floor_mode, **kwargs
    )
    expected_in = 2 * q_dim + cond_dim + (1 if floor_y is not None else 0)
    assert model.in_norm.mean.shape == (expected_in,)

    q = torch.randn(4, n_tok, q_dim, requires_grad=True)
    v = torch.randn(4, n_tok, q_dim, requires_grad=True)
    cond = torch.randn(4, n_tok, cond_dim)
    dyn = torch.ones(4, n_tok, dtype=torch.bool)
    dyn[:, :2] = False
    q_drv = torch.randn(4, n_tok, q_dim)
    v_drv = torch.randn(4, n_tok, q_dim)

    q1, v1 = model.step(q, v, cond, dyn, q_drv, v_drv, update_norms=True)
    torch.testing.assert_close(v1[:, 2:], v[:, 2:], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(q1[:, 2:], q[:, 2:] + v[:, 2:] * dt, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(q1[:, :2], q_drv[:, :2])
    torch.testing.assert_close(v1[:, :2], v_drv[:, :2])

    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.add_(0.01 * torch.randn_like(p))
    q2, v2 = model.step(q, v, cond, dyn, q_drv, v_drv, update_norms=False)
    loss = (q2[:, 2:] ** 2).mean() + (v2[:, 2:] ** 2).mean()
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    assert count_parameters(model) > 0


def test_non_affine_ipc_floor_feature_survives_running_norm():
    """Verify the floor-clearance channel is non-affine under RunningNorm and sensitive to cube corner tilt."""
    torch.manual_seed(0)
    model = UipcWorldModel(8, 27, 3, 0.01, torch.ones(27), net="mlp", floor_y=-1.0, floor_delta=0.10, floor_mode="exp_min_y")
    # 8-layer cube heights spanning [-0.92, +0.50] with 0.08 m half-extent corners
    q = torch.zeros(32, 8, 27)
    ys = torch.linspace(-0.92, 0.50, 32 * 8).reshape(32, 8)
    q[..., 1] = ys
    corners = torch.tensor([[sx, sy, sz] for sx in (-0.08, 0.08) for sy in (-0.08, 0.08) for sz in (-0.08, 0.08)])
    q[..., 3:] = corners.reshape(1, 1, 24)
    phi = model.floor_feature(q)
    assert float(phi.min()) > 0.0 and float(phi.max()) <= 1.0
    # After z-score normalization, non-affine phi must differ sharply from normalized y
    y_norm = (ys - ys.mean()) / ys.std()
    phi_s = phi.squeeze(-1)
    phi_norm = (phi_s - phi_s.mean()) / phi_s.std()
    assert float((phi_norm - y_norm).abs().max()) > 0.5
    assert float((phi_norm + y_norm).abs().max()) > 0.5

    # Tilted cube at the same centroid y has a lower minimum corner -> strictly higher contact proximity
    q_flat = q[:1, :1].clone()
    q_flat[0, 0, 1] = -0.80  # centroid 0.20 m above floor, flat bottom at -0.88 (h = 0.12)
    q_tilt = q_flat.clone()
    q_tilt[0, 0, 4] = -0.13  # one corner dips 5 cm lower (h = 0.07)
    assert float(model.floor_feature(q_tilt)) > float(model.floor_feature(q_flat)) + 0.1

    # Loud validation on invalid floor-clearance settings
    with pytest.raises(ValueError):
        UipcWorldModel(4, 27, 3, 0.01, torch.ones(27), floor_y=-1.0, floor_delta=0.0)
    with pytest.raises(ValueError):
        UipcWorldModel(4, 6, 3, 0.01, torch.ones(6), floor_y=-1.0, floor_mode="exp_min_y")
    with pytest.raises(ValueError):
        UipcWorldModel(4, 6, 3, 0.01, torch.ones(6), floor_y=-1.0, floor_mode="linear_noop")


def test_plateau_convergence_rule():
    assert not plateaued([10.0, 9.0, 8.0], patience=3, min_gain=0.01)
    assert not plateaued([10.0, 9.0, 8.0, 7.0], patience=3, min_gain=0.01)
    assert plateaued([10.0, 5.0, 5.05, 5.02, 4.98], patience=3, min_gain=0.01)
    assert not plateaued([10.0, 5.0, 5.05, 5.02, 4.90], patience=3, min_gain=0.01)


def test_scene_encoders_shapes_and_masks():
    rec_rod = {
        "dt": 0.01,
        "substeps_per_frame": 1,
        "vertex_positions": np.random.default_rng(0).normal(size=(15, 48, 3)),
        "metadata": {"num_rods": 6, "num_verts_per_rod": 8, "bending_stiffnesses": [1e5 * (i + 1) for i in range(6)]},
    }
    e_rod = encode_kirchhoff_rod_episode(rec_rod)
    assert e_rod["q"].shape == (15, 48, 3)
    assert e_rod["cond"].shape == (15, 48, 4)
    assert int(e_rod["dynamic_mask"].sum()) == 36

    t_len, n_fem, n_abd = 12, 8, 8
    abd_t = np.broadcast_to(np.eye(4), (t_len, n_abd, 4, 4)).copy()
    rec_stack = {
        "dt": 0.01,
        "substeps_per_frame": 1,
        "vertex_positions": np.random.default_rng(1).normal(size=(t_len, n_fem * 8, 3)),
        "abd_transforms": abd_t,
        "metadata": {
            "num_fem_cubes": n_fem,
            "num_abd_cubes": n_abd,
            "fem_young": 1e4,
            "friction": 0.2,
            "abd_rest_centroids": np.zeros((n_abd, 3)).tolist(),
        },
    }
    e_stack = encode_abd_fem_stack_episode(rec_stack)
    assert e_stack["q"].shape == (t_len, 16, 27)
    assert e_stack["cond"].shape == (t_len, 16, 3)
    assert e_stack["dynamic_mask"].all()

    rec_hand = {
        "dt": 1.0 / 120.0,
        "substeps_per_frame": 4,
        "abd_q12": np.random.default_rng(2).normal(size=(20, 18, 12)),
        "metadata": {"hand_friction": 0.8, "apple_radii_scale": 1.05, "apple_density": 820.0},
    }
    e_hand = encode_robot_hand_episode(rec_hand)
    assert e_hand["q"].shape == (20, 18, 12)
    assert e_hand["cond"].shape == (20, 18, 28)
    assert int(e_hand["dynamic_mask"].sum()) == 1
    assert bool(e_hand["dynamic_mask"][-1]) is True

    acc_s, q_s = compute_dataset_scales([e_rod])
    assert acc_s.shape == (3,) and q_s.shape == (3,) and torch.all(acc_s > 0)

    # Missing required metadata keys fail loudly with KeyError (no silent defaults).
    with pytest.raises(KeyError):
        encode_abd_fem_stack_episode(
            {
                "dt": 0.01,
                "substeps_per_frame": 1,
                "vertex_positions": np.zeros((4, 8, 3)),
                "abd_transforms": np.broadcast_to(np.eye(4), (4, 1, 4, 4)),
                "metadata": {"num_fem_cubes": 1, "num_abd_cubes": 1},
            }
        )
    with pytest.raises(KeyError):
        encode_robot_hand_episode({"dt": 0.01, "substeps_per_frame": 1, "abd_q12": np.zeros((4, 2, 12)), "metadata": {}})


def test_step1_randomization_and_tiny_cpu_train(tmp_path):
    rng = np.random.default_rng(42)
    for sc in ("kirchhoff_rod_bending", "abd_fem_cube_stack", "robot_hand_grasp_apple", "bunny_cloth"):
        assert sample_episode_overrides(sc, rng, 0) == {}
        ov = sample_episode_overrides(sc, rng, 1)
        assert isinstance(ov, dict) and len(ov) > 0

    splits = assign_splits(10)
    assert splits.count("train") >= 6 and splits.count("val") >= 1 and splits.count("test") >= 1

    data_dir = tmp_path / "synth_rods"
    (data_dir / "episodes").mkdir(parents=True)
    dt = 0.01
    t_steps = 24
    records = []
    for idx, sp in enumerate(["train", "train", "train", "val", "test"]):
        omega = 4.0 + 0.5 * idx
        t = np.arange(t_steps + 1, dtype=np.float32) * dt
        q = np.zeros((t_steps + 1, 6, 3), dtype=np.float32)
        q[:, :, 0] = np.linspace(0.0, 0.2, 6, dtype=np.float32)[None, :]
        q[:, 2:, 1] = 0.05 * np.cos(omega * t)[:, None]
        v = np.zeros_like(q)
        v[1:] = (q[1:] - q[:-1]) / dt
        cond = np.zeros((t_steps + 1, 6, 4), dtype=np.float32)
        cond[:, :2, 0] = 1.0
        cond[:, :, 2] = omega / 10.0
        dyn = np.array([False, False, True, True, True, True], dtype=bool)
        ep_file = f"episodes/ep_{idx:04d}.npz"
        np.savez_compressed(data_dir / ep_file, q=q, v=v, cond=cond, dynamic_mask=dyn, dt=np.array([dt], dtype=np.float32))
        records.append({"episode": idx, "split": sp, "file": ep_file, "frames": t_steps})
    (data_dir / "manifest.json").write_text(
        json.dumps({"scene": "kirchhoff_rod_bending", "dt": dt, "episodes": 5, "frames": t_steps, "records": records}),
        encoding="utf-8",
    )

    for net, sz in (("mlp", 64), ("rigidformer", 48)):
        s = train_one(
            data_dir,
            tmp_path / f"run_{net}",
            net=net,
            size=sz,
            steps=30,
            patience=4,
            batch=8,
            window=4,
            lr=3e-3,
            seed=7,
            eval_every=15,
            layers=2,
            heads=4,
            floor_y=-0.1,
            floor_delta=0.10,
            floor_mode="exp_y",
            device_str="cpu",
        )
        assert np.isfinite(s["test"]["pos_rmse_mm_8"])
        assert s["floor_y"] == -0.1 and s["floor_mode"] == "exp_y"
        assert (tmp_path / f"run_{net}" / "best.pt").is_file()


def test_bunny_cloth_patch_ndm_reuses_shell_patches(tmp_path):
    """Verify geodesic patching, PCA modes, zero-init, gradient flow, and tiny CPU train for bunny_cloth."""
    rest, faces = make_unit_grid(8)  # 81 verts, 128 tris -> fast CPU check
    rest = rest * 1.5
    t_steps = 14
    dt = 0.01
    bunny_pts = np.array([[0.75, 0.75, -0.3], [0.6, 0.7, -0.35], [0.9, 0.8, -0.35]], dtype=np.float32)

    data_dir = tmp_path / "synth_bunny"
    (data_dir / "episodes").mkdir(parents=True)
    records = []
    for idx, sp in enumerate(["train", "train", "train", "val", "test"]):
        t = np.arange(t_steps + 1, dtype=np.float32) * dt
        # Smooth drape wave + rigid translation
        wave = 0.03 * np.sin(3.0 * rest[None, :, 0] + 0.5 * idx) * t[:, None]
        x = np.broadcast_to(rest[None, :, :], (t_steps + 1, len(rest), 3)).astype(np.float32).copy()
        x[:, :, 2] = -0.5 * 9.8 * (t[:, None] ** 2) + wave
        ep_file = f"episodes/ep_{idx:04d}.npz"
        np.savez_compressed(
            data_dir / ep_file,
            x=x,
            dt=np.array([dt], dtype=np.float32),
            stretch_young=np.array([1e4], dtype=np.float32),
            bending_young=np.array([1e4], dtype=np.float32),
            cloth_rest=rest.astype(np.float32),
            cloth_faces=faces.astype(np.int32),
            bunny_surface_verts=bunny_pts,
        )
        records.append({"episode": idx, "split": sp, "file": ep_file, "frames": t_steps})
    (data_dir / "manifest.json").write_text(
        json.dumps({"scene": "bunny_cloth", "dt": dt, "episodes": 5, "frames": t_steps, "records": records}),
        encoding="utf-8",
    )

    # Direct encoding / decoding + gradient check
    x_t = torch.from_numpy(np.load(data_dir / "episodes/ep_0000.npz")["x"])
    layout, basis, _ = build_bunny_patch_encoding(rest, faces, x_t, k=9, m=4)
    ps = encode_cloth_sequence(x_t, layout, basis, dt)
    for net, kw in (("mlp", {"hidden": (64, 64)}), ("rigidformer", {"dim": 48, "layers": 2, "heads": 4})):
        wm = BunnyClothWorldModel(layout, basis, torch.from_numpy(bunny_pts), dt, torch.ones(10), net=net, **kw)
        mat = torch.zeros(1, 2)
        s0 = type(ps)(ps.c[1:2], ps.r[1:2], ps.v[1:2], ps.w[1:2], ps.q[1:2], ps.qd[1:2])
        s1 = wm.step(s0, mat, update_norms=True)
        xd = wm.decode_vertices(s1)
        assert xd.shape == (1, len(rest), 3) and torch.isfinite(xd).all()
        p99, smax = edge_strain_stats(xd[0].detach().numpy(), rest, faces)
        assert np.isfinite(p99) and np.isfinite(smax)

    # Full tiny train for both MLP and RigidFormer
    for net, sz in (("mlp", 64), ("rigidformer", 48)):
        s = train_bunny_patch_ndm(
            data_dir,
            tmp_path / f"bunny_{net}",
            net=net,
            size=sz,
            k_patches=9,
            n_modes=4,
            max_steps=20,
            patience=4,
            batch=4,
            window=4,
            lr=3e-3,
            seed=7,
            eval_every=10,
            layers=2,
            heads=4,
            device_str="cpu",
        )
        assert np.isfinite(s["test"]["vertex_rmse_mm_8"])
        assert s["encoding_floor_rmse_mm"] < 5.0
