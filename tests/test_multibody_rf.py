"""Unit tests for MultiBodyRigidFormer symmetries, C^1 cutoff, superposition, and the multi-body contact benchmark."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.multibody_contact import mj_scenes as mjs
from benchmarks.multibody_contact import train_and_eval as te
from benchmarks.multibody_contact.mj_scenes import (
    ClutterPushEnv,
    _max_penetration,
    collect_clutter_push_episode,
    collect_domino_cascade_episode,
    collect_rigid_pile_episode,
)
from benchmarks.multibody_contact.train_and_eval import (
    REPORTABLE_SEED_MIN,
    SimDynamicsModel,
    _require_single_cuda_device,
    _validate_disjoint_seed_ranges,
    _validate_reportable_seed_gate,
    build_fair_model,
    eval_clutter_push_mpc,
    eval_open_loop,
    mcnemar_exact_p,
    paired_bootstrap_diff_ci95,
    parse_args,
    probe_trained_cutoff,
    run_benchmark,
    stack_episodes,
    train_world_model,
    wilson_ci_95,
)
from ndm_gym.worldmodels.multibody_rf import GeometricContactBlock, MultiBodyWorldModel


@pytest.fixture(autouse=True)
def _forbid_reportable_seeds_in_tests():
    """Fence all scene collectors and MPC env resets so a gate regression fails before simulating seed >= 13000."""
    orig_dom = mjs.collect_domino_cascade_episode
    orig_pile = mjs.collect_rigid_pile_episode
    orig_clutter = mjs.collect_clutter_push_episode
    orig_scene = te.collect_scene_episodes
    orig_reset = ClutterPushEnv.reset

    def _guard_seed(fn, seed, *args, **kwargs):
        if int(seed) >= REPORTABLE_SEED_MIN:
            raise AssertionError(f"Seed fence triggered: {fn.__name__} received reportable seed {seed} >= {REPORTABLE_SEED_MIN}")
        return fn(seed, *args, **kwargs)

    def _guard_scene(scene, n_episodes, *args, seed_offset, **kwargs):
        if int(n_episodes) > 0 and int(seed_offset) + int(n_episodes) > REPORTABLE_SEED_MIN:
            raise AssertionError(
                f"Seed fence triggered: collect_scene_episodes({scene!r}) requested [{seed_offset}, {seed_offset + n_episodes}) "
                f"entering >= {REPORTABLE_SEED_MIN}"
            )
        return orig_scene(scene, n_episodes, *args, seed_offset=seed_offset, **kwargs)

    def _guard_reset(self, seed, *args, **kwargs):
        if int(seed) >= REPORTABLE_SEED_MIN:
            raise AssertionError(f"Seed fence triggered: ClutterPushEnv.reset received reportable seed {seed} >= {REPORTABLE_SEED_MIN}")
        return orig_reset(self, seed, *args, **kwargs)

    with pytest.MonkeyPatch.context() as fence_mp:
        mod = sys.modules[__name__]
        for target_mod in (mjs, te, mod):
            fence_mp.setattr(target_mod, "collect_domino_cascade_episode", lambda seed, *a, **kw: _guard_seed(orig_dom, seed, *a, **kw))
            fence_mp.setattr(target_mod, "collect_rigid_pile_episode", lambda seed, *a, **kw: _guard_seed(orig_pile, seed, *a, **kw))
            fence_mp.setattr(target_mod, "collect_clutter_push_episode", lambda seed, *a, **kw: _guard_seed(orig_clutter, seed, *a, **kw))
        fence_mp.setattr(te, "collect_scene_episodes", _guard_scene)
        fence_mp.setattr(ClutterPushEnv, "reset", _guard_reset)
        yield


def _randomize_model_heads(model: MultiBodyWorldModel, seed: int = 123) -> None:
    """Populate zero-initialized output/edge heads with deterministic non-zero weights to test exact symmetries."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "head" in name or "geo_enc" in name:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))


def test_multibody_rf_exact_permutation_and_translation_equivariance():
    torch.manual_seed(0)
    acc_scale = torch.ones(9)

    # 1. Exact 3-D translation + permutation equivariance (translation_mode="3d", no floor/walls)
    rf_3d = MultiBodyWorldModel(
        9, 5, 0.02, acc_scale, net="rigidformer", translation_mode="3d", floor_z=None, arena_half_xy=None, dim=64, layers=2, heads=4
    )
    _randomize_model_heads(rf_3d, seed=7)
    rf_3d.eval()

    q = torch.randn(3, 8, 9)
    v = torch.randn(3, 8, 9)
    c = torch.randn(3, 8, 5)
    acc_base = rf_3d.predict_acc(q, v, c)
    assert float(acc_base.detach().abs().max()) > 1e-3

    # Arbitrary 3-D translation of all tokens -> identical accelerations
    q_shift = q.clone()
    q_shift[..., :3] += torch.tensor([11.7, -6.3, 4.2])
    acc_shift = rf_3d.predict_acc(q_shift, v, c)
    torch.testing.assert_close(acc_shift, acc_base, atol=1e-5, rtol=1e-5)

    # Arbitrary token permutation -> identically permuted accelerations
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3])
    acc_perm = rf_3d.predict_acc(q[:, perm], v[:, perm], c[:, perm])
    torch.testing.assert_close(acc_perm, acc_base[:, perm], atol=1e-5, rtol=1e-5)

    # Exact contact locality & N-invariance: adding 4 distant bodies (> contact_radius=0.55 m) leaves existing bodies unchanged
    q_close = torch.randn(2, 5, 9) * 0.1
    v_close = torch.randn(2, 5, 9)
    c_close = torch.randn(2, 5, 5)
    acc_5 = rf_3d.predict_acc(q_close, v_close, c_close)
    q_far = torch.randn(2, 4, 9) * 0.1
    q_far[..., 0] += 5.0  # 5 m away >> contact_radius (0.55 m)
    acc_9 = rf_3d.predict_acc(
        torch.cat((q_close, q_far), dim=1),
        torch.cat((v_close, torch.randn(2, 4, 9)), dim=1),
        torch.cat((c_close, torch.randn(2, 4, 5)), dim=1),
    )
    torch.testing.assert_close(acc_9[:, :5], acc_5, atol=1e-5, rtol=1e-5)

    # 2. Horizontal XY translation + permutation equivariance with Z-up floor clearance (away from walls)
    rf_xy = MultiBodyWorldModel(
        9, 5, 0.02, acc_scale, net="rigidformer", translation_mode="xy", floor_z=0.0, arena_half_xy=None, dim=64, layers=2, heads=4
    )
    _randomize_model_heads(rf_xy, seed=11)
    rf_xy.eval()
    q_pos_z = q.clone()
    q_pos_z[..., 2] = q_pos_z[..., 2].abs() + 0.05
    acc_xy = rf_xy.predict_acc(q_pos_z, v, c)
    q_xy_shift = q_pos_z.clone()
    q_xy_shift[..., :2] += torch.tensor([-8.5, 13.1])
    torch.testing.assert_close(rf_xy.predict_acc(q_xy_shift, v, c), acc_xy, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rf_xy.predict_acc(q_pos_z[:, perm], v[:, perm], c[:, perm]), acc_xy[:, perm], atol=1e-5, rtol=1e-5)


def test_multibody_rf_c1_cutoff_continuity_and_zero_grad_beyond_rcut():
    """Catches a hard attention-mask jump and a step envelope; verifies finite gradients at w == 0."""
    torch.manual_seed(13)
    rf = MultiBodyWorldModel(
        9,
        5,
        0.02,
        torch.ones(9),
        net="rigidformer",
        translation_mode="3d",
        floor_z=None,
        arena_half_xy=None,
        dim=64,
        layers=2,
        heads=4,
        contact_radius=0.55,
    )
    _randomize_model_heads(rf, seed=29)
    rf.eval()

    r_cut = rf.net.contact_radius
    assert r_cut == pytest.approx(0.55)
    q_in = torch.zeros(1, 2, 9)
    q_in[0, 1, 0] = r_cut - 1e-5
    q_out = q_in.clone()
    q_out[0, 1, 0] = r_cut + 1e-5
    v = torch.randn(1, 2, 9)
    c = torch.randn(1, 2, 5)

    # Full model continuity across r_cut (both weighted softmax and edge-message paths)
    a_in = rf.predict_acc(q_in, v, c)
    a_out = rf.predict_acc(q_out, v, c)
    scale = float(a_out.detach().abs().max())
    assert scale > 1e-2
    assert float((a_in - a_out).detach().abs().max()) < 1e-4 * scale

    # Isolate edge-value envelope continuity alone (catches a step envelope even if attention were constant)
    rf_edge = MultiBodyWorldModel(
        9,
        5,
        0.02,
        torch.ones(9),
        net="rigidformer",
        translation_mode="3d",
        floor_z=None,
        arena_half_xy=None,
        dim=32,
        layers=1,
        heads=4,
        contact_radius=0.55,
    )
    _randomize_model_heads(rf_edge, seed=31)
    with torch.no_grad():
        rf_edge.net.blocks[0].qkvg.weight[2 * 32 : 3 * 32].zero_()  # zero value V so only edge_val contributes
    rf_edge.eval()
    ae_in = rf_edge.predict_acc(q_in, v, c)
    ae_out = rf_edge.predict_acc(q_out, v, c)
    ae_near = rf_edge.predict_acc(q_in * 0.3, v, c)
    assert float((ae_near - ae_out).detach().abs().max()) > 1e-3  # edge path is active inside r_cut
    assert float((ae_in - ae_out).detach().abs().max()) < 1e-5

    # C^1 radial slope |da0/dd| at r_cut - delta must decay proportionally to delta (a C^0 envelope stays O(1))
    torch.manual_seed(19)
    rf_c1 = MultiBodyWorldModel(
        9,
        5,
        0.02,
        torch.ones(9),
        net="rigidformer",
        translation_mode="xy",
        floor_z=0.0,
        arena_half_xy=None,
        dim=64,
        layers=2,
        heads=4,
        contact_radius=0.55,
    )
    _randomize_model_heads(rf_c1, seed=37)
    rf_c1.eval()
    g_c1 = torch.Generator().manual_seed(43)
    v_c1 = 0.2 * torch.randn(1, 2, 9, generator=g_c1)
    c_c1 = 0.2 * torch.randn(1, 2, 5, generator=g_c1)

    def radial_slope(delta: float) -> float:
        q_d = torch.zeros(1, 2, 9)
        q_d[0, :, 2] = 0.12
        q_d[0, 1, 0] = r_cut - delta
        q_d.requires_grad_(True)
        acc0 = rf_c1.predict_acc(q_d, v_c1, c_c1)[0, 0, :3]
        sq = 0.0
        for k in range(3):
            g_k = torch.autograd.grad(acc0[k], q_d, retain_graph=(k < 2))[0]
            sq += float(g_k[0, 1, 0]) ** 2
        return math.sqrt(sq)

    s_1e2, s_1e3, s_1e4 = radial_slope(1e-2), radial_slope(1e-3), radial_slope(1e-4)
    assert s_1e2 > 1e-4
    assert s_1e3 < 0.25 * s_1e2
    assert s_1e4 < 0.25 * s_1e3

    # finite gradients with neighbor at EXACT d == r_cut (u == 1.0 in fp32; catches softmax(l + log w) NaNs) and beyond
    for x1 in (r_cut, r_cut + 1e-3, r_cut + 0.5):
        q_edge = torch.zeros(1, 2, 9)
        q_edge[0, 1, 0] = x1
        q_edge.requires_grad_(True)
        rf.zero_grad(set_to_none=True)
        rf.train()
        loss = rf.predict_acc(q_edge, v, c).pow(2).sum()
        loss.backward()
        assert torch.isfinite(loss)
        assert q_edge.grad is not None and torch.isfinite(q_edge.grad).all()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in rf.parameters())


def test_multibody_rf_additive_impulse_superposition_and_rel_velocity():
    """Catches softmax-averaged edge messages and a zeroed relative velocity."""
    torch.manual_seed(17)
    # 1. Exact additive superposition: duplicating a contacting neighbor doubles the edge-value output
    blk = GeometricContactBlock(dim=32, n_heads=4, use_edge_values=True)
    with torch.no_grad():
        # Zero V projection and FFN so block output = x + proj((edge_msg) * sigmoid(g))
        blk.qkvg.weight[2 * 32 : 3 * 32].zero_()
        blk.w3.weight.zero_()
        blk.w3.bias.zero_()
    blk.eval()

    x0 = torch.randn(1, 1, 32)
    x_nbr = torch.randn(1, 1, 32)
    cos1 = torch.ones(1, 1, 2, 3)
    sin1 = torch.zeros(1, 1, 2, 3)
    cos2 = torch.ones(1, 1, 3, 3)
    sin2 = torch.zeros(1, 1, 3, 3)
    bias_val = torch.tensor(0.35)
    ev_single = torch.randn(1, 4, 1, 1, 8)
    env_w = torch.tensor(0.64)

    # 1 contacting neighbor (2 tokens: self=0, nbr=1)
    x_two = torch.cat((x0, x_nbr), dim=1)
    bias_two = torch.zeros(1, 4, 2, 2)
    bias_two[:, :, 0, 1] = bias_val
    ev_two = torch.zeros(1, 4, 2, 2, 8)
    ev_two[:, :, 0, 1, :] = ev_single[:, :, 0, 0, :]
    cw_two = torch.tensor([[[[1.0, float(env_w)], [float(env_w), 1.0]]]])
    ce_two = torch.tensor([[[[0.0, float(env_w)], [float(env_w), 0.0]]]])
    delta_one = blk(x_two, cos1, sin1, bias_two, ev_two, cw_two, ce_two)[0, 0] - x0[0, 0]

    # 2 identical contacting neighbors at the same pose (3 tokens: self=0, nbr=1, nbr=2)
    x_three = torch.cat((x0, x_nbr, x_nbr), dim=1)
    bias_three = torch.zeros(1, 4, 3, 3)
    bias_three[:, :, 0, 1] = bias_val
    bias_three[:, :, 0, 2] = bias_val
    ev_three = torch.zeros(1, 4, 3, 3, 8)
    ev_three[:, :, 0, 1, :] = ev_single[:, :, 0, 0, :]
    ev_three[:, :, 0, 2, :] = ev_single[:, :, 0, 0, :]
    cw_three = torch.tensor([[[[1.0, float(env_w), float(env_w)], [float(env_w), 1.0, 1.0], [float(env_w), 1.0, 1.0]]]])
    ce_three = torch.tensor([[[[0.0, float(env_w), float(env_w)], [float(env_w), 0.0, 1.0], [float(env_w), 1.0, 0.0]]]])
    delta_two = blk(x_three, cos2, sin2, bias_three, ev_three, cw_three, ce_three)[0, 0] - x0[0, 0]

    assert float(delta_one.detach().abs().max()) > 1e-3
    torch.testing.assert_close(delta_two, 2.0 * delta_one, atol=1e-5, rtol=1e-5)

    # 2. Pairwise relative-velocity sensitivity: holding tok_x and pos constant, changing vel changes output
    rf = MultiBodyWorldModel(
        9, 5, 0.02, torch.ones(9), net="rigidformer", translation_mode="3d", floor_z=None, arena_half_xy=None, dim=64, layers=2, heads=4
    )
    _randomize_model_heads(rf, seed=41)
    rf.eval()
    tok_x = torch.randn(2, 4, rf.net.embed.in_features)
    pos = torch.randn(2, 4, 3) * 0.12
    vel_a = torch.zeros(2, 4, 3)
    vel_b = torch.randn(2, 4, 3) * 2.0
    out_a = rf.net(tok_x, pos, vel_a)
    out_b = rf.net(tok_x, pos, vel_b)
    assert float((out_a - out_b).detach().abs().max()) > 1e-3


def test_multibody_rf_zero_shot_variable_n_and_mlp_loud_refusal():
    acc_scale = torch.ones(9)
    rf = MultiBodyWorldModel(9, 5, 0.02, acc_scale, net="rigidformer", translation_mode="xy", floor_z=0.0, dim=64, layers=2, heads=4)
    mlp = MultiBodyWorldModel(9, 5, 0.02, acc_scale, net="mlp", n_tokens=8, translation_mode="none", floor_z=0.0, hidden=(128, 128))
    _randomize_model_heads(rf, seed=5)
    rf.eval()
    mlp.eval()

    for n_tok in (4, 8, 20):
        q = torch.randn(2, n_tok, 9)
        v = torch.randn(2, n_tok, 9)
        c = torch.randn(2, n_tok, 5)
        dyn = torch.ones(2, n_tok, dtype=torch.bool)
        q1, v1 = rf.step(q, v, c, dyn)
        assert q1.shape == (2, n_tok, 9) and v1.shape == (2, n_tok, 9)
        assert torch.isfinite(q1).all() and torch.isfinite(v1).all()

    q8, v8, c8 = torch.randn(2, 8, 9), torch.randn(2, 8, 9), torch.randn(2, 8, 5)
    assert mlp.predict_acc(q8, v8, c8).shape == (2, 8, 9)
    with pytest.raises(ValueError, match="fixed n_tokens=8"):
        mlp.predict_acc(torch.randn(2, 14, 9), torch.randn(2, 14, 9), torch.randn(2, 14, 5))


def test_fair_boundary_channel_parity_and_identical_minibatches():
    """Checks the MLP wall gate and identical minibatch streams for RF and MLP."""
    acc = torch.ones(9)
    for scene, n_tok, cond_dim, n_boundary in (
        ("domino_cascade", 8, 5, 2),
        ("rigid_pile", 8, 8, 6),
        ("clutter_push_mpc", 7, 8, 6),
    ):
        rf = build_fair_model("rigidformer", scene, n_tok, 9, cond_dim, 0.02, acc, rf_dim=32, rf_layers=1, rf_heads=4)
        mlp = build_fair_model("mlp", scene, n_tok, 9, cond_dim, 0.02, acc, mlp_hidden=(64, 64))
        q = torch.randn(3, n_tok, 9) * 0.25
        q[..., 2] = q[..., 2].abs() + 0.02
        v = torch.randn(3, n_tok, 9)
        c = torch.randn(3, n_tok, cond_dim)
        rf_f = rf.build_token_features(q, v, c)
        mlp_f = mlp.build_token_features(q, v, c)
        rf_bnd = rf_f[..., -n_boundary:]
        mlp_bnd = mlp_f[..., -n_boundary:]
        assert torch.equal(rf_bnd, mlp_bnd), f"Boundary channel mismatch on {scene}"
        assert float(rf_bnd.abs().max()) > 1e-2 and float(rf_bnd.std()) > 1e-4

    # identical first-step minibatch sequence between RF and MLP for the same seed
    train_eps = [collect_domino_cascade_episode(i, n_bodies=6, n_steps=20) for i in range(4)]
    val_eps = [collect_domino_cascade_episode(100 + i, n_bodies=6, n_steps=20) for i in range(2)]
    b_rf: list[tuple[int, int]] = []
    b_mlp: list[tuple[int, int]] = []
    train_world_model(
        "rigidformer",
        "domino_cascade",
        train_eps,
        val_eps,
        seed=7,
        steps=2,
        batch=8,
        window=4,
        eval_every=2,
        eval_horizons=(8, 16),
        select_horizon=16,
        rf_dim=32,
        rf_layers=1,
        rf_heads=4,
        record_batch_sample=b_rf,
    )
    train_world_model(
        "mlp",
        "domino_cascade",
        train_eps,
        val_eps,
        seed=7,
        steps=2,
        batch=8,
        window=4,
        eval_every=2,
        eval_horizons=(8, 16),
        select_horizon=16,
        mlp_hidden=(64, 64),
        record_batch_sample=b_mlp,
    )
    assert len(b_rf) == 8 and b_rf == b_mlp


def test_zero_initial_penetration_and_ordered_slots():
    # Ordered and permuted arms share exact physical episodes and trajectories (dev seeds only)
    ep_dom_ord = collect_domino_cascade_episode(3, n_bodies=6, n_steps=8, permute_slots=False)
    ep_dom_perm = collect_domino_cascade_episode(3, n_bodies=6, n_steps=8, permute_slots=True)
    p0 = ep_dom_ord["q"][0, :, :2]
    d_adj = np.linalg.norm(p0[1:] - p0[:-1], axis=-1)
    assert float(d_adj.max() - d_adj.min()) < 1e-4
    inv_dom = np.argsort(ep_dom_perm["meta"]["token_order"])
    assert np.array_equal(ep_dom_perm["q"][:, inv_dom], ep_dom_ord["q"])
    assert np.array_equal(ep_dom_perm["v"][:, inv_dom], ep_dom_ord["v"])
    assert np.array_equal(ep_dom_perm["cond"][:, inv_dom], ep_dom_ord["cond"])

    # Zero initial penetration on N=14 rigid_pile (dev seeds 4000..4007) and exact physical arm parity
    for s in range(4000, 4008):
        ep_pile = collect_rigid_pile_episode(s, n_bodies=14, n_steps=3)
        assert ep_pile["q"].shape == (4, 14, 9) and np.isfinite(ep_pile["q"]).all()
    ep_pile_ord = collect_rigid_pile_episode(4000, n_bodies=8, n_steps=8, permute_slots=False)
    ep_pile_perm = collect_rigid_pile_episode(4000, n_bodies=8, n_steps=8, permute_slots=True)
    inv_pile = np.argsort(ep_pile_perm["meta"]["token_order"])
    assert np.array_equal(ep_pile_perm["q"][:, inv_pile], ep_pile_ord["q"])
    assert np.array_equal(ep_pile_perm["cond"][:, inv_pile], ep_pile_ord["cond"])

    # Zero initial penetration on N=10 clutter_push_mpc (dev seeds 5000..5009), canonical (x, y) order & parity
    env_o = ClutterPushEnv(n_blocks=10)
    env_p = ClutterPushEnv(n_blocks=10)
    for s in range(5000, 5010):
        q0_o, _ = env_o.reset(s, permute_slots=False)
        q0_p, _ = env_p.reset(s, permute_slots=True)
        assert env_o.data is not None and _max_penetration(env_o.data) <= 1e-4
        assert env_p.data is not None and _max_penetration(env_p.data) <= 1e-4
        assert 0.22 <= env_o.target_dist() <= 0.42
        assert np.array_equal(env_p.goal_xy, env_o.goal_xy)
        assert env_p.target_dist() == pytest.approx(env_o.target_dist(), abs=1e-12)
        assert np.array_equal(q0_p[env_p.target_slot], q0_o[env_o.target_slot])
        xy_ord = [(float(p[0]), float(p[1])) for p in q0_o[1:, :2]]
        assert xy_ord == sorted(xy_ord), "clutter ordered arm must sort blocks by canonical (x, y)"
    ep_cl_ord = collect_clutter_push_episode(5000, n_blocks=6, n_steps=10, permute_slots=False)
    ep_cl_perm = collect_clutter_push_episode(5000, n_blocks=6, n_steps=10, permute_slots=True)
    inv_cl = np.argsort(ep_cl_perm["meta"]["token_order"])
    assert np.array_equal(ep_cl_perm["q"][:, inv_cl], ep_cl_ord["q"])
    assert np.array_equal(ep_cl_perm["cond"][:, inv_cl], ep_cl_ord["cond"])


def test_cli_run_record_checkpoints_no_overwrite_and_mpc_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # exact 1-seed overlap refused while adjacent non-overlapping ranges pass
    _validate_disjoint_seed_ranges([("train", 1000, 10), ("val", 1010, 5), ("test", 3000, 10)])
    with pytest.raises(ValueError, match="Overlapping"):
        _validate_disjoint_seed_ranges([("train", 1000, 10), ("val", 1009, 5)])

    # Reportable seed gate (train/val must stay < 13000 even under --reportable)
    _validate_reportable_seed_gate([("train", 1000, 96), ("test", 3000, 16), ("mpc", 5000, 10)], reportable=False)
    _validate_reportable_seed_gate([("train", 12904, 96), ("val", 2000, 16)], reportable=True)
    _validate_reportable_seed_gate(
        [("train", 1000, 96), ("val", 2000, 16), ("test", 13000, 24), ("zero_shot", 14000, 24), ("mpc", 15000, 20)],
        reportable=True,
    )
    for bad_range in (
        [("test", 13000, 1)],
        [("test", 12990, 24)],
        [("zero_shot", 14000, 1)],
        [("mpc", 15000, 1)],
        [("train", 12950, 96)],
        [("val", 13000, 1)],
    ):
        with pytest.raises(ValueError, match="--reportable"):
            _validate_reportable_seed_gate(bad_range, reportable=False)
    for bad_train_val in (
        [("train", 13024, 96)],
        [("val", 13120, 16)],
        [("train", 16000, 96)],
        [("train", 12950, 96)],
        [("train", 12905, 96)],
    ):
        with pytest.raises(ValueError, match="train/val ranges must remain below 13000"):
            _validate_reportable_seed_gate(bad_train_val, reportable=True)
    for dev_eval_range in ([("test", 3000, 10)], [("zero_shot", 4000, 10)], [("mpc", 5000, 10)]):
        with pytest.raises(ValueError, match="--reportable requires"):
            _validate_reportable_seed_gate(dev_eval_range, reportable=True)

    # Single-GPU guard
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="require exactly one GPU"):
        _require_single_cuda_device("test")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="require exactly one GPU"):
        _require_single_cuda_device("test")

    # Exact closed-form Wilson 95% CI and loud refusal on total=0
    assert wilson_ci_95(8, 10) == pytest.approx([0.4902, 0.9433], abs=1e-3)
    assert wilson_ci_95(3, 10) == pytest.approx([0.1078, 0.6032], abs=1e-3)
    assert wilson_ci_95(10, 10) == pytest.approx([0.7225, 1.0], abs=1e-3)
    with pytest.raises(ValueError):
        wilson_ci_95(0, 0)

    # Exact McNemar test and paired bootstrap diff CI (constant + non-constant paired and shared-offset cases)
    mc = mcnemar_exact_p([1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0])
    assert mc["n10"] == 6 and mc["n01"] == 0 and mc["p_value"] == pytest.approx(2.0 * (0.5**6), abs=1e-5)
    pb = paired_bootstrap_diff_ci95([-10.0] * 10, [0.0] * 10, n_boot=500, seed=0)
    assert pb["mean_diff"] == pytest.approx(-10.0) and pb["ci95"] == [-10.0, -10.0]
    vals_a = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]
    vals_b = [10.0, 12.0, 14.0, 16.0, 20.0, 22.0, 24.0, 26.0]
    pb_nc = paired_bootstrap_diff_ci95(vals_a, vals_b, n_boot=2000, seed=7)
    pb_rev = paired_bootstrap_diff_ci95(vals_b, vals_a, n_boot=2000, seed=7)
    assert pb_nc["mean_diff"] == pytest.approx(-1.5)
    assert pb_nc["ci95"][0] < pb_nc["mean_diff"] < pb_nc["ci95"][1] < -0.4
    assert pb_nc["ci95"][1] - pb_nc["ci95"][0] < 2.2
    assert pb_rev["mean_diff"] == pytest.approx(-pb_nc["mean_diff"])
    assert pb_rev["ci95"] == pytest.approx([-pb_nc["ci95"][1], -pb_nc["ci95"][0]])

    # CLI choices, --rf-contact-radius none, straddling seed range, and loud budget guards
    assert parse_args(["--rf-contact-radius", "none", "--out-json", "x.json"]).rf_contact_radius is None
    assert build_fair_model("rigidformer", "domino_cascade", 8, 9, 5, 0.02, torch.ones(9), rf_contact_radius=None).net.contact_radius is None
    with pytest.raises(SystemExit):
        parse_args(["--scenes", "typo_scene", "--out-json", "x.json"])
    for bad_cli in (
        ["--scenes", "domino_cascade", "--steps", "0", "--out-json", str(tmp_path / "b1.json")],
        ["--scenes", "clutter_push_mpc", "--mpc-episodes", "0", "--out-json", str(tmp_path / "b2.json")],
        ["--scenes", "clutter_push_mpc", "--mpc-knots", "20", "--mpc-horizon", "16", "--out-json", str(tmp_path / "b3.json")],
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--test-seed-offset", "13000", "--out-json", str(tmp_path / "b4.json"),
        ],
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "24",
            "--test-seed-offset", "12990", "--out-json", str(tmp_path / "b5.json"),
        ],
        ["--scenes", "domino_cascade", "--mpc-refs-only", "--out-json", str(tmp_path / "b6.json")],
        # Reference controllers also require --reportable for MPC seeds >= 13000.
        [
            "--scenes", "clutter_push_mpc", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--skip-mpc", "--run-mpc-refs", "--mpc-seed-offset", "15000", "--mpc-episodes", "2",
            "--out-json", str(tmp_path / "refs_reserved_seeds.json"),
        ],
    ):
        with pytest.raises(ValueError):
            run_benchmark(parse_args(bad_cli))

    # Check for overlapping zero-shot and MPC episode seeds before training.
    for overlap_cli in (
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--zs-seed-offset", "1003", "--out-json", str(tmp_path / "ov1.json"),
        ],
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--mpc-seed-offset", "2001", "--out-json", str(tmp_path / "ov2.json"),
        ],
    ):
        with pytest.raises(ValueError, match="Overlapping"):
            run_benchmark(parse_args(overlap_cli))

    # --reportable refuses dirty, unreadable, or enclosing git repo, and dev zs/mpc offsets
    repo_root = str(Path(te.__file__).resolve().parents[2])
    rep_base = [
        "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
        "--reportable", "--test-seed-offset", "13000", "--zs-seed-offset", "14000", "--mpc-seed-offset", "15000",
    ]

    def fake_dirty_git(cmd, **_kw):
        if "--show-toplevel" in cmd:
            return repo_root + "\n"
        return " M dirty.py\n" if "status" in cmd else "deadbeef" * 5 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_dirty_git)
    with pytest.raises(RuntimeError, match="dirty git worktree"):
        run_benchmark(parse_args([*rep_base, "--out-json", str(tmp_path / "rep_dirty.json")]))

    def fake_missing_git(cmd, **_kw):
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(subprocess, "check_output", fake_missing_git)
    with pytest.raises(RuntimeError, match="valid git checkout"):
        run_benchmark(parse_args([*rep_base, "--out-json", str(tmp_path / "rep_missing.json")]))

    def fake_enclosing_git(cmd, **_kw):
        if "--show-toplevel" in cmd:
            return str(Path(repo_root).parent) + "\n"
        return "" if "status" in cmd else "deadbeef" * 5 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_enclosing_git)
    with pytest.raises(RuntimeError, match="enclosing git repository"):
        run_benchmark(parse_args([*rep_base, "--out-json", str(tmp_path / "rep_enclosing.json")]))
    # Non-reportable run inside an enclosing git repo must record unknown SHA, not the outer repo's SHA
    assert te._git_metadata(require_clean=False) == {"git_sha": "unknown", "git_dirty": None, "git_status_sha256": None}

    def fake_clean_git(cmd, **_kw):
        if "--show-toplevel" in cmd:
            return repo_root + "\n"
        return "" if "status" in cmd else "deadbeef" * 5 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_clean_git)
    # --reportable refuses train/val ranges entering >= 13000 even when disjoint from eval or when --skip-test --skip-mpc
    for bad_rep_train_val in (
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "96", "--val-eps", "16", "--test-eps", "24",
            "--reportable", "--train-seed-offset", "13024", "--val-seed-offset", "13120",
            "--test-seed-offset", "13000", "--zs-seed-offset", "14000", "--mpc-seed-offset", "15000",
            "--out-json", str(tmp_path / "rep_e1.json"),
        ],
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "96", "--val-eps", "16",
            "--reportable", "--skip-test", "--skip-mpc", "--train-seed-offset", "16000", "--val-seed-offset", "2000",
            "--out-json", str(tmp_path / "rep_e2.json"),
        ],
    ):
        with pytest.raises(ValueError, match="train/val ranges must remain below 13000"):
            run_benchmark(parse_args(bad_rep_train_val))
    for bad_rep_eval in (
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--reportable", "--test-seed-offset", "13000", "--zs-seed-offset", "4000", "--mpc-seed-offset", "15000",
            "--out-json", str(tmp_path / "rep_dev_zs.json"),
        ],
        [
            "--scenes", "domino_cascade", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--reportable", "--test-seed-offset", "13000", "--zs-seed-offset", "14000", "--mpc-seed-offset", "5000",
            "--out-json", str(tmp_path / "rep_dev_mpc.json"),
        ],
        # Reference controllers reject MPC seeds below 13000 in a reportable run.
        [
            "--scenes", "clutter_push_mpc", "--steps", "1", "--train-eps", "4", "--val-eps", "2", "--test-eps", "2",
            "--reportable", "--skip-mpc", "--run-mpc-refs", "--test-seed-offset", "13000", "--zs-seed-offset", "14000",
            "--mpc-seed-offset", "5000", "--mpc-episodes", "2", "--out-json", str(tmp_path / "rep_dev_refs.json"),
        ],
    ):
        with pytest.raises(ValueError, match="--reportable requires"):
            run_benchmark(parse_args(bad_rep_eval))
    monkeypatch.undo()

    # eval_open_loop refuses horizon > t_len - 2 loudly
    ep_short = [collect_clutter_push_episode(0, n_blocks=4, n_steps=12)]
    rf_short = build_fair_model("rigidformer", "clutter_push_mpc", 5, 9, 8, 0.04, torch.ones(9), rf_dim=32, rf_layers=1, rf_heads=4)
    with pytest.raises(ValueError, match="refusing to drop horizons"):
        eval_open_loop(rf_short, stack_episodes(ep_short, torch.device("cpu")), horizons=(8, 16))

    # Heuristic and true_sim reference rows work directly on eval_clutter_push_mpc
    ref_h = eval_clutter_push_mpc("heuristic", n_blocks=4, eval_seeds=[5000], max_steps=3)
    ref_s = eval_clutter_push_mpc("true_sim", n_blocks=4, eval_seeds=[5000], max_steps=2, horizon=4, n_knots=2, n_candidates=4, cem_iters=1)
    assert ref_h["episodes"] == 1 and len(ref_h["final_dists_mm"]) == 1 and len(ref_h["success_ci95_wilson"]) == 2
    assert ref_s["episodes"] == 1 and len(ref_s["successes"]) == 1

    # End-to-end dev CLI smoke (default offsets 3000/4000/5000) with run record, cutoff probe, checkpoint & overwrite guards
    out_json = tmp_path / "run_smoke.json"
    args = parse_args(
        [
            "--scenes",
            "domino_cascade",
            "--nets",
            "rigidformer",
            "--ordered-slots",
            "--train-eps",
            "4",
            "--val-eps",
            "2",
            "--test-eps",
            "2",
            "--steps",
            "2",
            "--batch",
            "4",
            "--window",
            "4",
            "--eval-every",
            "2",
            "--rf-dim",
            "32",
            "--rf-layers",
            "1",
            "--rf-heads",
            "4",
            "--device",
            "cpu",
            "--out-json",
            str(out_json),
        ]
    )
    assert args.test_seed_offset == 3000 and args.zs_seed_offset == 4000 and args.mpc_seed_offset == 5000
    res = run_benchmark(args)
    assert out_json.is_file()
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["permute_slots"] is False and doc["reportable"] is False
    assert "git_sha" in doc and "git_dirty" in doc and "script_sha256" in doc and "versions" in doc
    assert set(doc["versions"]) == {"python", "torch", "cuda", "numpy", "mujoco"}
    m_doc = doc["scenes"]["domino_cascade"]["models"]["rigidformer"]
    assert m_doc["ms_per_step"] >= 0.0 and "late_improvement_flag" in m_doc
    assert m_doc["model_config"]["contact_radius"] == pytest.approx(0.55)
    assert m_doc["cutoff_probe"]["enabled"] is True and m_doc["cutoff_probe"]["probes"] > 0
    cp = Path(m_doc["checkpoint_path"])
    assert cp.is_file()
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    assert ck["net"] == "rigidformer" and ck["permute_slots"] is False and ck["reportable"] is False
    assert res["scenes"]["domino_cascade"]["n_train"] == 8

    # test BOTH JSON-only overwrite refusal (clean checkpoints dir) AND checkpoint-only overwrite refusal (no JSON)
    json_only = tmp_path / "json_only_dir" / "only.json"
    json_only.parent.mkdir()
    json_only.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="existing output"):
        run_benchmark(parse_args(["--scenes", "domino_cascade", "--nets", "rigidformer", "--steps", "1", "--out-json", str(json_only)]))

    out_json.unlink()
    assert cp.is_file()
    with pytest.raises(FileExistsError, match="existing checkpoint"):
        run_benchmark(args)


def test_ordered_slots_plumbing_true_sim_reset_and_cem_determinism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Checks ordered-slot collection, the MPC ordered reset, the true_sim reset, and CEM RNG determinism."""
    # verify --ordered-slots reaches ALL 4 collect_scene_episodes calls and ALL ClutterPushEnv.reset calls
    orig_collect = te.collect_scene_episodes
    orig_reset = ClutterPushEnv.reset
    collect_perms: list[bool] = []
    reset_perms: list[bool] = []

    def spy_collect(*a, **kw):
        collect_perms.append(bool(kw.get("permute_slots", True)))
        return orig_collect(*a, **kw)

    def spy_reset(self, seed, *, permute_slots=True):
        reset_perms.append(bool(permute_slots))
        return orig_reset(self, seed, permute_slots=permute_slots)

    monkeypatch.setattr(te, "collect_scene_episodes", spy_collect)
    monkeypatch.setattr(ClutterPushEnv, "reset", spy_reset)

    out_json = tmp_path / "plumb_ordered.json"
    run_benchmark(
        parse_args(
            [
                "--scenes",
                "clutter_push_mpc",
                "--nets",
                "rigidformer",
                "--ordered-slots",
                "--train-eps",
                "2",
                "--val-eps",
                "1",
                "--test-eps",
                "1",
                "--steps",
                "1",
                "--batch",
                "2",
                "--window",
                "2",
                "--eval-every",
                "1",
                "--rf-dim",
                "32",
                "--rf-layers",
                "1",
                "--rf-heads",
                "4",
                "--mpc-episodes",
                "1",
                "--mpc-steps",
                "2",
                "--mpc-horizon",
                "4",
                "--mpc-knots",
                "2",
                "--mpc-candidates",
                "4",
                "--mpc-cem-iters",
                "1",
                "--run-mpc-refs",
                "--device",
                "cpu",
                "--out-json",
                str(out_json),
            ]
        )
    )
    assert len(collect_perms) == 4 and all(p is False for p in collect_perms)
    assert len(reset_perms) >= 10 and all(p is False for p in reset_perms)
    monkeypatch.undo()

    # SimDynamicsModel matches env.step on step 0 AND resets to env.data at the start of every CEM horizon
    env = ClutterPushEnv(n_blocks=4)
    env_ref = ClutterPushEnv(n_blocks=4)
    env.reset(5000, permute_slots=False)
    env_ref.reset(5000, permute_slots=False)
    act = np.array([0.45, -0.35], dtype=np.float32)
    q_real, v_real = env_ref.step(act)

    sim = SimDynamicsModel(env, n_candidates=2, horizon=3)
    q_dummy = torch.zeros(2, env.n_tokens, 9)
    v_dummy = torch.zeros(2, env.n_tokens, 9)
    dyn = torch.from_numpy(env.dynamic_mask).unsqueeze(0).expand(2, -1)
    c = torch.from_numpy(env.cond_static).unsqueeze(0).expand(2, -1, -1).clone()
    c[:, 0, 6:8] = torch.from_numpy(act)

    q_iter1_0, v_iter1_0 = sim.step(q_dummy, v_dummy, c, dyn)
    assert np.allclose(q_iter1_0[0].numpy(), q_real, atol=1e-5)
    assert np.allclose(v_iter1_0[0].numpy(), v_real, atol=1e-4)
    for _ in range(2):
        sim.step(q_dummy, v_dummy, c, dyn)
    q_iter2_0, v_iter2_0 = sim.step(q_dummy, v_dummy, c, dyn)
    assert torch.equal(q_iter2_0, q_iter1_0) and torch.equal(v_iter2_0, v_iter1_0)

    # CEM RNG determinism — repeated eval_clutter_push_mpc calls emit bit-identical action sequences
    torch.manual_seed(71)
    rf_cem = build_fair_model("rigidformer", "clutter_push_mpc", 5, 9, 8, 0.04, torch.ones(9), rf_dim=32, rf_layers=1, rf_heads=4)
    _randomize_model_heads(rf_cem, seed=71)
    rf_cem.eval()

    orig_step = ClutterPushEnv.step
    recorded: list[list[np.ndarray]] = [[], []]
    for run_idx in range(2):
        def spy_step(self, action_xy, _idx=run_idx):
            recorded[_idx].append(np.asarray(action_xy, dtype=np.float64).copy())
            return orig_step(self, action_xy)

        monkeypatch.setattr(ClutterPushEnv, "step", spy_step)
        eval_clutter_push_mpc(
            rf_cem, n_blocks=4, eval_seeds=[5000], max_steps=3, horizon=4, n_knots=2, n_candidates=8, cem_iters=2
        )
    assert len(recorded[0]) >= 2 and len(recorded[0]) == len(recorded[1])
    assert all(np.array_equal(a, b) for a, b in zip(recorded[0], recorded[1], strict=True))

    # Cutoff probe disabled on none, smooth on C^1 RF, and fires steep_ramp_flag on a known-answer step cutoff
    ep_p = stack_episodes([collect_domino_cascade_episode(10, n_bodies=8, n_steps=12)], torch.device("cpu"))
    rf_nocut = build_fair_model(
        "rigidformer", "domino_cascade", 8, 9, 5, 0.02, torch.ones(9), rf_dim=32, rf_layers=1, rf_heads=4, rf_contact_radius=None
    )
    assert probe_trained_cutoff(rf_nocut, ep_p)["enabled"] is False
    rf_c1 = build_fair_model(
        "rigidformer", "domino_cascade", 8, 9, 5, 0.02, torch.ones(9), rf_dim=32, rf_layers=1, rf_heads=4, rf_contact_radius=0.55
    )
    _randomize_model_heads(rf_c1, seed=73)
    p_c1 = probe_trained_cutoff(rf_c1, ep_p)
    assert p_c1["enabled"] is True and p_c1["probes"] > 0
    assert p_c1["step_2e5_m_s2"]["straddle_rcut"]["median"] < 0.05 and p_c1["steep_ramp_flag"] is False

    class _StepCutoffDummy:
        def __init__(self, r_cut: float = 0.55) -> None:
            self.kind = "rigidformer"
            self.net = type("_Net", (), {"contact_radius": r_cut})()

        def eval(self) -> "_StepCutoffDummy":
            return self

        def predict_acc(self, q: torch.Tensor, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            pos = q[..., :3]
            dist = torch.linalg.norm(pos.unsqueeze(2) - pos.unsqueeze(1), dim=-1)
            eye = torch.eye(q.shape[1], device=q.device, dtype=q.dtype)
            step = (dist < self.net.contact_radius).to(q.dtype) * (1.0 - eye)
            out = torch.zeros_like(q)
            out[..., 0] = step.sum(dim=-1)
            return out

    p_step = probe_trained_cutoff(_StepCutoffDummy(0.55), ep_p)
    assert p_step["enabled"] is True and p_step["probes"] > 0
    assert p_step["step_2e5_m_s2"]["straddle_rcut"]["median"] >= 0.99
    assert p_step["step_2e5_m_s2"]["deep"]["median"] < 1e-3
    assert p_step["steep_ramp_flag"] is True

    # late_improvement_flag fires at best_step == steps AND best_step == steps - 100 (but not steps - 200)
    tiny_ep = [collect_domino_cascade_episode(0, n_bodies=4, n_steps=5)]
    for vals_seq, exp_best_step, exp_gain, exp_flag in (
        ([100.0, 100.0, 100.0, 100.0, 100.0, 90.0], 600, 10.0, True),
        ([100.0, 100.0, 100.0, 100.0, 100.0, 99.5], 600, 0.5, False),
        ([100.0, 100.0, 100.0, 100.0, 90.0, 91.0], 500, 10.0, True),
        ([100.0, 100.0, 100.0, 90.0, 91.0, 91.0], 400, 10.0, False),
    ):
        seq_iter = iter(vals_seq)
        monkeypatch.setattr(te, "eval_open_loop", lambda _m, _d, horizons=(16,), _it=seq_iter: {"pos_rmse_mm_16": next(_it)})
        _, info_late = te.train_world_model(
            "mlp",
            "domino_cascade",
            tiny_ep,
            tiny_ep,
            seed=0,
            steps=600,
            batch=1,
            window=1,
            eval_every=100,
            eval_horizons=(16,),
            select_horizon=16,
            mlp_hidden=(8,),
        )
        assert info_late["best_step"] == exp_best_step
        assert info_late["last_500_val_gain_pct"] == pytest.approx(exp_gain)
        assert info_late["late_improvement_flag"] is exp_flag
    monkeypatch.undo()
