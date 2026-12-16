"""``--shared_state``'s CPU parts: the pair order's helpers (ndm_gym/pair_order.py) and the partner terms of PairMDP
(ndm_gym/tasks/pair_tracking.py). The pairs are made of the synthetic clips, the second side turned to face the first 1 m
ahead (test_paired_tracking.write_pairs). And, marked slow (GPU and Isaac Lab), train.py's and ndm_gym.evaluate's runs with
the flag, and, in a process of this file (``--worker``), the two-robot scene's rows."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
from test_paired_tracking import HAVE_ISAACLAB, HAVE_SIM, REPO, _pair_motion, run, write_pairs

from ndm_gym.core.rotations import so3_exp
from ndm_gym.pair_order import PARTNER_DIM, pair_rows, partner, relative_root, unpair_rows


def pair_states(motion, P: int, seed: int):
    """(f, S, xi) of 2P rows in pair order, built as conftest.random_states builds its rows: row j < P is on side 1 of pair
    j mod (number of pairs), row P + j at the same offset in that pair's side-2 clip."""
    side = lambda s: [i for i, m in enumerate(motion.meta) if m["side"] == s]  # noqa: E731
    a, b = torch.tensor(side(0)), torch.tensor(side(1))
    assert [n[:-3] for n in (motion.names[i] for i in a.tolist())] == [n[:-3] for n in (motion.names[i] for i in b.tolist())]
    n = 2 * P
    g = torch.Generator().manual_seed(seed)
    j = torch.arange(P)
    off = 40 + torch.randint(0, 50, (P,), generator=g)
    f = torch.cat((motion.clip_start[a[j % len(a)]] + off, motion.clip_start[b[j % len(a)]] + off))
    p, R, v, w, q, qd = motion.ref_state(f)
    rn = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    S = (p + 0.05 * rn(n, 3), so3_exp(0.1 * rn(n, 3)) @ R, v + 0.3 * rn(n, 3), w + 0.3 * rn(n, 3), q + 0.1 * rn(n, 29), qd + 0.5 * rn(n, 29))
    xi = torch.cat((0.3 + 0.9 * torch.rand(n, 1, generator=g), 0.02 * torch.rand(n, 29, generator=g) - 0.01, 0.1 * torch.rand(n, 3, generator=g) - 0.05), -1)
    return f, S, xi


def test_pair_rows_and_partner():
    for x, dim in ((torch.randn(6, 4), 0), (torch.randn(3, 6, 4), 1)):
        sw = torch.tensor([3, 4, 5, 0, 1, 2])
        assert torch.equal(partner(x, dim), x.index_select(dim, sw))
        assert torch.equal(partner(partner(x, dim), dim), x)
        y = pair_rows(x)
        assert y.shape == x.shape[:-2] + (3, 8)
        assert torch.equal(unpair_rows(y), x)
        assert torch.equal(y[..., 0, :], torch.cat((x[..., 0, :], x[..., 3, :]), -1))
    with pytest.raises(ValueError, match="pair"):
        partner(torch.randn(5, 4))
    with pytest.raises(ValueError, match="pair"):
        pair_rows(torch.randn(5, 4))


def test_relative_root():
    g = torch.Generator().manual_seed(0)
    R, R_o = so3_exp(0.5 * torch.randn(4, 3, generator=g)), so3_exp(0.5 * torch.randn(4, 3, generator=g))
    p, p_o = torch.randn(4, 3, generator=g), torch.randn(4, 3, generator=g)
    base = relative_root(p, R, p_o, R_o)
    assert base.shape == (4, 9)
    c, s = torch.cos(torch.tensor(0.7)), torch.sin(torch.tensor(0.7))
    Y = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    t = torch.tensor([1.0, -2.0, 0.3])
    moved = relative_root(p @ Y.T + t, Y @ R, p_o @ Y.T + t, Y @ R_o)
    assert (moved - base).abs().max() < 1e-6
    assert relative_root(p, R, p, R)[..., :3].abs().max() < 1e-6
    yaw = torch.tensor(0.4)
    Rz = torch.tensor([[torch.cos(yaw), -torch.sin(yaw), 0.0], [torch.sin(yaw), torch.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    ahead = relative_root(torch.tensor([1.0, 2.0, 0.9]), Rz, torch.tensor([1.0, 2.0, 0.9]) + Rz[:, 0], Rz)
    assert (ahead[:3] - torch.tensor([1.0, 0.0, 0.0])).abs().max() < 1e-5


def test_pair_mdp(kin, synthetic_mdp, tmp_path):
    from ndm_gym.tasks.pair_tracking import PairMDP
    from ndm_gym.tasks.tracking import MDP, OBS_DIM

    motion = _pair_motion(kin, tmp_path)
    mdp = PairMDP(kin, motion, synthetic_mdp.default_q)
    base = MDP(kin, motion, synthetic_mdp.default_q)
    P = 6
    f, S, xi = pair_states(motion, P, 0)
    a_prev = torch.randn(2 * P, 29)
    o = mdp.obs(S, a_prev, xi, f)
    assert mdp.obs_dim == o.shape[-1] == OBS_DIM + PARTNER_DIM == 117
    assert torch.equal(o[:, :OBS_DIM], base.obs(S, a_prev, xi, f))
    # row j's actual terms: the root of row j + P in row j's frame
    for j in range(2 * P):
        k = (j + P) % (2 * P)
        want = relative_root(S[0][j], S[1][j], S[0][k], S[1][k])
        assert (o[j, OBS_DIM : OBS_DIM + 9] - want).abs().max() < 1e-6
    # at a pair's first frame, side 2's reference root is 1 m ahead of side 1's
    first = lambda s: motion.clip_start[torch.tensor([i for i, m in enumerate(motion.meta) if m["side"] == s])]  # noqa: E731
    f0 = torch.cat((first(0), first(1)))
    S0 = pair_states(motion, len(f0) // 2, 0)[1]
    assert (mdp.partner_terms(S0, f0)[: len(f0) // 2, 9:12] - torch.tensor([1.0, 0.0, 0.0])).abs().max() < 1e-5
    # no noise on the partner terms
    assert torch.equal(mdp.add_noise(o)[:, OBS_DIM:], o[:, OBS_DIM:])
    assert not torch.equal(mdp.add_noise(o)[:, :OBS_DIM], o[:, :OBS_DIM])
    # time first: rows along dim 1 give the same as each step
    T = 3
    St = tuple(torch.stack([x + 0.01 * t for t in range(T)]) for x in S)
    ot = mdp.obs(St, a_prev.expand(T, -1, -1), xi.expand(T, -1, -1), f.expand(T, -1), pair_dim=1)
    for t in range(T):
        assert (ot[t] - mdp.obs(tuple(x[t] for x in St), a_prev, xi, f)).abs().max() < 1e-6
    # critic
    c = mdp.critic_features(S, f, xi)
    cb = base.critic_features(S, f, xi)
    assert torch.equal(c[:, : cb.shape[-1]], cb) and torch.equal(c[:, cb.shape[-1] :], o[:, OBS_DIM:])
    assert c.shape[-1] == cb.shape[-1] + PARTNER_DIM
    with pytest.raises(ValueError, match="f"):
        mdp.obs(S, a_prev, xi, None)
    with pytest.raises(ValueError, match="root_R"):
        mdp.obs(S, a_prev, xi, f, root_R=motion.root_R[f])


def _pair_world_models(**kw):
    from ndm_gym.worldmodels.accel import AccelWorldModel
    from ndm_gym.worldmodels.increment import IncrementWorldModel
    from ndm_gym.worldmodels.semi_implicit import SemiImplicitIncrementWorldModel

    return [cls(hidden=(32, 32), **kw) for cls in (AccelWorldModel, IncrementWorldModel, SemiImplicitIncrementWorldModel)]


def _fit_pair_model(wm, S, a, xi):
    """The last layer drawn at std 0.05 (it starts at zero), the input norm fit on the pairs' inputs."""
    nn.init.normal_(wm.net[-1].weight, std=0.05)
    wm.in_norm.update(wm.inputs(S, a, xi))
    return wm


def test_world_model_pair_locality(kin, tmp_path):
    motion = _pair_motion(kin, tmp_path)
    P = 3
    _, S, xi = pair_states(motion, P, 1)
    a = torch.randn(2 * P, 29)
    torch.manual_seed(0)
    for wm in _pair_world_models(pair=True):
        assert wm.pair and wm.in_dim == 142 and wm.net[0].in_features == 284 and wm.net[-1].out_features == 2 * wm.out_norm.mean.shape[-1]
        _fit_pair_model(wm, S, a, xi)
        base = wm.step(S, a, xi)
        S2 = tuple(x.clone() for x in S)
        S2[0][3] += 0.1  # pair 0's side 2
        out = wm.step(S2, a, xi)
        diff = torch.stack([(x - y).flatten(1).abs().amax(1) for x, y in zip(base, out)]).amax(0)
        assert diff[0] > 1e-4
        assert (diff > 0).nonzero().flatten().tolist() == [0, 3], type(wm).__name__


def test_world_model_pair_batches(kin, tmp_path):
    motion = _pair_motion(kin, tmp_path)
    P = 3
    _, S, xi = pair_states(motion, P, 2)
    a = torch.randn(2 * P, 29)
    S, a, xi = tuple(x.double() for x in S), a.double(), xi.double()
    torch.manual_seed(0)
    for wm in _pair_world_models(pair=True):
        wm.double()
        _fit_pair_model(wm, S, a, xi)
        full = wm.step(S, a, xi)
        for j in range(P):
            rows = [j, j + P]
            alone = wm.step(tuple(x[rows] for x in S), a[rows], xi[rows])
            for x, y in zip(full, alone):
                assert (x[rows] - y).abs().max() < 1e-12, type(wm).__name__


def test_world_model_pair_refusals(kin, tmp_path):
    from ndm_gym.worldmodels.accel import AccelWorldModel
    from ndm_gym.worldmodels.increment import IncrementWorldModel
    from ndm_gym.worldmodels.semi_implicit import SemiImplicitIncrementWorldModel

    for cls in (AccelWorldModel, IncrementWorldModel, SemiImplicitIncrementWorldModel):
        with pytest.raises(ValueError, match="--shared_state.*--wm_backbone mlp"):
            cls(hidden=(32, 32), rigidformer={}, pair=True)
    motion = _pair_motion(kin, tmp_path)
    _, S, xi = pair_states(motion, 2, 3)
    a = torch.randn(4, 29)
    for wm in _pair_world_models(pair=True):
        with pytest.raises(ValueError, match="deferred"):
            wm.step(S, a, xi, taps=[])


def _pair_policy(dtype=torch.float32):
    """A PairTrackingPolicy with the decoder's last layer drawn at std 0.05 (it starts near zero), so that the actions depend on the inputs."""
    from ndm_gym.policies.pair_policy import PairTrackingPolicy

    torch.manual_seed(0)
    pi = PairTrackingPolicy(obs_dim=7, goal_dim=5, hist=4, z_dim=8)
    nn.init.normal_(pi.dec[-1].weight, std=0.05)
    return pi.to(dtype)


def test_pair_policy_locality():
    pi = _pair_policy()
    assert pi.enc[0].in_features == 10 and pi.dec[0].in_features == 8 + 2 * 7 * 4 and pi.dec[-1].out_features == 58
    g = torch.Generator().manual_seed(0)
    hist, goal = torch.randn(6, 4, 7, generator=g), torch.randn(6, 5, generator=g)
    base = pi(hist, goal)
    assert base.shape == (6, 29)
    for which in ("hist", "goal"):
        h, gl = hist.clone(), goal.clone()
        (h if which == "hist" else gl)[4] += 0.5
        diff = (pi(h, gl) - base).abs().amax(1)
        assert (diff > 0).nonzero().flatten().tolist() == [1, 4], which
        assert diff[1] > 1e-6 and diff[4] > 1e-6, which


def test_pair_policy_batches():
    pi = _pair_policy(torch.float64)
    g = torch.Generator().manual_seed(1)
    hist, goal = torch.randn(6, 4, 7, generator=g).double(), torch.randn(6, 5, generator=g).double()
    full = pi(hist, goal)
    for j in range(3):
        rows = [j, j + 3]
        assert (full[rows] - pi(hist[rows], goal[rows])).abs().max() < 1e-12
    hist, goal = torch.randn(4, 6, 4, 7, generator=g).double(), torch.randn(4, 6, 5, generator=g).double()
    out = pi(hist, goal)
    assert out.shape == (4, 6, 29)
    for t in range(4):
        assert (out[t] - pi(hist[t], goal[t])).abs().max() < 1e-12


def test_pair_policy_latent():
    pi = _pair_policy()
    g = torch.Generator().manual_seed(2)
    hist, goal = torch.randn(6, 4, 7, generator=g), torch.randn(6, 5, generator=g)
    z = pi.encode(goal)
    assert z.shape == (6, 8)
    assert torch.equal(z[:3], z[3:])
    acts = pi.decode(z, hist)
    z2 = z.clone()
    z2[3:] = torch.randn(3, 8, generator=g)
    assert torch.equal(pi.decode(z2, hist), acts)
    assert torch.equal(pi(hist, goal), acts)


def pair_replay(motion, T: int, N: int, seed: int):
    """A ReplayBuffer(pairs=True) with ``test_algo_equivalence._fill``'s data, each pair's two columns aligned: the same offsets
    in the pair's two clips, the same ``ep_step`` and ``done``. About 30% of the starts lie within H (32) frames of their clip's
    end. ``a_prev``'s first two values hold the entry's env and time, as the tests of the draws read them."""
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.state import flatten_state

    P = N // 2
    buf = ReplayBuffer(T, N, "cpu", pairs=True)
    g = torch.Generator().manual_seed(seed)
    for t in range(T):
        f, S, xi = pair_states(motion, P, seed=seed + 1000 + t)
        start = motion.clip_start[motion.clip_id[f]]
        room = torch.minimum((motion.clip_end[motion.clip_id[f]] - start)[:P], (motion.clip_end[motion.clip_id[f]] - start)[P:])
        off = torch.minimum((f - start)[:P] + t, room - 40)
        off = torch.where(torch.rand(P, generator=g) < 0.3, room - torch.randint(1, 32, (P,), generator=g), off)
        f = start + torch.cat((off, off))
        a_prev = torch.randn(N, 29, generator=g)
        a_prev[:, 0], a_prev[:, 1] = torch.arange(N), t
        done = torch.rand(P, generator=g) < 0.05
        buf.add({"s": flatten_state(S), "s1": flatten_state(motion.ref_state(f + 1)), "a": torch.randn(N, 29, generator=g),
                 "a_prev": a_prev, "xi": xi, "r": torch.rand(N, generator=g), "f": f,
                 "ep_step": torch.full((N,), t, dtype=torch.int32), "done": torch.cat((done, done))})  # fmt: skip
    return buf


def test_replay_draws_pairs():
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.state import STATE_DIM

    T, N = 12, 8
    buf = ReplayBuffer(T, N, "cpu", pairs=True)
    assert buf.pairs and not ReplayBuffer(T, N, "cpu").pairs
    for t in range(T):
        s = torch.zeros(N, STATE_DIM)
        s[:, 0], s[:, 1] = t, torch.arange(N)
        done = torch.rand(N // 2) < 0.2  # a pair's two envs end together
        buf.add({"s": s, "s1": s + 0.5, "a": torch.zeros(N, 29), "xi": torch.zeros(N, 33), "done": torch.cat((done, done)),
                 "a_prev": torch.zeros(N, 29), "r": torch.zeros(N), "f": torch.zeros(N, dtype=torch.long),
                 "ep_step": torch.zeros(N, dtype=torch.int32)})  # fmt: skip
    torch.manual_seed(0)
    for _ in range(5):
        w = buf.sample_windows(6, 3)
        env = w["s"][:, 0, 1].long()
        assert (env[:3] < 4).all() and torch.equal(env[3:], env[:3] + 4)
        assert torch.equal(w["s"][:3, :, 0], w["s"][3:, :, 0])
        assert torch.equal(w["s"][..., 1].long(), env[:, None].expand(6, 3))
        assert torch.equal(w["mask"][:3], w["mask"][3:]) and torch.equal(w["done"][:3], w["done"][3:])
        age, e = buf.sample_start_points(6)
        assert (e[:3] < 4).all() and torch.equal(e[3:], e[:3] + 4) and torch.equal(age[:3], age[3:])
    with pytest.raises(ValueError, match="pair"):
        buf.sample_windows(5, 3)
    with pytest.raises(ValueError, match="pair"):
        buf.sample_start_points(5)
    with pytest.raises(ValueError, match="pair"):
        ReplayBuffer(T, 7, "cpu", pairs=True)
    for call in (lambda: buf.sample_windows_prioritized(6, 3, 0.6), lambda: buf.sample_windows_multi(2, 6, 3),
                 lambda: buf.pre_failure_points(6, 5, lambda s1, f: torch.ones_like(f, dtype=torch.bool)),
                 lambda: buf.pre_failure_windows(6, 3, 5, lambda s1, f: torch.ones_like(f, dtype=torch.bool))):
        with pytest.raises(ValueError, match="pair"):
            call()


@pytest.mark.parametrize("nosync", [False, True])
def test_valid_starts_keep_pairs(kin, tmp_path, nosync):
    from types import SimpleNamespace

    from ndm_gym.algos.common import Algo

    motion = _pair_motion(kin, tmp_path)
    N, B = 8, 64  # --no_sync keeps the first B/2 of B candidate pairs: all valid unless fewer than half are (30% are not)
    buf = pair_replay(motion, 20, N, seed=3)
    algo = Algo.__new__(Algo)  # only what the samplers read
    algo.HZ, algo.Hh, algo.motion, algo.args = 32, 10, motion, SimpleNamespace(imag_fail_starts=0.0, imag_fail_window=50)
    algo.shared_state = True  # a replay with pairs is --shared_state's: the samplers refuse it otherwise
    torch.manual_seed(0)
    for _ in range(10):
        starts, hists = (algo.sample_valid_starts_nosync if nosync else algo.sample_valid_starts)(buf, B)
        assert starts["f"].shape == (B,) and hists["f"].shape == (B, 10)
        assert (starts["f"] + 32 <= motion.clip_end[motion.clip_id[starts["f"]]]).all()
        h = B // 2
        env, age = starts["a_prev"][:, 0].long(), starts["a_prev"][:, 1]
        assert (env[:h] < N // 2).all() and torch.equal(env[h:], env[:h] + N // 2)
        assert torch.equal(age[:h], age[h:])
        for k in ("a_prev", "f", "s", "xi"):
            assert starts[k].shape[0] == B and hists[k].shape[:2] == (B, 10)
        henv, hage = hists["a_prev"][..., 0].long(), hists["a_prev"][..., 1]
        assert torch.equal(henv[h:], henv[:h] + N // 2) and torch.equal(hage[:h], hage[h:])
        off = lambda f: f - motion.clip_start[motion.clip_id[f]]  # noqa: E731
        assert torch.equal(off(starts["f"][:h]), off(starts["f"][h:])) and torch.equal(off(hists["f"][:h]), off(hists["f"][h:]))


def test_mirror_pairs():
    from ndm_gym.algos.blinkmimic import Mirror
    from ndm_gym.state import STATE_DIM

    g = torch.Generator().manual_seed(0)
    B, k = 8, 3
    w = {"s": torch.randn(B, k, STATE_DIM, generator=g), "s1": torch.randn(B, k, STATE_DIM, generator=g),
         "a": torch.randn(B, k, 29, generator=g), "xi": torch.randn(B, k, 33, generator=g), "done": torch.zeros(B, k, dtype=torch.bool)}  # fmt: skip
    mir = Mirror("cpu")
    plain = mir.windows(w, B)
    out = Mirror("cpu", pairs=True).windows(w, 5)
    for key in ("s", "s1", "a", "xi"):
        for r in (0, 1, 4, 5):
            assert torch.equal(out[key][r], plain[key][r]) and not torch.equal(out[key][r], w[key][r])
        for r in (2, 3, 6, 7):
            assert torch.equal(out[key][r], w[key][r])
    assert out["done"] is w["done"]
    assert torch.equal(Mirror("cpu").windows(w, 5)["s"][:5], plain["s"][:5])
    with pytest.raises(ValueError, match="pair"):
        Mirror("cpu", pairs=True).windows(w, 4, stacked=True)


@pytest.fixture()
def eager(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)


def _pair_algo(name: str, kin, motion, **kw):
    """``name`` (supertrack, supermimic) on the pairs' motion with test_bptt_tricks._algo's arguments (a small MLP world model),
    --paired and --shared_state (``kw`` may turn it off); the task PairMDP with the flag, MDP without it."""
    from test_algo_equivalence import _args
    from test_bptt_tricks import ST_ARGS

    from ndm_gym.algos import ALGOS
    from ndm_gym.robots import g1
    from ndm_gym.tasks.pair_tracking import PairMDP
    from ndm_gym.tasks.tracking import MDP

    args = _args()
    vars(args).update({"algo": name, "wm_hidden": [64, 64], **ST_ARGS, "paired": True, "shared_state": True, **kw})
    mdp = (PairMDP if args.shared_state else MDP)(kin, motion, torch.tensor(g1.default_joint_pos_list()))
    torch.manual_seed(0)
    return ALGOS[name](args, kin, motion, mdp, "cpu")


def _fit_pair_algo(algo, buf):
    """The world model's last layer (zero at initialization) and the policy decoder's (a hundredth of its draw) drawn at std 0.05,
    and the normalizers fit on the replay a step at a time (each step's rows in pair order), as collect() fits them."""
    from ndm_gym.state import unflatten_state

    nn.init.normal_(algo.wm.net[-1].weight, std=0.05)
    nn.init.normal_(algo.pi.dec[-1].weight, std=0.05)
    d = buf.data
    for t in range(buf.T):
        S0 = unflatten_state(d["s"][t])
        algo.update_wm_norms(S0, unflatten_state(d["s1"][t]), d["a"][t], d["xi"][t])
        algo.update_pi_norms(algo.mdp.obs(S0, d["a_prev"][t], d["xi"][t], d["f"][t]), algo.motion.goal(d["f"][t], algo.K))


@pytest.mark.parametrize("name", ["supertrack", "supermimic"])
def test_encode_goals_pairs(eager, kin, tmp_path, name):
    """--shared_state: the policy is a PairTrackingPolicy, and --pi_encode_once's goal latents (the goals viewed as (H, B, goal)
    before the encoder, which joins each step's rows j and j + B/2) are the encoder's on each step's goals (B, goal), stacked; a
    pair's two rows hold one latent."""
    from ndm_gym.policies.pair_policy import PairTrackingPolicy

    motion = _pair_motion(kin, tmp_path)
    algo = _pair_algo(name, kin, motion)
    assert isinstance(algo.pi, PairTrackingPolicy)
    f = pair_states(motion, 6, 0)[0]
    H, K, B = algo.HZ, algo.K, len(f)
    goals = [motion.goal(f + t, K) for t in range(H)]
    algo.pi.goal_norm.update(torch.cat(goals))
    with torch.no_grad():
        Z = algo._encode_goals(f)
        Z = Z[2] if name == "supermimic" else Z  # SuperMimic's: (frames, goals, latents)
        want = torch.stack([algo.pi.encode(g) for g in goals])
    assert Z.shape == want.shape and Z.shape[:2] == (H, B)
    assert (Z - want).abs().max() < 1e-6
    assert torch.equal(Z[:, : B // 2], Z[:, B // 2 :])


def test_rollout_critic_inputs(eager, kin, tmp_path):
    """SuperMimic's critic inputs of the imagined transitions, (H + 1, B, D) (Review Focus 3): with --shared_state the states,
    frames, goals and contexts keep their (H + 1, B) dims and the partner terms look up rows along dim 1, equal to
    ``_critic_input`` at each step (rows along dim 0), stacked; without the flag, today's computation (time and rows flattened)
    bit for bit. The flag's critic reads the 18 partner terms too."""
    from ndm_gym.state import INV_DIM, normalize_xi
    from ndm_gym.tasks.tracking import CRITIC_EXTRA

    motion = _pair_motion(kin, tmp_path)
    algo, plain = _pair_algo("supermimic", kin, motion), _pair_algo("supermimic", kin, motion, shared_state=False)
    H, K = algo.HZ, algo.K
    D = algo.critic.norm.mean.shape[0]
    assert D == INV_DIM + CRITIC_EXTRA + PARTNER_DIM + 73 * K == plain.critic.norm.mean.shape[0] + PARTNER_DIM
    f, S0, xi = pair_states(motion, 6, 4)
    B = len(f)
    Ss = [pair_states(motion, 6, 10 + t)[1] for t in range(H)]  # each step's own states
    F_all = f + torch.arange(H + 1).unsqueeze(-1)
    G_all = motion.goal(F_all.flatten(), K).view(H + 1, B, -1)
    xi_n = normalize_xi(xi)
    X = algo._rollout_critic_inputs(S0, Ss, F_all, G_all, xi_n)
    want = torch.stack([algo._critic_input(S, F_all[t], xi_n, G_all[t]) for t, S in enumerate([S0] + Ss)])
    assert X.shape == want.shape == (H + 1, B, D)
    assert (X - want).abs().max() < 1e-6
    # without the flag: the lines SuperMimic's policy updates built X with before it
    S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
    xi_c = xi_n.unsqueeze(0).expand(H + 1, -1, -1).flatten(0, 1)
    today = plain.critic_input_c(S_c, F_all.flatten(), xi_c, G_all.flatten(0, 1)).view(H + 1, B, -1)
    assert torch.equal(plain._rollout_critic_inputs(S0, Ss, F_all, G_all, xi_n), today)


def test_world_model_inputs_pair_dim(kin, tmp_path):
    """The world models' inputs on (H + 1, B) states with the rows along dim 1 (``pair_dim=1``) equal each step's (rows along
    dim 0), stacked: the acceleration and the increment models (the semi-implicit model's are the increment model's)."""
    from ndm_gym.state import normalize_xi

    motion = _pair_motion(kin, tmp_path)
    H, P = 3, 3
    steps = [pair_states(motion, P, 20 + t) for t in range(H + 1)]
    S = tuple(torch.stack([s[1][i] for s in steps]) for i in range(6))
    xi = normalize_xi(torch.stack([s[2] for s in steps]))
    a = torch.randn(H + 1, 2 * P, 29, generator=torch.Generator().manual_seed(0))
    for wm in _pair_world_models(pair=True)[:2]:
        x = wm.inputs(S, a, xi, pair_dim=1)
        want = torch.stack([wm.inputs(tuple(c[t] for c in S), a[t], xi[t]) for t in range(H + 1)])
        assert x.shape == (H + 1, 2 * P, wm.in_dim), type(wm).__name__
        assert (x - want).abs().max() < 1e-6, type(wm).__name__


@pytest.mark.parametrize("graphable", [False, True], ids=["eager", "graphable"])
@pytest.mark.parametrize("name", ["supertrack", "supermimic"])
def test_updates_with_shared_state(eager, kin, tmp_path, name, graphable):
    """With --shared_state, a world-model update and a policy update on a replay of pairs, eagerly and as --update_graphs runs
    them (--fused_adam --no_sync), SuperMimic with two-g1-supermimic's options (test_critic_compile.PUBLISHED: --pi_encode_once,
    the semi-implicit world model), both with the two-G1 recipe's mirror of half of each world-model batch, whole pairs: the
    losses are finite, and the world model's and the policy's parameters move."""
    from test_critic_compile import GRAPHABLE, PUBLISHED, _update

    motion = _pair_motion(kin, tmp_path)
    kw = {**(PUBLISHED if name == "supermimic" else {}), **(GRAPHABLE if graphable else {})}
    algo = _pair_algo(name, kin, motion, wm_mirror=0.5, **kw)
    assert algo.mirror.pairs
    buf = pair_replay(motion, 24, 16, seed=5)
    _fit_pair_algo(algo, buf)
    before = [[p.detach().clone() for p in m.parameters()] for m in (algo.wm, algo.pi)]
    torch.manual_seed(1)
    losses = [(algo.wm_update_graphable if graphable else algo.wm_update)(buf)[0]]
    if name == "supermimic":  # the policy loss, the value loss, the imagined reward and survival
        losses += _update(algo, buf, graphable)[0]
    else:  # _update reads the critic, which SuperTrack has not: its policy update as _update calls it
        torch.manual_seed(3)
        losses.append((algo.policy_update_graphable if graphable else algo.policy_update)(buf)[0])
    assert all(bool(torch.isfinite(x)) for x in losses), losses
    for old, m in zip(before, (algo.wm, algo.pi)):
        assert all(not torch.equal(p0, p) for p0, p in zip(old, m.parameters())), type(m).__name__


def test_shared_state_refusals(eager, kin, tmp_path):
    """check_shared_state refuses, naming --shared_state and the option, what does not keep the pair order or has not been
    checked with it, and an odd batch (Review Focus 1); an algorithm checks its arguments with the flag, and its updates refuse
    a replay whose pairs differs from the flag, both ways (a partial object reads the class's default: no flag)."""
    from types import SimpleNamespace

    from test_algo_equivalence import _fill

    from ndm_gym.algos.common import Algo
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.pair_order import check_shared_state  # here, not at the top: the file's other tests run without it

    ok = dict(paired=True, pi_batch=2048, wm_batch=1024)
    check_shared_state(SimpleNamespace(**ok))
    check_shared_state(SimpleNamespace(**ok, wm_backbone="mlp", layout="1GPU", wm_sample="uniform", pi_rollout_clip=0.0,
                                       imag_fail_starts=0.0, wm_fail_windows=0.0, wm_smooth_w=0.0, eprobe_share=0.0))  # fmt: skip
    for bad, opt in ((dict(paired=False), "--paired"), (dict(wm_backbone="rigidformer"), "--wm_backbone rigidformer"),
                     (dict(pi_rollout_clip=2.0), "--pi_rollout_clip"), (dict(imag_fail_starts=0.1), "--imag_fail_starts"),
                     (dict(wm_fail_windows=0.1), "--wm_fail_windows"), (dict(wm_smooth_w=0.1), "--wm_smooth_w"),
                     (dict(eprobe_share=0.15), "--eprobe_share"), (dict(wm_sample="prioritized"), "--wm_sample prioritized"),
                     (dict(layout="AL"), "--layout AL"), (dict(layout="AWL"), "--layout AWL"), (dict(pi_batch=2047), "--pi_batch"),
                     (dict(wm_batch=1023), "--wm_batch")):  # fmt: skip
        with pytest.raises(ValueError, match=f"--shared_state.*{opt}"):
            check_shared_state(SimpleNamespace(**{**ok, **bad}))
    with pytest.raises(ValueError, match="--shared_state.*--paired"):  # without --paired's argument: off
        check_shared_state(SimpleNamespace(pi_batch=2048, wm_batch=1024))
    motion = _pair_motion(kin, tmp_path)
    with pytest.raises(ValueError, match="--shared_state.*--pi_batch"):  # the algorithm checks its arguments with the flag
        _pair_algo("supertrack", kin, motion, pi_batch=63)
    rows, pairs = _fill(ReplayBuffer, motion, seed=7), pair_replay(motion, 20, 8, seed=3)
    for name in ("supertrack", "supermimic"):
        for algo, buf in ((_pair_algo(name, kin, motion), rows), (_pair_algo(name, kin, motion, shared_state=False), pairs)):
            for update in (algo.wm_update, algo.wm_update_graphable, algo.policy_update, algo.policy_update_graphable):
                with pytest.raises(ValueError, match="--shared_state"):
                    update(buf)
    with pytest.raises(ValueError, match="--shared_state"):
        Algo.__new__(Algo).sample_valid_starts(pairs, 8)


@pytest.mark.skipif(not HAVE_ISAACLAB, reason="ndm_gym.train imports Isaac Lab's launcher")
def test_shared_state_options(capsys):
    """--shared_state on train.py's command line: with two-g1-supertrack's options the run has it (and not without it), and
    parse_args refuses with exit 2, naming the flag, what check_shared_state refuses: an odd --pi_batch (Review Focus 1),
    which the run takes without the flag."""
    from test_configs import parse

    two_g1 = ["--config", "two-g1-supertrack", "--motion_dir", "clip.npz"]
    args = parse("train", [*two_g1, "--shared_state"])
    assert args.shared_state is True and args.paired and parse("train", two_g1).shared_state is False
    with pytest.raises(SystemExit) as e:
        parse("train", [*two_g1, "--shared_state", "--pi_batch", "2047"])
    assert e.value.code == 2 and "--shared_state: --pi_batch must be even" in capsys.readouterr().err
    assert parse("train", [*two_g1, "--pi_batch", "2047"]).pi_batch == 2047


def test_shared_state_checkpoints(kin, synthetic_mdp, tmp_path):
    """A checkpoint's --shared_state must be the run's (Review Focus 2). check_resume refuses a checkpoint without the flag (or
    from before it) resumed with it, and one with it resumed without it. evaluate_group refuses a checkpoint whose run had it
    (its policy reads an env's two robots; --group plays one robot per world) before it touches the scene. evaluate refuses a
    checkpoint with the flag on a task that is not the pairs' (PairMDP) or outside the two-robot scene (without --paired), and
    one without it on the pairs' task."""
    from types import SimpleNamespace

    from ndm_gym.algos.blinkmimic import RESUME_MATCH, check_resume
    from ndm_gym.evaluate import evaluate, evaluate_group
    from ndm_gym.tasks.pair_tracking import PairMDP
    from ndm_gym.tasks.tracking import MDP

    on, off = (SimpleNamespace(**{**RESUME_MATCH, "shared_state": s}) for s in (True, False))
    for ck_args, resumed in ((vars(on), on), (vars(off), off), ({}, off)):
        check_resume(ck_args, resumed)
    for ck_args, resumed in ((vars(off), on), ({}, on), (vars(on), off)):
        with pytest.raises(ValueError, match="--shared_state"):
            check_resume(ck_args, resumed)

    class Untouched:  # a scene that fails the test when it is used
        def __getattr__(self, name):
            raise AssertionError(f"the scene's {name} was read before the checkpoint was refused")

    motion = _pair_motion(kin, tmp_path)
    pairs, rows = PairMDP(kin, motion, synthetic_mdp.default_q), MDP(kin, motion, synthetic_mdp.default_q)
    before = {"algo": "supertrack", "goal_frames": 10, "hist": 10, "amp": "none"}  # a run from before the flag
    ck_off, ck_on = {"args": before, "pi": {}}, {"args": {**before, "shared_state": True}, "pi": {}}
    with pytest.raises(ValueError, match="--shared_state"):
        evaluate_group(Untouched(), kin, motion, pairs, [ck_off, ck_on], 1)
    one_robot, two_robot = SimpleNamespace(device="cpu"), SimpleNamespace(device="cpu", instance_clip=torch.arange(len(motion.names)))
    for env, task, ck, why in ((two_robot, rows, ck_on, "PairMDP"), (one_robot, pairs, ck_on, "--paired"), (two_robot, pairs, ck_off, "PairMDP")):
        with pytest.raises(ValueError, match=f"--shared_state.*{why}"):
            evaluate(env, kin, motion, task, ck)


def test_evaluation_reads_the_runs_flag(tmp_path):
    """ndm_gym.evaluate builds the pairs' task (PairMDP) when the evaluated run had --shared_state: as --run_dir's args.json says,
    else (no args.json there) as --ckpt's arguments say; without either, the one-robot task. A run from before the flag had
    it off."""
    import json

    from ndm_gym.evaluate import run_shared_state

    ck = tmp_path / "ckpt_000004.pt"
    torch.save({"args": {"shared_state": True}, "pi": {}}, ck)
    assert run_shared_state(str(tmp_path), str(ck)) is True and run_shared_state(str(tmp_path), None) is False
    for flag in (True, False):  # args.json first
        (tmp_path / "args.json").write_text(json.dumps({"shared_state": flag}))
        assert run_shared_state(str(tmp_path), str(ck)) is flag
    (tmp_path / "args.json").write_text(json.dumps({"algo": "supertrack"}))
    assert run_shared_state(str(tmp_path), str(ck)) is False


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
@pytest.mark.parametrize("config, grip", [("two-g1-supertrack", True), ("two-g1-supermimic", False)], ids=["supertrack-grip", "supermimic"])
def test_shared_state_trains_and_evaluates(tmp_path, config, grip):
    """--shared_state in train.py and ndm_gym.evaluate: a run of the configuration on the hold pair (test_grip.write_hold_pair,
    300 frames) with its systems options (two-g1-supertrack's --st_wm_fused, two-g1-supermimic's --critic_fused, both
    --fused_adam), with the grip for two-g1-supertrack, 64 robots, 8 iterations, a checkpoint every 4: the three graphs
    captured, no row non-finite, --shared_state in args.json; the last checkpoint evaluated with --paired (and the run's grip),
    both sides' results finite. Refused, a non-zero exit naming the flag: the checkpoint evaluated without --paired (Review
    Focus 2)."""
    from test_grip import write_hold_pair

    pair, log = tmp_path / "pair", tmp_path / "run"
    write_hold_pair(pair, T=300, window=(10, 290))  # 300 frames: test_grip's run's, for --no_sync's imagination starts
    clips, with_grip = ["--motions", "interhuman", "--motion_dir", str(pair)], ["--grip"] if grip else []
    r = run("-m", "ndm_gym.train", "--config", config, "--shared_state", *clips, *with_grip, "--num_envs", "64", "--pi_batch", "256",
            "--wm_batch", "256", "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "1", "--ckpt_every", "4", "--iterations", "8",
            "--log_dir", str(log))  # fmt: skip
    for what in ("one collection step", "the world-model update", "the policy update"):
        assert f"captured {what}" in r.stdout, what
    rows = list(csv.DictReader(open(log / "train_log.csv")))
    assert [int(x["iteration"]) for x in rows] == list(range(1, 9)) and all(x["nonfinite"] == "0" for x in rows)
    assert json.load(open(log / "args.json"))["shared_state"] is True
    ck, out = log / "ckpt_000008.pt", tmp_path / "eval.json"
    run("-m", "ndm_gym.evaluate", "--run_dir", str(log), "--ckpt", str(ck), *clips, "--paired", *with_grip, "--out_json", str(out))
    res = json.load(open(out))
    assert len(res) == 1 and set(res[0]["per_clip"]) == {"hold_p1", "hold_p2"}, res
    assert all(math.isfinite(v) for v in res[0]["per_clip"].values()), res[0]["per_clip"]
    r = subprocess.run([sys.executable, "-m", "ndm_gym.evaluate", "--run_dir", str(log), "--ckpt", str(ck), *clips], cwd=REPO,
                       capture_output=True, text=True, timeout=1800)  # fmt: skip
    assert r.returncode != 0 and "--shared_state" in r.stderr and "two-robot scene (--paired)" in r.stderr, (r.returncode, r.stderr[-1500:])


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_scene_rows_are_pairs(tmp_path):
    """The collector's rows are in the order the networks assume (Review Focus 4): the two-robot scene in evaluation mode, the
    three synthetic pairs 1.0 m apart (test_paired_tracking.write_pairs) in 6 envs, every env reset to its pair's first frame.
    Each robot's actual partner terms (PairMDP.partner_terms of the scene's state: row j's partner is row j + n/2) equal its
    reference ones (its frame's and its partner row's), within 1 cm and 0.01, the partner 1 m ahead. And each row is the robot
    that plays its row's frame, its root and joints its reference's: the partner terms alone cannot show it here, as every pair
    starts in one pose (side 1's root the same in every clip, side 2 facing it) and the partner terms are the same seen from
    either side."""
    out = tmp_path / "rows.json"
    write_pairs(tmp_path / "pairs", 1.0)
    run(os.path.abspath(__file__), "--worker", "rows", "--pairs", str(tmp_path / "pairs"), "--out", str(out))
    rec = {k: torch.tensor(v) for k, v in json.load(open(out)).items()}
    act, ref = rec["terms"][:, :9], rec["terms"][:, 9:]
    assert len(act) == 12 and float((act[:, :3] - ref[:, :3]).norm(dim=-1).max()) < 0.01, (act[:, :3], ref[:, :3])
    assert float((act[:, 3:] - ref[:, 3:]).abs().max()) < 0.01, (act[:, 3:], ref[:, 3:])
    assert torch.allclose(ref[:, :3], torch.tensor([1.0, 0.0, 0.0]).expand(12, 3), atol=1e-4), ref[:, :3]
    assert float((rec["p"] - rec["ref_p"]).norm(dim=-1).max()) < 0.01 and float((rec["q"] - rec["ref_q"]).abs().max()) < 0.01


def worker(kind: str, pairs: str, out: str):
    """``--worker rows``: the two-robot scene in evaluation mode, 12 robots (6 envs, the pairs in ``pairs`` cycling), every env
    reset to its pair's first frame; each row's partner terms (PairMDP.partner_terms of the scene's state and frames), root
    position and joints, and its reference's at its frame (the joints within their limits, as reset writes them)."""
    from isaaclab.app import add_launcher_args, launch_simulation

    from ndm_gym.motion.library import MotionLib
    from ndm_gym.motion.sources import interhuman
    from ndm_gym.robots import g1
    from ndm_gym.sim.rigid.isaaclab_mjwarp import PairedTrackingSim, make_sim
    from ndm_gym.tasks.pair_tracking import PairMDP

    assert kind == "rows", kind
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    launcher = p.parse_args([])
    dev = "cuda:0"
    kin = g1.kinematics(dev)
    sim_cfg = make_sim(dev, launcher, paired=True)
    with launch_simulation(sim_cfg, launcher), torch.no_grad():
        motion = MotionLib(interhuman.load(pairs), kin, dev)
        mdp = PairMDP(kin, motion, torch.tensor(g1.default_joint_pos_list(), device=dev))
        env = PairedTrackingSim(sim_cfg, 12, motion, mdp, eval_mode=True)
        env.reset(torch.arange(env.N, device=dev), motion.clip_start[env.instance_clip])
        env.refresh()
        S, (ref_p, _, _, _, ref_q, _) = env.state(), motion.ref_state(env.f)
        rec = {"terms": mdp.partner_terms(S, env.f), "p": S[0], "q": S[4], "ref_p": ref_p, "ref_q": torch.clamp(ref_q, kin.q_lo, kin.q_hi)}
        json.dump({k: v.tolist() for k, v in rec.items()}, open(out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["rows"], required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    cli = ap.parse_args()
    worker(cli.worker, cli.pairs, cli.out)


def _load_tool(name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wm_diagnose_refuses_shared_state(tmp_path):
    """tools/wm_diagnose.py steps one robot's column at a time, so a --shared_state checkpoint's pair world model (rows j and
    j + n/2 are an env's two robots) would be fed rows that are not pairs. The tool refuses such a checkpoint, naming the flag
    and the file, before it builds the world model; a checkpoint without the flag (or from before it) is not refused. The
    flag set by --set_arg is refused too."""
    tool = _load_tool("wm_diagnose")
    path = str(tmp_path / "ckpt_000004.pt")
    with pytest.raises(ValueError, match=r"--shared_state.*ckpt_000004\.pt"):
        tool.refuse_shared_state({"algo": "supertrack", "shared_state": True}, path)
    tool.refuse_shared_state({"algo": "supertrack", "shared_state": False}, path)
    tool.refuse_shared_state({"algo": "supertrack"}, path)


def test_wm_diagnose_refuses_before_building_the_model(tmp_path, monkeypatch):
    """main() reaches the refusal before world_model_from_args and before any trajectory is stepped (here on CPU: the tool's
    device is cuda, so the refusal must come before anything that needs it)."""
    tool = _load_tool("wm_diagnose")
    traj = tmp_path / "traj.npz"
    np_ = pytest.importorskip("numpy")
    np_.savez(traj, names=np_.array(["a"]), s=np_.zeros((2, 1, 3)), u=np_.zeros((2, 1, 3)), xi=np_.zeros((2, 1, 3)),
              alive=np_.ones((2, 1)), clip_len=np_.array([3]))  # fmt: skip
    ck = tmp_path / "ckpt_000004.pt"
    torch.save({"args": {"algo": "supertrack", "shared_state": True}, "wm": {}}, ck)
    built = []
    monkeypatch.setattr(tool, "world_model_from_args", lambda a: built.append(a))
    monkeypatch.setattr(tool.g1, "kinematics", lambda dev: None)
    monkeypatch.setattr(torch, "tensor", lambda x, device=None: torch.as_tensor(x))
    monkeypatch.setattr(torch, "load", lambda p, map_location=None: torch.serialization.load(p, map_location="cpu", weights_only=False))
    monkeypatch.setattr(sys, "argv", ["wm_diagnose", "--traj", str(traj), "--ckpt", str(ck), "--labels", "x", "--out", str(tmp_path / "o.json")])
    with pytest.raises(ValueError, match="--shared_state"):
        tool.main()
    assert not built


def test_fit_refuses_shared_state(monkeypatch, capsys):
    """ndm_gym.wmbench.fit scores single-robot windows, so --shared_state (whose pair world model joins rows j and j + n/2) is
    refused when the arguments are parsed, as --wm_lr and --clips are: exit 2 naming the flag, even with --steps 0 (which would
    otherwise build the pair model and score mis-paired windows). Without the flag the arguments parse."""
    from ndm_gym.wmbench.fit import parse_args

    base = ["fit", "--algo", "supertrack", "--train", "a.pt", "--test", "t=b.pt", "--out", "o.csv", "--steps", "0"]
    monkeypatch.setattr(sys, "argv", base)
    assert parse_args().steps == 0
    monkeypatch.setattr(sys, "argv", [*base, "--paired", "--shared_state"])
    with pytest.raises(SystemExit) as e:
        parse_args()
    assert e.value.code == 2 and "--shared_state" in capsys.readouterr().err


def test_grad_stats_refuses_shared_state():
    """tools/grad_stats.py: a checkpoint whose run had --shared_state, or --set shared_state=1, is refused with an error naming
    the flag where the run's arguments are built (before any model or window); without it the arguments are as before."""
    tool = _load_tool("grad_stats")
    with pytest.raises(ValueError, match="--shared_state"):
        tool.refuse_shared_state({"shared_state": True})
    tool.refuse_shared_state({"shared_state": False})
    tool.refuse_shared_state({})


@pytest.mark.skipif(not HAVE_ISAACLAB, reason="run_arguments imports Isaac Lab's launcher")
def test_grad_stats_run_arguments_refuse_shared_state():
    tool = _load_tool("grad_stats")
    ck_args = {"algo": "supertrack"}
    assert tool.run_arguments(ck_args, [], set())["shared_state"] is False
    with pytest.raises(ValueError, match="--shared_state"):
        tool.run_arguments({**ck_args, "shared_state": True, "paired": True}, [], set())
    with pytest.raises(ValueError, match="--shared_state"):
        tool.run_arguments(ck_args, ["shared_state=1"], set())
