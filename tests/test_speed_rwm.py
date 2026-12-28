"""wmbench/speed_rwm.py: the timing of RWM's world model in its authors' code.

- the clock: only steps and the synchronizations at the segments' ends count (a made-up clock, values by hand);
- the state's 68 numbers and the pose's motion, on robots worked out by hand;
- a step's operators, of both rows: as many as counted by hand, and the same ones on the same sizes with new weights as with a checkpoint's;
- the wiring, on a small network against its formulas written out here: the recorded start states, the empty history, the setpoint of each step, the
  memory and the member carried through a segment, the member's mean as the next state;
- the second row: the network's numbers are the first row's bit for bit, but for the height; the pose by its definition;
- the rows: their columns, the sizes counted by hand;
- the device: one with a number becomes the current one before anything is loaded;
- what is refused.

What needs the authors' code runs in processes of its own (NDM_RWM_V2_RSL_RL names a checkout of github.com/leggedrobotics/rsl_rl_rwm at its release
rwm-v2.0, else these tests are skipped).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from conftest import REPO

SETUP = """
import hashlib, os, sys
import numpy as np
import torch
from ndm_gym.wmbench import speed_rwm

CODE = os.environ["NDM_RWM_V2_RSL_RL"]

def small():
    speed_rwm.NETWORK = {"rnn_type": "gru", "rnn_hidden_dim": 4, "rnn_num_layers": 1, "hidden_dims": (3,), "label_hidden_dims": (3,)}

def checkpoint(path, members=2, state=68):
    \"\"\"A file as the authors' trainer writes it; the weights and the normalization are drawn here.\"\"\"
    from rsl_rl.extensions.recurrent_dynamics import RecurrentWorldModel
    torch.manual_seed(5)
    net = RecurrentWorldModel(state, 29, num_labels=1, ensemble_size=members, state_mean=[0.1 * (i % 5) for i in range(state)],
                              state_std=[1.0 + 0.1 * (i % 3) for i in range(state)], action_mean=[0.02 * (i % 4) for i in range(29)], **speed_rwm.NETWORK)
    torch.save({"world_model_state_dict": net.state_dict(), "iter": 7}, path)

def windows(path, n=6, length=4, turned=False):
    \"\"\"Recorded windows with drawn joints and setpoints: upright robots that face x, or drawn rotations.\"\"\"
    g = np.random.default_rng(3)
    s = g.normal(size=(n, length + 1, 71)).astype(np.float32) * 0.1
    s[..., 3:7] = g.normal(size=(n, length + 1, 4)) if turned else (1.0, 0.0, 0.0, 0.0)
    s[..., 3:7] /= np.linalg.norm(s[..., 3:7], axis=-1, keepdims=True)
    np.savez(path, seed=0, s0=s[:, 0], s1=s[:, 1:], a=g.normal(size=(n, length, 29)).astype(np.float32), xi=g.normal(size=(n, 33)).astype(np.float32),
             f=np.arange(n * length).reshape(n, length), t0=np.zeros(n, np.int64), env=np.zeros(n, np.int64))

def options(*words):
    return ["--rsl_rl_rwm", CODE, "--device", "cpu", "--replay_windows", "6", "--replay_len", "4", "--num_envs", "3", *words]
"""


def _run(code: str) -> None:
    if not os.environ.get("NDM_RWM_V2_RSL_RL"):
        pytest.skip("NDM_RWM_V2_RSL_RL names no checkout of the authors' code")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": REPO, "OMP_NUM_THREADS": "1", "MUJOCO_GL": "disable"}
    r = subprocess.run([sys.executable, "-c", SETUP + textwrap.dedent(code)], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"


def test_only_the_steps_and_the_wait_at_their_end_count(monkeypatch):
    """Two segments of 2 and 1 steps. A step takes 3 s of the processor and leaves 2 s of work on the GPU, a synchronization waits for what is left,
    a restart takes 100 s and leaves 50 s. By hand: 3 + 3 + 4 = 10 s and 3 + 2 = 5 s."""
    from ndm_gym.wmbench import speed_pair, speed_rwm

    now, pending, log = [0.0], [0.0], []

    class Calls:
        def restart(self, k):
            log.append(("restart", k, torch.is_inference_mode_enabled()))
            now[0] += 100.0
            pending[0] += 50.0

        def step(self, j):
            log.append(("step", j, torch.is_inference_mode_enabled()))
            now[0] += 3.0
            pending[0] += 2.0

    def sync():
        now[0] += pending[0]
        pending[0] = 0.0

    monkeypatch.setattr(speed_pair, "time", type("Clock", (), {"perf_counter": staticmethod(lambda: now[0])}))
    assert speed_rwm.time_segments(Calls(), [2, 1], warmup=3, warm_seconds=0.0, sync=sync) == 15.0
    warm, first = [("restart", 0), ("step", 0), ("step", 1), ("step", 0)], [("restart", 0), ("step", 0), ("step", 1)]
    assert [x[:2] for x in log] == [*warm, *first, ("restart", 1), ("step", 0)]
    assert all(x[2] for x in log) and not torch.is_inference_mode_enabled()


def test_the_operators_of_one_step_are_counted():
    """By hand: a sum, a view and a product make three; the restart's own ones do not count. They are this library's: no file of the authors lies
    between its call and them."""
    from ndm_gym.wmbench import speed_rwm

    class Calls:
        def restart(self, k):
            self.x = torch.ones(2, 3) + 1

        def step(self, j):
            self.x = (self.x + 1).view(-1) * 2

    assert speed_rwm.count_operators(Calls()) == (3, 3)


def test_the_state_is_seen_from_the_robot():
    """A robot that lies on its right side: a quarter turn about x takes its y axis up and its z axis to the room's -y. So gravity points along its -y,
    and the room's (1, 2, 3) is its (1, 3, -2). The horizontal position is not among the numbers."""
    from ndm_gym.state import unflatten_state
    from ndm_gym.wmbench.speed_rwm import network_state

    q, qd, half = torch.arange(29) / 10.0, -torch.arange(29) / 5.0, math.sqrt(0.5)
    x = torch.cat((torch.tensor([7.0, 8.0, 0.3, half, half, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), q, qd))
    want = torch.cat((torch.tensor([0.3, 0.0, -1.0, 0.0]), q, torch.tensor([1.0, 3.0, -2.0, 4.0, 6.0, -5.0]), qd))
    got = network_state(unflatten_state(x.unsqueeze(0)))[0]
    assert got.shape == (68,) and torch.allclose(got, want, atol=1e-6)


def _seen(height, down, lin, ang):
    """The 68 numbers of robots with joints at rest."""
    rows = [[h, *d, *([0.0] * 29), *v, *w, *([0.0] * 29)] for h, d, v, w in zip(height, down, lin, ang)]
    return torch.tensor(rows, dtype=torch.double)


def test_the_pose_moves_by_the_velocities_at_both_ends():
    """By hand, a step of 0.02 s that counts the new velocity 0.625 times and the old one 0.375 times.

    - The first robot stands and faces the room's y axis. It walks ahead, at 1 m/s and then at 2, and turns to the left, at 4 rad/s and then at 8: the
      heading grows by 0.02 (5 + 1.5) = 0.13 rad. Its height comes from its motion, not from the network's number, 0.9.
    - The second one does not move, but the network says that gravity has tilted by 0.1 rad towards its nose: it pitches forward by as much.
    - The third is told that gravity points the other way round. No smallest turn leads there: it stays."""
    from ndm_gym.state import XI_DIM
    from ndm_gym.wmbench.speed_rwm import move_pose, placed, with_pose

    def about_z(angle):
        c, s = math.cos(angle), math.sin(angle)
        return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.double)

    down, rest = (0.0, 0.0, -1.0), (0.0, 0.0, 0.0)
    old = _seen([0.7, 0.7, 0.7], [down] * 3, [(1.0, 0.0, 0.0), rest, rest], [(0.0, 0.0, 4.0), rest, rest])
    new = _seen([0.9, 0.7, 0.7], [down, (math.sin(0.1), 0.0, -math.cos(0.1)), (0.0, 0.0, 1.0)], [(2.0, 0.0, 0.0), rest, rest], [(0.0, 0.0, 8.0), rest, rest])
    p, R = torch.tensor([[3.0, 4.0, 0.7]] * 3, dtype=torch.double), torch.stack((about_z(math.pi / 2), about_z(0.0), about_z(0.0)))
    context = with_pose(torch.zeros(3, XI_DIM, dtype=torch.double), p, R)
    S = placed(old, context)
    assert torch.allclose(S[0], p) and torch.allclose(S[1], R) and torch.allclose(S[2][0], torch.tensor([0.0, 1.0, 0.0], dtype=torch.double))
    p1, R1, v1, w1, q, qd, seen = move_pose(S, old, new)
    heading = math.pi / 2 + 0.13
    v = 2 * torch.tensor([math.cos(heading), math.sin(heading), 0.0], dtype=torch.double)
    assert torch.allclose(R1[0], about_z(heading)) and torch.allclose(v1[0], v) and torch.allclose(w1[0], torch.tensor([0.0, 0.0, 8.0], dtype=torch.double))
    assert torch.allclose(p1[0], p[0] + 0.02 * (0.625 * v + 0.375 * torch.tensor([0.0, 1.0, 0.0], dtype=torch.double)))
    c, s = math.cos(0.1), math.sin(0.1)
    assert torch.allclose(R1[1], torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.double)) and torch.allclose(p1[1], p[1])
    assert torch.allclose(R1[2], R[2]) and torch.allclose(p1[2], p[2]) and torch.isfinite(torch.cat([x.flatten() for x in (p1, R1, v1, w1)])).all()
    assert torch.allclose(seen[:, 0], p1[:, 2]) and torch.equal(seen[:, 1:], new[:, 1:]) and abs(float(seen[0, 0]) - 0.7) < 1e-12


@pytest.mark.parametrize("members,pose,count,ours", [(5, False, 94, 1), (5, True, 214, 121), (1, False, 57, 1), (1, True, 177, 121)])
def test_new_weights_run_the_same_operators_on_the_same_sizes(tmp_path, members, pose, count, ours):
    """The network's declared sizes, one step: with a checkpoint's weights on recorded windows, and with --fresh. In the authors' step one operator is
    this library's, the setpoint's. With the pose there are 120 more: the answer's parts put in their places (7), the pose read from the context, moved
    and set (109), and handed on (4). The first step also computes the replay's range, 8 more (two differences, a sum, a product, a slice, a view, the
    least and the most)."""
    _run(f"""
    from torch.utils._python_dispatch import TorchDispatchMode
    class List(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {{}}))
            sizes = lambda x: [(tuple(t.shape), str(t.dtype)) for t in torch.utils._pytree.tree_leaves(x) if isinstance(t, torch.Tensor)]
            done.append((str(func), sizes((args, kwargs)), sizes(out)))
            return out
    windows("{tmp_path}/w.npz", turned=True); speed_rwm.authors_code(CODE); checkpoint("{tmp_path}/model_7.pt", members={members})
    lists = []
    for words in (["--checkpoint", "{tmp_path}/model_7.pt", "--replay", "{tmp_path}/w.npz"], ["--fresh", "--members", "{members}"]):
        args = speed_rwm.parse_args(options("--out", "o.csv", *words))
        weights, members = speed_rwm.load_weights(args.checkpoint)[:2] if args.checkpoint else (None, args.members)
        assert members == {members}
        states, actions, context = speed_rwm.load_windows(args)
        assert states.shape == (6, 5, 68) and actions.shape == (6, 4, 29) and context.shape == (6, 42)
        dynamics = speed_rwm.build_dynamics(speed_rwm.state_only_task(3, "cpu", {pose}), states, actions, members, weights, "cpu")
        assert dynamics.world_model.training and (dynamics.history_length, dynamics.state_bound_margin) == (32, 5.0)
        calls = speed_rwm.ImaginedSegments(dynamics, states, actions, context, torch.arange(3).unsqueeze(0))
        assert (speed_rwm.count_operators(calls), speed_rwm.count_operators(calls)) == (({count} + 8, {ours}), ({count}, {ours}))
        done = []
        with torch.inference_mode():
            calls.restart(0)
            with List():
                calls.step(0)
        lists.append(done)
        assert float(states[0].abs().max()) > 0 and all(torch.isfinite(x).all() for x in calls.rollout.state)
    assert len(lists[0]) == {count} and lists[0] == lists[1]
    """)


def test_the_steps_are_the_formulas_on_the_recorded_windows(tmp_path):
    """Three robots over two segments of six windows: the state after each step against the GRU's and the heads' formulas, written out."""
    _run(f"""
    small(); windows("{tmp_path}/w.npz"); speed_rwm.authors_code(CODE); checkpoint("{tmp_path}/model_7.pt")
    from rsl_rl.extensions.recurrent_dynamics import RecurrentDynamics
    args = speed_rwm.parse_args(options("--out", "o.csv", "--checkpoint", "{tmp_path}/model_7.pt", "--replay", "{tmp_path}/w.npz"))
    weights, members, digest = speed_rwm.load_weights(args.checkpoint)
    assert members == 2 and digest == hashlib.sha256(open(args.checkpoint, "rb").read()).hexdigest()
    states, actions, context = speed_rwm.load_windows(args)
    w = np.load("{tmp_path}/w.npz")
    schedule = torch.tensor([[0, 1, 2], [3, 4, 5]])
    dynamics = speed_rwm.build_dynamics(speed_rwm.state_only_task(3, "cpu"), states, actions, members, weights, "cpu")
    assert type(dynamics).step is RecurrentDynamics.step and dynamics.world_model.ensemble_size == 2
    calls = speed_rwm.ImaginedSegments(dynamics, states, actions, context, schedule)
    W = {{k: v.double() for k, v in weights.items()}}
    mean, std, amean = W["state_mean"], W["state_std"], W["action_mean"]
    assert abs(float(std[1]) - 1.1) < 1e-6 and abs(float(amean[3]) - 0.06) < 1e-6
    def flat(s):   # upright, facing x: the height, gravity straight down, the joints, the velocities as in the room, the joints' velocities
        out = np.zeros(68); out[0] = s[2]; out[1:4] = [0, 0, -1]; out[4:33] = s[13:42]; out[33:39] = s[7:13]; out[39:68] = s[42:71]; return torch.tensor(out)
    def gru(x, h):
        r, z, n = [(W["rnn.weight_ih_l0"][4 * i : 4 * i + 4] @ x + W["rnn.bias_ih_l0"][4 * i : 4 * i + 4],
                    W["rnn.weight_hh_l0"][4 * i : 4 * i + 4], W["rnn.bias_hh_l0"][4 * i : 4 * i + 4]) for i in range(3)]
        reset, update = torch.sigmoid(r[0] + r[1] @ h + r[2]), torch.sigmoid(z[0] + z[1] @ h + z[2])
        return (1 - update) * torch.tanh(n[0] + reset * (n[1] @ h + n[2])) + update * h
    heads = sorted(k for k in W if k.startswith("mean_heads.0.") and k.endswith("weight"))
    assert len(heads) == 2
    def head(member, x):
        a, b = (k.replace("mean_heads.0.", f"mean_heads.{{member}}.") for k in heads)
        return W[b] @ torch.relu(W[a] @ x + W[a.replace("weight", "bias")]) + W[b.replace("weight", "bias")]
    with torch.inference_mode():
        for k in (0, 1):
            calls.restart(k)
            chosen = calls.rollout.model_ids.tolist()
            assert float(calls.rollout.hidden_state.abs().max()) == 0.0 and float(calls.rollout.action_history.abs().max()) == 0.0
            x = [flat(w["s0"][i]) for i in schedule[k].tolist()]; h = [torch.zeros(4, dtype=torch.double) for _ in range(3)]
            for j in range(4):
                calls.step(j)
                for r, i in enumerate(schedule[k].tolist()):
                    u = torch.tensor(w["a"][i, j]).double()
                    h[r] = gru(torch.cat(((x[r] - mean) / std, u - amean)), h[r])
                    x[r] = ((x[r] - mean) / std + head(chosen[r], h[r])) * std + mean
                    assert float((calls.rollout.state[0][r].double() - x[r]).abs().max()) < 1e-4, (k, j, r)
                    assert torch.equal(calls.rollout.action_history[r, -1], torch.tensor(w["a"][i, j]))
                assert calls.rollout.model_ids.tolist() == chosen
    low, high = dynamics._get_state_bounds()
    s = torch.stack([flat(v) for v in w["s1"].reshape(-1, 71)]).float()
    least, most = s.amin(0), s.amax(0)
    assert torch.allclose(low, least - 5 * (most - least), atol=1e-5) and torch.allclose(high, most + 5 * (most - least), atol=1e-5)
    """)


def test_the_second_row_moves_the_pose_beside_the_same_network(tmp_path):
    """Two steps of both rows from the same recorded states. In the first step the network reads the same numbers and says the same, bit for bit; of the
    next 68 numbers the height alone differs, which is the moved position's. The pose by its definition: the tilt is the predicted direction of
    gravity, the velocities are the predicted ones in the room's axes, the place comes from the velocities at the step's two ends. The second step
    starts from the pose that the first one handed on."""
    _run(f"""
    from ndm_gym.state import unflatten_state
    windows("{tmp_path}/w.npz", turned=True); speed_rwm.authors_code(CODE); checkpoint("{tmp_path}/model_7.pt", members=5)
    args = speed_rwm.parse_args(options("--out", "o.csv", "--checkpoint", "{tmp_path}/model_7.pt", "--replay", "{tmp_path}/w.npz"))
    weights, members, _ = speed_rwm.load_weights(args.checkpoint)
    states, actions, context = speed_rwm.load_windows(args)
    said, after = {{}}, {{}}
    for pose in (False, True):
        dynamics = speed_rwm.build_dynamics(speed_rwm.state_only_task(6, "cpu", pose), states, actions, members, weights, "cpu")
        def keep(module, x, y, pose=pose):   # the first step's
            said.setdefault(pose, (*x, *y))
        dynamics.world_model.register_forward_hook(keep)
        calls = speed_rwm.ImaginedSegments(dynamics, states, actions, context, torch.arange(6).unsqueeze(0))
        torch.manual_seed(2)
        with torch.inference_mode():
            calls.restart(0)
            one = dynamics.step(calls.rollout, calls.actions[0])
            after[pose] = one, dynamics.step(one[0], calls.actions[1])[0]
    a, b = said[False], said[True]
    assert len(a) == len(b) == 7 and all(torch.equal(x, y) for x, y in zip(a, b))   # state, action and memory in; mean, spread, label and memory out
    (flat, *a), (moved, *b) = after[False][0], after[True][0]
    assert all(torch.equal(x, y) for x, y in zip(a, b))   # reward, termination (the range's check of the network's answer), disagreement
    for name in ("goal", "action_history", "hidden_state", "model_ids"):
        assert torch.equal(getattr(flat, name), getattr(moved, name)), name
    p, R, v, w, q, qd, seen = moved.state
    assert len(flat.state) == 1 and flat.state[0].shape == seen.shape == (6, 68) and torch.equal(seen[:, 1:], flat.state[0][:, 1:])
    assert torch.equal(seen[:, 0], p[:, 2]) and not torch.equal(seen[:, 0], flat.state[0][:, 0])
    before = unflatten_state(torch.tensor(np.load("{tmp_path}/w.npz")["s0"]))[:3]
    for (p0, _, v0), state in ((before, moved.state), (moved.state[:3], after[True][1].state)):
        p, R, v, w, _, _, seen = (x.double() for x in state)
        _, down, _, lin, ang, _ = seen.split((1, 3, 29, 3, 3, 29), dim=-1)
        assert float((R @ R.mT - torch.eye(3)).abs().max()) < 1e-5 and float((torch.linalg.det(R) - 1).abs().max()) < 1e-5
        assert float((-R[:, 2] - down / down.norm(dim=-1, keepdim=True)).abs().max()) < 1e-5
        assert float((v - (R @ lin[..., None])[..., 0]).abs().max()) < 1e-5 and float((w - (R @ ang[..., None])[..., 0]).abs().max()) < 1e-5
        assert float((p - p0.double() - 0.02 * (0.625 * v + 0.375 * v0.double())).abs().max()) < 1e-5
    xi = torch.tensor(np.load("{tmp_path}/w.npz")["xi"])
    assert torch.equal(moved.context, torch.cat((xi, moved.state[0], moved.state[1][..., :2].reshape(6, 6)), -1)) and torch.equal(flat.context, context)
    """)


@pytest.mark.parametrize("fresh", [True, False])
def test_two_rows_say_what_was_timed(tmp_path, fresh):
    """Five steps of three robots in segments of 4 and 1. The sizes by hand: a GRU of 4 on 97 inputs has 3 (4 x 97 + 4 x 4 + 8) = 1,236 numbers,
    a head of 3 has 4 x 3 + 3 + 3 x 68 + 68 = 287, a label head 15 + 4 = 19, the bounds of the spread 136 a member: 1236 + 2 (2 x 287 + 19 + 136)."""
    words = '"--fresh", "--members", "2"' if fresh else f'"--checkpoint", "{tmp_path}/model_7.pt", "--replay", "{tmp_path}/w.npz"'
    _run(f"""
    small()
    if not {fresh}:
        windows("{tmp_path}/w.npz"); sys.path.insert(0, CODE); checkpoint("{tmp_path}/model_7.pt")
        for name in [k for k in sys.modules if k.split(".")[0] == "rsl_rl"]: del sys.modules[name]
        sys.path.remove(CODE)
    speed_rwm.main(options("--out", "{tmp_path}/o.csv", "--steps", "5", "--warmup", "2", "--warm_seconds", "0", {words}))
    head, *rows = open("{tmp_path}/o.csv").read().splitlines()
    assert head == "pair,mode,envs,robots,steps,seconds,robot_steps_per_s,pair_steps_per_s,ms_per_step,amp,gpu,driver,peak_mem_gb,detail"
    from rsl_rl.extensions.recurrent_dynamics import RecurrentWorldModel
    assert sum(p.numel() for p in RecurrentWorldModel(68, 29, 1, 2, **speed_rwm.NETWORK).parameters()) == 2694 == 1236 + 2 * (2 * 287 + 19 + 136)
    digest = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    file, counts = os.path.join(CODE, "rsl_rl/extensions/recurrent_dynamics.py"), []
    pair, mode = ("drawn", "rwm_single_drawn") if {fresh} else ("w.npz", "rwm_single_replay")
    what = ["the state as the authors keep it", "with the horizontal position and the heading"]
    for row, end, words, ours in zip(rows, ("", "_pose"), what, (1, 121), strict=True):
        v = dict(zip(head.split(","), row.split(",", 13)))
        want = dict(pair=pair, mode=mode + end, envs="3", robots="3", steps="5", amp="none", gpu="none", driver="none")
        assert {{k: v[k] for k in want}} == want
        assert abs(float(v["robot_steps_per_s"]) * float(v["seconds"]) - 15) < 0.5 and abs(float(v["ms_per_step"]) * 5 - 1e3 * float(v["seconds"])) < 0.2
        d = v["detail"].split(" | ")
        assert d[0] == "RWM v2.0 0.00 M parameters state 68 actions 29 labels 1 gru 1x4 members 2 heads 3 label heads 3 history 32 margin 5.0", d[0]
        assert d[1] == f"authors' step rsl_rl_rwm 5d9688892099 recurrent_dynamics.py {{digest(file)}} eager tf32 matmul False cudnn True", d[1]
        assert d[2] == f"state and action to the next state, {{words}}", d[2]
        assert d[3] == ("new weights (seed 0)" if {fresh} else "model_7.pt " + digest("{tmp_path}/model_7.pt")), d[3]
        assert d[4] == f"windows {{pair}}: 6 of 4 steps (seed 0), segments [4, 1], restarts untimed", d[4]
        assert d[7].startswith("operators ") and d[7].endswith(f", of this library {{ours}}"), d[7]
        counts.append(int(d[7].split(",")[0].split()[1]))
    assert counts[1] == counts[0] + 120
    """)


@pytest.mark.parametrize("device, current", [("cuda:2", ["cuda:2"]), ("cuda:0", ["cuda:0"]), ("cuda", []), ("cpu", [])])
def test_a_device_with_a_number_becomes_the_current_one(device, current, monkeypatch):
    """The waits, the peak of the memory, the card's name and its driver are those of the current device. No GPU is needed: ``set_device`` is
    replaced, and the program stops at the first thing that it loads, the authors' code."""
    from ndm_gym.wmbench import speed_rwm

    class FirstLoad(Exception):
        pass

    def stop(checkout):
        raise FirstLoad

    seen = []
    monkeypatch.setattr(torch.cuda, "set_device", seen.append)
    monkeypatch.setattr(speed_rwm, "authors_code", stop)
    with pytest.raises(FirstLoad):
        speed_rwm.main(["--rsl_rl_rwm", "none", "--fresh", "--device", device, "--out", "none.csv"])
    assert seen == current


def test_other_code_is_refused(tmp_path):
    """No checkout, another commit, a changed file, another rsl_rl: the row names the authors' release, so nothing else may run."""
    from ndm_gym.wmbench.speed_rwm import authors_code

    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(tmp_path / "other")]
    (tmp_path / "other").mkdir()
    subprocess.run([*git[:-2], "init", "-q", git[-1]], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "another"], check=True)
    with pytest.raises(ValueError, match="not a checkout of github.com/leggedrobotics/rsl_rl_rwm at 5d9688892099"):
        authors_code(str(tmp_path / "other"))
    with pytest.raises(ValueError, match="--rsl_rl_rwm .*missing"):
        authors_code(str(tmp_path / "missing"))
    _run(f"""
    import subprocess
    copy = "{tmp_path}/copy"
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", CODE, copy], check=True)
    subprocess.run(["git", "-C", copy, "checkout", "-q", speed_rwm.COMMIT], check=True)
    def refused(words, path, error):
        try:
            speed_rwm.authors_code(path)
        except error as e:
            assert words in str(e), str(e); return
        raise SystemExit("not refused: " + words)
    refused("not a checkout", os.path.join(copy, "rsl_rl"), ValueError)   # a folder of it
    open(os.path.join(copy, "rsl_rl/extensions/recurrent_dynamics.py"), "a").write("# one more line\\n")
    refused("is changed", copy, ValueError)
    subprocess.run(["git", "-C", copy, "checkout", "-q", "."], check=True)
    assert speed_rwm.authors_code(copy).startswith("rsl_rl_rwm 5d9688892099 recurrent_dynamics.py ")
    refused("already imported", CODE, RuntimeError)
    """)


def test_other_files_are_refused(tmp_path):
    """A checkpoint of another trainer, and one whose world model has other sizes."""
    _run(f"""
    small(); speed_rwm.authors_code(CODE)
    torch.save({{"policy": {{}}}}, "{tmp_path}/policy.pt")
    try:
        speed_rwm.load_weights("{tmp_path}/policy.pt"); raise SystemExit("a policy")
    except ValueError as e:
        assert "no world_model_state_dict" in str(e)
    checkpoint("{tmp_path}/model_7.pt", state=73)
    states, actions, _ = speed_rwm.load_windows(speed_rwm.parse_args(options("--out", "o.csv", "--fresh")))
    try:
        speed_rwm.build_dynamics(speed_rwm.state_only_task(3, "cpu"), states, actions, 2, speed_rwm.load_weights("{tmp_path}/model_7.pt")[0], "cpu")
    except RuntimeError as e:
        assert "size mismatch" in str(e); sys.exit(0)
    raise SystemExit("a state of 73 numbers")
    """)


def test_the_arguments():
    from ndm_gym.wmbench.speed_rwm import parse_args

    base = ["--rsl_rl_rwm", "code", "--out", "o.csv"]
    a = parse_args([*base, "--fresh"])
    assert (a.members, a.num_envs, a.steps, a.warmup, a.warm_seconds) == (5, 4096, 200, 20, 1.0)
    assert (a.replay_windows, a.replay_len, a.replay_seed, a.device) == (8192, 32, 0, "cuda:0")
    assert parse_args([*base, "--fresh", "--members", "1"]).members == 1
    files = ["--checkpoint", "m.pt", "--replay", "w.npz"]
    assert not parse_args([*base, *files]).fresh and parse_args([*base, "--fresh", "--replay", "w.npz"]).replay == "w.npz"
    for bad in ([], files[:2], files[2:], ["--fresh", *files], [*files, "--members", "5"], ["--fresh", "--members", "0"], ["--fresh", "--num_envs", "0"],
                ["--fresh", "--steps", "0"], ["--fresh", "--warmup", "-1"]):  # fmt: skip
        with pytest.raises(SystemExit):
            parse_args([*base, *bad])
