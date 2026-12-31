"""The two-robot scene's check for a diverged simulation (PairedTrackingSim.drop_diverged): an env whose state after a training step is not
finite, or beyond STATE_BOUND, ends its episode as terminated, its state before the step in place of the diverged one, and starts anew; the
other envs go on as without it. Evaluation has no such check. The scene and a training run in processes of this file (``--worker``, marked
slow: a GPU and Isaac Lab)."""

import argparse
import csv
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_paired_tracking import HAVE_ISAACLAB, HAVE_SIM, REPO, write_pairs

STEPS, AT, ENV, ROBOT = 12, 4, 2, 1  # env 2's second robot diverges in the scene's step 4 of 12
CALL = 20  # and in a training's 20th collection step, the 4th after its warm-up


@pytest.mark.skipif(not HAVE_ISAACLAB, reason="the scene's module needs Isaac Lab")
def test_a_diverged_env_keeps_the_state_before():
    """drop_diverged: a value that is not finite, or beyond STATE_BOUND in either direction, in any part of either robot's next state puts
    both robots' states before the step in its place and flags both; the other envs' states are the next ones bit for bit, and
    so is everything where no env diverged, up to the bound."""
    from ndm_gym.sim.rigid.isaaclab_mjwarp import STATE_BOUND, PairedTrackingSim

    assert STATE_BOUND == 1e3
    P = 5
    g = torch.Generator().manual_seed(0)
    shapes = ((3,), (3, 3), (3,), (3,), (29,), (29,))  # state()'s: root position, rotation, velocities, joints, joint velocities
    S, S1 = (tuple(torch.randn(2 * P, *s, generator=g) for s in shapes) for _ in range(2))
    S1[5][2, 7], S1[2][P + 4, 1] = 1e3, -1e3  # at the bound: kept
    sim = SimpleNamespace(P=P, n_diverged=torch.zeros((), dtype=torch.long))
    out, bad = PairedTrackingSim.drop_diverged(sim, S, S1)
    assert not bad.any() and int(sim.n_diverged) == 0 and all(torch.equal(x, y) for x, y in zip(out, S1))
    n = 0
    for value in (float("nan"), float("inf"), float("-inf"), 1.001e3, -1.001e3):
        for part in range(len(shapes)):
            diverged = tuple(x.clone() for x in S1)
            diverged[part][1].view(-1)[-1] = value  # env 1's first robot
            diverged[part][P + 3].view(-1)[0] = value  # env 3's second robot
            out, bad = PairedTrackingSim.drop_diverged(sim, S, diverged)
            n += 2
            assert bad.tolist() == [False, True, False, True, False] * 2 and int(sim.n_diverged) == n, (value, part)
            for x, x0, x1 in zip(out, S, S1):
                assert torch.equal(x[bad], x0[bad]) and torch.equal(x[~bad], x1[~bad]), (value, part)


def diverging(env) -> torch.Tensor:
    """A mask over the envs: in a step in which env i's entry is set, its robot ROBOT's joint velocities turn NaN after the state
    before the step was read and before the physics, as when the physics itself diverges."""
    import warp as wp

    hit = torch.zeros(env.P, dtype=torch.bool, device=env.device)
    hit_wp, write, robot = wp.from_torch(hit, dtype=wp.bool), env.scene.write_data_to_sim, (env.robot, env.robot_b)[ROBOT]

    def write_and_diverge():
        write()
        qd = robot.data.joint_vel.torch
        robot.write_joint_velocity_to_sim_mask(velocity=torch.where(hit[:, None], float("nan"), qd), env_mask=hit_wp)

    env.scene.write_data_to_sim = write_and_diverge
    return hit


def scene(mode: str, pairs: str, out: str, diverged: bool):
    """PairedTrackingSim on the synthetic pairs, 6 envs, episodes of at most 40 steps, no reset noise: STEPS steps with the
    joints held, by step() (``indexed``) or by step_core and step_tail_masked as one CUDA graph (``graph``, as train.py --collect_graph
    --reset_masked), or in evaluation mode, every robot from its clip's first frame (``eval``). With ``diverged`` env ENV
    diverges in step AT (``diverging``)."""
    from isaaclab.app import add_launcher_args, launch_simulation

    from ndm_gym.motion.library import MotionLib
    from ndm_gym.motion.sources import interhuman
    from ndm_gym.robots import g1
    from ndm_gym.sim.rigid.isaaclab_mjwarp import GraphedStep, PairedTrackingSim, make_sim
    from ndm_gym.tasks.tracking import MDP

    p = argparse.ArgumentParser()
    add_launcher_args(p)
    launcher = p.parse_args([])
    torch.manual_seed(0)
    dev, n = "cuda:0", 12
    kin = g1.kinematics(dev)
    motion = MotionLib(interhuman.load(pairs), kin, dev)
    mdp = MDP(kin, motion, torch.tensor(g1.default_joint_pos_list(), device=dev))
    sim_cfg = make_sim(dev, launcher, paired=True)
    keys = ("s", "s1", "r", "term", "done")
    rec = {k: [] for k in (*keys, "ep_step", "bin_G", "n_diverged")}
    with launch_simulation(sim_cfg, launcher), torch.no_grad():
        if mode == "eval":
            env = PairedTrackingSim(sim_cfg, n, motion, mdp, eval_mode=True)
            env.reset(torch.arange(n, device=dev), motion.clip_start[env.instance_clip])
        else:
            env = PairedTrackingSim(sim_cfg, n, motion, mdp, max_episode_steps=40, reset_noise=False)
        env.refresh()
        a, hit = torch.zeros(n, 29, device=dev), diverging(env)

        def masked():
            tr = env.step_tail_masked(env.step_core(a, env.capture_state()))
            return {k: tr[k] for k in keys}

        graphed = GraphedStep(env, masked, resets=True, name="the masked step")
        for t in range(STEPS):
            hit[ENV] = diverged and t == AT
            if mode == "graph":
                env.robot.data.root_link_vel_w  # current, as GraphedStep makes it before each call
                tr = graphed()
            else:
                tr = env.step(a, env.state())
            for k in keys:
                rec[k].append(tr[k].cpu())
            for k in ("ep_step", "bin_G", "n_diverged"):
                rec[k].append(getattr(env, k).cpu().clone())
    torch.save({k: torch.stack(v) for k, v in rec.items()}, out)


def training(options: list[str]):
    """ndm-train with ``options``, unchanged but for env ENV, which diverges in the CALLth collection step (``diverging``)."""
    from ndm_gym import train

    collect, seen = train.GraphedCollector.__call__, {"calls": 0}

    def counted(self):
        if not seen["calls"]:
            seen["hit"] = diverging(self.env)  # before the step is captured
        seen["calls"] += 1
        seen["hit"][ENV] = seen["calls"] == CALL
        return collect(self)

    train.GraphedCollector.__call__ = counted
    sys.argv = ["ndm-train", *options]
    train.main()


def work(*args: str) -> str:
    """This file's worker with ``args``; what it printed."""
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", *args], cwd=REPO, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:] + r.stderr[-4000:])
    return r.stdout


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the simulator needs a GPU and Isaac Lab")
@pytest.mark.parametrize("mode", ["indexed", "graph"])
def test_a_diverged_env_starts_anew(tmp_path, mode):
    """One robot's joint velocities turn NaN: that step ends the env's episode as terminated for both robots, with the state before it as its next
    state; the next step starts a new episode; every state, reward and start-frame statistic stays finite; the other envs'
    episodes end when they do without it."""
    write_pairs(tmp_path / "pairs", 1.2)
    recs = []
    for diverged in ("", "diverged"):
        out = tmp_path / f"{mode}{diverged}.pt"
        work(mode, str(tmp_path / "pairs"), str(out), diverged)
        recs.append(torch.load(out))
    a, b = recs
    P = a["done"].shape[1] // 2
    mine = torch.tensor([ENV, ENV + P])
    others = torch.tensor([i for i in range(2 * P) if i % P != ENV])
    assert not a["done"][:, mine][: AT + 1].any(), "the env's episode ends on its own before the NaN: the test shows nothing"
    assert a["n_diverged"].tolist() == [0] * STEPS and b["n_diverged"].tolist() == [0] * AT + [1] * (STEPS - AT)
    assert b["term"][AT, mine].all() and b["done"][AT, mine].all() and b["ep_step"][AT, mine].tolist() == [0, 0]
    assert torch.equal(b["s1"][AT, mine], b["s"][AT, mine])
    for k in ("s", "s1", "r", "bin_G"):
        assert torch.isfinite(b[k]).all(), k
    ended = [rec["done"][:, others].cumsum(0) > 0 for rec in (a, b)]  # up to each env's first end: the next start frames are drawn anew
    assert torch.equal(*ended)


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the simulator needs a GPU and Isaac Lab")
def test_evaluation_reports_a_diverged_env(tmp_path):
    """In evaluation mode the same NaN stays in the env's next states, so that its measures are not finite either; no episode is
    counted, and the other envs' states stay finite."""
    write_pairs(tmp_path / "pairs", 1.2)
    work("eval", str(tmp_path / "pairs"), str(tmp_path / "eval.pt"), "diverged")
    rec = torch.load(tmp_path / "eval.pt")
    P = rec["done"].shape[1] // 2
    finite = torch.isfinite(rec["s1"]).all(-1)  # (steps, robots)
    assert finite[:AT].all() and not finite[AT:, ENV + ROBOT * P].any() and rec["n_diverged"].tolist() == [0] * STEPS
    assert finite[:, [i for i in range(2 * P) if i % P != ENV]].all()


def nonfinite(x, name: str = "") -> list[str]:
    """The names of the tensors in ``x``, a checkpoint, that hold a value that is not finite."""
    if torch.is_tensor(x):
        return [] if torch.isfinite(x).all() else [name]
    items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, (list, tuple)) else ()
    return [n for k, v in items for n in nonfinite(v, f"{name}/{k}")]


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
def test_a_training_goes_on(tmp_path):
    """A training in which one env diverges once (two-g1-hold-supermimic on the hold pair of test_grip.write_hold_pair, 64 robots, 8
    iterations) runs to its end, its networks, normalizers and optimizers finite, and says once that one episode ended for it, as
    the partner dance's records count it (stop_rule.py)."""
    from test_grip import write_hold_pair
    from test_partner_dance_round import stop_rule

    pair, log = tmp_path / "pair", tmp_path / "run"
    write_hold_pair(pair, T=300, window=(10, 290))  # 300 frames, as test_shared_state's trainings
    out = work("train", "--config", "two-g1-hold-supermimic", "--motions", "interhuman", "--motion_dir", str(pair), "--num_envs", "64",
               "--pi_batch", "256", "--wm_batch", "256", "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "1", "--ckpt_every", "4",
               "--iterations", "8", "--log_dir", str(log))  # fmt: skip
    assert nonfinite(torch.load(log / "last.pt", map_location="cpu", weights_only=False)) == []
    assert [x["iteration"] for x in csv.DictReader(open(log / "train_log.csv"))] == [str(i) for i in range(1, 9)]
    assert out.count("episodes ended for a diverged simulation") == 1 and stop_rule.diverged_episodes(out) == 1


if __name__ == "__main__":
    sys.path.insert(0, REPO)
    kind, *rest = sys.argv[2:]
    if kind == "train":
        training(rest)
    else:
        scene(kind, rest[0], rest[1], bool(rest[2]))
