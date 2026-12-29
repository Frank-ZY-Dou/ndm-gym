"""HandSuperMimic updates, Wuji world model, replay and training checkpoints."""

import math

import pytest
import torch

from ndm_gym.algos import ALGOS, WUJI_REORIENTATION_ALGOS, world_model_from_args
from ndm_gym.algos.hand_algos import HandSuperMimic
from ndm_gym.algos.wuji_reorientation_algos import NATIVE_FORMAT, WujiHandSuperMimic, load_checkpoint
from ndm_gym.algos.wuji_reorientation_learner import Learner, TrainingConfig, replay_buffer
from ndm_gym.core.rotations import quat_to_mat
from ndm_gym.tasks.wuji_reorientation import HandGeometry, observation_frame, physical_state
from ndm_gym.train_wuji_reorientation import parse_args, train
from ndm_gym.worldmodels.wuji_reorientation import WujiReorientationWorldModel


def geometry():
    return HandGeometry(torch.zeros(20), -torch.ones(20), torch.ones(20), torch.zeros(3),
                        torch.eye(3), torch.zeros(3), torch.eye(3), torch.zeros(3), torch.ones(20),
                        torch.zeros(20), torch.ones(20))


def test_wuji_reorientation_config_and_rejections(tmp_path):
    args = parse_args(["--scene", str(tmp_path), "--out", str(tmp_path / "new")])
    assert args.algo == "hand-supermimic" and args.horizon == 32
    assert parse_args(["--out", "run", "--horizon", "3"]).horizon == 3
    assert args.task == "wuji-hand2-reorientation"
    assert (args.seed, args.num_envs, args.iterations, args.wm_only_iters, args.save_interval) == (42, 1024, 8000, 500, 500)
    with pytest.raises(FileNotFoundError, match="scene.json"):
        train(args)
    assert not args.out.exists()
    base = ["--scene", str(tmp_path), "--out", str(tmp_path)]
    for invalid in (["--horizon", "0"], ["--algo", "supertrack"], ["--iterations", "0"], ["--num-envs", "1"], ["--seed", "-1"],
                    ["--wm-only-iters", "-1"], ["--save-interval", "0"], ["--iterations", "2"]):
        with pytest.raises(SystemExit):
            parse_args(base + invalid)
    args = parse_args(base + ["--iterations", "3", "--wm-only-iters", "1", "--no-compile", "--seed", "7"])
    assert (args.iterations, args.wm_only_iters, args.compile, args.seed) == (3, 1, False, 7)
    with pytest.raises(FileExistsError):
        train(args)


def test_wuji_reorientation_registry_and_physical_targets():
    key = "hand-supermimic"
    assert key not in ALGOS and set(WUJI_REORIENTATION_ALGOS) == {key}
    algo = WUJI_REORIENTATION_ALGOS[key]
    wm = world_model_from_args(dict(task="wuji-hand2-reorientation", algo=key, wm_hidden=[12]))
    assert isinstance(wm, WujiReorientationWorldModel)
    with pytest.raises(ValueError, match="wuji-hand2-reorientation"):
        world_model_from_args(dict(task="pen", algo=key, wm_hidden=[12]))
    x = torch.zeros(2, 58)
    x[:, 43:52] = torch.eye(3).flatten()
    u = torch.ones(2, 20)
    ctx = torch.randn(2, 115)
    target = algo.setpoint(u, torch.zeros_like(u), torch.tensor([19, 20]), torch.zeros(20), -u, u)
    torch.testing.assert_close(target[0], torch.zeros(20))
    torch.testing.assert_close(target[1], torch.full((20,), .15))
    torch.testing.assert_close(wm.inputs(x, u, ctx), torch.cat((x, ctx, u), -1))
    with torch.no_grad():
        wm.net[-1].bias[[0, 42, 45, 51]] = torch.tensor([.2, .01, math.pi/2, .8])
    pred, logits = wm(x, u, ctx)
    torch.testing.assert_close(pred, wm.step(x, u, ctx))
    assert logits.shape == (2, 32)
    torch.testing.assert_close(pred[0, 43:52], torch.tensor([0., -1., 0., 1., 0., 0., 0., 0., 1.]), atol=1e-6, rtol=0)
    delta = wm.targets(x, pred)
    assert delta.shape == (2, 52)
    torch.testing.assert_close(delta[0, [0, 42, 45, 51]], torch.tensor([.2, .01, math.pi/2, .8]))
    with pytest.raises(ValueError):
        wm.step(x, u, torch.zeros(2, 114))


def test_wuji_wm_action_gradients_and_layout():
    algo = WUJI_REORIENTATION_ALGOS["hand-supermimic"]
    wm = algo.world_model_cls({"wm_hidden": [32]})
    with torch.no_grad():
        wm.net[-1].weight.normal_(0, .015)

    state = dict(format_version=NATIVE_FORMAT, config=dict(wm_hidden=[32], control_hz=50, horizon=32,
                 task="wuji-hand2-reorientation", algo="hand-supermimic"),
                 joint_names=[f"right_finger{i}_joint{j}" for i in range(1, 6) for j in range(1, 5)],
                 contact_dim=32, context_names=[("geom_friction", 66), ("actuator_kp_ratios", 20), ("actuator_kd_ratios", 20)],
                 modules=dict(wm=wm.state_dict()))
    restored = algo.world_model_from_checkpoint(state)
    x = torch.randn(5, 58)
    x[:, 43:52] = torch.eye(3).flatten()
    u, ctx = torch.randn(5, 20, requires_grad=True), torch.randn(5, 115)
    y, contacts = restored(x, u, ctx)
    torch.testing.assert_close(y, wm.step(x, u, ctx))
    (y.square().mean() + contacts.square().mean()).backward()
    assert torch.isfinite(u.grad).all() and u.grad.abs().sum() > 0
    state["context_names"].reverse()
    with pytest.raises(ValueError, match="context"):
        algo.world_model_from_checkpoint(state)
    state["context_names"].reverse()
    state["modules"]["wm"]["delta_norm.var"][1] = -1
    with pytest.raises(ValueError, match="statistics"):
        algo.world_model_from_checkpoint(state)


def test_imagination_observation_matches_the_released_geometry():
    task = geometry()
    task.palm = quat_to_mat(torch.randn(4))
    task.origin = torch.randn(3)
    task.tag_pos = torch.randn(3)
    task.tag_matrix = quat_to_mat(torch.randn(4))
    q, v, goal = torch.randn(7, 27), torch.randn(7, 26), torch.randn(7, 4)
    x = physical_state(q, v, task.origin, task.palm)
    u, a = torch.randn(7, 20), torch.randn(7, 20)
    ref = observation_frame(q[:, :20], q[:, 20:], goal, u, a, task.lower, task.upper, task.tag_pos, task.tag_matrix)
    torch.testing.assert_close(task.frame(x, quat_to_mat(goal), u, a), ref)


def test_native_optimizer_boundaries_and_checkpoint(tmp_path):
    torch.manual_seed(6)
    cfg = TrainingConfig(wm_hidden=(32, 32), wm_batch=8, pi_batch=8, horizon=4, wm_batches=2,
                         critic_epochs=1, critic_minibatches=2, compile=False)
    task = geometry()
    learner = Learner(task, cfg, "cpu")
    replay = replay_buffer(12, 8, "cpu")
    for i in range(16):
        x = torch.randn(8, 58) * .01
        x[:, 43:52] = torch.eye(3).flatten()
        drop = torch.arange(8) == i % 8
        tr = dict(s=x, s1=x.clone(), u=torch.randn(8, 20) * .1, xi=torch.randn(8, 115), contact=torch.zeros(8, 32),
                  history=torch.randn(8, 3, 69), previous=torch.zeros(8, 20), goal=quat_to_mat(torch.randn(8, 4)),
                  ep_step=torch.full((8,), 21 + i), hold=torch.zeros(8), done=drop, f=drop)
        tr["s1"][:, :20] += tr["u"] * .03
        replay.add(tr)
        learner.observe(tr)
    def copy_weights():
        return {k: torch.cat([p.detach().flatten() for p in m.parameters()]) for k, m in learner.modules.items()}

    before = copy_weights()
    metrics = learner.update(replay, policy=False)
    warm = copy_weights()
    assert set(k for k in warm if not torch.equal(warm[k], before[k])) == {"wm", "fail_head"}
    assert all(torch.isfinite(v) for v in metrics.values())
    assert learner.wm.norm.count == 128 and learner.wm.delta_norm.count == 128
    metrics = learner.improve_policy(replay)
    after = copy_weights()
    assert set(k for k in after if not torch.equal(after[k], warm[k])) == {"actor", "critic"}
    assert all(torch.isfinite(v) for v in metrics.values())
    assert metrics["actor_grad"] > 0
    ck = learner.checkpoint(3, 128, 2.0)
    torch.save(ck, tmp_path / "model.pt")
    obj = load_checkpoint(tmp_path / "model.pt")
    assert obj["config"]["algo"] == "hand-supermimic"
    actor = WujiHandSuperMimic.actor_from_checkpoint(obj)
    wm = WujiHandSuperMimic.world_model_from_checkpoint(obj)
    obs = torch.randn(3, 207)
    torch.testing.assert_close(actor(obs), learner.actor(obs))
    args = [tr[k] for k in ("s", "u", "xi")]
    torch.testing.assert_close(wm(*args), learner.wm(*args))
    with pytest.raises(ValueError, match="Hand 2"):
        WujiHandSuperMimic.actor_from_checkpoint(dict(obj, config=dict(obj["config"], task="pen")))


def test_imagined_state_reward_reaches_actor_through_frozen_wm():
    """Exclude direct action rewards, survival and bootstrap gradients from this test."""
    torch.manual_seed(313)
    task = geometry()
    task.reward = lambda x, goal, contact, raw, u, history, hold: (x[:, 40], hold)
    learner = Learner(task, TrainingConfig(wm_hidden=(32,), horizon=2, pi_batch=4, compile=False), "cpu")
    for m in [learner.wm, learner.fail_head, learner.critic]:
        m.requires_grad_(False)
    with torch.no_grad():
        learner.wm.net[-1].weight.normal_(0, .01)
        learner.fail_head[-1].weight.zero_()
        learner.critic.net[-1].weight.zero_()
    replay = replay_buffer(1, 4, "cpu")
    replay.data["s"][..., 43:52] = torch.eye(3).flatten()
    replay.data["goal"][:] = torch.eye(3)
    replay.data["ep_step"].fill_(22)
    replay.size = 1
    learner.improve_policy(replay)
    assert learner.actor.net[-1].bias.grad.norm() > 0
    assert all(p.grad is None for p in learner.wm.parameters())


@pytest.mark.parametrize("horizon", [3, 32])
def test_wuji_calls_original_hand_update_and_freezes_dynamics(horizon):
    cfg = TrainingConfig(wm_hidden=(32,), pi_batch=4, horizon=horizon, critic_epochs=1, critic_minibatches=2, compile=False)
    task = geometry()
    torch.manual_seed(19)
    algo = WUJI_REORIENTATION_ALGOS["hand-supermimic"]
    learner = algo.learner(task, cfg, "cpu")
    assert type(learner.hand).policy_update is HandSuperMimic.policy_update
    assert learner.hand.sm_objective.__func__ is HandSuperMimic._sm_objective
    assert learner.hand.critic_targets.__func__ is HandSuperMimic._critic_targets
    assert learner.hand.critic_loss.__func__ is HandSuperMimic._critic_loss
    buffer = replay_buffer(1, 4, "cpu")
    buffer.size = 1
    buffer.data["s"][..., 43:52] = torch.eye(3).flatten()
    buffer.data["history"].normal_(std=.05)
    buffer.data["goal"][:] = quat_to_mat(torch.randn(4, 4))
    buffer.data["ep_step"].fill_(23)
    buffer.data["xi"].normal_(std=.02)

    metrics = learner.improve_policy(buffer)
    assert learner.critic.norm.count == (horizon + 1) * 4
    assert metrics["actor_grad"] > 0 and all(torch.isfinite(x) for x in metrics.values())
    assert 0 <= metrics["survival"] <= 1
    for name, steps in (("actor", 1), ("critic", 2)):
        assert {int(s["step"]) for s in learner.optimizers[name].state.values()} == {steps}
    for module in (learner.wm, learner.fail_head):
        assert all(p.grad is None and p.requires_grad for p in module.parameters())
