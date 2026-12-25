"""Small offline training run on a single Panda drawer demonstration (Linux)."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch

from ndm_gym.algos.door_supermimic import DoorSuperMimic
from ndm_gym.algos.door_supertrack import DoorSuperTrack
from ndm_gym.worldmodels.mjcf import MjcfLayout
from .measure import ControlSamples


METHODS = {"supertrack": DoorSuperTrack, "supermimic": DoorSuperMimic}


@dataclass(frozen=True)
class Tracking:
    arm_rad: float = 0.04
    travel_m: float = 0.01


class DrawerTask:
    """Door algorithm adapter. All action offsets are relative to the same stationary grasp."""

    nq = nv = 10
    action_dim = 8
    obs_dim = 10
    goal_frames = 1
    goal_frame_dim = 10
    cfg = Tracking()
    tracking_widths = (cfg.arm_rad, cfg.travel_m)

    def __init__(self, states, dt, start):
        if states.ndim != 2 or states.shape[1] != self.nq + self.nv or not torch.isfinite(states).all():
            raise ValueError("Expected finite drawer positions and velocities")
        if start.shape != (self.action_dim,) or not torch.isfinite(start).all():
            raise ValueError("Expected a finite eight-channel initial setpoint")
        self.frames, self.dt = len(states), dt
        self.q, self.v = states.split(10, -1)
        self.ctrl_mid = start
        self.ctrl_half = states.new_tensor([0.02, 0.85, 0.02, 0.95, 0.02, 0.30, 0.02, 10.0])

    def setpoint(self, action):
        targets = self.ctrl_mid + self.ctrl_half * action
        return torch.cat((targets[..., :7], targets[..., 7:].clamp_min(0)), -1)

    def obs(self, state, previous):
        return state[0]

    def goal(self, state, frame):
        return self.q[(frame + 1).clamp_max(self.frames - 1)]

    def tracking_terms(self, state, frame):
        err = (state[0] - self.q[frame]).abs()
        return torch.stack((err[..., :7].mean(-1), err[..., -1]), -1)

    def reward(self, state, frame, action, previous):
        terms = self.tracking_terms(state, frame)
        return torch.exp(-terms / terms.new_tensor(self.tracking_widths)).mean(-1)


def demonstration(env, device):
    from .drawer import pull
    from .fixture import START

    states, controls = [env.reset()], []
    for _, _, grasped, success in pull(env):
        if not grasped:
            raise RuntimeError("Demonstration lost the handle")
        states.append(env.observe())
        controls.append(env.data.ctrl.copy())
    if not success:
        raise RuntimeError("Demonstration did not open the drawer")
    task = DrawerTask(
        torch.tensor(np.stack(states), device=device, dtype=torch.float32), env.dt, torch.tensor([*START, 0.0], dtype=torch.float32, device=device)
    )
    return task, torch.tensor(np.stack(controls), device=device, dtype=torch.float32)


def build(layout, method, task, device):
    prior = task.q.new_zeros((task.frames - 1, task.action_dim))
    algo = METHODS[method](task, layout, prior, hidden=(64, 64), horizon=4, device=device)
    algo.pi.residual_scale = 1.0
    return algo


@torch.no_grad()
def evaluate(env, algo, friction, record=None):
    """Hold the last state goal after the reference ends. Never play recorded controls."""
    task = algo.task
    rail = env.model.joint("slide").dofadr[0]
    original = env.model.dof_frictionloss[rail]
    env.model.dof_frictionloss[rail] = friction
    try:
        state = env.reset()
        previous = task.q.new_zeros(8)
        errors = []
        samples = ControlSamples()
        while not env.done:
            i = min(env.steps, task.frames - 2)
            st = task.q.new_tensor(state).split(10)
            action = algo.pi(task.obs(st, previous), task.q[i + 1], algo.reference_actions[i])
            state, _, _, success = env.step(task.setpoint(action).cpu().numpy())
            previous = action
            errors.append(env.travel - task.q[i + 1, -1].item())
            samples.sample(env)
            if record is not None:
                record.append(env.data.qpos.copy())
        return dict(
            friction_N=friction,
            success=success,
            seconds=float(env.data.time),
            travel_cm=100 * env.travel,
            **samples.summary(),
            rmse_cm=float(100 * np.sqrt(np.mean(np.square(errors)))),
        )
    finally:
        env.model.dof_frictionloss[rail] = original


def prepare(env):
    task, ctrl = demonstration(env, "cpu")
    layout = replace(MjcfLayout.from_model(env.model), dt=env.dt)
    return dict(states=torch.cat((task.q, task.v), -1), ctrl=ctrl, start=task.ctrl_mid, layout=asdict(layout))


def train(data, method, seed, device, wm_steps, bc_steps, policy_steps, *, task_cls=DrawerTask):
    if min(wm_steps, bc_steps, policy_steps) < 1:
        raise ValueError("All three update counts must be positive")
    torch.manual_seed(seed)
    layout = MjcfLayout(**data["layout"])
    task = task_cls(data["states"].to(device), layout.dt, data["start"].to(device))
    ctrl = data["ctrl"].to(device)
    if ctrl.shape != (task.frames - 1, task.action_dim) or not torch.isfinite(ctrl).all():
        raise ValueError("Invalid demonstration controls")
    algo = build(layout, method, task, device)
    actions = (ctrl - task.ctrl_mid) / task.ctrl_half
    if torch.any(actions.abs() > 1) or torch.any(ctrl[:, -1] < 0):
        raise ValueError("Demonstration exceeds the pre-grasp action range")
    prev = torch.cat((torch.zeros_like(actions[:1]), actions[:-1]))
    q, v = task.q, task.v
    obs = task.obs((q[:-1], v[:-1]), prev)
    algo.pi.norm.update(torch.cat((obs, q[1:]), -1))
    algo.wm.update_norms(q[:-1], v[:-1], ctrl, q[1:], v[1:])
    results = {
        "method": method,
        "seed": seed,
        "device": str(device),
        "transitions": len(ctrl),
        "updates": [wm_steps, bc_steps, policy_steps],
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    trace = []
    rng = torch.Generator(device=device).manual_seed(seed)

    def windows():
        return torch.randint(task.frames - algo.horizon, (64,), generator=rng, device=device)

    for i in range(wm_steps):
        ix = windows() + torch.arange(algo.horizon + 1, device=device)[:, None]
        loss = algo.wm_loss(q[ix], v[ix], ctrl[ix[:-1]])
        algo.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(algo.wm.parameters(), 1.0, error_if_nonfinite=True)
        algo.opt_wm.step()
        trace.append(("world", i, loss.item()))
    for i in range(bc_steps):
        loss = algo.supervised_update(obs, q[1:], actions)
        trace.append(("imitation", i, loss.item()))
    imitation = {k: v.detach().clone() for k, v in algo.pi.state_dict().items()}
    algo.opt_pi = torch.optim.Adam(algo.pi.parameters(), lr=1e-5)
    for i in range(policy_steps):
        f = windows()
        loss, grad = algo.policy_update((q[f], v[f]), f, prev[f])
        trace.append(("policy", i, loss.item(), grad.item()))
    return algo, results, trace, imitation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data", type=Path, help="Offline demonstration from prepare_drawer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wm-steps", type=int, default=300)
    parser.add_argument("--bc-steps", type=int, default=1600)
    parser.add_argument("--policy-steps", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    if args.data:
        data = torch.load(args.data, map_location="cpu", weights_only=True)
    else:
        from .drawer import Drawer

        data = prepare(Drawer())
    algo, results, trace, imitation = train(data, args.method, args.seed, args.device, args.wm_steps, args.bc_steps, args.policy_steps)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(imitation, args.output / "imitation.pt")
    torch.save(algo.state_dict(), args.output / "final.pt")
    (args.output / "trace.json").write_text(json.dumps(trace, allow_nan=False))
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
