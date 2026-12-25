"""Fixed-budget opening pilot on the full guided trifold with a reduced world model."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from ndm_gym.worldmodels.mjcf import MjcfLayout
from .fixture import START, SUBSTEPS, make_model
from .measure import ControlSamples
from .train_drawer import DrawerTask, METHODS, build, train
from .trifold import FRAME, LENGTH, MAX_GAP, THICKNESS, Trifold, cycle, panels


def rail_layout(dt):
    model = make_model("trifold.xml", rail_layout=True)
    return replace(MjcfLayout.from_model(model), dt=dt)


def reduced(env):
    """Retain all Panda joints and the passive carriage in both position and velocity."""
    d = env.data
    return np.r_[d.qpos[:9], d.joint("rail").qpos, d.qvel[:9], d.joint("rail").qvel]


def clearance(rail):
    """Differentiable ideal Z-fold approximation for imagined steps only."""
    cosine = (FRAME.width - rail) / LENGTH
    sine = (1 - cosine.square()).clamp_min(1e-6).sqrt()
    return (rail - THICKNESS / 2 * sine - 2 * FRAME.margin).clamp_min(0)


class TrifoldTask(DrawerTask):
    def __init__(self, states, dt, start):
        super().__init__(states, dt, start)
        self.ctrl_half = states.new_tensor([0.02, 1.30, 0.02, 1.30, 0.02, 0.30, 0.02, 10.0])

    def tracking_terms(self, state, frame):
        q, target = state[0], self.q[frame]
        arm = (q[..., :7] - target[..., :7]).abs().mean(-1)
        gap = (clearance(q[..., -1]) - clearance(target[..., -1])).abs()
        return torch.stack((arm, gap), -1)


def prepare(env):
    env.reset()
    states, controls, widths = [reduced(env)], [], [FRAME.widest(panels(env.data))]
    for t, cm, _, grasped in cycle(env):
        if not grasped:
            raise RuntimeError("Lost contact in the opening demonstration")
        states.append(reduced(env))
        controls.append(env.data.ctrl.copy())
        widths.append(cm / 100)
        if t >= 4:
            break
    states = torch.tensor(np.stack(states), dtype=torch.float32)
    error = np.abs(clearance(states[:, 9]).numpy() - widths).max()
    if error > 0.001 or min(widths[-25:]) < 0.9 * MAX_GAP:
        raise RuntimeError("Check rail reduction and reference clearance")
    return dict(
        states=states,
        ctrl=torch.tensor(np.stack(controls), dtype=torch.float32),
        start=torch.tensor([*START, 0.0], dtype=torch.float32),
        layout=asdict(rail_layout(env.dt)),
        widths=widths,
        reduction_error_mm=float(error * 1000),
    )


@torch.no_grad()
def evaluate(env, algo, widths, damping, record=None):
    """Measure all panels at physics rate. Count contact loss at the control rate."""
    m, d = env.model, env.data
    rail = m.joint("rail").dofadr[0]
    original = m.dof_damping[rail]
    m.dof_damping[rail] = damping
    try:
        env.reset()
        task = algo.task
        prev = task.q.new_zeros(8)
        held = 0
        success = False
        samples = ControlSamples()
        errors = []
        for step in range(round(10 / env.dt)):
            i = min(step, task.frames - 2)
            state = task.q.new_tensor(reduced(env)).split(10)
            action = algo.pi(task.obs(state, prev), task.q[i + 1], algo.reference_actions[i])
            env.set_action(task.setpoint(action).cpu().numpy())
            prev = action
            for _ in range(SUBSTEPS):
                mujoco.mj_step(m, d)
                mujoco.mj_fwdPosition(m, d)
                gap = FRAME.widest(panels(d))
                held = held + 1 if gap >= 0.9 * MAX_GAP else 0
                success |= held * m.opt.timestep >= 0.5
            mujoco.mj_forward(m, d)
            errors.append(gap - widths[i + 1])
            samples.sample(env)
            if record is not None:
                record.append(d.qpos.copy())
            if success:
                break
        return dict(
            damping=damping,
            success=bool(success),
            seconds=(step + 1) * env.dt,
            gap_cm=float(100 * gap),
            **samples.summary(),
            rmse_cm=float(100 * np.sqrt(np.mean(np.square(errors)))),
        )
    finally:
        m.dof_damping[rail] = original


def restore(env, path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    ident = checkpoint["task_identity"]
    states = torch.cat((ident["q"], ident["v"]), -1).to(device)
    task = TrifoldTask(states, env.dt, states.new_tensor([*START, 0.0]))
    algo = build(rail_layout(env.dt), checkpoint["method"], task, device)
    algo.load_state_dict(checkpoint)
    if torch.count_nonzero(algo.reference_actions):
        raise ValueError("Expected a zero control prior")
    return algo, checkpoint["widths"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    args.output.mkdir(parents=True, exist_ok=False)
    env = Trifold()
    data = prepare(env)
    for seed in args.seeds:
        for method in METHODS:
            dest = args.output / f"{method}-{seed}"
            dest.mkdir()
            algo, report, trace, imitation = train(data, method, seed, args.device, 300, 1600, 100, task_cls=TrifoldTask)
            torch.save({**algo.state_dict(), "widths": list(map(float, data["widths"]))}, dest / "final.pt")
            torch.save(imitation, dest / "imitation.pt")
            (dest / "trace.json").write_text(json.dumps(trace, allow_nan=False))
            report["reduction_error_mm"] = data["reduction_error_mm"]
            for stage in ("final", "imitation"):
                if stage == "imitation":
                    algo.pi.load_state_dict(imitation)
                report[stage] = [evaluate(env, algo, data["widths"], d) for d in (2.0, 1.0, 4.0)]
            (dest / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(method, seed, report["final"][0], flush=True)


if __name__ == "__main__":
    main()
