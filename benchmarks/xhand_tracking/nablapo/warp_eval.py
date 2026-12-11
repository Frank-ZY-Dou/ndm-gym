"""A dexhand run's actor in this library's own evaluator, on MuJoCo Warp.

    python warp_eval.py RUN_DIR --out DIR [--update U] [--clip DIR] [--num_envs 256] [--seed 0] [--device cuda:0]

Runs in ndm-gym's environment (torch and MuJoCo Warp; no JAX, NablaPO or NablaEngine). The actor is
RUN_DIR/ckpt/actor_<U>.npz (default: the last), the file rollout.py evaluates on NablaEngine; its network is read from
RUN_DIR/policy_spec.json and the clip from RUN_DIR/config.resolved.toml (relative to $SPIDER_DIR). The evaluation is
`ndm_gym.evaluate_hand` unmodified: this script registers the actor under `HAND_ALGOS["nablapo"]`, writes it as a
checkpoint of that evaluator's format (DIR/actor_<U>.pt) and calls its `main`, so the observation, the goal, the
position targets, the starts, the termination and the success are the library's and the physics is MuJoCo Warp's.
DIR gets that evaluator's metrics.json and rollout.npz (with the targets, for tools/hand_motion_check.py).

The policy was trained in NablaEngine: its rows here are a transfer to another simulator, not the run's own evaluation.
"""

import argparse
import json
import os
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

KEY = re.compile(r"^actor/\['(net|obs_norm)'\]((?:\[\d+\])+)$")


def read_actor(path):
    """(layers, obs_norm) of an actor file of NablaPO's trainer: layers [(W (in, out), b[, gain, bias])] in order,
    obs_norm (mean, var) or None. Raises on a key outside that layout."""
    layers, norm = {}, {}
    with np.load(path, allow_pickle=False) as d:
        for k in d.files:
            if k == "__meta__":
                continue
            m = KEY.match(k)
            if m is None:
                raise ValueError(f"{path}: key {k!r} is not of an mlp actor")
            idx = [int(i) for i in re.findall(r"\d+", m.group(2))]
            if m.group(1) == "net":
                layers.setdefault(idx[0], {})[idx[1]] = np.asarray(d[k], np.float32)
            else:
                norm[idx[0]] = np.asarray(d[k], np.float32)
    if not layers:
        raise ValueError(f"{path}: no actor network")
    out = [tuple(layers[i][j] for j in range(len(layers[i]))) for i in range(len(layers))]
    return out, ((norm[0], norm[1]) if norm else None)


def last_update(run):
    us = [int(p.stem.split("_")[1]) for p in (Path(run) / "ckpt").glob("actor_*.npz")]
    if not us:
        raise FileNotFoundError(f"{run}/ckpt: no actor_<update>.npz")
    return max(us)


def forward(layers, obs_norm, x, activation="silu", norm="ln1p", input_norm_eps=1e-8):
    """NablaPO's mlp actor (its nets/actor.py and nets/mlp.py) in torch at float32, then the task's tanh: the input
    normalised by obs_norm and clipped to 10 standard deviations, hidden layers normalised before their activation."""
    import torch

    if activation != "silu" or norm not in ("ln1p", "none"):
        raise ValueError(f"actor with activation {activation!r} and norm {norm!r}: only silu with ln1p or none is written here")
    if obs_norm is not None:
        x = ((x - obs_norm[0]) / torch.sqrt(obs_norm[1] + input_norm_eps)).clamp(-10.0, 10.0)
    for i, layer in enumerate(layers):
        x = x @ layer[0] + layer[1]
        if i < len(layers) - 1:
            if len(layer) == 4:
                mu = x.mean(-1, keepdim=True)
                var = (x.square().mean(-1, keepdim=True) - mu.square()).clamp(min=0.0)
                x = (x - mu) * torch.rsqrt(var + 1e-5) * layer[2] + layer[3]
            x = torch.nn.functional.silu(x)
    return torch.tanh(x)


class NablaPOActor:
    """The part of a hand algorithm that `ndm_gym.evaluate_hand` uses: built from the checkpoint's args, `act`."""

    def __init__(self, args, kin, task, dev):
        self.kin, self.task, self.dev, self.args = kin, task, dev, args
        self.layers, self.obs_norm = None, None

    def load_state_dict(self, ck):
        import torch

        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)  # noqa: E731
        self.layers = [tuple(t(a) for a in layer) for layer in ck["layers"]]
        self.obs_norm = None if ck["obs_norm"] is None else tuple(t(a) for a in ck["obs_norm"])
        width = self.task.obs_dim + self.task.goal_frame_dim * self.args.goal_frames
        if self.layers[0][0].shape[0] != width or self.layers[-1][0].shape[1] != self.kin.num_joints:
            raise ValueError(f"the actor maps {self.layers[0][0].shape[0]} inputs to {self.layers[-1][0].shape[1]} actions; "
                             f"the task has {width} and {self.kin.num_joints}")
        scale = t(self.args.action_scale)
        if scale.shape != self.task.scale.shape or not torch.allclose(scale, self.task.scale, rtol=1e-5, atol=1e-7):
            raise ValueError("the run's action scale is not the task's")

    def act(self, S, a_prev, f, noise=0.0, z=None):
        import torch

        if noise:
            raise ValueError("the actor is evaluated without noise")
        with torch.no_grad():
            x = torch.cat((self.task.obs(S, self.kin.forward(S[0]), a_prev), self.task.goal(S, f, self.args.goal_frames)), -1)
            return forward(self.layers, self.obs_norm, x.float(), self.args.activation, self.args.norm, self.args.input_norm_eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--update", type=int, default=None)
    ap.add_argument("--clip", default=None, help="the clip's trial directory (default: the run's task.clip under $SPIDER_DIR)")
    ap.add_argument("--num_envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import torch

    from ndm_gym import evaluate_hand
    from ndm_gym.algos.hand_algos import HAND_ALGOS
    from ndm_gym.state import CONTROL_DT

    run = Path(args.run)
    cfg = tomllib.loads((run / "config.resolved.toml").read_text())
    spec = json.loads((run / "policy_spec.json").read_text())
    net, control = spec["network"], spec["control"]
    if net["family"] != "mlp" or control["squash"] != "tanh" or abs(control["dt"] - CONTROL_DT) > 1e-9:
        raise ValueError(f"{run}: not an mlp actor with tanh actions at {CONTROL_DT} s")
    clip = args.clip
    if clip is None:
        if "SPIDER_DIR" not in os.environ and not os.path.isabs(cfg["task"]["clip"]):
            raise ValueError("set SPIDER_DIR or give --clip: the run's clip is relative to SPIDER's data directory")
        clip = os.path.join(os.environ.get("SPIDER_DIR", ""), cfg["task"]["clip"])
    u = args.update if args.update is not None else last_update(run)
    layers, obs_norm = read_actor(run / "ckpt" / f"actor_{u:06d}.npz")
    if bool(net["input_norm"]) != (obs_norm is not None):
        raise ValueError(f"{run}: the actor's input normaliser and its file disagree")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"actor_{u}.pt"
    torch.save({"args": {"clip": clip, "algo": "nablapo", "goal_frames": int(cfg["task"]["goal_frames"]),
                         "activation": net["activation"], "norm": net["norm"], "input_norm_eps": float(net["input_norm_eps"]),
                         "action_scale": control["action_scale"], "run": run.name},
                "iteration": u, "layers": layers, "obs_norm": obs_norm}, ckpt)
    HAND_ALGOS["nablapo"] = NablaPOActor
    sys.argv = ["evaluate_hand", "--ckpt", str(ckpt), "--out", str(out), "--num_envs", str(args.num_envs), "--seed", str(args.seed),
                "--device", args.device, "--save_targets"]
    evaluate_hand.main()


if __name__ == "__main__":
    main()
