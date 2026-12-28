"""Save PenSpin checkpoints and verify the final actor before evaluation."""

import json

import torch

from ..sim.wuji_pen_spin import REVISION
from ..tasks.wuji_pen_spin import GROUP, JOINTS, TASK, digest

FORMAT = "ndm-wuji-pen-spin-v1"
CONTRACT = dict(format=FORMAT, task=TASK, wuji_revision=REVISION, control_hz=50, joint_names=list(JOINTS), group=GROUP)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_checkpoint(path, config, iteration, agent, metrics):
    final = iteration == config["rounds"]
    file = path / ("model_final.pt" if final else f"model_{iteration}.pt")
    data = dict(
        config=config,
        iteration=iteration,
        steps=metrics["steps"],
        actor=agent.pi.state_dict(),
        world=agent.wm.state_dict(),
        opt_pi=agent.opt_pi.state_dict(),
        opt_wm=agent.opt_wm.state_dict(),
    )
    if agent.kind == "increment":
        data.update(critic=agent.critic.state_dict(), opt_v=agent.opt_v.state_dict())
    else:
        data["balancer"] = agent.bal.state_dict()
    torch.save(data, file)
    if final:
        write_json(
            path / "ndm_run.json",
            dict(
                task=TASK,
                algo=config["algo"],
                seed=config["seed"],
                iteration=iteration,
                steps=metrics["steps"],
                checkpoint=file.name,
                sha256=digest(file),
            ),
        )


def read_config(run):
    cfg = json.loads((run / "config.json").read_text())
    method = cfg.get("algorithm")
    kinds = {"supertrack": "accel", "supermimic": "increment"}
    if (
        cfg.get("group") != GROUP
        or method not in kinds
        or cfg.get("wm") != kinds[method]
        or cfg.get("lookahead", 0) not in (0, 5)
        or not isinstance(cfg.get("rounds"), int)
        or cfg["rounds"] < 1
    ):
        raise ValueError("Incompatible PenSpin configuration")
    if any(cfg.get(k) != v for k, v in CONTRACT.items()) or cfg.get("algo") != "hand-" + method:
        raise ValueError("PenSpin scene or model contract mismatch")
    return cfg


def load_weights(run, cfg, policy):
    """Load the final policy after verifying the run manifest and checkpoint."""
    manifest = json.loads((run / "ndm_run.json").read_text())
    file = run / "model_final.pt"
    expected = dict(task=TASK, algo=cfg["algo"], seed=cfg["seed"], iteration=cfg["rounds"], checkpoint=file.name)
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError("Run manifest does not match the PenSpin configuration")
    checksum = digest(file)
    if manifest["sha256"] != checksum:
        raise ValueError("Final checkpoint SHA-256 mismatch")
    states = torch.load(file, map_location="cpu", weights_only=True)
    if states["config"] != cfg or states["iteration"] != cfg["rounds"] or states["steps"] != manifest["steps"]:
        raise ValueError("Checkpoint does not match the completed run")
    if not all(torch.isfinite(t).all() for t in states["actor"].values()):
        raise ValueError("Nonfinite actor weights")
    policy.load_state_dict(states["actor"], strict=True)
    return {file.name: checksum}
