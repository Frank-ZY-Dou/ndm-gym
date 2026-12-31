"""The motion check of the partner dance's runs (README.md, "Measures"), the same for both algorithms: how the two robots of
a run move beside the reference, which a tracking error does not show: shaking, joints at their limits, sliding feet.

Per run, after its group's step (stop_rule.py): one recorded evaluation of its checkpoint at the stop, from the clip's
first frame and with the run's own options (ckpt_<stop>_motion.npz; one that is there is kept), and its numbers,
motion.json. They are the humanoid task's (benchmarks/h1_lafan1_tracking/motion.py, whose docstring defines them), the
run's two robots taking the place of its clips, each over its steps until it ends or fails: the joints' jerk, the share of
their velocity power above 5 Hz, the steps at a joint's limit and the feet's slip, each beside the reference's same
frames, and that check's bounds. A robot down within 2 s is left out and named (``short``), and summarize.py refuses such a
record. A run whose training broke has no checkpoint at a stop, and so no numbers.

    python benchmarks/g1_partner_dance/motion.py <run directory> [...]
"""

import argparse
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT = 0.02  # s, a control step
KEPT = ("steps", "short", "f_high", "policy", "reference", "ratio", "passes")  # of the humanoid check's numbers


def script(task: str, name: str):
    """benchmarks/<task>/<name>.py as a module."""
    spec = importlib.util.spec_from_file_location(f"{task}_{name}", os.path.join(ROOT, "benchmarks", task, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


humanoid, stop_rule = script("h1_lafan1_tracking", "motion"), script("g1_partner_dance", "stop_rule")


def rollouts(recording) -> dict:
    """A pair's recorded evaluation (ndm-eval --record) as the humanoid check reads its rollouts: per robot, over its steps
    until it was done, its poses (the root's position, its quaternion with w first, the joints) and the reference's at the
    frames that it tracked."""
    import torch

    from ndm_gym.core.rotations import mat_to_quat

    out = {}
    for k, name in enumerate(recording["names"]):
        alive = recording["alive"][:, k]
        n = len(alive) if alive.all() else int(alive.argmin())
        f = recording["f"][:n, k]
        ref_quat = mat_to_quat(torch.as_tensor(recording["ref_root_R"][f])).numpy()
        out[f"{name}/qpos"] = np.concatenate([recording[key][:n, k] for key in ("root_p", "root_quat", "q")], -1)
        out[f"{name}/reference_qpos"] = np.concatenate((recording["ref_root_p"][f], ref_quat, recording["ref_q"][f]), -1)
        out[f"{name}/terminated_at"] = -1  # its rows end there
    return out


def measure(recording, spec) -> dict:
    """The motion numbers of a recorded evaluation of one pair of ``spec``'s robot, both robots together, and each robot's."""
    from ndm_gym.robots.humanoid import HumanoidKinematics, load_scene

    if recording["alive"].shape[1] != 2:
        raise ValueError(f"a recording of {recording['alive'].shape[1]} robots, not of one pair")
    model = load_scene(spec)
    limited, lo, hi = humanoid.joint_limits(model, spec)
    out = humanoid.measure(rollouts(recording), HumanoidKinematics(model, spec, "cpu"), lo, hi, limited, DT)
    robots = [{"robot": row["clip"], **{k: v for k, v in row.items() if k != "clip"}} for row in out["per_clip"]]
    return {**{k: out[k] for k in KEPT}, "robots": robots}


def recording_of(run: str, stop: int) -> str:
    """The run's recorded evaluation at its stop's checkpoint, made here unless it is there; under another name until it is whole."""
    path = os.path.join(run, f"ckpt_{stop:06d}_motion")
    if not os.path.exists(f"{path}.npz"):
        options = stop_rule.eval_options(stop_rule.run_args(run))
        stop_rule.run_eval([stop_rule.python(), "-m", "ndm_gym.evaluate", "--run_dir", run, "--ckpt", f"{run}/ckpt_{stop:06d}.pt", *options,
                            "--record", f"{path}.part.npz"])  # fmt: skip
        os.replace(f"{path}.part.npz", f"{path}.npz")
    return f"{path}.npz"


def check(run: str) -> None:
    """One run's motion.json, and its numbers in one line."""
    sys.path.insert(0, ROOT)
    from ndm_gym.robots.humanoid import ROBOTS

    run = os.path.abspath(run)
    name, stop = os.path.basename(run), stop_rule.read_json(os.path.join(run, "stop.json"))["stop"]
    if stop is None:
        print(f"{name}: its training broke, no checkpoint to record")
        return
    with np.load(recording_of(run, stop)) as f:
        out = measure(dict(f), ROBOTS["g1"])
    stop_rule.write(os.path.join(run, "motion.json"), {"iteration": stop, **out})
    p, r, x = out["policy"], out["reference"], out["ratio"]
    left = f"; left out, down within {humanoid.MIN_STEPS * DT:.0f} s: {', '.join(out['short'])}" if out["short"] else ""
    print(f"{name}: jerk {x['jerk']:.3f} x, share above {out['f_high']} Hz {x['high_share']:.3f} x the reference's; steps at a limit "
          f"{100 * p['limit']:.2f} % (the reference's {100 * r['limit']:.2f} %); foot slip {1000 * p['slip']:.2f} mm per step (the reference's "
          f"{1000 * r['slip']:.2f}); {'passes' if out['passes'] else 'fails'} the check{left}")  # fmt: skip


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description="The partner dance's motion check: each run's stop recorded once, and its motion.json.")
    p.add_argument("runs", nargs="+", metavar="RUN", help="runs after their group's step (stop_rule.py)")
    for run in p.parse_args(argv).runs:
        try:
            check(run)
        except ValueError as e:
            sys.exit(f"motion.py: {run}: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
