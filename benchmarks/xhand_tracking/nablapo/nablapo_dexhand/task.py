"""The dexhand task (host side): loads the clip's scene and reference, builds the DexHandEnv and its engine step, the
evaluator and the policy specification."""

import copy
import dataclasses
import os

import numpy as np
from nablapo.tasks.api import Built, DRTerm, SamplerSpace, Task, Term

from .config import DexHandConfig
from .env import DexHandEnv


def process_age():
    """Seconds since this process started (Linux; None elsewhere): the build record's start-up timeline."""
    try:
        with open("/proc/self/stat") as f:
            start = int(f.read().rsplit(")", 1)[1].split()[19])  # field 22, starttime: clock ticks after boot
        with open("/proc/uptime") as f:
            return round(float(f.read().split()[0]) - start / os.sysconf("SC_CLK_TCK"), 1)
    except (OSError, ValueError, IndexError):
        return None


IMPORTED_AT = process_age()  # after the imports of jax, mujoco and NablaPO's configuration


def clip_dir(cfg):
    """The clip's trial directory: task.clip, relative to $SPIDER_DIR unless absolute."""
    c = cfg.clip
    if not c:
        raise ValueError("task.clip: the clip's trial directory, <data>/processed/<dataset>/<robot>/<side>/<task>/"
                         "<trial>")
    if not os.path.isabs(c):
        c = os.path.join(os.environ.get("SPIDER_DIR", ""), c)
    if not os.path.isfile(os.path.join(c, "trajectory_kinematic.npz")):
        raise FileNotFoundError(f"task.clip: no trajectory_kinematic.npz in {c}")
    return c


class DexhandTask(Task):
    name = "dexhand"
    Config = DexHandConfig
    actor_family = "mlp"
    reward_terms = tuple(Term(n, kernel="exp") for n in ("keypoint", "finger", "palm_ori", "object_pos",
                                                         "object_ori")) + (
        Term("action_rate", kernel="l2"), Term("target_rate", kernel="l2", help="ndm-gym's target-rate penalty"))
    termination_terms = (Term("object_pos", help="object farther than termination.object_pos from the reference"),
                         Term("palm", help="palm site farther than termination.palm from the reference"))
    dr_terms = (DRTerm("reset_noise", site="reset", help="ndm-gym's start perturbation (task.reset)"),)
    # the family's defaults for core keys: ndm-gym's policy network and the clip's length as the episode limit
    defaults = {"learner.actor.hidden": (1024, 512, 256), "learner.actor.input_norm": True,
                "learner.window.max_episode_steps": 101}

    def make_env(self, eval_mode=False):
        cfg = self.cfg
        if eval_mode:
            cfg = dataclasses.replace(cfg, reset=dataclasses.replace(cfg.reset, noise="off"))
        return DexHandEnv(cfg, clip_dir(cfg))

    def eval_env(self, env):
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, reset=dataclasses.replace(env.cfg.reset, noise="off"))
        return e

    def build(self, ctx):
        start = process_age()
        env = self.make_env()
        rec = env.attach_physics()
        env.timing.update(process_at_import_s=IMPORTED_AT, process_at_build_s=start, process_built_s=process_age())
        self._env = env
        n = env.n_frames
        bin_size = max(1, int(round(self.cfg.bin_seconds / env.dt)))
        space = SamplerSpace("library", n, clip_starts=np.array([0]), clip_lengths=np.array([n]), bin_size=bin_size,
                             valid=env.valid)
        record = {"physics": rec, "clips": 1, "frames": n, "clip": env.clip_dir, "start_frames": int(env.valid.sum()),
                  "scene": {"nq": int(env.m.nq), "nv": int(env.m.nv), "nu": int(env.m.nu), "npair": int(env.m.npair),
                            "notes": env.scene.notes},
                  "timing": dict(env.timing)}
        from nablapo.physics import engine
        return Built(env=env, space=space, record=record, batch_sizes=tuple(sorted(set(ctx["batch_sizes"]))),
                     remat_policy=engine.remat_policy(), diagnostics=engine.diagnostics)

    def evaluator(self, protocol, ctx):
        from .evaluate import DexHandEvaluator
        env = getattr(self, "_env", None)
        if env is None:
            env = self.make_env(eval_mode=True)
            env.attach_physics()
        return DexHandEvaluator(self, protocol, ctx["actor_spec"], env)

    def policy_spec(self, env):
        from nablapo import __version__
        return {"task": {"name": self.name, "version": 1, "clip": env.clip_dir},
                "control": {"dt": env.dt, "action_mode": "residual", "squash": self.cfg.squash,
                            "action_scale": np.asarray(env.scale).tolist(),
                            "control_range": [np.asarray(env.q_lo).tolist(), np.asarray(env.q_hi).tolist()]},
                "library_version": __version__}
