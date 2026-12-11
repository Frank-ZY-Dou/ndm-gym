"""Dexhand evaluation, as ndm-gym's evaluate_hand measures it: rollouts of the deterministic actor over the whole clip
from its first frame, without resets.

- nominal: one rollout from the unperturbed first frame;
- perturbed: `envs` rollouts from starts perturbed as training's resets (task.reset's noise), the protocol's seed.

A rollout succeeds if it never terminates (the object or the palm site farther than task.termination's distances from
the reference) and the object ends within task.success.final_object_pos of its last reference position. Errors are
means over the clip's frames (the start included) and the rollouts, terminated ones too. With `reference_targets`
the rows are those of the reference pose as the position targets (zero action), from the same starts.
"""

import jax
import jax.numpy as jnp
import numpy as np


def make_rollout(env, act_apply, n, noise):
    steps = env.n_frames - 1

    @jax.jit
    def run(actor, key, tables, zero):
        e = env.bind(tables)
        keys = jax.random.split(key, n)
        st = e.reset_with(keys, jnp.zeros(n, jnp.int32), noise)

        def errors(s):
            er = e.errors(s)
            return dict(object_pos=er["object_pos"], object_ori=jnp.sqrt(er["object_ori_sq"]),
                        fingertip=jnp.mean(er["keypoint"][:, 1:], -1), palm=er["keypoint"][:, 0],
                        palm_ori=jnp.sqrt(er["palm_ori_sq"]), object_z=s.aux["p"][:, 2], qpos=s.qpos,
                        action=s.prev_a)

        def body(c, _):
            s, failed, ret = c
            hist, goal = e.policy_obs(s)
            a = act_apply(actor, hist, goal)
            a = jnp.where(zero, jnp.zeros_like(a), a)
            s2 = e.batch_step(s, a)
            r, _ = e.reward(s, s2, a)
            ret = ret + jnp.where(failed, 0.0, r)
            failed = failed | e.terminated(s2)
            return (s2, failed, ret), errors(s2)

        (_, failed, ret), out = jax.lax.scan(body, (st, jnp.zeros(n, bool), jnp.zeros(n)), None, length=steps)
        first = errors(st)
        out = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b], 0), first, out)
        return out, failed, ret
    return run


def summarize(env, out, failed, ret):
    """ndm-gym's evaluate_hand summary of rollouts (T, n) and their terminations (n,)."""
    o = {k: np.asarray(v) for k, v in out.items()}
    failed = np.asarray(failed)
    final = o["object_pos"][-1]
    ok = ~failed & (final < env.cfg.success.final_object_pos)
    mm = lambda x: float(np.mean(x) * 1000)  # noqa: E731
    return {"success_rate": float(np.mean(ok)), "terminated": float(np.mean(failed)),
            "object_pos_mm": mm(o["object_pos"]), "object_pos_final_mm": mm(final),
            "object_pos_max_mm": float(np.max(o["object_pos"]) * 1000),
            "object_ori_rad": float(np.mean(o["object_ori"])),
            "fingertip_mm": mm(o["fingertip"]), "palm_mm": mm(o["palm"]), "palm_ori_rad": float(np.mean(o["palm_ori"])),
            "object_lift_m": float(np.mean(o["object_z"][-1] - o["object_z"][0])),
            "return": float(np.mean(np.asarray(ret)) / ((env.n_frames - 1) * env.max_reward))}


PROTOCOL_KEYS = ("physics", "solver_iterations", "precision", "envs", "seed", "reset_noise")


class DexHandEvaluator:
    """evaluate(actor_params) -> summary dict (the perturbed rollouts' values at the top level, the nominal rollout's
    under "nominal"), compiled once."""

    def __init__(self, task, protocol, actor_spec, env):
        import dataclasses

        from nablapo.nets import actor as actor_net
        assert protocol["family"] == "dexhand", protocol
        missing = [k for k in PROTOCOL_KEYS if k not in protocol]
        if missing:  # no key takes a default: a protocol file states its whole evaluation
            raise ValueError(f"dexhand evaluation protocol {protocol.get('name')!r}: missing {missing}")
        if protocol["physics"] != "engine":
            raise ValueError(f"dexhand evaluation: physics {protocol['physics']!r} is not supported (engine)")
        env = task.eval_env(env)
        it = int(protocol["solver_iterations"])
        if it != env.cfg.solver_iterations:
            env.step_fn = env.make_step_fn(it)
        self.env, self.protocol, self.solver_iterations = env, protocol, it
        self.names = [env.clip_dir]
        self.n = int(protocol["envs"])
        spec = dataclasses.replace(actor_spec, precision=protocol["precision"])
        self.act_apply = actor_net.make(spec)[0]
        self.nominal = make_rollout(env, self.act_apply, 1, False)
        self.perturbed = make_rollout(env, self.act_apply, self.n, bool(protocol["reset_noise"]))
        self.key = jax.random.PRNGKey(int(protocol["seed"]))

    def rollouts(self, actor, zero=False):
        """(nominal outputs, perturbed outputs): each (errors (T, n), failed (n,), return (n,)) on the host."""
        tables = self.env.tables()
        z = jnp.asarray(bool(zero))
        with jax.default_matmul_precision("highest"):
            nom = jax.device_get(self.nominal(actor, self.key, tables, z))
            per = jax.device_get(self.perturbed(actor, jax.random.fold_in(self.key, 1), tables, z))
        return nom, per

    def evaluate(self, actor, reference_targets=False):
        nom, per = self.rollouts(actor, reference_targets)
        out = summarize(self.env, *per)
        out["nominal"] = summarize(self.env, *nom)
        out["failed_clips"] = int(out["success_rate"] < 0.99)
        out["physics"] = {"backend": "engine", "solver_iterations": self.solver_iterations}
        return out
