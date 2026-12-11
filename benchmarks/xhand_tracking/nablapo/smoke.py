"""Smoke test of the dexhand task on a GPU: the engine against MuJoCo C, the reference pose as the targets, the
gradients and the step's speed.

    python smoke.py CONFIG [--set key=value ...] [--out smoke.json]

1. layout: the observation, goal and critic widths against the TaskEnv's ObsLayout; the reward at the reference;
2. physics: the reference pose as the position targets from the unperturbed first frame, NablaEngine against MuJoCo C
   (the source model, SPIDER's settings) over the clip: the largest object and palm distance between the two;
3. the reference targets' row of ndm-gym's evaluation on NablaEngine (256 perturbed starts);
4. gradients: d(return of a 16-step window)/d(actions) finite, against central differences along random directions;
5. speed: the forward control step, and a 32-step window's forward and backward, at 2,048 worlds.
"""

import argparse
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="smoke.json")
    ap.add_argument("--worlds", type=int, default=2048)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import mujoco
    import numpy as np
    from nablapo.config import resolve
    from nablapo.core.trainer import actor_spec_for
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry

    res = resolve(args.config, list(args.set))
    cfg = res.config
    task = registry.get(cfg.task.family)(cfg.task)
    t0 = time.time()
    built = task.build({"batch_sizes": (args.worlds,)})
    env = built.env
    out = {"build_s": round(time.time() - t0, 1), "record": built.record}
    print("built", json.dumps(out, default=str)[:2000], flush=True)
    tables = env.tables()
    e = env.bind(tables)

    # 1. layout and the reward at the reference
    B = 8
    keys = jax.random.split(jax.random.PRNGKey(0), B)
    frames = jnp.arange(B, dtype=jnp.int32) * 10
    s = e.reset_with(keys, frames, False)
    h, g = e.policy_obs(s)
    c = e.critic_obs(s)
    assert h.shape[1] == env.obs.hist_dim and g.shape[1] == env.obs.goal_dim and c.shape[1] == env.obs.critic_dim, \
        (h.shape, g.shape, c.shape, env.obs.hist_dim, env.obs.goal_dim, env.obs.critic_dim)
    r, terms = e.reward(s, s, jnp.zeros((B, env.nu)))
    out["layout"] = {"hist": int(h.shape[1]), "goal": int(g.shape[1]), "critic": int(c.shape[1]),
                     "reward_at_reference_over_max": float(jnp.mean(r) / env.max_reward),
                     "terms": {k: float(jnp.mean(v)) for k, v in terms.items()}}
    print("layout", out["layout"], flush=True)

    # 2. NablaEngine against MuJoCo C, the reference pose as the targets
    T = env.n_frames
    m = env.mc
    d = mujoco.MjData(m)
    d.qpos[:] = env.ref.qpos[0]
    d.qvel[:] = 0.0
    qc = [d.qpos.copy()]
    for f in range(T - 1):
        d.ctrl[:] = np.clip(env.ref.qpos[f + 1, :env.nu], np.asarray(env.q_lo), np.asarray(env.q_hi))
        for _ in range(int(round(env.dt / m.opt.timestep))):
            mujoco.mj_step(m, d)
        qc.append(d.qpos.copy())
    qc = np.asarray(qc)

    @jax.jit
    def ref_rollout(s0):
        def body(s, _):
            s2 = e.batch_step(s, jnp.zeros((s.qpos.shape[0], env.nu)))
            return s2, (s2.qpos, e.terminated(s2))
        _, (q, term) = jax.lax.scan(body, s0, None, length=T - 1)
        return jnp.concatenate([s0.qpos[None], q], 0), term

    s0 = e.reset_with(jax.random.split(jax.random.PRNGKey(1), 4), jnp.zeros(4, jnp.int32), False)
    qe, term = jax.device_get(ref_rollout(s0))
    oq = env.oq
    dp = np.linalg.norm(qe[:, 0, oq:oq + 3] - qc[:, oq:oq + 3], axis=-1)
    dh = np.linalg.norm(qe[:, 0, :3] - qc[:, :3], axis=-1)
    lift_c, lift_e = qc[-1, oq + 2] - qc[0, oq + 2], qe[-1, 0, oq + 2] - qe[0, 0, oq + 2]
    ref_p = env.ref.qpos[:, oq:oq + 3]
    err = lambda q: float(np.mean(np.linalg.norm(q[:, oq:oq + 3] - ref_p, axis=-1)) * 1000)  # noqa: E731
    def hf_share(q):  # the finger joints' share of velocity power above 5 Hz (power-weighted), as tools/hand_motion_check.py
        v = np.diff(q[:, 6:env.nu], axis=0) / env.dt
        p = np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2
        return float(p[np.fft.rfftfreq(len(v), env.dt) > 5.0].sum() / max(p.sum(), 1e-12))

    out["physics"] = {"finger_engine_vs_c_max_rad": float(np.abs(qe[:, 0, 6:env.nu] - qc[:, 6:env.nu]).max()),
                      "finger_hf_share_c": hf_share(qc), "finger_hf_share_engine": hf_share(qe[:, 0]),
                      "object_engine_vs_c_max_mm": float(dp.max() * 1000),
                      "object_engine_vs_c_mean_mm": float(dp.mean() * 1000),
                      "palm_engine_vs_c_max_mm": float(dh.max() * 1000),
                      "worlds_agree": float(np.abs(qe[:, 1:] - qe[:, :1]).max()),
                      "lift_c_cm": float(lift_c * 100), "lift_engine_cm": float(lift_e * 100),
                      "object_err_c_mm": err(qc), "object_err_engine_mm": err(qe[:, 0]),
                      "terminated_engine": bool(term[:, 0].any())}
    print("physics", out["physics"], flush=True)

    # 3. the reference targets' row of the evaluation
    from nablapo.eval.runner import load_protocol
    spec = actor_spec_for(env, cfg, task.actor_family)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    import os
    proto = load_protocol(cfg.eval.protocol or os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "eval",
                                                            "dexhand_nominal.toml"))
    ev = task.evaluator(proto, {"actor_spec": spec, "env": env})
    t1 = time.time()
    out["reference_targets"] = ev.evaluate(actor, reference_targets=True)
    out["reference_targets"]["seconds"] = round(time.time() - t1, 1)
    out["untrained_actor"] = ev.evaluate(actor)
    print("reference targets", json.dumps(out["reference_targets"])[:1500], flush=True)

    # 4. gradients of a window's return with respect to its actions
    Bg, H = 32, 16
    sg = e.reset_with(jax.random.split(jax.random.PRNGKey(2), Bg), jnp.arange(Bg, dtype=jnp.int32) % 20, True)

    def window_return(acts):
        def body(st, a):
            s2 = e.batch_step(st, a)
            rr, _ = e.reward(st, s2, a)
            return s2, rr
        _, rs = jax.lax.scan(body, sg, acts)
        return jnp.sum(rs)

    a0 = 0.1 * jax.random.normal(jax.random.PRNGKey(3), (H, Bg, env.nu))
    J, grad = jax.jit(jax.value_and_grad(window_return))(a0)
    grad = np.asarray(grad)
    fd = []
    for i in range(4):
        u = np.asarray(jax.random.normal(jax.random.PRNGKey(10 + i), a0.shape))
        u = u / np.linalg.norm(u)
        for eps in (1e-2, 3e-3):
            jp = float(jax.jit(window_return)(a0 + eps * u))
            jm = float(jax.jit(window_return)(a0 - eps * u))
            fd.append({"dir": i, "eps": eps, "fd": (jp - jm) / (2 * eps), "ad": float(np.sum(grad * u))})
    out["gradients"] = {"finite": bool(np.isfinite(grad).all()), "norm": float(np.linalg.norm(grad)),
                        "per_step_norm": np.linalg.norm(grad.reshape(H, -1), axis=1).round(5).tolist(),
                        "fd_checks": fd, "J": float(J)}
    print("gradients", json.dumps(out["gradients"])[:1500], flush=True)

    # 5. speed at the training batch
    N = args.worlds
    sn = e.reset_with(jax.random.split(jax.random.PRNGKey(4), N), jnp.zeros(N, jnp.int32), True)
    an = 0.1 * jax.random.normal(jax.random.PRNGKey(5), (32, N, env.nu))
    step = jax.jit(lambda st, a: e.batch_step(st, a))
    s1 = step(sn, an[0])
    jax.block_until_ready(s1.qpos)
    t2 = time.time()
    for k in range(20):
        s1 = step(s1, an[k % 32])
    jax.block_until_ready(s1.qpos)
    fwd = (time.time() - t2) / 20

    from nablapo.physics import engine as eng

    def window_n(acts, st):
        def body(c, a):
            s2 = e.batch_step(c, a)
            rr, _ = e.reward(c, s2, a)
            return s2, rr
        body = jax.checkpoint(body, policy=eng.remat_policy())
        _, rs = jax.lax.scan(body, st, acts)
        return jnp.sum(rs)

    vg = jax.jit(jax.value_and_grad(window_n))
    v, gn = vg(an, sn)
    jax.block_until_ready(gn)
    t3 = time.time()
    for _ in range(3):
        v, gn = vg(an, sn)
    jax.block_until_ready(gn)
    fb = (time.time() - t3) / 3
    out["speed"] = {"worlds": N, "step_ms": round(fwd * 1000, 2), "window32_fwd_bwd_s": round(fb, 3),
                    "grad_finite": bool(jnp.all(jnp.isfinite(gn))), "diagnostics": eng.diagnostics()}
    print("speed", out["speed"], flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("SMOKE_DONE", flush=True)


if __name__ == "__main__":
    main()
