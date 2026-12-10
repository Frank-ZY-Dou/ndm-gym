"""Evaluate a dexhand run's checkpoint on NablaEngine and keep its nominal rollout for rendering.

    python rollout.py RUN_DIR [--update U] [--out DIR]

The checkpoint is RUN_DIR/ckpt/actor_<U>.npz (default: the last), evaluated with the run's protocol (ndm-gym's
evaluate_hand rows: 256 perturbed starts and the nominal one), and the reference targets' rows from the same starts.
Writes DIR/rollout_<U>.json (the rows) and DIR/rollout_<U>.npz (qpos (T, nq) of the policy's and of the reference
targets' nominal rollouts, the reference's qpos, the clip directory, the control timestep) for tools/render.py, and
DIR/ndm_eval_<U>/ (rollout.npz and metrics.json in the layout of ndm-gym's `ndm_gym.evaluate_hand --save_targets`, for
its tools/hand_motion_check.py and tools/render_hand.py: the nominal rollouts' qpos, squashed actions and position
targets, the reference). DIR defaults to RUN_DIR. NablaPO's nablapo-eval builds enc_dec actors from a task library; this task's actor is an mlp.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--update", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import jax
    import numpy as np
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints, load_protocol
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry

    jax_setup()
    run = Path(args.run)
    cfg = resolve(run / "config.resolved.toml").config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=True)
    env.attach_physics()
    spec = actor_spec_for(env, cfg, task.actor_family)
    cks = dict(light_checkpoints(run))
    u = args.update if args.update is not None else max(cks)
    arrays, meta = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    ev = task.evaluator(load_protocol(cfg.eval.protocol), {"actor_spec": spec, "env": env})
    rec = {"run": run.name, "update": u, "wall_s": meta["wall_s"], "actor": meta.get("actor"),
           "policy": ev.evaluate(actor), "reference_targets": ev.evaluate(actor, reference_targets=True)}
    nom_policy, _ = ev.rollouts(actor)
    nom_ref, _ = ev.rollouts(actor, zero=True)
    out = Path(args.out) if args.out else run
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rollout_{u}.json").write_text(json.dumps(rec, indent=1))
    np.savez_compressed(out / f"rollout_{u}.npz", policy=np.asarray(nom_policy[0]["qpos"])[:, 0],
                        reference_targets=np.asarray(nom_ref[0]["qpos"])[:, 0], reference=np.asarray(env.ref.qpos),
                        clip=env.clip_dir, dt=env.dt)
    nu, o, last = env.nu, env.oq, env.n_frames - 1
    ref_q = np.asarray(env.ref.qpos, np.float64)
    nxt = np.minimum(np.arange(last) + 1, last)

    def targets(a):  # env.ctrl_of for the nominal rollout: the actions taken at frames 0 .. T-2
        return np.clip(ref_q[nxt, :nu] + np.asarray(env.scale) * a, np.asarray(env.q_lo), np.asarray(env.q_hi))

    acts = np.asarray(nom_policy[0]["action"])[1:, 0]
    nd = out / f"ndm_eval_{u}"
    nd.mkdir(exist_ok=True)
    np.savez(nd / "rollout.npz", qpos=np.asarray(nom_policy[0]["qpos"])[:, 0],
             reference_targets_qpos=np.asarray(nom_ref[0]["qpos"])[:, 0], actions=acts, targets=targets(acts),
             reference_targets=targets(np.zeros_like(acts)), reference_q=ref_q[:, :nu], reference_p=ref_q[:, o:o + 3],
             reference_R=np.asarray(env.ref.obj_R), control_dt=env.dt)
    (nd / "metrics.json").write_text(json.dumps(
        {"clip": env.clip_dir, "iteration": u, "frames": env.n_frames, "control_dt": env.dt,
         "nominal": rec["policy"]["nominal"], "perturbed": {k: v for k, v in rec["policy"].items() if k != "nominal"},
         "reference_targets": {k: v for k, v in rec["reference_targets"].items() if k != "nominal"}}, indent=2))
    row = {k: rec["policy"][k] for k in ("success_rate", "object_pos_mm", "object_pos_final_mm", "fingertip_mm",
                                         "object_lift_m")}
    print("ROLLOUT", json.dumps({"run": run.name, "update": u, "policy": row,
                                 "nominal_object_pos_mm": rec["policy"]["nominal"]["object_pos_mm"]}), flush=True)


if __name__ == "__main__":
    main()
