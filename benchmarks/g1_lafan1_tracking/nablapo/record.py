"""Record NablaPO's evaluation rollout of one checkpoint as the trajectories ``tools/render.py`` draws.

Runs inside NablaPO's environment, on a GPU: its own evaluator (``nablapo.eval.runner.RunEvaluator``) builds the
protocol's environment and loads the actor it evaluates; the rollout here is its ``make_rollout`` (every clip once from
its first frame, the same keys) with each step's generalized positions kept. The file has the layout of
``python -m ndm_gym.evaluate --record``: the robot's root and joints per step and clip, and the reference of every
library frame. The 29 joints are put in the order of this library's G1 description, by name (its run's
``policy_spec.json`` names its joints); a name missing on either side is an error. The renderer draws them on that model.

    # from NablaPO's checkout, in its environment, on a GPU (default: the last light checkpoint)
    python <this repository>/benchmarks/g1_lafan1_tracking/nablapo/record.py runs/npo_s0 --out npo.npz
    # from this repository
    MUJOCO_GL=egl python tools/render.py <checkout>/npo.npz npo.mp4 --clips dance1_subject2 --seconds 10 --title NablaPO
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

G1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "g1_description", "g1_29dof.xml")


def library_joints(path):
    """The hinge joints of an MJCF in MuJoCo's order (the document's), without the free joint."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no G1 description {path} (tools/download_data.sh)")
    body = ET.parse(path).getroot().find("worldbody")  # not the defaults' or the equalities' joint elements
    return [j.get("name") for j in body.iter("joint") if j.get("type", "hinge") == "hinge"]


def pack(names, qpos, index, alive, ref_qpos, starts, lengths, joints, library):
    """The arrays of ``python -m ndm_gym.evaluate --record`` from a rollout's generalized positions.

    ``qpos`` [T, C, 7 + J] (root position, root quaternion w x y z, joints in the order ``joints`` names), ``index`` [T, C]
    the library frame of each step, ``alive`` [T, C]; ``ref_qpos`` [F, 7 + J] the library's frames, ``starts`` and
    ``lengths`` [C] its clips. The joints come out in the order ``library`` names.
    """
    if sorted(joints) != sorted(library) or len(set(joints)) != len(joints):
        raise ValueError(f"the joints differ: only NablaPO's {sorted(set(joints) - set(library))}, "
                         f"only this library's {sorted(set(library) - set(joints))}")  # fmt: skip
    order = np.array([7 + list(joints).index(n) for n in library])
    qpos, ref = np.asarray(qpos), np.asarray(ref_qpos)
    qpos = np.concatenate([qpos[..., :7], qpos[..., order]], -1)
    ref = np.concatenate([ref[:, :7], ref[:, order]], -1)
    w, x, y, z = ref[:, 3:7].T
    ref_R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)  # fmt: skip
    return dict(
        names=np.array(names), root_p=qpos[..., :3], root_quat=qpos[..., 3:7], q=qpos[..., 7:], f=np.asarray(index),
        alive=np.asarray(alive), ref_root_p=ref[:, :3], ref_root_R=ref_R.astype(np.float32), ref_q=ref[:, 7:],
        clip_start=np.asarray(starts), clip_len=np.asarray(lengths),
    )  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--update", type=int, default=None, help="the light checkpoint (default: the last)")
    ap.add_argument("--protocol", default="lafan1_nominal_origin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--g1", default=G1, help="this library's G1 description, whose joint order the file takes")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    from nablapo.core import checkpoint
    from nablapo.core.windows import batched
    from nablapo.eval.runner import RunEvaluator, light_checkpoints
    from nablapo.nets import actor as actor_net

    cks = dict(light_checkpoints(a.run))
    update = a.update if a.update is not None else max(cks)
    runner = RunEvaluator(a.run, a.protocol)
    ev = runner.ev
    assert not ev.batch, "a protocol that evaluates every clip in one batch"
    arrays, meta = checkpoint.read(cks[update])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), runner.spec))
    env, steps = ev.env, ev.steps

    @jax.jit
    def rollout(actor, frames, key, tables):
        f = batched(env, tables)
        n = frames.shape[0]
        k0, k1 = jax.random.split(key)
        state = f["reset"](jax.random.split(k0, n), frames)

        def body(c, k):
            state, alive = c
            hist, goal = f["policy_obs"](state, jax.random.split(k, n))
            s2 = f["step"](state, ev.act_apply(actor, hist, goal))
            alive = alive & ~f["terminated"](s2) & ~f["truncated"](s2)
            return (s2, alive), (s2.dx.qpos, s2.index, alive)

        return jax.lax.scan(body, (state, jnp.ones(n, bool)), jax.random.split(k1, steps))[1]

    with jax.default_matmul_precision("highest"):
        qpos, index, alive = jax.device_get(rollout(actor, ev.starts, ev.key, env.tables()))
    with open(os.path.join(a.run, "policy_spec.json")) as f:
        joints = json.load(f)["robot"]["joint_names"]
    arrays = pack(ev.names, qpos, index, alive, env.ref_qpos, env.starts, env.lengths, joints, library_joints(a.g1))
    np.savez_compressed(a.out, update=update, wall_s=meta["wall_s"], protocol=a.protocol, **arrays)
    done = alive.sum(0) >= np.asarray(env.lengths) - 2
    print(f"update {update}: {int(done.sum())} of {len(done)} clips to the end -> {a.out}")


if __name__ == "__main__":
    main()
