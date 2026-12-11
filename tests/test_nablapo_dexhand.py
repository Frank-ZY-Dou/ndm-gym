"""CPU tests of benchmarks/xhand_tracking/nablapo's dexhand task on a SPIDER clip ($SPIDER_DIR, the XHand apple by default).
Skipped without NablaPO, NablaEngine and jax (its environment, not this library's) or without the clip."""

import dataclasses
import os
import sys

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("nablaengine")
pytest.importorskip("nablapo")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks", "xhand_tracking", "nablapo"))

CLIP = os.environ.get("DEXHAND_CLIP", "processed/hrdexdb_24f/xhand/right/apple-0/0")
ROOT = os.environ.get("SPIDER_DIR", "")
pytestmark = pytest.mark.skipif(not ROOT or not os.path.isdir(os.path.join(ROOT, CLIP)),
                                reason="needs a SPIDER clip ($SPIDER_DIR)")


@pytest.fixture(scope="module")
def env():
    from nablapo_dexhand.config import DexHandConfig
    from nablapo_dexhand.env import DexHandEnv
    cfg = DexHandConfig(clip=CLIP)
    return DexHandEnv(cfg, os.path.join(ROOT, CLIP))


def test_scene_passes_the_forest_engine_check(env):
    from nablapo_dexhand import scene
    rep = scene.check(env.scene)
    assert rep.ok(), rep.table()
    assert env.m.nq == env.mc.nq == env.nu + 7 and env.m.npair > 0


def test_reference_as_ndm_gym(env):
    # 102 frames at 50 Hz for the apple (ndm-gym's xhand_tracking results), the last 25 the held last pose
    if CLIP.endswith("apple-0/0"):
        assert env.n_frames == 102
    q = env.ref.qpos
    assert np.allclose(q[-25:], q[-1])
    assert np.allclose(np.linalg.norm(q[:, -4:], axis=-1), 1.0, atol=1e-6)


def test_kinematics_match_mujoco(env):
    import jax.numpy as jnp
    import mujoco
    q = env.ref.qpos[::7]
    a = env._derive(jnp.asarray(q, jnp.float32), jnp.zeros((len(q), env.mc.nv), jnp.float32))
    d = mujoco.MjData(env.mc)
    for i, row in enumerate(q):
        d.qpos[:] = row
        mujoco.mj_kinematics(env.mc, d)
        np.testing.assert_allclose(np.asarray(a["kp"][i]), d.site_xpos[env.sites], atol=2e-5)
        np.testing.assert_allclose(np.asarray(a["palm_R"][i]).ravel(), d.xmat[env.palm_body], atol=2e-5)


def test_reward_at_the_reference_is_the_maximum(env):
    import jax
    import jax.numpy as jnp
    e = env.bind(env.tables())
    frames = jnp.arange(0, env.n_frames - 1, 9, dtype=jnp.int32)
    s = e.reset_with(jax.random.split(jax.random.PRNGKey(0), len(frames)), frames, False)
    r, terms = e.reward(s, s, jnp.zeros((len(frames), env.nu)))
    # a start is the reference's pose inside the joint ranges: the maximum where the reference is inside them (the Allegro
    # hand's first frames are not)
    q = np.asarray(env.ref_qpos)[np.asarray(frames), :env.nu]
    inside = np.all((q >= np.asarray(env.q_lo)) & (q <= np.asarray(env.q_hi)), axis=-1)
    assert inside.any() and np.all(np.asarray(r) <= env.max_reward * (1 + 1e-4))
    np.testing.assert_allclose(np.asarray(r)[inside], env.max_reward, rtol=1e-4)
    assert not bool(jnp.any(e.terminated(s)))
    h, g = e.policy_obs(s)
    assert h.shape[1] == env.obs.hist_dim and g.shape[1] == env.obs.goal_dim
    if env.nu == 18:  # the XHand and the Inspire hand: 12 finger joints
        assert (env.obs.hist_dim, env.obs.goal_dim) == (90, 135)
    assert e.critic_obs(s).shape[1] == env.obs.critic_dim


def test_reset_noise_and_start_frames(env):
    import jax
    import jax.numpy as jnp
    e = env.bind(env.tables())
    n = 64
    s = e.reset_with(jax.random.split(jax.random.PRNGKey(1), n), jnp.zeros(n, jnp.int32), True)
    q0, lo, hi = (np.asarray(x) for x in (env.ref_qpos[0, :env.nu], env.q_lo, env.q_hi))
    q = np.asarray(s.qpos[:, :env.nu])
    assert np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6)
    free = (q0 - lo > 0.1) & (hi - q0 > 0.1)  # joints whose noise the ranges do not cut
    assert free.any() and 0.01 < (q - q0)[:, free].std() < 0.03
    dp = np.asarray(s.qpos[:, env.oq:env.oq + 2] - env.ref_qpos[0, env.oq:env.oq + 2])
    assert np.abs(dp).max() <= env.cfg.reset.object_noise + 1e-6
    assert env.valid[0] and not env.valid[env.last]
    # the rest frames: the object within rest_tol of its first position
    p = env.ref.qpos[:, env.oq:env.oq + 3]
    assert np.all(np.linalg.norm(p[env.valid] - p[0], axis=-1) <= env.cfg.reset.rest_tol)
    first = dataclasses.replace(env.cfg, reset=dataclasses.replace(env.cfg.reset, frames="first"))
    e1 = env.__class__.__new__(env.__class__)
    e1.__dict__.update(env.__dict__)
    e1.cfg = first
    assert e1._start_frames().sum() == 1
