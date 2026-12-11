"""The dexhand environment (a TaskEnv acting on whole batches): one floating hand and one object along a SPIDER clip,
on NablaEngine's forest engine.

- physics: the clip's scene (scene.py) on the forest engine, two 10 ms steps per 20 ms control step, the scene's
  position actuators (SPIDER's gains)
- actions: one per joint of the hand, squashed (task.squash) and scaled per joint (the palm's translation, its
  rotation, the fingers): an offset of the position targets about the next reference frame's pose, clipped to the
  joint ranges (ndm-gym's HandTask.setpoint)
- policy input: ndm-gym's observation (the joints, a tenth of their velocities, the fingertips about the palm in the
  palm's frame, the palm's rotation, the object about the palm, the previous squashed action) and goal (the next
  task.goal_frames reference frames: the joints' offsets, the object's offset and relative rotation); the critic
  sees both
- reward: ndm-gym's tracking reward (keypoints, finger joints, palm rotation, object position and rotation, action
  rate; optionally its target-rate penalty), times the control timestep
- termination: the object or the palm site farther than task.termination's distances from the reference, or a
  non-finite physics step; truncation at the clip's last frame
"""

import copy
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from nablapo.tasks.api import ObsLayout, Segment

from . import reference as ref_mod
from . import scene as scene_mod

DT = ref_mod.CONTROL_DT
SUBSTEPS = int(round(DT / scene_mod.SIM_DT))


class DexState(NamedTuple):
    qpos: jnp.ndarray      # (B, nq) the hand's joints, the object's position and quaternion
    qvel: jnp.ndarray      # (B, nv)
    warm: jnp.ndarray      # (B, nv) the solver's warm start
    index: jnp.ndarray     # (B,) reference frame
    ep: jnp.ndarray        # (B,) steps since reset
    prev_a: jnp.ndarray    # (B, nu) the previous squashed action
    bad: jnp.ndarray       # (B,) bool: the step returned a non-finite state (the previous one kept; terminal)
    key: jnp.ndarray       # (B, 2)
    aux: dict              # kinematics of (qpos, qvel); not in compact(): restore recomputes it


@jax.custom_vjp
def clip_ste(a):
    """clip(a, -1, 1) with the gradient passed straight through."""
    return jnp.clip(a, -1.0, 1.0)


clip_ste.defvjp(lambda a: (jnp.clip(a, -1.0, 1.0), None), lambda _, g: (g,))


def six(R):
    """The first two columns of rotations (B, 3, 3), flattened (B, 6)."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def rot_angle_sq(Ra, Rb):
    """Squared geodesic angle between rotations (ndm-gym's core.rotations.rot_angle_sq)."""
    tr = jnp.sum(Ra * Rb, (-1, -2))
    return jnp.arccos(jnp.clip((tr - 1.0) / 2.0, -1.0 + 1e-6, 1.0 - 1e-6)) ** 2


def _norm(x):
    return jnp.sqrt(jnp.sum(x * x, -1) + 1e-12)


class DexHandEnv:
    batched = True
    wm_state = None
    wm_ctx_dim = 0
    TABLES = ("ref_qpos", "ref_qvel", "ref_kp", "ref_kp_vel", "ref_palm_R", "ref_obj_R", "ref_obj_w")

    def __init__(self, cfg, clip_dir):
        t0 = time.perf_counter()
        from nablaengine.envs import kin as kin_mod
        from nablaengine.envs import ops as ops_mod
        self.cfg, self.clip_dir = cfg, clip_dir
        t1 = time.perf_counter()
        sc = scene_mod.build_scene(clip_dir, cfg.solver_iterations)
        self.scene, self.m, self.mc = sc, sc.model, sc.source
        _, _, self.oq, self.od = sc.layout()
        nu = self.nu = self.action_dim = sc.nu
        self.sites = sc.keypoint_sites()
        t2 = time.perf_counter()
        self.ref = ref_mod.build(clip_dir, self.mc, self.sites)
        t3 = time.perf_counter()
        self.timing = {"import_s": round(t1 - t0, 2), "scene_s": round(t2 - t1, 2), "reference_s": round(t3 - t2, 2)}
        self.n_frames = self.ref.frames
        self.last = self.n_frames - 1
        f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
        self.ref_qpos, self.ref_qvel = f32(self.ref.qpos), f32(self.ref.qvel)
        self.ref_kp, self.ref_palm_R = f32(self.ref.keypoints), f32(self.ref.palm_R)
        self.ref_kp_vel = f32(ref_mod.gradient(self.ref.keypoints, DT))
        self.ref_obj_R, self.ref_obj_w = f32(self.ref.obj_R), f32(self.ref.obj_w)
        jr = np.asarray(self.mc.jnt_range[[int(self.mc.actuator_trnid[a, 0]) for a in range(nu)]], np.float64)
        self.q_lo, self.q_hi = f32(jr[:, 0]), f32(jr[:, 1])
        scale = [cfg.palm_translation_scale] * 3 + [cfg.palm_rotation_scale] * 3 + [cfg.finger_scale] * (nu - 6)
        self.scale = f32(scale)
        w = cfg.reward
        width = np.array([w.keypoint_std] * 3 + [w.palm_ori_std] * 3 + [w.finger_std] * (nu - 6))
        self.rate_k = f32(np.asarray(scale) / width)
        # targets in policy units: the actions are already per-joint scaled offsets (ndm-gym's action space)
        self.action_scale = jnp.ones(nu, jnp.float32)
        self.action_origin = jnp.zeros(nu, jnp.float32)
        self.dt = DT
        self.max_reward = DT * sum(max(getattr(w, k), 0.0)
                                   for k in ("keypoint", "finger", "palm_ori", "object_pos", "object_ori"))
        self.hazard_thresholds = (cfg.termination.object_pos, cfg.termination.palm)
        self.o = ops_mod.JaxOps()
        self.K = kin_mod.Kinematics(self.mc)
        self.palm_body = int(self.mc.site_bodyid[self.sites[0]])
        self.obj_body = int(self.mc.body(scene_mod.OBJECT_BODY).id)
        self.valid = self._start_frames()
        self.step_fn = self.jax_ffi = None
        self.cw = 0
        self._layout()
        self.timing["tables_s"] = round(time.perf_counter() - t3, 2)

    # ---------------------------------------------------------------- set-up
    def _start_frames(self):
        r = self.cfg.reset
        n = self.n_frames
        valid = np.zeros(n, bool)
        if r.frames == "first":
            valid[0] = True
        elif r.frames == "all":
            valid[:self.last] = True
        else:
            p = self.ref.qpos[:, self.oq:self.oq + 3]
            rest = np.linalg.norm(p - p[0], axis=-1) <= r.rest_tol
            k = int(np.argmin(rest)) if not rest.all() else n  # the first frame off the rest pose
            valid[:max(min(k, self.last), 1)] = True
        return valid

    def _layout(self):
        nu, K = self.nu, len(self.sites)
        hist = (Segment("joint_pos", nu, help="the hand's joints (m, rad)"),
                Segment("joint_vel", nu, 0.1, help="a tenth of their velocities"),
                Segment("fingertips", 3 * (K - 1), help="the fingertip sites about the palm site, in the palm's frame"),
                Segment("palm_rot", 6, help="the palm's rotation, first two columns"),
                Segment("object_pos", 3, help="the object about the palm site, in the palm's frame"),
                Segment("object_rot", 6, help="the object's rotation in the palm's frame, first two columns"),
                Segment("object_lin_vel", 3, help="the object's velocity in the palm's frame"),
                Segment("object_ang_vel", 3, 0.1, help="a tenth of its angular velocity in the palm's frame"),
                Segment("prev_action", nu, help="the previous squashed action"))
        goal = tuple(s for k in range(1, self.cfg.goal_frames + 1) for s in (
            Segment(f"ref{k}_joints", nu, help=f"reference frame +{k}: its joints minus the hand's"),
            Segment(f"ref{k}_object_pos", 3, help=f"reference frame +{k}: its object position minus the object's"),
            Segment(f"ref{k}_object_rot", 6, help=f"reference frame +{k}: its object rotation in the object's frame")))
        hd, gd = sum(s.dim for s in hist), sum(s.dim for s in goal)
        critic = (Segment("obs", hd), Segment("goal", gd))
        self.obs = ObsLayout(hist, 1, goal, 0, critic, actor_norm="running")

    def attach_physics(self):
        """NablaEngine's library for the scene and the control step (after which batch_step runs)."""
        t0 = time.perf_counter()
        from nablaengine import jax_ffi
        cfg = self.cfg
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        info = jax_ffi.init(model=self.m, foot_pairs=[], max_contacts=cfg.max_contacts, max_rows=cfg.max_rows,
                            contact_surrogate=self.surrogate)
        self.cw = int(info.get("com_words", 0) or 0)
        self.jax_ffi = jax_ffi
        self.step_fn = self.make_step_fn(cfg.solver_iterations)
        self.timing["engine_s"] = round(time.perf_counter() - t0, 2)
        return {"backend": "engine", **{k: info.get(k) for k in ("version", "commit", "engine", "key", "arch",
                                                                  "maxcon", "nefc", "built")}}

    @property
    def surrogate(self):
        """Whether the backward takes the engine's contact-gradient surrogates (engine_cone_mu, engine_impulse_clip)."""
        return self.cfg.engine_cone_mu > 0 or self.cfg.engine_impulse_clip > 0

    def make_step_fn(self, iterations):
        cfg = self.cfg
        sur = dict(cone_mu=cfg.engine_cone_mu, impulse_clip=cfg.engine_impulse_clip or None) if self.surrogate else {}
        return self.jax_ffi.make_step(iterations=int(iterations), substeps=SUBSTEPS, clamp_kv=cfg.engine_clamp_kv,
                                      normal=cfg.engine_normal, **sur)

    def tables(self):
        return {k: getattr(self, k) for k in self.TABLES}

    def bind(self, tables):
        e = copy.copy(self)
        e.__dict__.update(tables)
        return e

    # ---------------------------------------------------------------- kinematics, errors
    def squash(self, action):
        s = self.cfg.squash
        if s == "tanh":
            return jnp.tanh(action)
        if s == "clip":
            return clip_ste(action)
        return action

    def _derive(self, q, v):
        F = self.K.fk(self.o, q, v)
        kp = jnp.stack([F.site_xpos(s) for s in self.sites], 1)
        R = F.xmat[:, self.obj_body]
        pb = self.palm_body
        palm_v = F.v0[:, pb] + jnp.cross(F.w[:, pb], kp[:, 0])
        od = self.od
        return dict(kp=kp, palm_R=F.xmat[:, pb], palm_v=palm_v, p=q[:, self.oq:self.oq + 3], R=R,
                    vo=v[:, od:od + 3], wo=jnp.einsum("bij,bj->bi", R, v[:, od + 3:od + 6]))

    def errors(self, s):
        """Tracking errors against each state's frame: keypoints (B, K) and object position (m), finger joints (rad,
        RMS), and the squared rotation angles of the palm and the object (ndm-gym's HandTask.errors)."""
        f, a, nu = s.index, s.aux, self.nu
        return dict(keypoint=_norm(a["kp"] - self.ref_kp[f]),
                    finger=jnp.sqrt(jnp.mean((s.qpos[:, 6:nu] - self.ref_qpos[f, 6:nu]) ** 2, -1) + 1e-12),
                    palm_ori_sq=rot_angle_sq(a["palm_R"], self.ref_palm_R[f]),
                    object_pos=_norm(a["p"] - self.ref_qpos[f, self.oq:self.oq + 3]),
                    object_ori_sq=rot_angle_sq(a["R"], self.ref_obj_R[f]))

    # ---------------------------------------------------------------- reset / step (batches)
    def _make_state(self, q, v, frames, key):
        B = q.shape[0]
        return DexState(q, v, jnp.zeros_like(v), frames.astype(jnp.int32), jnp.zeros(B, jnp.int32),
                        jnp.zeros((B, self.nu), jnp.float32), jnp.zeros(B, bool), key, self._derive(q, v))

    def reset_with(self, keys, frames, noise):
        """Start states at reference frames (B,): the reference's pose inside the joint ranges, perturbed with noise
        (task.reset)."""
        r, nu, oq = self.cfg.reset, self.nu, self.oq
        ks = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
        q = self.ref_qpos[frames]
        v = self.ref_qvel[frames] if r.velocity == "ref" else jnp.zeros_like(self.ref_qvel[frames])
        if noise:
            zq = jax.vmap(lambda k: jax.random.normal(k, (nu,)))(ks[:, 0]) * r.joint_noise
            zp = jax.vmap(lambda k: jax.random.uniform(k, (2,), minval=-1.0, maxval=1.0))(ks[:, 1]) * r.object_noise
            q = q.at[:, :nu].set(q[:, :nu] + zq)
            q = q.at[:, oq:oq + 2].add(zp)
        # inside the joint ranges with or without noise, as HandSim.reset: a reference pose outside them (the Allegro
        # hand's first frames) would be pushed back by the limits in the first steps
        q = q.at[:, :nu].set(jnp.clip(q[:, :nu], self.q_lo, self.q_hi))
        return self._make_state(q, v, frames, ks[:, 2])

    def reset(self, keys, frames):
        return self.reset_with(keys, frames, self.cfg.reset.noise == "on")

    def ctrl_of(self, a, frames):
        """Position targets for squashed actions a (B, nu) taken at frames (B,): offsets about the next frame's pose."""
        f2 = jnp.minimum(frames + 1, self.last)
        return jnp.clip(self.ref_qpos[f2, :self.nu] + self.scale * a, self.q_lo, self.q_hi)

    def step(self, state, action):
        raise NotImplementedError("the dexhand task steps whole batches (batch_step)")

    def batch_step(self, state, action):
        B = action.shape[0]
        a = self.squash(action)
        f2 = jnp.minimum(state.index + 1, self.last)
        ctrl = self.ctrl_of(a, state.index)
        q2, v2, w2 = self.step_fn(state.qpos, state.qvel, state.warm, ctrl, jnp.ones((B,), jnp.float32),
                                  jnp.zeros((B, self.cw), jnp.float32))
        return self._finish(state, f2, a, q2, v2, w2)

    def _finish(self, state, f2, a, q2, v2, w2):
        bad = ~(jnp.all(jnp.isfinite(q2), -1) & jnp.all(jnp.isfinite(v2), -1)) | jnp.any(jnp.abs(v2) > 1e3, -1)
        q2 = jnp.where(bad[:, None], state.qpos, q2)
        v2 = jnp.where(bad[:, None], 0.0, v2)
        w2 = jnp.where(bad[:, None] | ~jnp.isfinite(w2), 0.0, w2)
        key = jax.vmap(lambda k: jax.random.split(k, 2)[0])(state.key)
        return DexState(q2, v2, w2, f2, state.ep + 1, a, bad, key, self._derive(q2, v2))

    # ---------------------------------------------------------------- observations
    def _obs(self, s):
        a, nu = s.aux, self.nu
        kp, Rp = a["kp"], a["palm_R"]
        Rt = jnp.swapaxes(Rp, -1, -2)
        local = lambda x: jnp.einsum("bij,bj->bi", Rt, x)  # noqa: E731
        tips = jnp.einsum("bkj,bji->bki", kp[:, 1:] - kp[:, :1], Rp)  # rows x^T R = (R^T x)^T
        return jnp.concatenate([s.qpos[:, :nu], 0.1 * s.qvel[:, :nu], tips.reshape(tips.shape[0], -1), six(Rp),
                                local(a["p"] - kp[:, 0]), six(Rt @ a["R"]), local(a["vo"]), 0.1 * local(a["wo"]),
                                s.prev_a], -1)

    def _goal(self, s):
        q, a, nu, oq = s.qpos, s.aux, self.nu, self.oq
        Rt = jnp.swapaxes(a["R"], -1, -2)
        parts = []
        for k in range(1, self.cfg.goal_frames + 1):
            g = jnp.minimum(s.index + k, self.last)
            rq = self.ref_qpos[g]
            parts += [rq[:, :nu] - q[:, :nu], rq[:, oq:oq + 3] - a["p"], six(Rt @ self.ref_obj_R[g])]
        return jnp.concatenate(parts, -1)

    def policy_obs(self, state, key=None):
        return self._obs(state), self._goal(state)

    def critic_obs(self, state):
        return jnp.concatenate([self._obs(state), self._goal(state)], -1)

    # ---------------------------------------------------------------- reward / termination
    def reward(self, prev, state, action):
        c, s = self.cfg.reward, state
        f, a, nu = s.index, s.aux, self.nu
        kp_sq = jnp.mean(jnp.sum((a["kp"] - self.ref_kp[f]) ** 2, -1), -1)
        fin_sq = jnp.mean((s.qpos[:, 6:nu] - self.ref_qpos[f, 6:nu]) ** 2, -1)
        obj_sq = jnp.sum((a["p"] - self.ref_qpos[f, self.oq:self.oq + 3]) ** 2, -1)
        palm_sq = rot_angle_sq(a["palm_R"], self.ref_palm_R[f])
        ori_sq = rot_angle_sq(a["R"], self.ref_obj_R[f])
        da = s.prev_a - prev.prev_a
        terms = dict(keypoint=c.keypoint * jnp.exp(-kp_sq / c.keypoint_std ** 2),
                     finger=c.finger * jnp.exp(-fin_sq / c.finger_std ** 2),
                     palm_ori=c.palm_ori * jnp.exp(-palm_sq / c.palm_ori_std ** 2),
                     object_pos=c.object_pos * jnp.exp(-obj_sq / c.object_pos_std ** 2),
                     object_ori=c.object_ori * jnp.exp(-ori_sq / c.object_ori_std ** 2),
                     action_rate=c.action_rate * jnp.mean(da ** 2, -1))
        if c.target_rate:
            terms["target_rate"] = -c.target_rate * jnp.mean((self.rate_k * da) ** 2, -1)
        terms = {k: DT * v for k, v in terms.items()}
        return sum(terms.values()), terms

    def _distances(self, s):
        f, a = s.index, s.aux
        return (_norm(a["p"] - self.ref_qpos[f, self.oq:self.oq + 3]), _norm(a["kp"][:, 0] - self.ref_kp[f, 0]))

    def terminated(self, state):
        e_o, e_p = self._distances(state)
        t = self.cfg.termination
        return (e_o > t.object_pos) | (e_p > t.palm) | state.bad

    def truncated(self, state):
        return state.index >= self.last

    def hazard_features(self, state):
        """[margin, rate] of the object's and the palm's distance tests."""
        f, a, t = state.index, state.aux, self.cfg.termination
        d_o = a["p"] - self.ref_qpos[f, self.oq:self.oq + 3]
        d_p = a["kp"][:, 0] - self.ref_kp[f, 0]
        e_o, e_p = _norm(d_o), _norm(d_p)
        r_o = jnp.sum(d_o * (a["vo"] - self.ref_qvel[f, self.od:self.od + 3]), -1) / e_o
        r_p = jnp.sum(d_p * (a["palm_v"] - self.ref_kp_vel[f, 0]), -1) / e_p
        return jnp.stack([t.object_pos - e_o, r_o, t.palm - e_p, r_p], -1)

    def survival(self, state, tau=(0.02, 0.04)):
        """Differentiable stand-in for the distance tests, 1 at zero error."""
        tz = tau[0]
        t = self.cfg.termination
        e_o, e_p = self._distances(state)
        s_o = jax.nn.sigmoid((t.object_pos - e_o) / tz) / jax.nn.sigmoid(t.object_pos / tz)
        s_p = jax.nn.sigmoid((t.palm - e_p) / tz) / jax.nn.sigmoid(t.palm / tz)
        return jnp.minimum(s_o, 1.0) * jnp.minimum(s_p, 1.0)

    # ---------------------------------------------------------------- replay rows
    @staticmethod
    def compact(state):
        return dict(qpos=state.qpos, qvel=state.qvel, warm=state.warm, index=state.index, ep=state.ep,
                    prev_a=state.prev_a, bad=state.bad, key=state.key)

    def restore(self, c):
        return DexState(c["qpos"], c["qvel"], c["warm"], c["index"], c["ep"], c["prev_a"], c["bad"], c["key"],
                        self._derive(c["qpos"], c["qvel"]))
