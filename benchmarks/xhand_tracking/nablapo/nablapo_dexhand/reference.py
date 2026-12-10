"""The tracking reference of a SPIDER clip, as ndm-gym builds it (``motion.sources.spider.load_reference`` and
``tasks.hand_tracking.build_reference``).

``<trial>/trajectory_kinematic.npz`` holds ``qpos`` (n, nq): the human demonstration retargeted to the hand by inverse
kinematics, one frame every ``ref_dt`` seconds of ``<task>/task_info.json``. It is resampled at the control rate
(linearly; the object's quaternion spherically), its last pose held for ``HOLD`` frames, and differentiated by central
differences (one-sided at the ends). The keypoints (the palm site, then the fingertip sites) and the palm's rotation
are MuJoCo's kinematics of the source model.
"""

import json
import os
from dataclasses import dataclass

import mujoco
import numpy as np

CONTROL_DT = 0.02
HOLD = 25  # frames of the last pose appended to a clip (0.5 s)


@dataclass
class Reference:
    """A clip at the control rate, (T, ...) per field (float64)."""
    qpos: np.ndarray       # (T, nq) hand joints, object position and quaternion (w, x, y, z)
    qvel: np.ndarray       # (T, nv) hand joint velocities, object linear (world) and angular (body frame) velocity
    obj_R: np.ndarray      # (T, 3, 3) the object's rotation
    obj_w: np.ndarray      # (T, 3) its angular velocity in the world frame
    keypoints: np.ndarray  # (T, K, 3) the palm site, then the fingertip sites
    palm_R: np.ndarray     # (T, 3, 3) the rotation of the palm site's body

    @property
    def frames(self):
        return int(self.qpos.shape[0])


def quat_slerp(a, b, t):
    """Spherical interpolation of unit quaternions (..., 4) at t (...,), along the shorter arc."""
    d = np.sum(a * b, -1)
    b = np.where((d < 0)[..., None], -b, b)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(th)
    small = s < 1e-6
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * th) / np.where(small, 1.0, s))
    wb = np.where(small, t, np.sin(t * th) / np.where(small, 1.0, s))
    return wa[..., None] * a + wb[..., None] * b


def quat_to_mat(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def so3_log(R):
    """Rotation vectors of rotations R (..., 3, 3)."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    k = np.where(s > 1e-8, th / (2.0 * np.where(s > 1e-8, s, 1.0)), 0.5)
    return v * k[..., None]


def gradient(x, dt):
    g = np.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def angular_velocity(R, dt):
    """World angular velocity of a rotation sequence (T, 3, 3) by central differences, one-sided at the ends."""
    w = np.zeros((R.shape[0], 3))
    w[1:-1] = so3_log(R[2:] @ np.swapaxes(R[:-2], -1, -2)) / (2 * dt)
    w[0] = so3_log(R[1] @ R[0].T) / dt
    w[-1] = so3_log(R[-1] @ R[-2].T) / dt
    return w


def load_qpos(clip_dir, nq, dt=CONTROL_DT):
    """The clip's kinematic qpos resampled every dt seconds (T, nq), the object's quaternion spherically."""
    task_dir = os.path.dirname(os.path.normpath(clip_dir))
    with open(os.path.join(task_dir, "task_info.json")) as f:
        ref_dt = float(json.load(f)["ref_dt"])
    with np.load(os.path.join(clip_dir, "trajectory_kinematic.npz"), allow_pickle=False) as d:
        qpos = np.asarray(d["qpos"], np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != nq or qpos.shape[0] < 2 or not np.isfinite(qpos).all():
        raise ValueError(f"{clip_dir}: qpos {qpos.shape} does not fit the scene's {nq} coordinates")
    x = np.arange(0, int(round((qpos.shape[0] - 1) * ref_dt / dt)) + 1, dtype=np.float64) * dt / ref_dt
    i0 = np.minimum(np.floor(x).astype(np.int64), qpos.shape[0] - 2)
    t = np.clip(x - i0, 0.0, 1.0)
    a, b = qpos[i0], qpos[i0 + 1]
    out = a + (b - a) * t[:, None]
    o = nq - 7
    quat = quat_slerp(a[:, o + 3:], b[:, o + 3:], t)
    out[:, o + 3:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return out


def build(clip_dir, model, keypoint_sites, dt=CONTROL_DT, hold=HOLD):
    """The Reference of a clip for the source model (the hand's joints, then the object's free joint)."""
    q = load_qpos(clip_dir, model.nq, dt)
    q = np.concatenate([q, np.repeat(q[-1:], hold, 0)], 0)
    nu = model.nq - 7
    p, R = q[:, nu:nu + 3], quat_to_mat(q[:, nu + 3:])
    w = angular_velocity(R, dt)
    w_body = np.einsum("tji,tj->ti", R, w)
    qvel = np.concatenate([gradient(q[:, :nu], dt), gradient(p, dt), w_body], -1)
    d = mujoco.MjData(model)
    kp, palm_R = [], []
    palm_body = int(model.site_bodyid[keypoint_sites[0]])
    for row in q:
        d.qpos[:] = row
        mujoco.mj_kinematics(model, d)
        kp.append(d.site_xpos[keypoint_sites].copy())
        palm_R.append(d.xmat[palm_body].reshape(3, 3).copy())
    return Reference(q, qvel, R, w, np.asarray(kp), np.asarray(palm_R))
