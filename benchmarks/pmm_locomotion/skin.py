"""Geno's skinned mesh (PMM's web-demo rig, third_party/pmm/demo/shared/assets/geno) as a MuJoCo ``<skin>`` on the 24
simulated bodies, so that MuJoCo skins it at render time from the bodies' poses; and the release's own skinning to check it
against (``release_vertices``: the bone poses of PMM's ``pmm_infer/rig.py``, then linear blend skinning from the bind pose,
as ``demo/shared/rig.mjs`` does: bone world matrix times the inverse bind matrix, the mesh bound at the identity).

The rig poses its 75 bones from the 24 bodies: a driven bone is its body's pose times a fixed offset (the rig's ``drive``),
a finger or *End bone its parent's pose times its rest pose (``rest``), so every bone moves rigidly with one body. A vertex
is then sum_k w_k body(b_k) S(b_k) v with S(b) = offset(b) bind(b)^-1 fixed; MuJoCo's skin computes sum_j w_j body_j
bind_j^-1 v' with one bind pose per body. The bind pose of body j is S(b)^-1 of its driven bone b (where the body stands when
that bone is at its bind pose), which is no qpos of the ragdoll but needs none; the vertices are the rig's own (v' = v) except
where a body's finger bones are not at their bind pose (their rest pose is the web demo's hand pose): there v' is the vertex
that body's bones give, mapped back to the bind space (``SkinBinding.residual`` reports what that leaves, metres).

    from benchmarks.pmm_locomotion import skin
    b = skin.binding()               # once
    b.add_to(spec, prefix="")        # a <skin> on the spec's bodies (Hips, Spine, ...: PMM's geno.xml names)
    v = skin.release_vertices(b.rig, body_pos, body_quat)     # (T, V, 3) MuJoCo world, the release's skinning
"""

import os

import numpy as np

from benchmarks.pmm_locomotion import pmm

RIG = os.path.join(pmm.PMM, "demo", "shared", "assets", "geno", "geno.json")


def rig_module():
    """PMM's ``pmm_infer/rig.py`` (the web demo's rig in numpy: load_rig, pose_bones, compose, qrot, qinv)"""
    return pmm.pmm_module("pmm_infer.rig")


def inverse(p: np.ndarray) -> np.ndarray:
    """the inverse of poses (..., 7: x y z qw qx qy qz)"""
    r = rig_module()
    qi = r.qinv(p[..., 3:])
    return np.concatenate([-r.qrot(qi, p[..., :3]), qi], -1)


def apply(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """poses (..., 7) applied to points (..., 3)"""
    return p[..., :3] + rig_module().qrot(p[..., 3:], v)


def release_vertices(rig: dict, body_pos: np.ndarray, body_quat: np.ndarray) -> np.ndarray:
    """the release's skinning: the 24 bodies' world poses (T, 24, 3) and (T, 24, 4) wxyz, in the rig's drive_bodies order
    (MuJoCo bodies 1..24) -> the mesh's vertices (T, V, 3), MuJoCo world, metres"""
    r = rig_module()
    world = r.pose_bones(rig, np.asarray(body_pos, np.float64), np.asarray(body_quat, np.float64))  # (T, B, 7)
    S = r.compose(world, np.broadcast_to(inverse(rig["bind"]), world.shape))  # bone * bind^-1
    v, idx, w = rig["position"], rig["skin_index"], rig["skin_weight"]
    out = np.zeros((len(world), len(v), 3))
    for k in range(idx.shape[1]):
        out += w[None, :, k, None] * apply(S[:, idx[:, k]], np.broadcast_to(v, (len(world),) + v.shape))
    return out


class SkinBinding:
    """The rig bound to the 24 bodies: ``bodies`` (MuJoCo body names), ``bindpos`` (24, 3) / ``bindquat`` (24, 4) the bodies'
    bind poses, ``vert`` (V, 3) the skin's vertices in the bind space, ``face`` (F, 3), ``vertid`` / ``vertweight`` per body
    (the vertices it moves and their weights), ``residual`` the largest change of a vertex (m) that one bind pose per body
    leaves at the bind configuration of the bones (0 when every body's bones agree)."""

    def __init__(self, rig: dict):
        r = rig_module()
        self.rig = rig
        nb, drive_bones = len(rig["bones"]), list(rig["drive_bones"])
        driven = {b: i for i, b in enumerate(drive_bones)}
        body, offset = np.zeros(nb, int), np.zeros((nb, 7))
        for b, p in enumerate(rig["parents"]):  # parents come before their children
            if b in driven:
                body[b], offset[b] = driven[b], rig["drive"][driven[b]]
            elif p < 0 or p >= b:
                raise ValueError(f"bone {rig['bones'][b]}: no driven ancestor before it")
            else:
                body[b], offset[b] = body[p], r.compose(offset[p], rig["rest"][b])
        S = r.compose(offset, inverse(rig["bind"]))  # each bone's skinning transform in its body's frame
        bind = inverse(S[drive_bones])  # (24, 7): the body's pose with its driven bone at the bind pose
        names = rig["meta"]["drive_body_names"]
        if [int(x) for x in rig["drive_bodies"]] != list(range(1, 25)) or len(names) != 24:
            raise ValueError("the rig's drive bodies are not MuJoCo bodies 1..24")
        v, idx, w = rig["position"], rig["skin_index"], rig["skin_weight"]
        V = len(v)
        W = np.zeros((V, 24))  # each vertex's weight per body
        local = np.zeros((V, 24, 3))  # sum of w S(b) v over the bones of each body
        for k in range(idx.shape[1]):
            j = body[idx[:, k]]
            np.add.at(W, (np.arange(V), j), w[:, k])
            np.add.at(local, (np.arange(V), j), w[:, k, None] * apply(S[idx[:, k]], v))
        if (W.sum(1) <= 0).any():
            raise ValueError("vertices without a weight")
        on = W > 0
        p = np.where(on[..., None], local / np.where(on, W, 1)[..., None], 0)  # the vertex in each body's frame
        back = apply(bind[None], p)  # mapped to the bind space through each body's bind pose
        wn = W / W.sum(1, keepdims=True)
        vert = (wn[..., None] * back).sum(1)
        self.residual = float(np.where(on, np.linalg.norm(back - vert[:, None], axis=-1), 0).max())
        self.bodies, self.bindpos, self.bindquat = list(names), bind[:, :3], bind[:, 3:]
        self.vert, self.face = vert, np.asarray(rig["index"]).reshape(-1, 3)
        self.vertid = [np.nonzero(on[:, j])[0] for j in range(24)]
        self.vertweight = [W[on[:, j], j] for j in range(24)]
        self.weight_sum = W.sum(1)

    def add_to(self, spec, prefix: str = "", name: str = "geno_skin", rgba=(0.8, 0.42, 0.33, 1.0), material: str = "", group: int = 0):
        """a ``<skin>`` on ``spec``'s bodies ``prefix`` + Hips, Spine, ... (PMM's geno.xml names); returns it"""
        s = spec.add_skin()
        s.name, s.rgba, s.group, s.inflate = name, list(rgba), group, 0.0
        if material:
            s.material = material
        s.vert = self.vert.astype(np.float32).ravel().tolist()
        s.face = self.face.astype(np.int32).ravel().tolist()
        s.bodyname = [prefix + n for n in self.bodies]
        s.bindpos = self.bindpos.ravel().tolist()
        s.bindquat = self.bindquat.ravel().tolist()
        s.vertid = [ids.astype(int).tolist() for ids in self.vertid]
        s.vertweight = [w.astype(float).tolist() for w in self.vertweight]
        return s


def binding() -> SkinBinding:
    """the release's Geno rig (geno.json + geno.bin.gz) bound to the 24 bodies"""
    if not os.path.isfile(RIG):
        raise FileNotFoundError(f"{RIG}: PMM is not checked out; run bash benchmarks/pmm_locomotion/download.sh")
    return SkinBinding(rig_module().load_rig(RIG))


def skin_vertices(model, data, skin: int = 0) -> np.ndarray:
    """MuJoCo's skinned vertices of skin ``skin`` (V, 3) for the bodies' poses in ``data`` (after mj_kinematics), as the
    renderer draws them (mjv_updateScene; no OpenGL context needed)"""
    import mujoco

    opt = mujoco.MjvOption()
    opt.skingroup[:] = 1
    opt.flags[mujoco.mjtVisFlag.mjVIS_SKIN] = 1
    scn = mujoco.MjvScene(model, maxgeom=1000)
    mujoco.mjv_updateScene(model, data, opt, None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scn)
    a, n = int(scn.skinvertadr[skin]), int(scn.skinvertnum[skin])
    return np.array(scn.skinvert[3 * a : 3 * (a + n)], np.float64).reshape(n, 3)
