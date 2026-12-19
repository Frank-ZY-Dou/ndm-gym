"""Record a rollout of PMM's Geno character for a heads-up display: driven by held keys as PMM's web demo reads them, with
the ground forces, the time of every network (and simulator) call, and G's sampled plans. By default the character is
fully neural: G plans, pi tracks the plan and the learned world model W predicts the next body state in place of the
simulator (``--mode wm``); ``--mode physics`` runs pi in MuJoCo instead.

    python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --out pmm/route_hud.npz
    python -m benchmarks.pmm_locomotion.hud --keys benchmarks/pmm_locomotion/keys_route.json --mode physics --out pmm/route_hud_physics.npz

Keys (``HeldKeys``): a timeline of the held keys, ``[{"t": 0.5, "keys": ["s", "shift"]}, ..., {"t": 20.5, "end": true}]``,
read as PMM's web demo reads its keyboard (demo/loco/worker.mjs ``tick``): stick = (D - A, W - S) in the camera's frame
(W = away from the camera, D = to its right), gait = sprint while Space is held, else run while Shift is, else walk. Each
change of the held keys becomes a joystick event of PMM's scripts (pmm.ScriptInput), so the keys drive the character through
the same path as run.py --input; ``cam_yaw`` is the camera's azimuth (PMM's frame: 0 = on +Z looking at -Z).
``python -m benchmarks.pmm_locomotion.render hud`` renders the recording with the keys, the modules and the ground forces on screen.

The recording (``record``) runs the rollout twice from the same input and seed: once as run.py does (pmm.rollout: its wall
time gives the real-time factor) and once with probes, which time each call of G (onnxruntime), pi (onnxruntime) and W
(onnxruntime, once per 60 Hz control step) or ``mj_step`` (4 per control step); the probes only read, and the two runs'
qpos are checked to be identical.
Forces. In physics, a probe reads the contacts after each ``mj_step`` (``mj_contactForce``, summed per foot). W predicts the
next body state only (its output is the state's change: no contacts, no forces), so with W the forces are those of
inverse dynamics of the motion W predicts (``contact_fit``), on the same MuJoCo model (used for kinematics only, never
stepped): per 60 Hz frame, the momentum change minus gravity is fitted with non-negative forces at the collision points
within TOUCH (3 cm) of the floor, in a friction pyramid of mu = 1, with a small ridge (RIDGE) that shares the load over
the touching points of both feet.
Its npz has pmm.rollout's keys and: mode (physics or wm), keys (held, per frame, KEYS order), cam_yaw, setpoint (the
commanded speed, m/s); fn (N) / ft (N, world xy) / mu per foot (L, R) and fn_other (N, the normal force of every other
contact with the floor): in physics the mean over the control step's substeps, with W the frame's contact fit (and fit_res,
N: the fit's residual force); weight (N); g_ms, pi_ms and wm_ms or mj_ms (every call); plan_step (the control step of each
of G's samples) with plan_xyz (its 1.5 s plan of the root, MuJoCo world, 30 fps from the plan's pivot); threads; wall_s
(pmm.rollout's).
"""

import argparse
import json
import os
import time

import numpy as np

from benchmarks.pmm_locomotion import pmm

KEYS = ("w", "a", "s", "d", "shift", "space")
FEET = {"LeftFoot": 0, "LeftToeBase": 0, "RightFoot": 1, "RightToeBase": 1}
C_YUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # MuJoCo = C BVH (PMM's G frame is the BVH's, Y up)
MODES = ("wm", "physics")
MU, TOUCH, RIDGE = 1.0, 0.03, 1e-3  # the contact fit: friction (Geno's geoms and the floor: 1), reach (m), ridge (body weights^2)
_EDGES = np.array([[MU, 0, 1], [-MU, 0, 1], [0, MU, 1], [0, -MU, 1]]) / np.sqrt(1 + MU * MU)  # the friction pyramid's edges
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def keys_command(held) -> tuple[list, str]:
    """held keys -> (stick, gait), as PMM's web demo's tick() reads its keyboard"""
    unknown = set(held) - set(KEYS)
    if unknown:
        raise ValueError(f"keys must be among {KEYS}, got {sorted(unknown)}")
    k = {n: n in held for n in KEYS}
    stick = [float(k["d"]) - float(k["a"]), float(k["w"]) - float(k["s"])]
    return stick, "sprint" if k["space"] else "run" if k["shift"] else "walk"


class HeldKeys(pmm.ScriptInput):
    """A timeline of held keys as joystick events (pmm.ScriptInput); ``held(t)``: the keys held at t s (a step applies the
    keys of the last change at or before its time); ``cam_yaw`` (rad) goes with every input, so the stick is in the
    camera's frame."""

    def __init__(self, timeline: list, cam_yaw: float = 0.0, name: str = "keys"):
        changes = [e for e in timeline if "keys" in e]
        ends = [e for e in timeline if e.get("end")]
        if not changes or changes[0]["t"] != 0 or len(ends) != 1 or any(set(e) - {"t", "keys", "end", "note"} for e in timeline):
            raise ValueError('a key timeline is [{"t": 0, "keys": [...]}, {"t": .., "keys": [...]}, ..., {"t": .., "end": true}]')
        ts = [e["t"] for e in changes]
        if ts != sorted(ts) or ends[0]["t"] <= ts[-1]:
            raise ValueError("the timeline's times must increase, the end last")
        events = []
        for e in changes:
            stick, gait = keys_command(e["keys"])
            events.append({"t": float(e["t"]), "stick": stick, "gait": gait})
        events.append({"t": float(ends[0]["t"]), "end": True})
        super().__init__(events, name)
        self.timeline, self.cam_yaw, self._end = changes, float(cam_yaw), ends[0]
        self._t = np.array(ts, float)

    def fresh(self) -> "HeldKeys":
        """the same timeline from its start (an input is read once: pmm.ScriptInput keeps its place)"""
        return HeldKeys(self.timeline + [self._end], self.cam_yaw, self.name)

    def held(self, t: float) -> list:
        return list(self.timeline[int(np.searchsorted(self._t, t + 1e-9, side="right")) - 1]["keys"])

    def at(self, t: float) -> dict:
        return {**super().at(t), "cam_yaw": self.cam_yaw}


def load_keys(path: str, cam_yaw: float) -> HeldKeys:
    with open(path) as f:
        return HeldKeys(json.load(f), cam_yaw, os.path.basename(path))


class _Probe:
    """the mujoco module, its mj_step timed and followed by a read of the contacts (summed per foot)"""

    def __init__(self, mj, model):
        self._mj, self.ms, self.rows = mj, [], []
        foot = np.full(model.ngeom, -1)
        for g in range(model.ngeom):
            foot[g] = FEET.get(model.body(model.geom_bodyid[g]).name, -1)
        self._foot, self._floor = foot, [g for g in range(model.ngeom) if model.geom_bodyid[g] == 0]
        self._f6 = np.zeros(6)

    def __getattr__(self, name):
        return getattr(self._mj, name)

    def mj_step(self, m, d):
        t0 = time.perf_counter()
        self._mj.mj_step(m, d)
        self.ms.append(1000 * (time.perf_counter() - t0))
        F, mu, other = np.zeros((2, 3)), np.zeros(2), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 not in self._floor and g2 not in self._floor:
                continue
            self._mj.mj_contactForce(m, d, i, self._f6)
            f = c.frame.reshape(3, 3).T @ self._f6[:3]  # world; the normal points from geom1 to geom2
            body_geom = g2 if g1 in self._floor else g1
            if g2 in self._floor:
                f = -f
            k = self._foot[body_geom]
            if k < 0:
                other += f[2]
            else:
                F[k] += f
                mu[k] = max(mu[k], c.friction[0])
        self.rows.append((F, mu, other))


def _timed(fn, store):
    def call(*a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        store.append((1000 * (time.perf_counter() - t0), out))
        return out

    return call


def _low_points(mj, m, d):
    """the lowest points of the collision shapes that can touch the floor (a sphere's bottom, the bottoms of a capsule's two
    ends, a box's 8 corners), MuJoCo world, and the geom of each"""
    pts, geoms = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        p, R, s, kind = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            new = [p - [0, 0, s[0]]]
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            new = [p + e * s[1] * R[:, 2] - [0, 0, s[0]] for e in (-1, 1)]
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            new = list(p + (_CORNERS * s) @ R.T)
        else:
            raise ValueError(f"geom {g}: no low points for geom type {kind}")
        pts += new
        geoms += [g] * len(new)
    return np.array(pts), np.array(geoms)


def _extent(mj, m, d, qpos) -> float:
    """the collision shapes' vertical extent at qpos (m): the highest point of any shape minus the lowest"""
    d.qpos[:] = qpos
    mj.mj_kinematics(m, d)
    top = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        p, R, s, kind = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if kind == mj.mjtGeom.mjGEOM_SPHERE:
            top.append(p[2] + s[0])
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            top.append(p[2] + abs(s[1] * R[2, 2]) + s[0])
        elif kind == mj.mjtGeom.mjGEOM_BOX:
            top.append((p + (_CORNERS * s) @ R.T)[:, 2].max())
    return float(max(top) - _low_points(mj, m, d)[0][:, 2].min())


def contact_fit(m, qpos: np.ndarray, fps: float = pmm.CTRL_HZ) -> dict:
    """The ground forces that a motion needs, by inverse dynamics on the MuJoCo model ``m`` (kinematics only: nothing is
    simulated): per frame of ``qpos`` (T, nq), the whole body's momentum change minus gravity (central differences, the
    angular part about the centre of mass) is fitted with non-negative loads on the edges of a friction pyramid (mu = MU)
    at the collision points within TOUCH of the floor (z = 0), least squares with a ridge of RIDGE on the loads so the load
    spreads over the touching points instead of a corner pick. The angular rows are scaled by the standing height (the
    collision shapes' extent at frame 0, the standing start). -> fn (T, 2) N, ft (T, 2, 2) N world xy, mu (T, 2) per foot
    (L, R: the Foot and ToeBase geoms), fn_other (T,) N (every other body), fit_res (T, 3) N (the force the fit leaves),
    weight (N)."""
    import mujoco
    from scipy.optimize import nnls

    q = np.array(qpos, np.float64)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    T, dt = len(q), 1.0 / fps
    d = mujoco.MjData(m)
    mass, g = float(m.body_subtreemass[1]), -float(m.opt.gravity[2])
    if not np.isclose(mass, m.body_subtreemass[0]):
        raise ValueError("the model holds more than the character")
    weight = mass * g
    foot = np.array([FEET.get(m.body(m.geom_bodyid[i]).name, -1) for i in range(m.ngeom)])
    height = _extent(mujoco, m, d, q[0])
    qvel = np.zeros((T, m.nv))
    for t in range(T):
        i0, i1 = max(t - 1, 0), min(t + 1, T - 1)
        mujoco.mj_differentiatePos(m, qvel[t], (i1 - i0) * dt, q[i0], q[i1])
    mom, com, pts = np.zeros((T, 6)), np.zeros((T, 3)), []
    for t in range(T):
        d.qpos[:], d.qvel[:] = q[t], qvel[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_subtreeVel(m, d)
        mom[t, :3], mom[t, 3:], com[t] = mass * d.subtree_linvel[1], d.subtree_angmom[1], d.subtree_com[1]
        p, geoms = _low_points(mujoco, m, d)
        near = p[:, 2] < TOUCH
        pts.append((p[near], geoms[near]))
    idx = np.clip(np.arange(T)[:, None] + [-1, 1], 0, T - 1)
    rate = (mom[idx[:, 1]] - mom[idx[:, 0]]) / ((idx[:, 1] - idx[:, 0]) * dt)[:, None]
    fn, ft, mu, fn_other, res = np.zeros((T, 2)), np.zeros((T, 2, 2)), np.zeros((T, 2)), np.zeros(T), np.zeros((T, 3))
    for t in range(T):
        w = np.concatenate([(rate[t, :3] + [0.0, 0.0, weight]) / weight, rate[t, 3:] / (weight * height)])  # body weights
        c, geoms = pts[t]
        if not len(c):
            res[t] = w[:3] * weight
            continue
        r = c - com[t]
        A = np.stack([np.concatenate([e, np.cross(ri, e) / height]) for ri in r for e in _EDGES], 1)
        k = A.shape[1]
        lam = nnls(np.vstack([A, np.sqrt(RIDGE) * np.eye(k)]), np.concatenate([w, np.zeros(k)]))[0]
        res[t] = (w - A @ lam)[:3] * weight
        f = (lam.reshape(len(c), 4) @ _EDGES) * weight  # N per point, world
        side = foot[geoms]
        for s in (0, 1):
            fs = f[side == s].sum(0)
            fn[t, s], ft[t, s] = fs[2], fs[:2]
            mu[t, s] = MU if fs[2] > 0 else 0.0
        fn_other[t] = f[side < 0, 2].sum()
    return dict(fn=fn, ft=ft, mu=mu, fn_other=fn_other, fit_res=res, weight=np.float64(weight))


def record(demo: pmm.Demo, keys: HeldKeys, seconds: float, seed: int = 0, mode: str = "wm") -> dict:
    """the rollout (pmm.rollout's keys) of the character ``mode`` (wm or physics) with the keys held, forces, call times and
    plans; see the module's docstring"""
    if mode not in MODES:
        raise ValueError(f"the HUD's mode is one of {MODES}, got {mode!r}")
    if mode not in demo.chars or (mode == "physics" and demo.mj is None):
        raise ValueError(f"the HUD's recording is of the {mode} character: pmm.Demo(('{mode}',))")
    plain = pmm.rollout(demo, mode, keys.fresh(), seconds, seed)
    mj, infer = demo.mj, demo.infer
    probe = _Probe(mj, demo.L.m) if mode == "physics" else None
    g_calls, pi_calls, w_calls = [], [], []
    sample, policy, wm = infer.sample, infer.policy, infer.wm
    infer.sample, infer.policy = _timed(sample, g_calls), _timed(policy, pi_calls)
    if probe is not None:
        demo.mj = probe
    else:
        infer.wm = _timed(wm, w_calls)
    try:
        run = pmm.Runner(demo, mode, keys.fresh(), seed)
        n = int(round(seconds * pmm.CTRL_HZ))
        qpos = np.zeros((n + 1, 76))
        qpos[0] = run.qpos()
        meta, L = demo.meta["g"], demo.L
        mean, std = np.array(meta["root_mean"]), np.array(meta["root_std"])
        plan_step, plan_xyz, setpoint = [], [], np.zeros(n + 1)
        for k in range(n):
            ng = len(g_calls)
            cmd = run.tick()
            qpos[k + 1], setpoint[k + 1] = run.qpos(), cmd["setpoint"]
            if cmd["planned"] and len(g_calls) > ng:  # G's sampled window: rows K-1 .. (the pivot, then 1.5 s ahead)
                x = np.asarray(g_calls[-1][1], np.float64).reshape(meta["J"], 6, L.T)
                h = run.ses.rt.chars[0].hist_root[L.K - 1]
                root = x[24, :3, L.K - 1 :].T * std + mean + np.array([h[0], 0.0, h[2]])
                plan_step.append(k)
                plan_xyz.append(root @ C_YUP.T)
    finally:
        demo.mj, infer.sample, infer.policy, infer.wm = mj, sample, policy, wm
    if not np.array_equal(qpos.astype(np.float32), plain["qpos"]):
        raise RuntimeError("the probed run differs from pmm.rollout's: the probes changed the motion")
    held = np.array([[k in keys.held(i / pmm.CTRL_HZ) for k in KEYS] for i in range(n + 1)])
    out = dict(plain, keys=held, key_names=np.array(KEYS), cam_yaw=np.float64(keys.cam_yaw), setpoint=setpoint,
               g_ms=np.array([c[0] for c in g_calls]), pi_ms=np.array([c[0] for c in pi_calls]), plan_step=np.array(plan_step),
               plan_xyz=np.array(plan_xyz, np.float32), timeline=json.dumps(keys.timeline))  # fmt: skip
    if mode == "wm":
        if len(w_calls) != n:
            raise RuntimeError(f"{len(w_calls)} calls of W for {n} control steps")
        return dict(out, wm_ms=np.array([c[0] for c in w_calls]), **contact_fit(pmm.geno_model(), qpos))
    sub = demo.L.decimation
    if len(probe.rows) != sub * n:
        raise RuntimeError(f"{len(probe.rows)} mj_step calls for {n} control steps of {sub}")
    F = np.array([r[0] for r in probe.rows]).reshape(n, sub, 2, 3).mean(1)
    mu = np.array([r[1] for r in probe.rows]).reshape(n, sub, 2).max(1)
    other = np.array([r[2] for r in probe.rows]).reshape(n, sub).mean(1)
    first = lambda a: np.concatenate([a[:1], a])  # noqa: E731  frame 0 (the start) takes the first step's forces
    m = demo.L.m
    return dict(out, fn=first(F[..., 2]), ft=first(F[..., :2]), mu=first(mu), fn_other=first(other),
                weight=np.float64(-m.opt.gravity[2] * m.body_subtreemass[0]), mj_ms=np.array(probe.ms))  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])  # fmt: skip
    ap.add_argument("--keys", required=True, help="the key timeline (JSON)")
    ap.add_argument("--cam_yaw", type=float, default=-90.0, help="the camera's azimuth in PMM's frame (deg); render.py hud's "
                    "default view (MuJoCo azimuth = this + 180)")  # fmt: skip
    ap.add_argument("--mode", choices=MODES, default="wm", help="wm: pi with the learned world model W, no simulator (the "
                    "default); physics: pi in MuJoCo")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    demo = pmm.Demo((args.mode,), threads=args.threads)
    keys = load_keys(args.keys, np.radians(args.cam_yaw))
    rec = record(demo, keys, keys.end, seed=args.seed, mode=args.mode)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, mode=args.mode, model="ours", seed=args.seed, threads=args.threads, input=json.dumps({"keys": keys.name}), **rec)
    bw = (rec["fn"].sum(1) + rec["fn_other"]) / rec["weight"]
    sim, src = ("W", "wm_ms") if args.mode == "wm" else ("mj_step", "mj_ms")
    print(f"{args.mode}: {rec['seconds']:.1f} s, falls {len(rec['falls'])}, {rec['seconds'] / rec['wall_s']:.2f}x real time on {args.threads} "
          f"threads; median ms: G {np.median(rec['g_ms']):.2f}, pi {np.median(rec['pi_ms']):.3f}, {sim} {np.median(rec[src]):.3f}; "
          f"normal force mean {bw.mean():.3f} BW, peak {bw.max():.2f} BW -> {args.out}")  # fmt: skip
    if args.mode == "wm":
        res = np.linalg.norm(rec["fit_res"], axis=1) / rec["weight"]
        print(f"forces: inverse dynamics of the motion W predicts; the fit leaves {100 * res.mean():.2f} % BW on average "
              f"(median {100 * np.median(res):.2f} %), {100 * (bw == 0).mean():.1f} % of frames without a load")  # fmt: skip


if __name__ == "__main__":
    main()
