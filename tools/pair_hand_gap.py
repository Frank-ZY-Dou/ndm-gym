"""How far apart the two robots' hands are in a two-person clip, frame by frame: each hand against each of the partner's
hands, and against the partner's nearest body. A hold needs the held hands to meet in the reference before a policy can
keep them together.

    python tools/pair_hand_gap.py data/interhuman/interhuman_1566.npz
    python tools/pair_hand_gap.py logs/pair_st/eval.npz [--pair interhuman_1566] [--csv gaps.csv]

The input is a two-person clip retargeted to two G1s (tools/convert_interhuman.py) or a recorded two-robot evaluation
(``python -m ndm_gym.evaluate --paired --record``), whose rollout is measured beside its reference over the frames where both
robots are up. A robot's surface is its visual meshes' vertices (at most ``--points`` per mesh) placed by MuJoCo's kinematics
on the G1's MJCF; a hand is the wrist yaw link and the bodies below it (the rubber hand). A gap is the least distance between
two such vertex sets: over the true gap by up to about the points' spacing (printed; more ``--points`` make it finer), about 0
where the surfaces meet or cross, and only a lower bound beyond ``FAR``. Per pair of hands, and per hand against the partner's
body: the least, 10th-percentile and median gap, the share of frames under ``--touch`` and under ``--near``, and the spans of
at least ``--min_span`` s under ``--near`` (a pair of hands) or the partner's bodies the hand is nearest to there (a hand).
A clip's joints are placed by its ``dof_names``, a recording's by ndm_gym's G1 joint names, the order ``evaluate --record``
writes; either must name every joint of the MJCF. Needs numpy and mujoco on the CPU, and for a recording ndm_gym (torch).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MJCF = os.path.join(ROOT, "data", "g1_description", "g1_29dof.xml")
RECORDED_FPS = 50.0  # evaluate --record: one row per control step
FAR = 0.15  # m: a gap whose lower bound is larger is not resolved vertex by vertex
SIDES = ("left", "right")
HAND_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))  # (p1's hand, p2's hand), as indices into SIDES


class Surface:
    """The G1's visual-mesh vertices on one MjModel, the hands' among them. ``place`` poses one robot and returns its vertices
    and its two hand centres in the world; ``pose``, ``points`` and ``centre`` do it piece by piece."""

    def __init__(self, mjcf: str, points: int):
        self.mjcf = mjcf
        m = self.m = mujoco.MjModel.from_xml_path(mjcf)
        self.d = mujoco.MjData(m)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1 or m.jnt_qposadr[free[0]] != 0:
            raise ValueError(f"{mjcf}: expected one free joint, at qpos[0:7]")
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in hinges}
        self.model_order = [int(m.jnt_qposadr[j]) for j in hinges]  # a recording's joint order (tools/render.py writes it so)
        meshes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        geoms = [g for g in meshes if m.geom_group[g] == 1] or meshes  # the visual meshes, or every mesh without them
        if not geoms:
            raise ValueError(f"{mjcf}: no mesh geoms to take the surface from")
        verts, owner = [], []
        for g in geoms:
            i = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            v = v[:: max(1, -(-len(v) // points))]
            verts.append(v.astype(np.float64)), owner.append(np.full(len(v), g))
        self.v, self.geom = np.concatenate(verts), np.concatenate(owner)
        self.body = m.geom_bodyid[self.geom]
        mujoco.mj_kinematics(m, self.d)
        world = self._world()
        self.wrist, self.hand, self.offset, self.radius, self.extent = [], [], [], [], []
        for s in SIDES:
            w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_yaw_link")
            if w < 0:
                raise ValueError(f"{mjcf}: no body {s}_wrist_yaw_link")
            idx = np.flatnonzero(np.isin(self.body, [b for b in range(m.nbody) if self._below(b, w)]))
            if not len(idx):
                raise ValueError(f"{mjcf}: no mesh vertices on {s}_wrist_yaw_link or below it")
            local = (world[idx] - self.d.xpos[w]) @ self.d.xmat[w].reshape(3, 3)  # in the wrist's frame
            lo, hi = local.min(0), local.max(0)
            c = (lo + hi) / 2  # the centre of the hand's bounding box
            self.wrist.append(w), self.hand.append(idx), self.offset.append(c), self.extent.append(hi - lo)
            self.radius.append(float(np.linalg.norm(local - c, axis=1).max()))

    def _below(self, b: int, w: int) -> bool:
        """Whether body ``b`` is ``w`` or hangs below it."""
        while b > 0:
            if b == w:
                return True
            b = int(self.m.body_parentid[b])
        return False

    def _world(self) -> np.ndarray:
        return self.points(slice(None))

    def points(self, idx) -> np.ndarray:
        """The world positions of the surface points ``idx`` (indices into ``v``) at the pose last set."""
        R = self.d.geom_xmat[self.geom[idx]].reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", R, self.v[idx]) + self.d.geom_xpos[self.geom[idx]]

    def pose(self, root_p, root_quat, q, adr) -> None:
        """Poses the robot: its root at ``root_p``, ``root_quat`` (wxyz), its joint positions ``q`` at the qpos addresses ``adr``."""
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[0:3], d.qpos[3:7] = root_p, root_quat
        d.qpos[adr] = q
        mujoco.mj_kinematics(self.m, d)

    def centre(self, s: int) -> np.ndarray:
        """Hand ``s``'s centre (its bounding box's, fixed in its wrist's frame) in the world, at the pose last set."""
        w = self.wrist[s]
        return self.d.xpos[w] + self.d.xmat[w].reshape(3, 3) @ self.offset[s]

    def place(self, root_p, root_quat, q, adr) -> tuple[np.ndarray, list[np.ndarray]]:
        """The robot posed as ``pose`` poses it: its vertices (N, 3) and its two hand centres in the world."""
        self.pose(root_p, root_quat, q, adr)
        return self._world(), [self.centre(s) for s in range(2)]

    def addresses(self, names, where: str) -> list[int]:
        """The qpos addresses of the joints ``names``, in their order, for the file ``where``. A joint the MJCF lacks is refused,
        and so is a joint of the MJCF's that ``names`` lacks: it would stay at the MJCF's default."""
        extra = [n for n in names if n not in self.qadr]
        if extra:
            raise ValueError(f"{self.mjcf} lacks the joints {extra} of {where}")
        lacking = [n for n in self.qadr if n not in names]
        if lacking:
            raise ValueError(f"{where} lacks the MJCF's joints {lacking}")
        return [self.qadr[n] for n in names]


def gap(A: np.ndarray, ca: np.ndarray, ra: float, B: np.ndarray) -> tuple[float, int]:
    """The least distance between the points ``A`` (within ``ra`` of their centre ``ca``) and the points ``B``, and the index of
    B's point at it; once its lower bound exceeds FAR, that bound and the B point nearest ``ca``."""
    dc = np.linalg.norm(B - ca, axis=1)
    j = int(dc.argmin())
    if dc[j] - ra > FAR:
        return float(dc[j] - ra), j
    cand = np.flatnonzero(dc <= dc[j] + 2 * ra)  # the nearest pair's B point lies within this distance of ca
    Bc = B[cand]
    d2 = (A * A).sum(1)[:, None] + (Bc * Bc).sum(1)[None, :] - 2 * A @ Bc.T
    i, k = np.unravel_index(int(d2.argmin()), d2.shape)
    return float(np.sqrt(max(d2[i, k], 0.0))), int(cand[k])


def measure(surf: Surface, poses: list) -> dict:
    """One frame's gaps for the two robots' ``place`` results: the four pairs of hands, then each hand against the partner's
    whole surface with the partner's body nearest it."""
    V, C = [p[0] for p in poses], [p[1] for p in poses]
    out = {}
    for a, b in HAND_PAIRS:
        out[f"p1 {SIDES[a]} - p2 {SIDES[b]}"] = gap(V[0][surf.hand[a]], C[0][a], surf.radius[a], V[1][surf.hand[b]])[0]
    for r in range(2):
        for s in range(2):
            g, j = gap(V[r][surf.hand[s]], C[r][s], surf.radius[s], V[1 - r])
            out[f"p{r + 1} {SIDES[s]}"], out[f"p{r + 1} {SIDES[s]} body"] = g, surf.m.body(int(surf.body[j])).name
    return out


def spacing(P: np.ndarray) -> float:
    """The median distance from each point to its nearest other point: the resolution of the gaps."""
    d2 = (P * P).sum(1)[:, None] + (P * P).sum(1)[None, :] - 2 * P @ P.T
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(np.maximum(d2.min(1), 0.0))))


def quat(R: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def g1_joint_names() -> list[str]:
    """ndm_gym's G1 joint order, in which ``evaluate --record`` writes a recording's joints (imports ndm_gym, and so torch)."""
    root = os.path.abspath(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from ndm_gym.robots.g1 import G1_JOINT_NAMES

    return list(G1_JOINT_NAMES)


def stats(g: np.ndarray, a) -> str:
    lo, p10, med = 100 * np.percentile(g, [0, 10, 50])
    return f"{lo:5.1f} / {p10:5.1f} / {med:5.1f};  {100 * (g < a.touch).mean():3.0f}% / {100 * (g < a.near).mean():3.0f}%"


def spans(g: np.ndarray, a, fps: float) -> str:
    """The runs of frames under --near lasting at least --min_span, with their median gap (cm)."""
    n_min, out, start = max(1, round(a.min_span * fps)), [], None
    for t, x in enumerate(np.append(g < a.near, False)):
        if x and start is None:
            start = t
        elif not x and start is not None:
            if t - start >= n_min:
                out.append(f"{start / fps:.1f}-{t / fps:.1f} s ({100 * np.median(g[start:t]):.1f})")
            start = None
    return ", ".join(out) or "none"


def report(title: str, rows: list[dict], fps: float, a) -> None:
    print(f"\n{title}: {len(rows)} frames ({len(rows) / fps:.1f} s)")
    if not rows:
        return
    head = f"gap (cm) least / 10th pct / median;  frames under {100 * a.touch:g} / {100 * a.near:g} cm"
    print(f"  pairs of hands, {head};  spans under {100 * a.near:g} cm of {a.min_span:g} s or more (their median gap)")
    for k in (k for k in rows[0] if " - " in k):
        g = np.array([r[k] for r in rows])
        print(f"    {k:<18} {stats(g, a)};  {spans(g, a, fps)}")
    print(f"  each hand against the partner's body, {head};  the partner's bodies nearest it under {100 * a.near:g} cm")
    for k in (k for k in rows[0] if " - " not in k and not k.endswith(" body")):
        g = np.array([r[k] for r in rows])
        near = [r[k + " body"] for r in rows if r[k] < a.near]
        top = ", ".join(f"{b} {100 * n / len(near):.0f}%" for b, n in Counter(near).most_common(3))
        print(f"    {k:<18} {stats(g, a)};  {top or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", help="a retargeted two-person clip (tools/convert_interhuman.py) or a recorded two-robot evaluation")
    ap.add_argument("--pair", nargs="+", default=None, help="a recording's two-person clips to measure (default: every one)")
    ap.add_argument("--mjcf", default=MJCF, help="the G1's MJCF with its meshes (tools/download_data.sh --no-usd builds it)")
    ap.add_argument("--points", type=int, default=500, help="at most this many vertices of each mesh")
    ap.add_argument("--touch", type=float, default=0.02, help="a gap under this (m) counts as touching")
    ap.add_argument("--near", type=float, default=0.05, help="a gap under this (m) counts as near; the spans are of near frames")
    ap.add_argument("--min_span", type=float, default=0.5, help="the shortest run of near frames listed (s)")
    ap.add_argument("--csv", default=None, help="also write every frame's gaps (m) and the partner's nearest bodies here")
    a = ap.parse_args()
    if not 0 < a.touch <= a.near < FAR:
        ap.error(f"need 0 < --touch <= --near < {FAR}")
    if a.points < 1 or a.min_span < 0:
        ap.error("need --points >= 1 and --min_span >= 0")
    surf = Surface(a.mjcf, a.points)
    box = " and ".join("x".join(f"{100 * x:.1f}" for x in e) for e in surf.extent)
    sp = max(spacing(surf.v[h]) for h in surf.hand)
    print(f"{os.path.basename(a.mjcf)}: {len(surf.v)} surface points; the hands {len(surf.hand[0])} and {len(surf.hand[1])}, "
          f"{100 * sp:.1f} cm apart (median), their bounding boxes {box} cm in the wrists' frames")  # fmt: skip
    with np.load(a.npz, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    tables = []  # (title, rows, fps)
    if "dof" in d:  # a retargeted clip
        if a.pair:
            ap.error("--pair picks a recording's clips; a clip's file holds one pair")
        adr = surf.addresses([str(n) for n in d["dof_names"]], a.npz)
        record = json.loads(str(d["record"])) if "record" in d else {}
        for line in (record.get("annotation") or [])[:3]:
            print(f"  annotation: {line}")
        rows = [measure(surf, [surf.place(d["root_p"][t, s], d["root_quat"][t, s], d["dof"][t, s], adr) for s in (0, 1)])
                for t in range(len(d["root_p"]))]  # fmt: skip
        tables.append((os.path.splitext(os.path.basename(a.npz))[0], rows, float(d["fps"])))
    elif "q" in d and "names" in d:  # a recorded two-robot evaluation, its joints in ndm_gym's G1 order
        adr = surf.addresses(g1_joint_names(), f"{a.npz}'s joints (ndm_gym's G1 order)")
        names = [str(n) for n in d["names"]]
        for pair in a.pair or sorted({n.rsplit("_p", 1)[0] for n in names}):
            if f"{pair}_p1" not in names or f"{pair}_p2" not in names:
                raise ValueError(f"{a.npz}: no two-person clip {pair} (clips {names})")
            cols = [names.index(f"{pair}_p{s}") for s in (1, 2)]
            up = d["alive"][:, cols].all(1)
            T = len(up) if up.all() else int(np.argmin(up))  # the rows before either robot's end
            sim = [measure(surf, [surf.place(d["root_p"][t, c], d["root_quat"][t, c], d["q"][t, c], adr) for c in cols])
                   for t in range(T)]  # fmt: skip
            ref = [measure(surf, [surf.place(d["ref_root_p"][f], quat(d["ref_root_R"][f]), d["ref_q"][f], adr)
                                  for f in (int(d["f"][t, c]) for c in cols)]) for t in range(T)]  # fmt: skip
            tables += [(f"{pair}, reference", ref, RECORDED_FPS), (f"{pair}, rollout", sim, RECORDED_FPS)]
    else:
        raise ValueError(f"{a.npz}: neither a retargeted two-person clip (dof, dof_names) nor a recorded evaluation (names, q)")
    for title, rows, fps in tables:
        report(title, rows, fps, a)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            keys = next((list(rows[0]) for _, rows, _ in tables if rows), [])  # the first table with rows
            w.writerow(["table", "frame", "t_s", *keys])
            for title, rows, fps in tables:
                for t, r in enumerate(rows):
                    w.writerow([title, t, f"{t / fps:.3f}", *(f"{r[k]:.5f}" if isinstance(r[k], float) else r[k] for k in keys)])
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()
