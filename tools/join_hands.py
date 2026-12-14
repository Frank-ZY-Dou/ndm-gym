"""The partner dance's reference pass on a two-person clip retargeted to two G1s (tools/convert_interhuman.py): it finds the
pair of hands the two people hold, marks the windows where they hold them, and brings those hands within ``--contact`` of
each other there, so that the grip has hands to join and frames to switch on in.

    python tools/join_hands.py data/interhuman/interhuman_2255.npz --out data/interhuman_hold/interhuman_2255.npz
    python tools/join_hands.py data/interhuman/interhuman_2544.npz --frames 550 1310 --out data/interhuman_hold/interhuman_2544_11to26.npz

A gap is tools/pair_hand_gap.py's: the least distance between two hands' visual-mesh vertices (at most ``--points`` per
mesh). The held pair is the pair of hands within ``--near`` in the most frames (between pairs near as often, the one with
the lower median gap). A window is a run of frames with the held pair within ``--near``, runs joined across partings of at
most ``--bridge`` s; windows under ``--min_window`` s are dropped. Each window frame starts from the change of the last
frame that was joined or scaled, faded by a cosine over ``--ramp`` s (no change at a window's first frame). Where that
would bring the hands nearer than the clip has them or than ``--contact``, whichever is less, the change is scaled down,
keeping its direction, until they are no nearer. If the gap is then over ``--contact``, damped least squares on each
held arm's seven joints (shoulder pitch, roll and yaw, elbow, wrist roll, pitch and yaw; within their ranges, a joint at
its range held there) move the two hands' nearest points towards each other, along the line between them, until the gap
is ``--contact``. So a frame is joined from where the frame before it was, and a change no longer needed fades out over
``--ramp`` s, as the change at a window's edge frame does beyond the window, without pushing the hands into each other
(as far as the gap shows: it cannot see an overlap). The roots and every other joint stay the input's. ``--frames``
first cuts the clip to frames [FROM, TO) and moves the pair's pelvis midpoint to the origin on the cut's first frame, as
the converter anchors a clip.

Writes ``<out>``, a clip of the input's arrays, with the held pair, the windows and the gaps before and after in its
record's ``hold`` (and the cut in its ``trim``), and ``<out>.json``, the record; ndm_gym's reader
(``ndm_gym.motion.sources.interhuman``) passes the record to both clips' ``meta``. Needs numpy and mujoco only, on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pair_hand_gap as phg

ARRAYS = ("root_p", "root_quat", "dof", "dof_names", "fps", "record")  # a retargeted two-person clip's
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
DAMPING = 0.05  # m: the damped least squares' lambda
STEPS = 20  # at most this many steps a frame
TOL = 1e-4  # m: a frame is done once its gap is within this of --contact
SPLITS = 12  # halvings of the share of a carried change that would bring the hands too near
TRIM_RULE = ("frames [from, to) of the converted clip, the pair's pelvis midpoint moved to the origin on the first frame, "
             "as the converter anchors it")  # fmt: skip
HOLD_RULE = ("the held pair: the pair of hands within near_m in the most frames (ties: the lower median gap); windows: runs "
             "of frames with it within near_m, joined across partings of at most bridge_s, those under min_window_s dropped; "
             "each window frame starts from the change of the last frame joined or scaled, faded by a cosine over ramp_s, "
             "and scaled down, keeping its direction, where it would bring the hands nearer than the clip has them or than "
             "contact_m, whichever is less; where the gap is then over contact_m, the held arms' shoulder, elbow and wrist "
             "joints moved from there by damped least squares (a joint at its range held there) to bring the hands' nearest "
             "points together until the gap is contact_m; the change at a window's edge frame faded out by the same cosine "
             "beyond it; gaps between the hands' visual-mesh vertices, at most points per mesh (tools/join_hands.py)")  # fmt: skip


def hold_windows(hold: np.ndarray, fps: float, bridge_s: float, min_s: float) -> list[tuple[int, int]]:
    """The windows [start, end) of the frames ``hold``: its runs, joined across partings of at most ``bridge_s``, then those
    shorter than ``min_s`` dropped."""
    runs, start = [], None
    for t, x in enumerate(np.append(np.asarray(hold, bool), False)):
        if x and start is None:
            start = t
        elif not x and start is not None:
            runs.append([start, t])
            start = None
    wins = []
    for s, e in runs:
        if wins and (s - wins[-1][1]) / fps <= bridge_s + 1e-9:
            wins[-1][1] = e
        else:
            wins.append([s, e])
    return [(int(s), int(e)) for s, e in wins if (e - s) / fps >= min_s - 1e-9]


def held_pair(gaps: np.ndarray, near: float) -> int:
    """The index into HAND_PAIRS of the pair of hands within ``near`` in the most frames of ``gaps`` (T, 4); between pairs
    near as often, the one with the lower median gap, then the first."""
    count, median = (gaps < near).sum(0), np.median(gaps, 0)
    return min(range(gaps.shape[1]), key=lambda p: (-int(count[p]), float(median[p]), p))


def cut(d: dict, lo: int, hi: int, of: str) -> dict:
    """Frames [lo, hi) of the clip ``d`` (its record a dict), the pair's pelvis midpoint moved to the origin in x and y on
    the first of them; the record says so in ``trim``, and its ``frames`` count the cut."""
    fps = float(d["fps"])
    root_p = d["root_p"][lo:hi].copy()
    shift = -root_p[0, :, :2].mean(0)
    root_p[..., :2] += shift
    record = {**d["record"], "frames": hi - lo}
    record["trim"] = {"of": of, "from_frame": lo, "to_frame": hi, "from_s": round(lo / fps, 6), "to_s": round(hi / fps, 6),
                      "xy_shift_m": [float(x) for x in shift], "rule": TRIM_RULE}  # fmt: skip
    return {**d, "root_p": root_p, "root_quat": d["root_quat"][lo:hi].copy(), "dof": d["dof"][lo:hi].copy(), "record": record}


def hands(surf: phg.Surface, root_p, root_quat, q, adr) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """One robot's two hands, posed: their points and their centres in the world."""
    surf.pose(root_p, root_quat, q, adr)
    return [surf.points(h) for h in surf.hand], [surf.centre(s) for s in range(2)]


def hand_gaps(surf: phg.Surface, d: dict, adr) -> np.ndarray:
    """Each frame's gaps between p1's hands and p2's, (T, 4) in HAND_PAIRS' order."""
    out = np.empty((len(d["root_p"]), len(phg.HAND_PAIRS)))
    for t in range(len(out)):
        (P1, C1), (P2, _) = (hands(surf, d["root_p"][t, r], d["root_quat"][t, r], d["dof"][t, r], adr) for r in (0, 1))
        out[t] = [phg.gap(P1[a], C1[a], surf.radius[a], P2[b])[0] for a, b in phg.HAND_PAIRS]
    return out


def arm(surf: phg.Surface, side: int, names: list[str]) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """Hand ``side``'s arm: its seven joints' columns in ``names``, their dof addresses (the Jacobian's columns) and their
    ranges (unbounded where a joint has none)."""
    m = surf.m
    joints = [f"{phg.SIDES[side]}_{j}_joint" for j in ARM]
    ids = [m.joint(n).id for n in joints]
    limited = m.jnt_limited[ids].astype(bool)
    lo, hi = np.where(limited, m.jnt_range[ids, 0], -np.inf), np.where(limited, m.jnt_range[ids, 1], np.inf)
    return [names.index(n) for n in joints], [int(m.jnt_dofadr[j]) for j in ids], lo, hi


def step(J: np.ndarray, err: np.ndarray, q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """One damped least squares step of the joints ``q`` (within [lo, hi]) moving a point by ``err``, ``J`` the point's
    Jacobian (3, n). A joint the step would carry past its range stops there and is held, and the others are solved again
    for the rest, rather than left with a share of the step that the held joint cannot take."""
    lam = DAMPING**2 * np.eye(3)
    free, dq = np.ones(len(q), bool), np.zeros(len(q))
    for _ in range(len(q)):
        Jf = J[:, free]
        dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + lam, err - J[:, ~free] @ dq[~free])
        out = free & ((q + dq < lo) | (q + dq > hi))
        if not out.any():
            break
        dq[out] = np.clip(q[out] + dq[out], lo[out], hi[out]) - q[out]
        free &= ~out
    return np.clip(q + dq, lo, hi)


def fade(k: int, R: int) -> float:
    """The share of a change left ``k`` frames on, as it fades by a cosine over ``R`` frames: 1 at k = 0, 0 past R."""
    return 0.5 * (1 + np.cos(np.pi * k / (R + 1))) if k <= R else 0.0


def within(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, dtype) -> np.ndarray:
    """``x`` clamped to [lo, hi] and cast to ``dtype``, nudged back inside where the cast rounds past a bound."""
    y = np.clip(x, lo, hi).astype(dtype)
    y = np.where(y > hi, np.nextafter(y, np.array(-np.inf, dtype)), y)
    return np.where(y < lo, np.nextafter(y, np.array(np.inf, dtype)), y)


def join(surf: phg.Surface, d: dict, adr, pair: int, wins, contact: float, ramp_s: float) -> tuple[np.ndarray, list[float]]:
    """The clip ``d``'s joints (in its dtype) with the hands ``HAND_PAIRS[pair]`` brought to ``contact`` in the windows
    ``wins``, and each window frame's gap after. A window frame starts from the change of the window's last frame joined
    or scaled, faded by ``fade`` over ``ramp_s``. Where that would bring the hands nearer than the clip has them or than
    ``contact``, whichever is less, the change is scaled down, keeping its direction, to the largest share found (in
    ``SPLITS`` halvings) that leaves them no nearer; a share of nothing carries nothing on. If the gap is then over
    ``contact``, the frame is joined from there, and otherwise kept so: a change no longer needed fades out as it does
    beyond a window's edge frames, over ``ramp_s``, without pushing the hands into each other (as far as the gap shows).
    A joint stays within its range, or within the input's value where that is past the range; frames left alone keep the
    input's values."""
    m, md = surf.m, surf.d
    names = [str(n) for n in d["dof_names"]]
    sides = phg.HAND_PAIRS[pair]
    arms = [arm(surf, sides[r], names) for r in (0, 1)]
    T, fps = len(d["dof"]), float(d["fps"])
    R = int(round(ramp_s * fps))
    old = np.asarray(d["dof"], dtype=np.float64)
    new = old.copy()
    jacp = np.zeros((3, m.nv))

    def bounds(t: int, r: int) -> tuple[np.ndarray, np.ndarray]:
        cols, _, lo, hi = arms[r]
        return np.minimum(lo, old[t, r, cols]), np.maximum(hi, old[t, r, cols])

    def state(t: int, q: list[np.ndarray]):
        """Both robots at frame ``t``, their held arms at ``q``: the held hands' nearest points (one on each hand), each
        point's Jacobian, and the gap."""
        x = [old[t, r].copy() for r in (0, 1)]
        P = []
        for r in (0, 1):
            x[r][arms[r][0]] = q[r]
            surf.pose(d["root_p"][t, r], d["root_quat"][t, r], x[r], adr)
            P.append(surf.points(surf.hand[sides[r]]))
            if r == 0:
                c0 = surf.centre(sides[0])
        g, k = phg.gap(P[0], c0, surf.radius[sides[0]], P[1])
        i = int(np.linalg.norm(P[0] - P[1][k], axis=1).argmin())
        near = [(P[0][i], surf.hand[sides[0]][i]), (P[1][k], surf.hand[sides[1]][k])]
        J = [None, None]
        for r in (1, 0):  # robot 1 is posed already
            if r == 0:
                surf.pose(d["root_p"][t, 0], d["root_quat"][t, 0], x[0], adr)
            mujoco.mj_comPos(m, md)
            mujoco.mj_jac(m, md, jacp, None, near[r][0], int(surf.body[near[r][1]]))
            J[r] = jacp[:, arms[r][1]].copy()
        return [p for p, _ in near], J, g

    def scaled(t: int, q0: list[np.ndarray], change: list[np.ndarray], share: float) -> list[np.ndarray]:
        """The held arms at frame ``t``: the clip's ``q0`` and ``share`` of ``change``, within the ranges."""
        return [np.clip(q0[r] + share * change[r], *bounds(t, r)) for r in (0, 1)]

    out = np.array(d["dof"], copy=True)
    after, moved = [], []
    for s, e in wins:
        last = None  # the window's last frame joined or scaled, and its change per robot
        for t in range(s, e):
            q0 = [old[t, r, arms[r][0]] for r in (0, 1)]
            w = fade(t - last[0], R) if last else 0.0
            q = scaled(t, q0, last[1], w) if w else q0
            pts, J, g = state(t, q)
            if w and g < contact:
                floor = min(contact, state(t, q0)[2])  # the hands no nearer than the clip has them or than contact, whichever is less
                if g < floor:  # the largest share of the carried change found to keep the gap at floor or more
                    lo, hi = 0.0, w
                    for _ in range(SPLITS):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if state(t, scaled(t, q0, last[1], mid))[2] >= floor else (lo, mid)
                    q = scaled(t, q0, last[1], lo) if lo else q0
                    pts, J, g = state(t, q)
                    last = (t, [q[r] - q0[r] for r in (0, 1)]) if lo else None
            best = (abs(g - contact), g, q)
            if g > contact:
                for _ in range(STEPS):
                    if abs(g - contact) <= TOL:
                        break
                    u = (pts[1] - pts[0]) / max(float(np.linalg.norm(pts[1] - pts[0])), 1e-9)
                    # each nearest point half the gap's excess towards the other
                    q = [step(J[r], sign * 0.5 * (g - contact) * u, q[r], *bounds(t, r)) for r, sign in ((0, 1.0), (1, -1.0))]
                    pts, J, g = state(t, q)
                    if abs(g - contact) < best[0]:
                        best = (abs(g - contact), g, q)
                last = (t, [best[2][r] - q0[r] for r in (0, 1)])
            if any(not np.array_equal(best[2][r], q0[r]) for r in (0, 1)):
                for r in (0, 1):
                    new[t, r, arms[r][0]] = best[2][r]
                moved.append(t)
            after.append(float(best[1]))

    def put(t: int, x: np.ndarray, r: int) -> None:
        out[t, r, arms[r][0]] = within(x, *bounds(t, r), out.dtype)

    for t in moved:
        for r in (0, 1):
            put(t, new[t, r, arms[r][0]], r)
    inside = np.zeros(T, bool)
    for s, e in wins:
        inside[s:e] = True
    edges = [(s, -1) for s, _ in wins] + [(e - 1, 1) for _, e in wins]  # (edge frame, the side its ramp is on)
    for t in np.flatnonzero(~inside) if wins else []:
        k, edge = min((int(t - x) * side, x) for x, side in edges if (t - x) * side > 0)  # the nearest edge facing frame t
        if k > R or edge not in moved:
            continue
        for r in (0, 1):
            cols = arms[r][0]
            put(t, old[t, r, cols] + fade(k, R) * (new[edge, r, cols] - old[edge, r, cols]), r)
    return out, after


def summary(g: np.ndarray) -> dict:
    return {"min": round(float(g.min()), 5), "median": round(float(np.median(g)), 5), "max": round(float(g.max()), 5)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", help="a retargeted two-person clip (tools/convert_interhuman.py)")
    ap.add_argument("--out", required=True, help="the clip to write (.npz); its record also goes to <out>.json")
    ap.add_argument("--frames", nargs=2, type=int, metavar=("FROM", "TO"), help="first cut the clip to frames [FROM, TO)")
    ap.add_argument("--near", type=float, default=0.05, help="a gap under this (m) counts as holding")
    ap.add_argument("--bridge", type=float, default=0.7, help="join runs of holding frames across partings this long or shorter (s)")
    ap.add_argument("--min_window", type=float, default=0.5, help="drop windows shorter than this (s)")
    ap.add_argument("--contact", type=float, default=0.01, help="bring the held hands to this gap (m) in the windows")
    ap.add_argument("--ramp", type=float, default=0.2, help="fade the change out over this long beyond each window (s)")
    ap.add_argument("--points", type=int, default=500, help="at most this many vertices of each mesh")
    ap.add_argument("--mjcf", default=phg.MJCF, help="the G1's MJCF with its meshes (tools/download_data.sh --no-usd builds it)")
    a = ap.parse_args()
    if not 0 < a.contact < a.near < phg.FAR:
        ap.error(f"need 0 < --contact < --near < {phg.FAR}")
    if a.bridge < 0 or a.min_window < 0 or a.ramp < 0 or a.points < 1:
        ap.error("need --bridge, --min_window and --ramp >= 0 and --points >= 1")
    if not a.out.endswith(".npz") or os.path.realpath(a.out) == os.path.realpath(a.npz):
        ap.error("--out must be a .npz other than the input")
    with np.load(a.npz, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if sorted(d) != sorted(ARRAYS):
        raise ValueError(f"{a.npz}: arrays {sorted(d)}, expected a retargeted two-person clip ({', '.join(ARRAYS)})")
    d["record"] = json.loads(str(d["record"]))
    T, J = len(d["root_p"]), len(d["dof_names"])
    for k, w in (("root_p", 3), ("root_quat", 4), ("dof", J)):
        if d[k].shape != (T, 2, w) or not np.isfinite(d[k]).all():
            raise ValueError(f"{a.npz}: {k} has shape {d[k].shape}, expected ({T}, 2, {w}), finite")
    if a.frames:
        lo, hi = a.frames
        if not 0 <= lo < hi <= T:
            ap.error(f"--frames needs 0 <= FROM < TO <= {T}, the clip's frames")
        d = cut(d, lo, hi, os.path.basename(a.npz))
    surf = phg.Surface(a.mjcf, a.points)
    adr = surf.addresses([str(n) for n in d["dof_names"]], a.npz)
    fps, T = float(d["fps"]), len(d["root_p"])
    gaps = hand_gaps(surf, d, adr)
    pair = held_pair(gaps, a.near)
    wins = hold_windows(gaps[:, pair] < a.near, fps, a.bridge, a.min_window)
    held = [f"p1 {phg.SIDES[phg.HAND_PAIRS[pair][0]]}", f"p2 {phg.SIDES[phg.HAND_PAIRS[pair][1]]}"]
    if not wins:
        raise ValueError(f"{a.npz}: no hold window: {' and '.join(held)}, the pair of hands within {a.near:g} m in the most "
                         f"frames ({int((gaps[:, pair] < a.near).sum())} of {T}), never stay so for {a.min_window:g} s")  # fmt: skip
    dof, _ = join(surf, d, adr, pair, wins, a.contact, a.ramp)
    after = hand_gaps(surf, {**d, "dof": dof}, adr)[:, pair]
    inside = np.concatenate([np.arange(s, e) for s, e in wins])
    change = np.abs(dof.astype(np.float64) - d["dof"])
    t, r, j = np.unravel_index(int(change.argmax()), change.shape)
    largest = {"rad": round(float(change.max()), 5), "frame": int(t), "robot": f"p{r + 1}", "joint": str(d["dof_names"][j])}
    before_s, after_s = summary(gaps[inside, pair]), summary(after[inside])
    over = int((after[inside] > a.contact + TOL).sum())
    hold = {"pair": held, "windows": [[s, e] for s, e in wins], "windows_s": [[round(s / fps, 3), round(e / fps, 3)] for s, e in wins],
            "near_m": a.near, "bridge_s": a.bridge, "min_window_s": a.min_window, "contact_m": a.contact, "ramp_s": a.ramp,
            "points": a.points, "gap_in_windows_m": {"before": before_s, "after": after_s}, "frames_over_contact": over,
            "largest_joint_change": largest, "rule": HOLD_RULE}  # fmt: skip
    record = {**d["record"], "hold": hold}

    name = os.path.splitext(os.path.basename(a.npz))[0]
    print(f"{name}: {T} frames ({T / fps:.1f} s); held: {' - '.join(held)}, within {100 * a.near:g} cm in "
          f"{100 * (gaps[:, pair] < a.near).mean():.0f}% of frames")  # fmt: skip
    print(f"  windows: {', '.join(f'{s / fps:.2f}-{e / fps:.2f} s' for s, e in wins)} ({len(inside) / fps:.1f} s)")
    cm = {k: " / ".join(f"{100 * v[x]:.1f}" for x in ("min", "median", "max")) for k, v in (("before", before_s), ("after", after_s))}
    print(f"  gap in the windows (cm), least / median / most: before {cm['before']}, after {cm['after']}; "
          f"{over} frames over {100 * a.contact:g} cm")  # fmt: skip
    print(f"  the largest joint change: {largest['rad']:.3f} rad, {largest['robot']}'s {largest['joint']} at frame {largest['frame']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, root_p=d["root_p"], root_quat=d["root_quat"], dof=dof, dof_names=d["dof_names"], fps=d["fps"],
                        record=np.array(json.dumps(record)))  # fmt: skip
    with open(a.out + ".json", "w") as f:
        json.dump(record, f, indent=1)
    print(f"wrote {a.out} and {a.out}.json")


if __name__ == "__main__":
    main()
