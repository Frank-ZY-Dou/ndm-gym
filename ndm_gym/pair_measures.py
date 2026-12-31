"""The partner dance's measures (benchmarks/g1_partner_dance/README.md, "Measures"), computed inside the evaluation. The
rules are plain torch: the least distance between the two robots' held hands, tools/pair_hand_gap.py's at POINTS vertices
per mesh but placed by the wrist yaw links' poses from the evaluation's kinematics; the reference clip's held pair of
hands and the frames where it holds them; and ``PairMeasures``, which the evaluation steps through each pair and which gives
each pair's counts, shares, offset error and (with the grip) grip measures. The module imports torch, numpy and MuJoCo (through
the grip's rules) only."""

from __future__ import annotations

import numpy as np
import torch

from .sim.rigid import grip
from .state import CONTROL_DT

NEAR = 0.05  # m: a gap under this is held
POINTS = 500  # vertices per mesh of each hand's surface (tools/pair_hand_gap.py's default)
HAND_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))  # (p1's hand, p2's hand), as indices into grip.SIDES, as tools/pair_hand_gap.py's


def hands_name(k: int) -> list[str]:
    """``HAND_PAIRS[k]`` in the hold record's format: 2 gives ``["p1 right", "p2 left"]``."""
    a, b = HAND_PAIRS[k]
    return [f"p1 {grip.SIDES[a]}", f"p2 {grip.SIDES[b]}"]


class HandGap:
    """The least distance between a pair's two held hands. ``points``: each hand's surface points (n, 3) in its wrist yaw
    link's frame, float32 on ``kin.device``, indexed as ``grip.SIDES``; ``wrist``: the two wrist yaw links' indices among
    ``kin``'s tracked bodies, which index the poses given to ``__call__``."""

    def __init__(self, kin, points: int = POINTS):
        tracked = [kin.body_names[i] for i in kin.tracked_idx]
        names = [f"{s}_wrist_yaw_link" for s in grip.SIDES]
        lacking = [n for n in names if n not in tracked]
        if lacking:
            raise ValueError(f"the hand gap places the hands by the wrist yaw links, which the kinematics' tracked bodies lack: {lacking}")
        self.wrist = tuple(tracked.index(n) for n in names)
        self.points = tuple(
            torch.tensor(grip.hand_points(kin.mjcf_path, s, points, frame="wrist_yaw_link"), dtype=torch.float32, device=kin.device)
            for s in grip.SIDES
        )

    def __call__(self, bp1: torch.Tensor, bR1: torch.Tensor, bp2: torch.Tensor, bR2: torch.Tensor, hands: tuple[int, int],
                 chunk: int = 8) -> torch.Tensor:  # fmt: skip
        """(W,): the least distance between p1's hand ``hands[0]`` and p2's hand ``hands[1]`` (indices into ``grip.SIDES``),
        each placed by its wrist's pose from the tracked bodies' poses ``bp`` (W, 14, 3) and ``bR`` (W, 14, 3, 3) of p1 and p2.
        ``chunk`` worlds at a time, as ``grip.nearest`` holds a (W, n, m, 3) array."""
        (s1, s2), out = hands, []
        for i in range(0, bp1.shape[0], chunk):
            j = slice(i, i + chunk)
            A = grip.world_points(bp1[j, self.wrist[s1]], bR1[j, self.wrist[s1]], self.points[s1])
            B = grip.world_points(bp2[j, self.wrist[s2]], bR2[j, self.wrist[s2]], self.points[s2])
            out.append(grip.nearest(A, B)[0])
        return torch.cat(out) if out else bp1.new_zeros(0)


def held_pair_of(gaps: torch.Tensor, near: float = NEAR) -> int:
    """The index into ``HAND_PAIRS`` of the pair under ``near`` in the most frames, from ``gaps`` (T, 4), one column per
    ``HAND_PAIRS`` entry. Ties go to the lower median gap (numpy's), then to the lower index."""
    g = gaps.detach().cpu().double().numpy()
    count, median = (g < near).sum(0), np.median(g, axis=0)
    return min(range(len(HAND_PAIRS)), key=lambda k: (-int(count[k]), float(median[k]), k))


def reference_hold(gap: HandGap, motion, c1: int, c2: int, near: float = NEAR) -> tuple[int, torch.Tensor]:
    """The reference's held pair and its hold frames, from the two sides of one pair in ``motion``: clip ``c1`` (p1) and
    clip ``c2`` (p2), of equal length T. The held pair is ``held_pair_of`` over the four hand pairs' gaps at the T frames, an
    index into ``HAND_PAIRS``; the hold frames are (T,) bool, the held pair's gap under ``near``. Where clip ``c1`` has a hold
    record, its pair must be the held pair, or a ValueError names the clip and both pairs."""
    T = int(motion.clip_len[c1])
    if int(motion.clip_len[c2]) != T:
        raise ValueError(f"clips {motion.names[c1]} and {motion.names[c2]} have {T} and {int(motion.clip_len[c2])} frames: a pair's sides must match")
    s1, s2 = (int(motion.clip_start[c]) for c in (c1, c2))
    bp1, bR1 = motion.body_p[s1 : s1 + T], motion.body_R[s1 : s1 + T]
    bp2, bR2 = motion.body_p[s2 : s2 + T], motion.body_R[s2 : s2 + T]
    gaps = torch.stack([gap(bp1, bR1, bp2, bR2, hands) for hands in HAND_PAIRS], 1)
    k = held_pair_of(gaps, near)
    if "hold" in (motion.meta[c1] or {}):
        rec = HAND_PAIRS.index(grip.held_pair([motion.meta[c1], motion.meta[c2]], [motion.names[c1], motion.names[c2]]))
        if rec != k:
            raise ValueError(f"clip {motion.names[c1]}'s hold record names the hands {hands_name(rec)}, but its reference holds {hands_name(k)} "
                             f"most (under {near} m in the most frames): the grip and the measures would take different pairs of hands")  # fmt: skip
    return k, gaps[:, k] < near


class PairMeasures:
    """The measures of the evaluation's pairs, counted step by step (README, "Measures"). ``clip_of`` (2P,): env i's sides are
    the clips ``clip_of[i]`` (p1) and ``clip_of[P + i]`` (p2). ``turn``: (FROM, TO or None) in seconds, the span of the clip
    whose frames round(FROM / CONTROL_DT) up to round(TO / CONTROL_DT), not included (without TO, up to the clip's end), also
    counted on its own. ``grip``: the steps' outputs give the grip's (``grip_on``, ``grip_force``, ``grip_released``, (P,) each).
    A step counts for an env while both its robots were up at its start; the counted frames are 1 to T - 1."""

    def __init__(self, kin, motion, clip_of: torch.Tensor, turn: tuple[float, float | None] | None = None, grip: bool = False,
                 near: float = NEAR, points: int = POINTS):  # fmt: skip
        n = len(clip_of)
        self.motion, self.near, self.grip, self.turn = motion, near, grip, turn
        self.P = P = n // 2
        self.clip_of = clip_of.to(motion.clip_start.device)
        if turn is not None:
            self._check_turn(turn)
        gap = HandGap(kin, points)
        self.gap = gap
        self.pair = torch.zeros(P, dtype=torch.long)
        lens = [int(motion.clip_len[int(self.clip_of[i])]) for i in range(P)]
        self.hold = torch.zeros(P, max(lens, default=0), dtype=torch.bool)
        self.in_turn = torch.zeros_like(self.hold)
        cache = {}
        for i in range(P):
            c1, c2 = int(self.clip_of[i]), int(self.clip_of[P + i])
            if (c1, c2) not in cache:
                cache[c1, c2] = reference_hold(gap, motion, c1, c2, near)
            k, mask = cache[c1, c2]
            T = lens[i]
            mask = mask.cpu().clone()
            mask[0] = False
            self.pair[i], self.hold[i, :T] = k, mask
            if turn is not None:
                a, b = self._span(turn, T)
                self.in_turn[i, a:b] = True
        self.hold_frames = self.hold.sum(1)
        self.turn_frames = (self.hold & self.in_turn).sum(1)
        self.counts = {k: torch.zeros(P, dtype=torch.long) for k in ("held", "held_turn", "gripped", "releases")}
        self.offsets, self.forces = [], []  # per step: (values (P,), counted (P,) bool)

    @staticmethod
    def _span(turn, T: int) -> tuple[int, int]:
        return round(turn[0] / CONTROL_DT), (T if turn[1] is None else round(turn[1] / CONTROL_DT))

    def _check_turn(self, turn) -> None:
        if len(self.motion.meta) != 2:
            raise ValueError(f"--turn takes a library of one two-person clip, but it holds {len(self.motion.meta)} clips")
        if turn[0] < 0:
            raise ValueError(f"--turn FROM must not be negative, got {turn[0]}")
        if turn[1] is not None and turn[1] <= turn[0]:
            raise ValueError(f"--turn TO ({turn[1]}) must be above FROM ({turn[0]})")
        T = int(self.motion.clip_len[int(self.clip_of[0])])
        a, b = self._span(turn, T)
        if a >= T or b > T:
            raise ValueError(f"--turn {turn[0]} {turn[1] if turn[1] is not None else ''} gives the frames {a} to {b}, outside the clip's {T} frames")

    def step(self, S1, f1: torch.Tensor, alive: torch.Tensor, out: dict, poses: tuple[torch.Tensor, torch.Tensor]) -> None:
        """One evaluation step: ``S1`` the state after it, ``f1`` (2P,) the library frames after it, ``alive`` (2P,) bool, up at
        its start, ``out`` its outputs, ``poses`` the tracked bodies' positions (2P, B, 3) and rotations (2P, B, 3, 3) at ``S1``,
        ``kin.forward(*S1)[:2]``: the evaluation gives its tracking errors', so the measures compute no kinematics."""
        if self.grip:
            missing = [k for k in ("grip_on", "grip_force", "grip_released") if k not in out]
            if missing:
                raise ValueError(f"the grip's measures need the step's outputs {missing}, which it lacks")
        P, m = self.P, self.motion
        f1 = f1.to(m.clip_start.device)
        k = (f1[:P] - m.clip_start[self.clip_of[:P]]).cpu()
        T = torch.tensor([int(m.clip_len[int(c)]) for c in self.clip_of[:P]])
        counted = (alive[:P] & alive[P:]).cpu() & (k >= 1) & (k < T)
        kk = k.clamp(0, self.hold.shape[1] - 1)
        at_hold = counted & self.hold[torch.arange(P), kk]
        held = torch.zeros(P, dtype=torch.bool)
        want = at_hold.nonzero().flatten()
        if len(want):
            bp, bR = poses
            for pair in self.pair[want].unique().tolist():
                idx = want[self.pair[want] == pair]
                di = idx.to(bp.device)
                held[idx] = (self.gap(bp[di], bR[di], bp[P + di], bR[P + di], HAND_PAIRS[pair]) < self.near).cpu()
        self.counts["held"] += held
        self.counts["held_turn"] += held & self.in_turn[torch.arange(P), kk]
        p = S1[0][:, :2].to(m.root_p.device)
        ref = m.root_p[f1][:, :2]
        self.offsets.append((((p[P:] - p[:P]) - (ref[P:] - ref[:P])).norm(dim=-1).cpu(), counted))
        if self.grip:
            on = out["grip_on"].cpu().bool()
            self.counts["gripped"] += counted & at_hold & on
            self.counts["releases"] += counted & out["grip_released"].cpu().bool()
            self.forces.append((out["grip_force"].cpu().float(), counted & on))

    @staticmethod
    def _share(num: int, den: int):
        return None if den == 0 else round(num / den, 4)

    @staticmethod
    def _quantile(values: list[torch.Tensor], q: float, digits: int):
        return round(float(torch.quantile(torch.stack(values).double(), q)), digits) if values else None

    def results(self) -> list[dict]:
        """One dict per env, in order: ``held_hands``, ``hold_frames``, ``held_frames``, ``hold_share``, ``offset_err``; with a
        turn ``turn_frames``, ``held_turn_frames``, ``hold_share_turn``; with the grip ``gripped_frames``, ``grip_share``,
        ``grip_releases``, ``grip_force_median``, ``grip_force_p99``. A measure over no frames is None."""
        res = []
        for i in range(self.P):
            hold, held = int(self.hold_frames[i]), int(self.counts["held"][i])
            off = [v[i] for v, c in self.offsets if c[i]]
            r = {"held_hands": hands_name(int(self.pair[i])), "hold_frames": hold, "held_frames": held, "hold_share": self._share(held, hold),
                 "offset_err": self._quantile(off, 0.5, 5)}  # fmt: skip
            if self.turn is not None:
                tf, ht = int(self.turn_frames[i]), int(self.counts["held_turn"][i])
                r.update(turn_frames=tf, held_turn_frames=ht, hold_share_turn=self._share(ht, tf))
            if self.grip:
                gripped = int(self.counts["gripped"][i])
                forces = [v[i] for v, c in self.forces if c[i]]
                r.update(gripped_frames=gripped, grip_share=self._share(gripped, hold), grip_releases=int(self.counts["releases"][i]),
                         grip_force_median=self._quantile(forces, 0.5, 3), grip_force_p99=self._quantile(forces, 0.99, 3))  # fmt: skip
            res.append(r)
        return res
