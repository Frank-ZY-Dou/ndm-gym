"""The partner dance's measures (``ndm_gym.pair_measures``, benchmarks/g1_partner_dance/README.md, "Measures"): the hand gap,
tools/pair_hand_gap.py's at 500 points per mesh, placed by the wrist yaw links' poses from the kinematics; the reference
clip's held pair of hands and hold frames; and ``PairMeasures``, stepped through a pair (or two) of robots on the reference,
moved or down, with the grip's outputs. CPU, torch, numpy and MuJoCo (the G1's MJCF, data/); one slow GPU test runs the
measures in ndm_gym.evaluate (--paired, --grip, --turn), which needs Isaac Lab."""

import json
import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch

from conftest import DEV, REPO
from ndm_gym.motion.library import MotionLib
from ndm_gym.motion.sources import interhuman
from ndm_gym.pair_measures import HAND_PAIRS, NEAR, HandGap, PairMeasures, hands_name, held_pair_of, reference_hold
from ndm_gym.robots import g1
from ndm_gym.sim.rigid import grip
from ndm_gym.state import flatten_state

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import pair_hand_gap as phg  # noqa: E402
from test_grip import HAVE_SIM, run, write_hold_pair  # noqa: E402
from test_join_hands import facing_clip, write  # noqa: E402

# the held hands' gap, frame by frame: 10 frames held, 5 parted, 10 held again, 5 let go; the hold frames are 0-9 and 15-24
GAPS = [0.03] * 10 + [0.08] * 5 + [0.02] * 10 + [0.2] * 5
HELD = HAND_PAIRS.index((1, 0))  # p1's right hand and p2's left, which facing_clip holds


@pytest.fixture(scope="module")
def surf500():
    return phg.Surface(phg.MJCF, 500)


def measure_motion(tmp_path, kin, surf, *clips) -> MotionLib:
    """A library of the two-person clips ``(name, gaps, record_pair)``, one file each (50 fps, so the library's frames are the
    clip's): tests/test_join_hands.py's facing clip with the held hands ``gaps`` apart at ``surf``'s points, and, unless
    ``record_pair`` is None, a hold record of that pair over the whole clip. The j-th file's sides are clips 2j (p1) and
    2j + 1 (p2), the files in name order."""
    for name, gaps, record_pair in clips:
        clip = facing_clip(surf, np.array(gaps))
        if record_pair is not None:
            clip["record"] = {**clip["record"], "hold": {"pair": record_pair, "windows": [[0, len(gaps)]]}}
        write(os.path.join(tmp_path, f"{name}.npz"), clip)
    return MotionLib(interhuman.load(str(tmp_path)), kin, DEV)


def test_hand_points_frames():
    """The hands' points in the wrist yaw link's frame, placed by its pose at qpos0, are the rubber hand's, placed by its
    own; the default frame is the rubber hand's; any other frame is refused."""
    m = mujoco.MjModel.from_xml_path(phg.MJCF)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    for side, n in (("left", 954), ("right", 989)):
        rub = grip.hand_points(phg.MJCF, side, 500)
        wrist = grip.hand_points(phg.MJCF, side, 500, frame="wrist_yaw_link")
        assert rub.shape == wrist.shape == (n, 3)
        assert np.array_equal(grip.hand_points(phg.MJCF, side, 500, frame="rubber_hand"), rub)
        placed = []
        for X, body in ((rub, "rubber_hand"), (wrist, "wrist_yaw_link")):
            b = m.body(f"{side}_{body}").id
            placed.append(X @ d.xmat[b].reshape(3, 3).T + d.xpos[b])
        assert np.abs(placed[0] - placed[1]).max() < 1e-9
    with pytest.raises(ValueError, match="frame"):
        grip.hand_points(phg.MJCF, "left", 500, frame="pelvis")


def test_hand_gap_is_the_gap_tools(tmp_path, kin, surf500):
    """From the reference's tracked-body poses, the hands' gap is the tool's 500-point gap (placed by its own kinematics) within
    2e-5 m where the tool resolves it (under phg.FAR); past that, the measure's is over FAR too. The other three pairs of hands
    are far apart, and the chunks do not change the gaps."""
    gaps = [0.02, 0.06, 0.3]
    motion = measure_motion(tmp_path, kin, surf500, ("a", gaps, None))
    T = len(gaps)
    assert motion.clip_len.tolist() == [T, T]
    bp1, bR1 = motion.body_p[:T], motion.body_R[:T]
    bp2, bR2 = motion.body_p[T:], motion.body_R[T:]
    measure = HandGap(kin)
    got = measure(bp1, bR1, bp2, bR2, (1, 0))
    clip = facing_clip(surf500, np.array(gaps))
    for t in range(T):
        pose = [(clip["root_p"][t, r], clip["root_quat"][t, r], clip["dof"][t, r]) for r in range(2)]
        V1, C1 = surf500.place(*pose[0], surf500.model_order)
        V2, _ = surf500.place(*pose[1], surf500.model_order)
        tool = phg.gap(V1[surf500.hand[1]], C1[1], surf500.radius[1], V2[surf500.hand[0]])[0]
        if t < 2:
            assert tool < phg.FAR and abs(float(got[t]) - tool) < 2e-5, (t, float(got[t]), tool)
        else:
            assert float(got[t]) > phg.FAR
    for hands in HAND_PAIRS:
        if hands != (1, 0):
            assert (measure(bp1, bR1, bp2, bR2, hands) > NEAR).all(), hands
    assert torch.equal(measure(bp1, bR1, bp2, bR2, (1, 0), chunk=1), measure(bp1, bR1, bp2, bR2, (1, 0), chunk=8))


def test_held_pair_rule():
    """The held pair is the one under NEAR in the most frames; ties go to the lower median gap, then to the lower index."""
    far = 0.2
    g = torch.full((10, 4), far)
    g[:6, 2] = 0.03
    g[:4, 0] = 0.03
    assert held_pair_of(g) == 2
    g = torch.full((10, 4), far)
    g[:5, 1] = 0.04
    g[:5, 3] = 0.01
    assert held_pair_of(g) == 3
    assert held_pair_of(torch.full((10, 4), 0.03)) == 0
    g = torch.full((10, 4), 0.3)
    g[:, 2] = 0.1
    assert held_pair_of(g) == 2 and NEAR == 0.05


def test_hands_name():
    assert hands_name(2) == ["p1 right", "p2 left"] and hands_name(0) == ["p1 left", "p2 left"]


def test_reference_hold(tmp_path, kin, surf500):
    """The reference holds p1's right hand and p2's left, in the frames where their gap is under NEAR, with or without a record."""
    gaps = np.array(GAPS)
    for record in (["p1 right", "p2 left"], None):
        d = tmp_path / ("rec" if record else "bare")
        d.mkdir()
        motion = measure_motion(d, kin, surf500, ("hold", GAPS, record))
        pair, mask = reference_hold(HandGap(kin), motion, 0, 1)
        assert pair == HELD == 2
        assert mask.dtype == torch.bool and np.array_equal(mask.numpy(), gaps < 0.05)


def test_reference_hold_refuses_another_pair(tmp_path, kin, surf500):
    """A clip whose hold record names other hands than the reference holds is refused, naming both pairs."""
    motion = measure_motion(tmp_path, kin, surf500, ("hold", GAPS, ["p1 left", "p2 right"]))
    with pytest.raises(ValueError, match=r"(?s)p1 left.*p1 right"):
        reference_hold(HandGap(kin), motion, 0, 1)


def test_hand_gap_needs_the_wrists():
    with pytest.raises(ValueError, match="wrist_yaw_link"):
        HandGap(g1.kinematics(DEV, tracked=["pelvis", "torso_link"]))


HOLD = ("hold", GAPS, ["p1 right", "p2 left"])


def ref_state(motion, f):
    """The reference at library frames ``f`` (n,), as the evaluation's state ``(root_p, root_R, v, w, q, qd)``, at rest."""
    z = torch.zeros(len(f), 3)
    return motion.root_p[f], motion.root_R[f], z, z.clone(), motion.q[f], torch.zeros(len(f), motion.q.shape[1])


def play(pm, kin, motion, clip_of, T, down_from=None, move=None, outs=None, rise=0.0, poses=None, down=1):
    """Steps ``pm`` through t = 0 to T - 2 with the robots on the reference (f = clip_start[clip_of] + t, f1 = f + 1), each step
    given the tracked bodies' poses at its state ``S1``, ``kin.forward(*S1)[:2]``, as the evaluation gives the measures its
    tracking errors' (``poses(S1)`` in their place). ``move(k)``: side 2's root moves that many metres, at frame k = t + 1, along
    the horizontal unit vector from p1's reference pelvis to p2's; ``rise``: side 2's root is also raised that many metres at
    every frame; ``down_from``: a side is down from that step on, side 2 (``down`` 0: side 1); ``outs(k)``: the grip outputs,
    (1,) each."""
    n = len(clip_of)
    P = n // 2
    for t in range(T - 1):
        f1 = motion.clip_start[clip_of] + t + 1
        S1 = list(ref_state(motion, f1))
        if move is not None:
            u = motion.root_p[f1[1], :2] - motion.root_p[f1[0], :2]
            S1[0] = S1[0].clone()
            S1[0][P:, :2] += move(t + 1) * u / u.norm()
        if rise:
            S1[0] = S1[0].clone()
            S1[0][P:, 2] += rise
        alive = torch.ones(n, dtype=torch.bool)
        if down_from is not None and t >= down_from:
            alive[down * P : (down + 1) * P] = False
        S1 = tuple(S1)
        pm.step(S1, f1, alive, {} if outs is None else outs(t + 1), kin.forward(*S1)[:2] if poses is None else poses(S1))


def pair_measures(tmp_path, kin, surf, clips=(HOLD,), **kw):
    motion = measure_motion(tmp_path, kin, surf, *clips)
    clip_of = torch.arange(2 * len(clips))
    clip_of = torch.cat((clip_of[0::2], clip_of[1::2]))
    return motion, clip_of, PairMeasures(kin, motion, clip_of, **kw)


def test_pair_measures_on_the_reference(tmp_path, kin, surf500):
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500, turn=(0.2, 0.4))
    play(pm, kin, motion, clip_of, len(GAPS))
    (r,) = pm.results()
    assert r["held_hands"] == ["p1 right", "p2 left"]
    assert (r["hold_frames"], r["held_frames"], r["hold_share"]) == (19, 19, 1.0)
    assert abs(r["offset_err"]) < 1e-6
    assert (r["turn_frames"], r["held_turn_frames"], r["hold_share_turn"]) == (5, 5, 1.0)
    assert not any(k.startswith("grip") or k == "gripped_frames" for k in r)


def test_pair_measures_without_a_turn(tmp_path, kin, surf500):
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500)
    play(pm, kin, motion, clip_of, len(GAPS))
    (r,) = pm.results()
    assert not any("turn" in k for k in r)


@pytest.mark.parametrize("side", [0, 1], ids=["side 1", "side 2"])
def test_pair_measures_down(tmp_path, kin, surf500, side):
    """One robot, either side's, down in the middle of a hold, its partner up: the later hold frames count as not held, and the
    offset error stops counting."""
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500)
    play(pm, kin, motion, clip_of, len(GAPS), down_from=20, down=side)
    (r,) = pm.results()
    assert (r["held_frames"], r["hold_frames"], r["hold_share"]) == (15, 19, 0.7895)
    assert r["offset_err"] == 0.0
    # down from step 5 and moved 1 m after it: the steps after the fall are a majority, and none counts
    (tmp_path / "late").mkdir()
    motion, clip_of, pm = pair_measures(tmp_path / "late", kin, surf500)
    play(pm, kin, motion, clip_of, len(GAPS), down_from=5, move=lambda k: 1.0 if k > 5 else 0.0, down=side)
    assert pm.results()[0]["offset_err"] == 0.0


def test_pair_measures_offset_is_horizontal(tmp_path, kin, surf500):
    """Side 2 raised 0.3 m: the offset error, over the horizontal plane, stays 0 (the hands part, so the hold share falls)."""
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500)
    play(pm, kin, motion, clip_of, len(GAPS), rise=0.3)
    (r,) = pm.results()
    assert r["offset_err"] < 1e-6 and r["held_frames"] < r["hold_frames"]


def test_pair_measures_apart(tmp_path, kin, surf500):
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500)
    play(pm, kin, motion, clip_of, len(GAPS), move=lambda k: 0.1 if k >= 11 else 0.0)
    (r,) = pm.results()
    assert (r["held_frames"], r["hold_share"]) == (9, 0.4737)
    assert abs(r["offset_err"] - 0.1) < 1e-5


def test_pair_measures_place_the_hands_by_the_given_poses(tmp_path, kin, surf500):
    """The measures place the hands by the poses they are given (in the evaluation, its tracking errors'), not by the state:
    side 2's bodies moved 0.1 m away in the poses alone part the hands at every frame, while the offset error, from the state's
    roots, stays 0."""
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500)

    def apart(S1):
        bp, bR = kin.forward(*S1)[:2]
        u = S1[0][1, :2] - S1[0][0, :2]
        bp = bp.clone()
        bp[1, :, :2] += 0.1 * u / u.norm()
        return bp, bR

    play(pm, kin, motion, clip_of, len(GAPS), poses=apart)
    (r,) = pm.results()
    assert (r["hold_frames"], r["held_frames"]) == (19, 0)
    assert abs(r["offset_err"]) < 1e-6


def test_pair_measures_two_envs(tmp_path, kin, surf500):
    """P = 2: each env's result is its own P = 1 run's. Env 1 holds p1's left hand and p2's right (its sides swapped, clip_of
    [0, 3, 1, 2]), its side 2 down from step 10, while env 0 goes on, its side 2 moved 0.1 m from frame 11. Then two pairs of 30
    and 10 frames, stepped with the evaluation's clamped frames, count their own hold frames."""
    hold = ("a", GAPS, ["p1 right", "p2 left"])
    motion = measure_motion(tmp_path, kin, surf500, hold, ("b", GAPS, None))
    clip_of = torch.tensor([0, 3, 1, 2])

    def run_envs(rows, down=None, move=None):
        pm, P = PairMeasures(kin, motion, rows), len(rows) // 2
        for t in range(len(GAPS) - 1):
            f1 = motion.clip_start[rows] + t + 1
            S1 = list(ref_state(motion, f1))
            S1[0] = S1[0].clone()
            for i, mv in (move or {}).items():
                u = motion.root_p[f1[P + i], :2] - motion.root_p[f1[i], :2]
                S1[0][P + i, :2] += mv(t + 1) * u / u.norm()
            alive = torch.ones(len(rows), dtype=torch.bool)
            for row, step in (down or {}).items():
                alive[row] = t < step
            S1 = tuple(S1)
            pm.step(S1, f1, alive, {}, kin.forward(*S1)[:2])
        return pm.results()

    r0, r1 = run_envs(clip_of, down={3: 10}, move={0: lambda k: 0.1 if k >= 11 else 0.0})
    (a,) = run_envs(torch.tensor([0, 1]), move={0: lambda k: 0.1 if k >= 11 else 0.0})
    (b,) = run_envs(torch.tensor([3, 2]), down={1: 10})
    assert r0 == a and r1 == b
    assert (r0["held_hands"], r1["held_hands"]) == (["p1 right", "p2 left"], ["p1 left", "p2 right"])
    assert (r0["held_frames"], r0["hold_frames"], r1["held_frames"], r1["hold_frames"]) == (9, 19, 9, 19)
    assert abs(r0["offset_err"] - 0.1) < 1e-5 and r1["offset_err"] == 0.0
    d = tmp_path / "len"
    d.mkdir()
    motion = measure_motion(d, kin, surf500, hold, ("c", [0.03] * 10, None))
    clip_of = torch.tensor([0, 2, 1, 3])
    pm = PairMeasures(kin, motion, clip_of)
    for t in range(len(GAPS) - 1):
        f = torch.minimum(motion.clip_start[clip_of] + t, motion.clip_end[clip_of] - 1)
        alive = motion.clip_start[clip_of] + t + 1 <= motion.clip_end[clip_of]
        S1 = ref_state(motion, f + 1)
        pm.step(S1, f + 1, alive, {}, kin.forward(*S1)[:2])
    r0, r1 = pm.results()
    assert (r0["held_frames"], r0["hold_frames"], r1["held_frames"], r1["hold_frames"]) == (19, 19, 9, 9)


def test_pair_measures_grip(tmp_path, kin, surf500):
    """The hands drift apart while the grip is on: those frames are gripped but not held."""
    on = lambda k: 2 <= k <= 9 or 16 <= k <= 25  # noqa: E731

    def outs(k):
        return {
            "grip_on": torch.tensor([on(k)]),
            "grip_force": torch.tensor([float(k) if on(k) else 0.0]),
            "grip_released": torch.tensor([k == 9]),
        }

    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500, grip=True)
    play(pm, kin, motion, clip_of, len(GAPS), move=lambda k: 0.1 if 16 <= k <= 18 else 0.0, outs=outs)
    (r,) = pm.results()
    assert (r["gripped_frames"], r["grip_share"], r["held_frames"], r["grip_releases"]) == (17, 0.8947, 16, 1)
    forces = [k for k in range(30) if on(k)]
    assert abs(r["grip_force_median"] - np.median(forces)) < 1e-3
    assert abs(r["grip_force_p99"] - np.percentile(forces, 99)) < 1e-3
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500, grip=True)
    with pytest.raises(ValueError, match="grip"):
        play(pm, kin, motion, clip_of, len(GAPS))


def test_pair_measures_without_hold_frames(tmp_path, kin, surf500):
    """A reference without hold frames: the shares are None, not a division by zero."""
    off = lambda k: {"grip_on": torch.tensor([False]), "grip_force": torch.tensor([0.0]), "grip_released": torch.tensor([False])}  # noqa: E731
    motion, clip_of, pm = pair_measures(tmp_path, kin, surf500, clips=[("apart", [0.2] * 10, None)], turn=(0.0, 0.1), grip=True)
    play(pm, kin, motion, clip_of, 10, outs=off)
    (r,) = pm.results()
    assert r["hold_frames"] == 0 and r["hold_share"] is None and r["hold_share_turn"] is None and r["grip_share"] is None
    assert r["grip_force_median"] is None and r["grip_force_p99"] is None
    assert r["offset_err"] == 0.0


def test_pair_measures_turn_refusals(tmp_path, kin, surf500):
    motion = measure_motion(tmp_path, kin, surf500, HOLD)
    clip_of = torch.tensor([0, 1])
    for turn in ((0.4, 0.2), (-0.1, None), (0.6, None), (0.2, 0.62)):
        with pytest.raises(ValueError, match="--turn"):
            PairMeasures(kin, motion, clip_of, turn=turn)
    for turn, n in (((0.58, None), 0), ((0.2, 0.6), 10)):
        assert PairMeasures(kin, motion, clip_of, turn=turn).results()[0]["turn_frames"] == n
    d = tmp_path / "two"
    d.mkdir()
    motion = measure_motion(d, kin, surf500, ("a", GAPS, ["p1 right", "p2 left"]), ("b", GAPS, ["p1 right", "p2 left"]))
    clip_of = torch.tensor([0, 2, 1, 3])
    with pytest.raises(ValueError, match="--turn"):
        PairMeasures(kin, motion, clip_of, turn=(0.2, 0.4))
    assert len(PairMeasures(kin, motion, clip_of).results()) == 2


class Playback:
    """A two-robot scene for the evaluation loop: its robots play the reference back, but for ``change(S, k)``, which moves them in
    place at their clips' frame k, and row i falls in the step ``falls[i]``, alone, as in PairedTrackingSim: its partner goes on."""

    def __init__(self, motion, clip_of, change, falls: dict[int, int]):
        n = len(clip_of)
        self.motion, self.instance_clip, self.change, self.falls = motion, clip_of, change, falls
        self.device, self.grip, self.alpha = "cpu", None, torch.ones(29)
        self.a_prev, self.xi = torch.zeros(n, 29), torch.zeros(n, 33)
        self.done_eval, self.failed_eval = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)

    def reset(self, ids, frames):
        self.f, self.t = frames.clone(), 0

    def state(self):
        S = tuple(x.clone() for x in ref_state(self.motion, self.f))
        self.change(S, self.f - self.motion.clip_start[self.instance_clip])
        return S

    def step(self, a, S):
        f, self.f = self.f, self.f + 1
        fallen = torch.tensor([self.falls.get(i) == self.t for i in range(len(f))])
        self.t += 1
        self.failed_eval |= fallen & ~self.done_eval
        self.done_eval |= fallen | (self.f >= self.motion.clip_end[self.instance_clip])
        zero = torch.zeros(len(f))
        return {"s1": flatten_state(self.state()), "f": f, "r": zero, "terms": {k: zero for k in ("track", "action_rate", "joint_limit")}}


def test_evaluation_gives_each_pairs_measures(tmp_path, kin, surf500):
    """evaluate() itself, on a scene that plays three hold pairs back (Playback): each pair's results are its own, from its
    robots' poses after every step and that step's reference frame, and the run's results are the pairs' means.
    a: side 2 stands 0.1 m farther off in the frames 5 to 9 and from 20 on, 15 of the 29 counted ones, so that a step's lag
    would show in the held frames (1 to 4 and 15 to 19) and in the median offset error, 0.1 m; its MPJPE is 0.1 m in those 15
    steps, and 0 relative to the root.
    b: side 1 lifts a leg, its hip bent by 0.5 rad: held throughout, in place, and both MPJPEs half of that robot's own.
    c: side 1 falls alone in the step to frame 6 and lies 1 m away from frame 7 on: the pair fails, only the 6 hold frames up to
    its fall are held, and neither the offset error nor the MPJPE counts a step after it."""
    from ndm_gym.evaluate import evaluate
    from ndm_gym.policies.tracking_policy import TrackingPolicy
    from ndm_gym.tasks.tracking import MDP, OBS_DIM

    motion = measure_motion(tmp_path, kin, surf500, *((name, GAPS, ["p1 right", "p2 left"]) for name in "abc"))
    hip = g1.G1_JOINT_NAMES.index("left_hip_pitch_joint")

    def change(S, k):
        S[0][3, 0] += 0.1 * (5 <= k[3] < 10 or k[3] >= 20)  # a's side 2, away from side 1: facing_clip's partners face along x
        S[4][1, hip] += 0.5  # b's side 1
        S[0][2, 0] -= 1.0 * (k[2] >= 7)  # c's side 1

    clip_of = torch.tensor([0, 2, 4, 1, 3, 5])
    ck = {"args": {"algo": "supertrack", "goal_frames": 10, "hist": 10, "amp": "none"}, "pi": TrackingPolicy(OBS_DIM, 730, hist=10).state_dict()}
    mdp = MDP(kin, motion, torch.tensor(g1.default_joint_pos_list()))
    res = evaluate(Playback(motion, clip_of, change, falls={2: 5}), kin, motion, mdp, ck)
    a, b, c = (res["pairs"][name] for name in "abc")
    assert [(p["success"], p["failed"]) for p in (a, b, c)] == [(True, []), (True, []), (False, ["c_p1"])]
    assert [(p["held_frames"], p["hold_frames"], p["hold_share"]) for p in (a, b, c)] == [(9, 19, 0.4737), (19, 19, 1.0), (6, 19, 0.3158)]
    assert [p["offset_err"] for p in (a, b, c)] == pytest.approx([0.1, 0.0, 0.0], abs=1e-5)
    S = tuple(x.clone() for x in ref_state(motion, motion.clip_start[[2]]))
    S[4][0, hip] += 0.5
    bent = float((kin.forward(*S)[0] - motion.body_p[motion.clip_start[[2]]]).norm(dim=-1).mean())
    assert bent > 0.02 and [p["mpjpe_g"] for p in (a, b, c)] == pytest.approx([0.5 * 0.1 * 15 / 29, 0.5 * bent, 0.0], abs=2e-5)
    assert [p["mpjpe_l"] for p in (a, b, c)] == pytest.approx([0.0, 0.5 * bent, 0.0], abs=2e-5)
    for k in ("hold_share", "offset_err"):
        assert res[k] == pytest.approx((a[k] + b[k] + c[k]) / 3), k
    assert res["pair_success"] == pytest.approx(2 / 3) and (res["n_failed"], res["failed"]) == (1, ["c_p1"])


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
def test_measures_in_evaluation(tmp_path):
    """The measures in ndm_gym.evaluate (--paired): a SuperTrack run on the hold pair as test_grip's, evaluated with --grip
    and --turn 1.0 3.0 twice: each pair's counts and shares agree, the grip's among them (a run without the grip has none:
    test_shared_state_trains_and_evaluates), and the all-checkpoint mode's (also with --turn) eval.json holds the means of its
    evaluations. The same checkpoint evaluated without --grip is refused, a non-zero exit that says to add it."""
    from test_paired_systems import SYSTEMS

    pair, log = tmp_path / "pair", tmp_path / "run"
    write_hold_pair(pair, T=300, window=(10, 290))
    clips = ["--motions", "interhuman", "--motion_dir", str(pair)]
    run("-m", "ndm_gym.train", "--algo", "supertrack", *clips, "--paired", "--grip", "--num_envs", "64", "--pi_batch", "256", "--wm_batch", "256",
        "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "1", "--ckpt_every", "4", *SYSTEMS, "--iterations", "8",
        "--log_dir", str(log))  # fmt: skip
    ckpt = str(log / "ckpt_000008.pt")
    out = tmp_path / "eval.json"
    run("-m", "ndm_gym.evaluate", "--run_dir", str(log), "--ckpt", ckpt, *clips, "--paired", "--grip", "--turn", "1.0", "3.0", "--repeats", "2",
        "--out_json", str(out))  # fmt: skip
    results = json.load(open(out))
    assert len(results) == 2
    for res in results:
        p = res["pairs"]["hold"]
        assert p["held_hands"] == ["p1 right", "p2 left"] and p["hold_frames"] == 299 and p["turn_frames"] == 100, p
        assert 0 <= p["held_frames"] <= 299 and 0 <= p["held_turn_frames"] <= p["held_frames"], p
        assert p["hold_share"] == round(p["held_frames"] / 299, 4) and res["hold_share"] == p["hold_share"], p
        assert np.isfinite(p["offset_err"]) and p["offset_err"] >= 0 and np.isfinite(p["mpjpe_l"]), p
        assert p["gripped_frames"] <= 299 and p["grip_share"] == round(p["gripped_frames"] / 299, 4) and p["grip_releases"] >= 0, p
        for k in ("grip_force_median", "grip_force_p99"):
            assert (p[k] is None) == (p["gripped_frames"] == 0), (k, p)
    r = subprocess.run([sys.executable, "-m", "ndm_gym.evaluate", "--run_dir", str(log), "--ckpt", ckpt, *clips, "--paired"], cwd=REPO,
                       capture_output=True, text=True, timeout=1800)  # fmt: skip
    assert r.returncode != 0 and "trained with the grip; evaluate it with --paired --grip" in r.stderr, (r.returncode, r.stderr[-1500:])
    run("-m", "ndm_gym.evaluate", "--run_dir", str(log), *clips, "--paired", "--grip", "--turn", "1.0", "3.0", "--repeats", "2")
    mean = json.load(open(log / "ckpt_000008_eval.json"))
    assert len(mean["repeats"]) == 2 and all(r["pairs"]["hold"]["hold_frames"] == 299 for r in mean["repeats"])
    assert abs(mean["hold_share"] - sum(r["hold_share"] for r in mean["repeats"]) / 2) < 1e-9
    assert all(r["pairs"]["hold"]["turn_frames"] == 100 for r in mean["repeats"])
    assert abs(mean["hold_share_turn"] - sum(r["hold_share_turn"] for r in mean["repeats"]) / 2) < 1e-9
