"""tools/join_hands.py, the partner dance's reference pass: the hold windows and the held pair on made-up gaps, the
least squares step at a joint's range, the cut on a made-up clip, the joining of the held hands on two G1s facing each
other (the G1's MJCF, data/), and the tool, whose clip ndm_gym.motion.sources.interhuman reads. CPU, numpy and MuJoCo
only (the reader's check imports torch)."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import join_hands as jh  # noqa: E402
import pair_hand_gap as phg  # noqa: E402

POINTS = 50  # vertices per mesh: coarse, for speed (the tools' default is 500)
FPS = 50.0
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz
FACING = np.array([0.0, 0.0, 0.0, 1.0])  # turned 180 degrees about the vertical
HEIGHT = 0.8  # m, the pelvis's height
HELD = phg.HAND_PAIRS.index((1, 0))  # p1's right hand and p2's left
# the held hands' gap, frame by frame: held at 3 cm, parted for 0.32 s (to 8 cm), held again, then let go to 20 cm
GAPS = np.array([0.03] * 30 + [0.04, 0.055, 0.065, 0.075] + [0.08] * 10 + [0.075, 0.065, 0.055, 0.04] + [0.03] * 40
                + [0.04, 0.06, 0.09, 0.12, 0.15, 0.18] + [0.2] * 40)  # fmt: skip
WINDOW = (0, 89)  # frames 0-30 and 47-88 within 5 cm, the 16-frame parting bridged


@pytest.fixture(scope="module")
def surf():
    return phg.Surface(phg.MJCF, POINTS)


def runs(*spec) -> np.ndarray:
    """A hold mask from (value, frames) runs."""
    return np.concatenate([np.full(n, bool(v)) for v, n in spec])


def test_windows_bridge_and_drop():
    """At 50 fps: runs of hold frames joined across a parting of 35 frames (0.70 s) but not 36; windows of 24 frames (0.48 s)
    dropped and of 25 (0.50 s) kept, also after joining; partings at the clip's ends stay outside."""

    def w(hold):
        return jh.hold_windows(hold, FPS, 0.7, 0.5)

    assert w(runs((1, 30), (0, 35), (1, 30))) == [(0, 95)]
    assert w(runs((1, 30), (0, 36), (1, 30))) == [(0, 30), (66, 96)]
    assert w(runs((0, 5), (1, 24), (0, 40), (1, 25), (0, 3))) == [(69, 94)]
    assert w(runs((0, 10), (1, 10), (0, 20), (1, 10), (0, 10))) == [(10, 50)]
    assert w(np.zeros(50, bool)) == [] and w(np.ones(50, bool)) == [(0, 50)]


def test_held_pair():
    """The pair of hands within --near in the most frames; between pairs near as often, the lower median gap."""
    g = np.full((10, 4), 0.2)
    g[:6, 2] = 0.01
    g[:7, 1] = 0.04
    assert jh.held_pair(g, 0.05) == 1
    g[:7, 3] = 0.03
    assert jh.held_pair(g, 0.05) == 3


def test_step_holds_a_joint_at_its_range():
    """A step that would carry a joint past its range stops it there and moves the others for the rest, so that the point
    still moves as asked (to the damping's precision); clamping the free step afterwards would fall short. An arm whose
    joints are all at their ranges does not move."""
    rng = np.random.default_rng(4)
    J = rng.normal(size=(3, 7)) * 0.3
    err = np.array([0.02, -0.01, 0.015])
    q, lo, hi = np.zeros(7), np.full(7, -1.0), np.full(7, 1.0)
    free = jh.step(J, err, q, lo, hi)
    k = int(np.argmax(free))
    assert free[k] > 0.01 and np.linalg.norm(J @ free - err) < 0.01 * np.linalg.norm(err)
    hi[k] = 0.0  # joint k at its upper bound, which the free step would pass
    held = jh.step(J, err, q, lo, hi)
    assert held[k] == 0.0 and (held >= lo).all() and (held <= hi).all()
    assert np.linalg.norm(J @ held - err) < 0.02 * np.linalg.norm(err)
    assert np.linalg.norm(J @ np.clip(free, lo, hi) - err) > 10 * np.linalg.norm(J @ held - err)
    assert np.array_equal(jh.step(J, err, q, q, q), q)


def test_cut():
    """Frames [3, 9) of a made-up clip, moved so that the pair's pelvis midpoint is at x = y = 0 on the first frame; heights,
    the pair's relative positions, orientations and joints are kept, and the record says what was cut."""
    rng = np.random.default_rng(0)
    T = 12
    d = {"root_p": rng.normal(size=(T, 2, 3)).astype(np.float32), "root_quat": rng.normal(size=(T, 2, 4)).astype(np.float32),
         "dof": rng.normal(size=(T, 2, 29)).astype(np.float32), "dof_names": np.array([f"j{i}" for i in range(29)]),
         "fps": np.array(FPS), "record": {"source": "made up", "frames": T}}  # fmt: skip
    c = jh.cut(d, 3, 9, "pair_0001.npz")
    assert c["root_p"].shape == (6, 2, 3) and np.allclose(c["root_p"][0, :, :2].mean(0), 0.0, atol=1e-6)
    assert np.array_equal(c["root_p"][..., 2], d["root_p"][3:9, :, 2])
    assert np.allclose(c["root_p"][:, 1] - c["root_p"][:, 0], d["root_p"][3:9, 1] - d["root_p"][3:9, 0], atol=1e-6)
    assert np.array_equal(c["root_quat"], d["root_quat"][3:9]) and np.array_equal(c["dof"], d["dof"][3:9])
    rec, trim = c["record"], c["record"]["trim"]
    assert rec["frames"] == 6 and rec["source"] == "made up" and d["record"]["frames"] == T
    assert {k: trim[k] for k in ("of", "from_frame", "to_frame", "from_s", "to_s")} == {
        "of": "pair_0001.npz", "from_frame": 3, "to_frame": 9, "from_s": 0.06, "to_s": 0.18}  # fmt: skip
    assert np.allclose(trim["xy_shift_m"], -d["root_p"][3, :, :2].mean(0), atol=1e-6)


def raised(surf, side: int) -> np.ndarray:
    """Joint positions in the MJCF's order with hand ``side``'s arm raised 0.8 rad at the shoulder, to whichever side puts
    the hand ahead of the robot."""
    names = list(surf.qadr)
    best = None
    for sign in (1.0, -1.0):
        q = np.zeros(len(names))
        q[names.index(f"{phg.SIDES[side]}_shoulder_pitch_joint")] = sign * 0.8
        _, C = surf.place(np.zeros(3), UPRIGHT, q, surf.model_order)
        if best is None or C[side][0] > best[0]:
            best = (C[side][0], q)
    return best[1]


def held_gap(surf, distance: float, q1, q2) -> float:
    """p1 at the origin facing +x, p2 ``distance`` m ahead facing it: the gap between p1's right hand and p2's left."""
    V1, C1 = surf.place(np.array([0.0, 0.0, HEIGHT]), UPRIGHT, q1, surf.model_order)
    V2, _ = surf.place(np.array([distance, 0.0, HEIGHT]), FACING, q2, surf.model_order)
    return phg.gap(V1[surf.hand[1]], C1[1], surf.radius[1], V2[surf.hand[0]])[0]


def facing_clip(surf, gaps) -> dict:
    """Two G1s facing each other, p1's right arm and p2's left raised ahead, each frame at the distance (by bisection, past
    the one where the hands' centres meet) that gives the held hands the gap wanted. The joints in the MJCF's order."""
    names = list(surf.qadr)
    q1, q2 = raised(surf, 1), raised(surf, 0)
    _, C1 = surf.place(np.array([0.0, 0.0, HEIGHT]), UPRIGHT, q1, surf.model_order)
    _, C2 = surf.place(np.array([0.0, 0.0, HEIGHT]), FACING, q2, surf.model_order)
    meet = float(C1[1][0] - C2[0][0])
    distance = {}
    for g in sorted(set(np.round(gaps, 6))):
        lo, hi = meet, meet + 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if held_gap(surf, mid, q1, q2) < g else (lo, mid)
        distance[g] = hi
    T = len(gaps)
    root_p = np.zeros((T, 2, 3), np.float32)
    root_p[..., 2] = HEIGHT
    root_p[:, 1, 0] = [distance[g] for g in np.round(gaps, 6)]
    return {"root_p": root_p, "root_quat": np.broadcast_to(np.stack((UPRIGHT, FACING)), (T, 2, 4)).astype(np.float32),
            "dof": np.stack([np.tile(q1, (T, 1)), np.tile(q2, (T, 1))], 1).astype(np.float32), "dof_names": np.array(names),
            "fps": np.array(FPS), "record": {"source": "made up"}}  # fmt: skip


@pytest.fixture(scope="module")
def clip(surf):
    return facing_clip(surf, GAPS)


def arm_columns(names: list[str], side: str) -> list[int]:
    return [names.index(f"{side}_{j}_joint") for j in jh.ARM]


def test_join(surf, clip):
    """The held pair is p1's right hand and p2's left, in one window across the parting. After joining, the hands are within
    --contact (to the points' resolution) throughout it; only p1's right arm and p2's left arm move; past the window, the
    edge frame's offsets fade to zero over the ramp, and later frames are the input's; every joint stays in its range."""
    d = clip
    names = list(d["dof_names"])
    adr = surf.addresses(names, "the made-up clip")
    gaps = jh.hand_gaps(surf, d, adr)
    assert jh.held_pair(gaps, 0.05) == HELD
    assert jh.hold_windows(gaps[:, HELD] < 0.05, FPS, 0.7, 0.5) == [WINDOW]
    dof, after = jh.join(surf, d, adr, HELD, [WINDOW], 0.01, 0.2)
    assert len(after) == WINDOW[1] and max(after) <= 0.013
    new = jh.hand_gaps(surf, {**d, "dof": dof}, adr)[:, HELD]
    assert (new[: WINDOW[1]] <= 0.013).all() and (new[: WINDOW[1]] < gaps[: WINDOW[1], HELD] + 1e-9).all()

    moved = [(0, arm_columns(names, "right")), (1, arm_columns(names, "left"))]
    for r, cols in moved:
        still = [i for i in range(len(names)) if i not in cols]
        assert np.array_equal(dof[:, r, still], d["dof"][:, r, still])
        assert np.abs(dof[: WINDOW[1], r, cols] - d["dof"][: WINDOW[1], r, cols]).max() > 0.01
    R = 10  # 0.2 s at 50 fps
    assert np.array_equal(dof[WINDOW[1] + R :], d["dof"][WINDOW[1] + R :])
    edge = dof[WINDOW[1] - 1] - d["dof"][WINDOW[1] - 1]
    for k in range(1, R + 1):
        w = 0.5 * (1 + np.cos(np.pi * k / (R + 1)))
        assert np.allclose(dof[WINDOW[1] - 1 + k] - d["dof"][WINDOW[1] - 1 + k], w * edge, atol=1e-6)

    lo, hi = surf.m.jnt_range[[surf.m.joint(n).id for n in names]].T
    assert (dof >= lo - 1e-9).all() and (dof <= hi + 1e-9).all()


def test_join_stops_at_the_ranges(surf, monkeypatch):
    """With the held arms' ranges pinned to their current positions, nothing moves and the gap left is reported."""
    d = facing_clip(surf, np.full(30, 0.04))
    names = list(d["dof_names"])
    adr = surf.addresses(names, "the made-up clip")
    real = jh.arm

    def pinned(surf, side, names):
        cols, dofs, _, _ = real(surf, side, names)
        q = d["dof"][0, 0 if side == 1 else 1, cols].astype(np.float64)
        return cols, dofs, q, q

    monkeypatch.setattr(jh, "arm", pinned)
    dof, after = jh.join(surf, d, adr, HELD, [(0, 30)], 0.01, 0.2)
    assert np.array_equal(dof, d["dof"]) and min(after) > 0.035


def test_join_carries_a_change_no_nearer_than_the_clip(surf):
    """Inside a window, a frame starts from the last joined frame's change, faded by the ramp's cosine. Where the clip's
    own gap closes faster than that (here from 3 cm to 1.5 cm for a frame, then 0.5 cm), the carried change is scaled
    down, keeping its direction, so that the hands come no nearer than the clip has them, nor than --contact: to 1 cm
    at 1.5 cm, and none of it at 0.5 cm. Carried whole, it would push the hands into each other."""
    d = facing_clip(surf, np.array([0.03] * 20 + [0.015] + [0.005] * 29))
    names = list(d["dof_names"])
    adr = surf.addresses(names, "the made-up clip")
    dof, after = jh.join(surf, d, adr, HELD, [(0, 50)], 0.01, 0.2)
    cols = [(0, arm_columns(names, "right")), (1, arm_columns(names, "left"))]
    change = np.concatenate([dof[:, r, c].astype(np.float64) - d["dof"][:, r, c] for r, c in cols], 1)
    assert np.abs(change[19]).max() > 0.01  # the last frame at 3 cm, brought to 1 cm
    assert abs(after[19] - 0.01) <= 1e-4 and abs(after[20] - 0.01) <= 1e-4  # 1.5 cm brought to 1 cm, not past it
    share = float(change[20] @ change[19] / (change[19] @ change[19]))
    assert 0.05 < share < 0.98 and np.allclose(change[20], share * change[19], atol=1e-6)  # frame 19's change, scaled down
    assert np.array_equal(dof[21:], d["dof"][21:])  # at 0.5 cm, any of it would bring the hands nearer than the clip


def write(path, d: dict) -> None:
    np.savez(path, **{k: v for k, v in d.items() if k != "record"}, record=np.array(json.dumps(d["record"])))


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["join_hands.py", *argv])
    jh.main()


def test_tool(surf, clip, tmp_path, monkeypatch):
    """The tool writes a clip of the same arrays, roots as they were, and the record (also as <out>.json) with the held pair,
    the window and the gaps before and after; ndm_gym's two-person reader loads it, the windows in its clips' meta."""
    src, out = tmp_path / "pair_0001.npz", tmp_path / "hold" / "pair_0001.npz"
    write(src, clip)
    run(monkeypatch, str(src), "--out", str(out), "--points", str(POINTS))
    with np.load(out) as f:
        assert sorted(f.files) == sorted(jh.ARRAYS)
        assert np.array_equal(f["root_p"], clip["root_p"]) and f["dof"].dtype == np.float32
        rec = json.loads(str(f["record"]))
    hold = rec["hold"]
    assert hold["pair"] == ["p1 right", "p2 left"] and hold["windows"] == [list(WINDOW)]
    assert hold["gap_in_windows_m"]["before"]["max"] > 0.07 and hold["gap_in_windows_m"]["after"]["max"] <= 0.013
    assert rec["source"] == "made up" and "trim" not in rec
    with open(str(out) + ".json") as f:
        assert json.load(f) == rec

    pytest.importorskip("torch")
    from ndm_gym.motion.sources.interhuman import load_pair

    clips = load_pair(str(out))
    assert [c.name for c in clips] == ["pair_0001_p1", "pair_0001_p2"] and clips[1].meta["hold"]["windows"] == [list(WINDOW)]


def test_tool_refusals(surf, tmp_path, monkeypatch):
    """Settings out of range, --frames outside the clip, --out the input, a clip whose hands never stay together long enough
    (also after a cut), a clip lacking one of the G1's joints and a file of other arrays are refused, not written."""
    src, out = tmp_path / "pair_0001.npz", str(tmp_path / "out.npz")
    write(src, facing_clip(surf, np.full(40, 0.03)))
    for bad in (["--contact", "0.05"], ["--near", str(phg.FAR)], ["--contact", "0"], ["--bridge", "-1"], ["--min_window", "-1"],
                ["--ramp", "-0.1"], ["--points", "0"], ["--frames", "5", "5"], ["--frames", "0", "41"]):  # fmt: skip
        with pytest.raises(SystemExit):
            run(monkeypatch, str(src), "--out", out, "--points", str(POINTS), *bad)
    with pytest.raises(SystemExit):
        run(monkeypatch, str(src), "--out", str(src))
    with pytest.raises(ValueError, match="no hold window"):
        run(monkeypatch, str(src), "--out", out, "--points", str(POINTS), "--frames", "0", "20")  # 0.4 s held
    far = tmp_path / "far.npz"
    write(far, facing_clip(surf, np.full(40, 0.2)))
    with pytest.raises(ValueError, match="no hold window"):
        run(monkeypatch, str(far), "--out", out, "--points", str(POINTS))
    lacking = facing_clip(surf, np.full(40, 0.03))
    write(src, {**lacking, "dof": lacking["dof"][..., 1:], "dof_names": lacking["dof_names"][1:]})
    with pytest.raises(ValueError, match=r"lacks the MJCF's joints \['left_hip_pitch_joint'\]"):
        run(monkeypatch, str(src), "--out", out, "--points", str(POINTS))
    other = tmp_path / "other.npz"
    np.savez(other, x=np.zeros(3))
    with pytest.raises(ValueError, match="expected a retargeted two-person clip"):
        run(monkeypatch, str(other), "--out", out)
    assert not os.path.exists(out)
