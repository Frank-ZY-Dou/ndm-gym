"""tools/pair_hand_gap.py: the least distance between two point sets and its bound, on made-up points; the G1's hands and the
gaps between two G1s' hands and bodies, on the G1's MJCF (data/, scripts/setup.sh); the report's spans and shares; and the
tool on a retargeted two-person clip and on a recorded two-robot evaluation, both written here. CPU, numpy and MuJoCo, and
ndm_gym (torch) for a recording's joint order."""

import csv
import json
import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import pair_hand_gap as phg  # noqa: E402

POINTS = 50  # vertices per mesh: coarse, for speed (the tool's default is 500)
UPRIGHT = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz
FACING = np.array([0.0, 0.0, 0.0, 1.0])  # turned 180 degrees about the vertical
HEIGHT = 0.8  # m, the pelvis's height: only the robots' placement relative to each other matters


@pytest.fixture(scope="module")
def surf():
    return phg.Surface(phg.MJCF, POINTS)


def brute(A: np.ndarray, B: np.ndarray) -> tuple[float, int]:
    """The least distance between two point sets, every pair compared, and the index of B's point at it."""
    d = np.linalg.norm(A[:, None] - B[None], axis=-1)
    i, k = np.unravel_index(d.argmin(), d.shape)
    return float(d[i, k]), int(k)


def hinge_ranges(m) -> tuple[np.ndarray, np.ndarray]:
    """The hinges' ranges, in the order ``Surface.place`` takes the joint positions with ``model_order``."""
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    return m.jnt_range[hinges, 0], m.jnt_range[hinges, 1]


def pair_at(surf, distance: float, q1=None, q2=None) -> list:
    """p1 at the origin facing +x, p2 ``distance`` m ahead of it facing p1, in the joint positions given (zeros otherwise)."""
    z = np.zeros(len(surf.model_order))
    return [surf.place(np.array([0.0, 0.0, HEIGHT]), UPRIGHT, z if q1 is None else q1, surf.model_order),
            surf.place(np.array([distance, 0.0, HEIGHT]), FACING, z if q2 is None else q2, surf.model_order)]  # fmt: skip


def meeting_distance(surf) -> float:
    """The distance between the robots at which, in the zero pose, p2's left hand's centre is on p1's right hand's."""
    (_, (_, p1_right)), (_, (p2_left, _)) = pair_at(surf, 0.0)
    return float(p1_right[0] - p2_left[0])


def run_tool(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["pair_hand_gap.py", *argv])
    phg.main()


def read_csv(path) -> dict[str, list[dict]]:
    tables = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tables.setdefault(r["table"], []).append(r)
    return tables


def same_row(row: dict, gaps: dict) -> bool:
    """A CSV row (gaps in m to 5 decimals, nearest bodies by name) against ``measure``'s gaps for the same frame."""
    return all(abs(float(row[k]) - v) <= 6e-6 if isinstance(v, float) else row[k] == v for k, v in gaps.items())


def test_gap_is_the_least_distance_or_its_bound():
    """Random point clouds at random offsets. Where A's centre is within FAR plus A's radius of B, the gap is the least
    distance over every pair of points, at the B point it gives, though only B's points near A's centre are compared.
    Beyond, it is the lower bound: the distance from A's centre to B's nearest point less A's radius, at that point."""
    rng = np.random.default_rng(0)
    resolved = bounded = 0
    for _ in range(300):
        ca = rng.uniform(-1.0, 1.0, 3)
        A = ca + rng.uniform(-1.0, 1.0, (40, 3)) * rng.uniform(0.01, 0.08)
        ra = float(np.linalg.norm(A - ca, axis=1).max())
        towards = rng.normal(size=3)
        B = ca + towards / np.linalg.norm(towards) * rng.uniform(0.0, 0.8) + rng.uniform(-1.0, 1.0, (300, 3)) * rng.uniform(0.01, 0.2)
        g, k = phg.gap(A, ca, ra, B)
        true, _ = brute(A, B)
        dc = np.linalg.norm(B - ca, axis=1)
        if dc.min() - ra > phg.FAR:
            bounded += 1
            assert k == int(dc.argmin()) and g == pytest.approx(dc.min() - ra, abs=1e-12) and g <= true
        else:
            resolved += 1
            assert g == pytest.approx(true, abs=1e-9)
            assert np.linalg.norm(A - B[k], axis=1).min() == pytest.approx(true, abs=1e-9)
    assert resolved > 50 and bounded > 50


def test_surface_hands(surf):
    """Each hand is its wrist yaw link and the rubber hand below it, the left at +y in the robot's frame and the right
    mirroring it. In any pose a hand's points stay within its radius of its centre, the bound the gaps rely on; the root
    moves every point rigidly, and an elbow moves its own hand only."""
    m = surf.m
    assert [{m.body(int(b)).name for b in surf.body[h]} for h in surf.hand] == [
        {"left_wrist_yaw_link", "left_rubber_hand"},
        {"right_wrist_yaw_link", "right_rubber_hand"},
    ]
    assert not set(surf.hand[0]) & set(surf.hand[1])
    _, (left, right) = surf.place(np.zeros(3), UPRIGHT, np.zeros(29), surf.model_order)
    assert left[1] > 0.1 and right[1] < -0.1 and np.allclose(left * [1, -1, 1], right, atol=0.005)

    lo, hi = hinge_ranges(m)
    rng = np.random.default_rng(1)
    for _ in range(5):
        quat = rng.normal(size=4)
        V, C = surf.place(rng.uniform(-1.0, 1.0, 3), quat / np.linalg.norm(quat), rng.uniform(lo, hi), surf.model_order)
        for s in range(2):
            assert np.linalg.norm(V[surf.hand[s]] - C[s], axis=1).max() <= surf.radius[s] + 1e-9

    q = rng.uniform(lo, hi)
    V0, C0 = surf.place(np.zeros(3), UPRIGHT, q, surf.model_order)
    t, yaw = np.array([0.3, -0.2, 0.5]), 0.7
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    V1, C1 = surf.place(t, [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], q, surf.model_order)
    assert np.allclose(V1, V0 @ R.T + t, atol=1e-9) and all(np.allclose(c1, R @ c0 + t, atol=1e-9) for c0, c1 in zip(C0, C1))

    bent = q.copy()
    bent[list(surf.qadr).index("left_elbow_joint")] += 0.3
    V2, _ = surf.place(np.zeros(3), UPRIGHT, bent, surf.model_order)
    assert np.array_equal(V2[surf.hand[1]], V0[surf.hand[1]]) and np.abs(V2[surf.hand[0]] - V0[surf.hand[0]]).max() > 0.01


def test_measure_is_the_least_distance(surf):
    """Two G1s facing each other, in the zero pose and in random poses, at distances where hands meet, nearly meet and are
    far apart. Each pair of hands' gap is the least distance between their points, or past FAR its lower bound. Each
    hand's gap to the partner is the least distance to any of the partner's points, at a point of the body it names (past
    FAR, the body nearest the hand's centre)."""
    m = surf.m
    lo, hi = hinge_ranges(m)
    rng = np.random.default_rng(2)
    resolved = bounded = 0

    def check(A, c, r, B, g):
        nonlocal resolved, bounded
        true, _ = brute(A, B)
        dc = np.linalg.norm(B - c, axis=1)
        if dc.min() - r > phg.FAR:
            bounded += 1
            assert g == pytest.approx(dc.min() - r, abs=1e-12) and g <= true
            return int(dc.argmin())
        resolved += 1
        assert g == pytest.approx(true, abs=1e-9)
        return None

    for distance, scale in ((d, s) for d in (0.45, 0.55, 0.65, 0.8, 1.2, 2.0) for s in (0.0, 0.3)):
        poses = pair_at(surf, distance, scale * rng.uniform(lo, hi), scale * rng.uniform(lo, hi))
        out = phg.measure(surf, poses)
        (V1, C1), (V2, C2) = poses
        for a, b in phg.HAND_PAIRS:
            check(V1[surf.hand[a]], C1[a], surf.radius[a], V2[surf.hand[b]], out[f"p1 {phg.SIDES[a]} - p2 {phg.SIDES[b]}"])
        for r, (Vr, Cr, Vo) in enumerate(((V1, C1, V2), (V2, C2, V1))):
            for s, side in enumerate(phg.SIDES):
                g, body = out[f"p{r + 1} {side}"], out[f"p{r + 1} {side} body"]
                nearest = check(Vr[surf.hand[s]], Cr[s], surf.radius[s], Vo, g)
                if nearest is None:
                    on_body = surf.body == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
                    assert brute(Vr[surf.hand[s]], Vo[on_body])[0] == pytest.approx(g, abs=1e-9)
                else:
                    assert body == m.body(int(surf.body[nearest])).name
    assert resolved > 10 and bounded > 10, (resolved, bounded)


def test_hands_meet_and_part(surf):
    """Two G1s in the zero pose facing each other, p2's left hand's centre on p1's right hand's: those hands touch, as do
    p1's left and p2's right, the same by symmetry, while the hands across from each other are about 20 cm apart. Moved
    apart along the line between the robots, the gap grows, by no more than the robots moved."""
    base = meeting_distance(surf)
    out = phg.measure(surf, pair_at(surf, base))
    assert out["p1 right - p2 left"] < 0.01 and out["p1 left - p2 right"] == pytest.approx(out["p1 right - p2 left"], abs=1e-9)
    assert 0.15 < out["p1 left - p2 left"] < 0.3 and 0.15 < out["p1 right - p2 right"] < 0.3
    steps = (0.2, 0.25, 0.3)
    gaps = [phg.measure(surf, pair_at(surf, base + x))["p1 right - p2 left"] for x in steps]
    assert all(0 < b - a <= 0.05 + 1e-9 for a, b in zip(gaps, gaps[1:])) and gaps[-1] < phg.FAR


def test_report_spans_and_shares():
    """The spans under --near of at least --min_span, with their median gap in cm, and the least, 10th-percentile and
    median gap with the shares of frames under --touch and --near."""
    a = type("Args", (), {"touch": 0.02, "near": 0.05, "min_span": 0.5})()
    g = np.array([0.01] * 30 + [0.1] * 10 + [0.03] * 5 + [0.1] * 2 + [0.04] * 4)  # at 10 fps: 3 s, then 0.5 s, then 0.4 s
    assert phg.spans(g, a, 10.0) == "0.0-3.0 s (1.0), 4.0-4.5 s (3.0)"
    assert phg.spans(np.full(4, 0.1), a, 10.0) == "none"
    assert phg.stats(np.array([0.01, 0.01, 0.03, 0.1]), a) == "  1.0 /   1.0 /   2.0;   50% /  75%"


def write_clip(path, surf, distances, permute: bool) -> list[np.ndarray]:
    """A retargeted two-person clip, the robots facing each other at each frame's distance, p1's left elbow bending as they
    part; ``permute``: its joints stored in reversed order (dof_names says so). Returns each frame's joint positions."""
    names = list(surf.qadr)
    T = len(distances)
    q = np.zeros((T, 2, len(names)))
    q[:, 0, names.index("left_elbow_joint")] = np.linspace(0.0, 0.5, T)
    root_p = np.zeros((T, 2, 3))
    root_p[:, :, 2] = HEIGHT
    root_p[:, 1, 0] = distances
    order = list(range(len(names)))[::-1] if permute else list(range(len(names)))
    record = {"source": "synthetic", "annotation": ["two people hold hands", "they step apart"]}
    np.savez(path, root_p=root_p, root_quat=np.broadcast_to(np.stack((UPRIGHT, FACING)), (T, 2, 4)), dof=q[..., order],
             dof_names=np.array([names[i] for i in order]), fps=np.array(30.0), record=np.array(json.dumps(record)))  # fmt: skip
    return [q[t] for t in range(T)]


def test_tool_on_a_clip(surf, tmp_path, monkeypatch, capsys):
    """A retargeted clip, its joints stored out of the G1's order: one table of every frame, at the clip's frame rate, the
    gaps those of the poses in the G1's order; the clip's annotation is printed."""
    base = meeting_distance(surf)
    distances = base + np.array([0.0, 0.05, 0.1, 0.2, 0.3])
    path, out = tmp_path / "pair_0001.npz", tmp_path / "gaps.csv"
    q = write_clip(path, surf, distances, permute=True)
    run_tool(monkeypatch, str(path), "--points", str(POINTS), "--csv", str(out))
    assert "annotation: two people hold hands" in capsys.readouterr().out
    tables = read_csv(out)
    assert list(tables) == ["pair_0001"] and [r["frame"] for r in tables["pair_0001"]] == ["0", "1", "2", "3", "4"]
    assert [r["t_s"] for r in tables["pair_0001"]] == [f"{t / 30:.3f}" for t in range(5)]
    for row, d, qt in zip(tables["pair_0001"], distances, q):
        assert same_row(row, phg.measure(surf, pair_at(surf, d, qt[0], qt[1])))


def write_recording(path, surf, up_a: int, farther_b: float, down: int = 1) -> dict[str, list]:
    """A recorded two-robot evaluation of two pairs, a and b, as ``evaluate --record`` writes it: columns a_p1, b_p1, a_p2,
    b_p2, each following its own 6-frame clip of a reference library from the clip's first frame, for 4 steps. The rollout
    is the reference, except that one of a's robots, a_p2 (``down`` 0: a_p1), is up for its first ``up_a`` steps only and
    b_p2 stands ``farther_b`` m farther from b_p1 than the reference does. Returns each pair's reference poses per step,
    (root_p, quat, q) per robot."""
    names, L, T = ["a_p1", "b_p1", "a_p2", "b_p2"], 6, 4
    nq = len(surf.model_order)
    base = meeting_distance(surf)
    ref_p, ref_R, ref_q = np.zeros((4 * L, 3)), np.tile(np.eye(3), (4 * L, 1, 1)), np.zeros((4 * L, nq))
    ref_p[:, 2] = HEIGHT
    for c, gap0 in ((2, 0.0), (3, 0.1)):  # p2's clips: facing p1, stepping back 2 cm a frame
        ref_p[c * L : (c + 1) * L, 0] = base + gap0 + 0.02 * np.arange(L)
        ref_R[c * L : (c + 1) * L] = np.diag([-1.0, -1.0, 1.0])
    ref_q[0:L, list(surf.qadr).index("right_elbow_joint")] = np.linspace(0.0, 0.3, L)
    f = np.arange(T)[:, None] + L * np.arange(4)[None, :]
    root_p, q = ref_p[f].copy(), ref_q[f].copy()
    root_quat = np.where(np.arange(4)[None, :, None] >= 2, FACING, UPRIGHT) * np.ones((T, 4, 1))
    root_p[:, 3, 0] += farther_b
    alive = np.ones((T, 4), bool)
    alive[up_a:, 2 * down] = False
    np.savez_compressed(path, names=np.array(names), root_p=root_p, root_quat=root_quat, q=q, f=f, alive=alive,
                        ref_root_p=ref_p, ref_root_R=ref_R, ref_q=ref_q)  # fmt: skip
    quat = [UPRIGHT, UPRIGHT, FACING, FACING]
    return {pair: [[(ref_p[f[t, c]], quat[c], ref_q[f[t, c]]) for c in cols] for t in range(T)] for pair, cols in (("a", (0, 2)), ("b", (1, 3)))}


@pytest.mark.parametrize("down", [0, 1], ids=["side_1", "side_2"])
def test_tool_on_a_recording(surf, tmp_path, monkeypatch, down):
    """A recorded evaluation: per pair, sorted, the reference's table and the rollout's at 50 frames a second, over the
    steps before either robot is down (one of a's robots, either side's, its partner staying up); the reference measured at
    the frames each robot was following. Where the rollout is the reference, its gaps are the reference's; where p2 stands
    10 cm farther off, the held hands' gap is larger, by no more than that. --pair measures the pairs named, and refuses a
    pair not recorded."""
    path, out = tmp_path / "eval.npz", tmp_path / "gaps.csv"
    ref = write_recording(path, surf, up_a=3, farther_b=0.1, down=down)
    run_tool(monkeypatch, str(path), "--points", str(POINTS), "--csv", str(out))
    tables = read_csv(out)
    assert list(tables) == ["a, reference", "a, rollout", "b, reference", "b, rollout"]
    assert [len(tables[k]) for k in tables] == [3, 3, 4, 4]
    assert [r["t_s"] for r in tables["b, rollout"]] == [f"{t / 50:.3f}" for t in range(4)]
    for pair in ("a", "b"):
        for row, poses in zip(tables[f"{pair}, reference"], ref[pair]):
            assert same_row(row, phg.measure(surf, [surf.place(p, qt, q, surf.model_order) for p, qt, q in poses]))
    assert tables["a, rollout"] == [{**r, "table": "a, rollout"} for r in tables["a, reference"]]
    k = "p1 right - p2 left"
    assert all(0.01 < float(s[k]) - float(r[k]) <= 0.1 + 1e-5 for s, r in zip(tables["b, rollout"], tables["b, reference"]))

    run_tool(monkeypatch, str(path), "--points", str(POINTS), "--pair", "b", "--csv", str(out))
    assert list(read_csv(out)) == ["b, reference", "b, rollout"]
    with pytest.raises(ValueError, match="no two-person clip c"):
        run_tool(monkeypatch, str(path), "--points", str(POINTS), "--pair", "c")


def test_tool_refusals(surf, tmp_path, monkeypatch):
    """Settings out of range, --pair on a clip's file, a clip with joints the MJCF lacks, and a file of neither kind are
    refused, not measured some other way."""
    clip = tmp_path / "pair_0001.npz"
    write_clip(clip, surf, [meeting_distance(surf)], permute=False)
    for bad in (["--touch", "0.06"], ["--near", str(phg.FAR)], ["--touch", "0"], ["--points", "0"], ["--min_span", "-1"], ["--pair", "x"]):
        with pytest.raises(SystemExit):
            run_tool(monkeypatch, str(clip), *bad)
    with np.load(clip) as f:
        d = dict(f)
    d["dof_names"] = np.array(["wrist_twist_joint", *d["dof_names"][1:]])
    np.savez(clip, **d)
    with pytest.raises(ValueError, match=r"lacks the joints \['wrist_twist_joint'\]"):
        run_tool(monkeypatch, str(clip), "--points", str(POINTS))
    other = tmp_path / "other.npz"
    np.savez(other, x=np.zeros(3))
    with pytest.raises(ValueError, match="neither a retargeted two-person clip"):
        run_tool(monkeypatch, str(other), "--points", str(POINTS))


def test_addresses_by_name(surf):
    """A file's joints are placed by name: reversed names give the reversed addresses; a joint the MJCF lacks, and a joint
    of the MJCF's that the file lacks (it would stay at the MJCF's default), are refused."""
    names = list(surf.qadr)
    assert surf.addresses(names[::-1], "a file") == surf.model_order[::-1]
    with pytest.raises(ValueError, match=r"lacks the joints \['wrist_twist_joint'\] of a file"):
        surf.addresses(["wrist_twist_joint", *names], "a file")
    with pytest.raises(ValueError, match=r"a file lacks the MJCF's joints \['left_hip_pitch_joint'\]"):
        surf.addresses(names[1:], "a file")


def test_tool_refuses_a_clip_lacking_a_joint(surf, tmp_path, monkeypatch):
    """A clip without one of the G1's joints is refused rather than measured with that joint at the MJCF's default."""
    clip = tmp_path / "pair_0001.npz"
    write_clip(clip, surf, [meeting_distance(surf)], permute=False)
    with np.load(clip) as f:
        d = dict(f)
    np.savez(clip, **{**d, "dof": d["dof"][..., 1:], "dof_names": d["dof_names"][1:]})
    with pytest.raises(ValueError, match=r"lacks the MJCF's joints \['left_hip_pitch_joint'\]"):
        run_tool(monkeypatch, str(clip), "--points", str(POINTS))


def test_recording_is_placed_by_joint_name(surf, tmp_path, monkeypatch):
    """A recording's joints are placed by ndm_gym's G1 joint names, not by the MJCF's order: written in a permuted order,
    with the names given in that order, it gives the gaps of the same recording written in the MJCF's order."""
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    write_recording(a, surf, up_a=4, farther_b=0.1)
    with np.load(a) as f:
        d = dict(f)
    perm = np.random.default_rng(3).permutation(len(surf.model_order))
    np.savez(b, **{**d, "q": d["q"][..., perm], "ref_q": d["ref_q"][..., perm]})
    names = list(surf.qadr)
    monkeypatch.setattr(phg, "g1_joint_names", lambda: [names[i] for i in perm])
    run_tool(monkeypatch, str(b), "--points", str(POINTS), "--csv", str(tmp_path / "b.csv"))
    monkeypatch.setattr(phg, "g1_joint_names", lambda: names)
    run_tool(monkeypatch, str(a), "--points", str(POINTS), "--csv", str(tmp_path / "a.csv"))
    assert read_csv(tmp_path / "b.csv") == read_csv(tmp_path / "a.csv")


def test_g1_joint_names_are_the_mjcfs(surf):
    """ndm_gym's G1 joint order, in which recordings are written, names the MJCF's joints (the same order today)."""
    pytest.importorskip("torch")
    assert sorted(phg.g1_joint_names()) == sorted(surf.qadr)


def test_csv_keeps_its_columns_after_an_empty_table(surf, tmp_path, monkeypatch):
    """Pair a's p2 down from the first step: its tables are empty, and the CSV still has every column, with pair b's rows."""
    path, out = tmp_path / "eval.npz", tmp_path / "gaps.csv"
    write_recording(path, surf, up_a=0, farther_b=0.0)
    run_tool(monkeypatch, str(path), "--points", str(POINTS), "--csv", str(out))
    with open(out, newline="") as f:
        header = next(csv.reader(f))
    assert header == ["table", "frame", "t_s", *phg.measure(surf, pair_at(surf, 1.0))]
    tables = read_csv(out)
    assert list(tables) == ["b, reference", "b, rollout"] and len(tables["b, rollout"]) == 4
