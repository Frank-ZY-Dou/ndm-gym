"""The partner dance's grip (``ndm_gym.sim.rigid.grip``, benchmarks/g1_partner_dance/README.md, "Grip"): the held pair
and the hold frames from the clips' hold records (tools/join_hands.py), the switch and the release, the hands' nearest
points, and the hands' points, which are tools/pair_hand_gap.py's; the class ``Grip`` with stand-ins for the scene; and
where another grip than the run's is refused. CPU, torch, numpy and MuJoCo (the G1's MJCF, data/).
And, in a process of this file (``--worker``, marked slow, GPU and Isaac Lab), the grip in the two-robot scene: its
CONNECT in the solver's model, its steps, eager and captured, and its write against Newton's own switch."""

import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch

from conftest import REPO
from ndm_gym.core.rotations import quat_to_mat
from ndm_gym.sim.rigid import grip

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import pair_hand_gap as phg  # noqa: E402
from test_join_hands import facing_clip, write  # noqa: E402

HAVE_ISAACLAB = importlib.util.find_spec("isaaclab") is not None
HAVE_SIM = torch.cuda.is_available() and HAVE_ISAACLAB
MJCF = phg.MJCF
HOLD = {"pair": ["p1 right", "p2 left"], "windows": [[2, 5]]}
STEP_RUNS = ("indexed", "masked", "graph")
FORCE_TOL = 1e-3  # N: about four times the largest difference in grip_force between two indexed runs, 2.5e-4 N (L40S)


def meta_of(pairs) -> tuple[list[dict], list[str]]:
    """Both sides' ``meta`` and names for the pairs ``(name, record)``, as ndm_gym.motion.sources.interhuman gives them."""
    meta, names = [], []
    for name, rec in pairs:
        for s in range(2):
            meta.append({"pair": name, "side": s, **rec})
            names.append(f"{name}_p{s + 1}")
    return meta, names


def frames(pairs, lens):
    """``grip.hold_frames`` over a library of the pairs ``(name, record)``, of ``lens`` frames each."""
    meta, names = meta_of(pairs)
    clip_len = torch.tensor([n for n in lens for _ in range(2)])
    return grip.hold_frames(meta, names, torch.cumsum(clip_len, 0) - clip_len, clip_len)


def test_held_pair():
    """(p1's hand, p2's hand) as indices into SIDES, the same in every clip. A clip without the pass's hold record and
    clips holding different pairs of hands are refused."""
    rec = {"fps": 50.0, "hold": HOLD}
    meta, names = meta_of([("a", rec), ("b", rec)])
    assert grip.held_pair(meta, names) == (1, 0)
    with pytest.raises(ValueError, match=r"b_p2.*tools/join_hands\.py"):
        grip.held_pair(meta[:3] + [{"pair": "b", "side": 1, "fps": 50.0}], names)
    other = {"fps": 50.0, "hold": {**HOLD, "pair": ["p1 left", "p2 left"]}}
    with pytest.raises(ValueError, match="one pair of hands per run"):
        grip.held_pair(*meta_of([("a", rec), ("b", other)]))


def test_hold_frames():
    """Every clip's windows, [start, end) in its own frames, as flags over the library's frames (both sides of a pair); a
    window may end with its clip. Refused: a clip at another rate than 50 Hz (the library resamples it, and the windows
    count the clip's own frames), a window past its clip's frames, and a pair whose two sides have different windows."""
    a = {"fps": 50.0, "hold": HOLD}
    b = {"fps": 50.0, "hold": {**HOLD, "windows": [[0, 3], [6, 8]]}}
    want = torch.zeros(36, dtype=torch.bool)
    want[[2, 3, 4, 12, 13, 14, 20, 21, 22, 26, 27, 28, 29, 30, 34, 35]] = True  # pair a: frames 0-19, pair b: 20-35
    assert torch.equal(frames([("a", a), ("b", b)], [10, 8]), want)
    with pytest.raises(ValueError, match="a_p1.*50 Hz"):
        frames([("a", {**a, "fps": 30.0})], [10])
    with pytest.raises(ValueError, match="a_p1.*50 Hz"):
        frames([("a", {"hold": HOLD})], [10])
    with pytest.raises(ValueError, match=r"a_p1.*\[5, 12\) is past its 10 frames"):
        frames([("a", {**a, "hold": {**HOLD, "windows": [[5, 12]]}})], [10])
    with pytest.raises(ValueError, match=r"a_p1.*tools/join_hands\.py"):
        frames([("a", {"fps": 50.0})], [10])
    meta, names = meta_of([("a", a)])
    meta[1] = {**meta[1], "hold": {**HOLD, "windows": [[2, 6]]}}
    with pytest.raises(ValueError, match="pair a's two sides have different hold windows"):
        grip.hold_frames(meta, names, torch.tensor([0, 10]), torch.tensor([10, 10]))


def update(on, armed, hold, gap, force, cap=grip.CAP):
    b = lambda x: torch.tensor(x, dtype=torch.bool)  # noqa: E731
    f = lambda x: torch.tensor(x, dtype=torch.float64)  # noqa: E731
    return [t.tolist() for t in grip.update(b(on), b(armed), b(hold), f(gap), f(force), grip.NEAR, cap)]


def test_update():
    """The switch and the release, one world per case: off and armed, a grip switches on in a hold window within --near;
    on, it stays on until its window ends or its force passes the cap (over it, not at it), however far apart the hands
    are; a release disarms it until the hands have been farther apart than --near."""
    T, F = True, False
    # (on, armed, hold, gap, force) -> (on, armed, released, new)
    cases = [((F, T, T, 0.04, 0.0), (T, T, F, T)), ((F, T, T, 0.06, 0.0), (F, T, F, F)), ((F, T, F, 0.01, 0.0), (F, T, F, F)),
             ((T, T, T, 0.08, 50.0), (T, T, F, F)), ((T, T, T, 0.03, 100.0), (T, T, F, F)),
             ((T, T, T, 0.03, 100.5), (F, F, T, F)), ((T, T, F, 0.03, 10.0), (F, T, F, F))]  # fmt: skip
    got = update(*[[c[0][i] for c in cases] for i in range(5)])
    assert [tuple(g[i] for g in got) for i in range(len(cases))] == [c[1] for c in cases]
    # the released world: still off within --near, armed once the hands part beyond it, then on within it again
    on, armed = [F], [F]
    for gap, want in ((0.03, (F, F, F, F)), (0.06, (F, T, F, F)), (0.04, (T, T, F, T))):
        got = update(on, armed, [T], [gap], [0.0])
        assert tuple(g[0] for g in got) == want
        on, armed = got[0], got[1]
    # a cap per world
    assert update([T, T], [T, T], [T, T], [0.03, 0.03], [50.0, 50.0], torch.tensor([100.0, 10.0], dtype=torch.float64))[2] == [F, T]


def test_nearest_and_frames():
    """``nearest`` is the least distance over the points, with its two points; ``to_frame`` inverts ``world_points``; and
    an xyzw pose (Isaac Lab's order) put in wxyz order for ``quat_to_mat``, as ``_robot_state`` does, turns as it says."""
    g = torch.Generator().manual_seed(0)
    A, B = torch.randn(3, 7, 3, generator=g, dtype=torch.float64), torch.randn(3, 5, 3, generator=g, dtype=torch.float64)
    d, a, b = grip.nearest(A, B)
    for w in range(3):
        D = np.linalg.norm(A[w].numpy()[:, None] - B[w].numpy()[None], axis=-1)
        i, k = np.unravel_index(D.argmin(), D.shape)
        assert abs(float(d[w]) - D[i, k]) < 1e-12 and torch.equal(a[w], A[w, i]) and torch.equal(b[w], B[w, k])
    R = quat_to_mat(torch.randn(3, 4, generator=g, dtype=torch.float64))
    p, X = torch.randn(3, 3, generator=g, dtype=torch.float64), torch.randn(6, 3, generator=g, dtype=torch.float64)
    Y = grip.world_points(p, R, X)
    assert Y.shape == (3, 6, 3)
    for j in range(6):
        assert torch.allclose(grip.to_frame(p, R, Y[:, j]), X[j].expand(3, 3), atol=1e-12)
    xyzw = torch.tensor([[0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]], dtype=torch.float64)  # 90 degrees about z
    R = quat_to_mat(torch.cat((xyzw[:, 3:4], xyzw[:, :3]), -1))
    x = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(grip.world_points(torch.zeros(1, 3, dtype=torch.float64), R, x), torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.float64))


def test_nearest_is_exact_where_the_hands_meet():
    """In float32, the simulator's precision, ``nearest`` keeps a gap of 0.1 mm between points 3.7 m from the origin to
    within 10 nm of the float32 points' own distance, since it takes the distances from the points' differences: there
    |a|^2 + |b|^2 - 2 a.b (``torch.cdist``'s matrix-product mode, in TF32 under train.py's allow_tf32) loses it."""
    g = torch.Generator().manual_seed(0)
    c = torch.tensor([3.0, -2.0, 1.0], dtype=torch.float64)
    A = (c + 0.1 * torch.randn(2, 128, 3, generator=g, dtype=torch.float64)).float()
    B = (c + 0.1 * torch.randn(2, 128, 3, generator=g, dtype=torch.float64)).float()
    B[:, 7] = A[:, 5] + torch.tensor([1e-4, 0.0, 0.0])  # a pair 0.1 mm apart
    D = torch.linalg.vector_norm(A.double()[:, :, None] - B.double()[:, None], dim=-1)  # the float32 points' distances
    gap, a, b = grip.nearest(A, B)
    for w in range(2):
        assert divmod(int(D[w].argmin()), 128) == (5, 7) and torch.equal(a[w], A[w, 5]) and torch.equal(b[w], B[w, 7])
        assert abs(float(gap[w]) - float(D[w, 5, 7])) < 1e-8, (float(gap[w]), float(D[w, 5, 7]))


def test_hand_points_are_the_gap_tools():
    """``hand_points`` is tools/pair_hand_gap.py's hand at POINTS vertices per mesh (the wrist yaw link's and the rubber
    hand's), fixed in the rubber hand's frame. Placed by the rubber hands' poses on two G1s facing each other, p1's right
    hand and p2's left, their nearest points give the tool's gap at those points. That gap is at most 1.7 cm over the
    tool's 500-point gap (the largest excess in the joined clips' hold windows) and at most 0.5 cm under it: neither point
    set holds the other, and the 500-point gap is over the meshes' own by up to about its spacing (0.2 cm)."""
    s64, s500 = phg.Surface(MJCF, grip.POINTS), phg.Surface(MJCF, 500)
    X = {}
    for si, side in enumerate(grip.SIDES):
        X[side] = grip.hand_points(MJCF, side, grip.POINTS)
        rh = s64.m.body(f"{side}_rubber_hand").id
        want = (s64._world()[s64.hand[si]] - s64.d.xpos[rh]) @ s64.d.xmat[rh].reshape(3, 3)  # qpos0, as Surface left it
        assert X[side].shape == (128, 3) and np.abs(X[side] - want).max() < 1e-9
    clip = facing_clip(s500, np.array([0.02, 0.06]))
    for t, target in enumerate((0.02, 0.06)):
        pose = [(clip["root_p"][t, r], clip["root_quat"][t, r], clip["dof"][t, r]) for r in range(2)]
        V1, C1 = s500.place(*pose[0], s500.model_order)
        V2, _ = s500.place(*pose[1], s500.model_order)
        g500 = phg.gap(V1[s500.hand[1]], C1[1], s500.radius[1], V2[s500.hand[0]])[0]
        V1, C1 = s64.place(*pose[0], s64.model_order)
        V2, _ = s64.place(*pose[1], s64.model_order)
        tool = phg.gap(V1[s64.hand[1]], C1[1], s64.radius[1], V2[s64.hand[0]])[0]
        placed = []
        for r, side in ((0, "right"), (1, "left")):
            s64.pose(*pose[r], s64.model_order)
            rh = s64.m.body(f"{side}_rubber_hand").id
            p, R = torch.from_numpy(s64.d.xpos[rh].copy()), torch.from_numpy(s64.d.xmat[rh].reshape(3, 3).copy())
            placed.append(grip.world_points(p[None], R[None], torch.from_numpy(X[side])))
        g64 = float(grip.nearest(*placed)[0][0])
        assert abs(g500 - target) < 1e-4 and abs(g64 - tool) < 1e-9
        assert g500 - 0.005 <= g64 <= g500 + 0.017, (target, g500, g64)


def write_hold_pair(d, T: int = 60, window=(10, 40), gap: float = 0.02) -> None:
    """One two-person clip, ``hold.npz`` in ``d``, in ndm_gym.motion.sources.interhuman's format: tests/test_join_hands.py's
    two G1s facing each other, p1's right arm and p2's left raised, static at 50 fps with the held hands ``gap`` apart
    (at that file's 50 points per mesh), and the hold record tools/join_hands.py writes, with one window."""
    clip = facing_clip(phg.Surface(MJCF, 50), np.full(T, gap))
    clip["record"] = {"fps": 50.0, "frames": T, "hold": {"pair": ["p1 right", "p2 left"], "windows": [list(window)]}}
    os.makedirs(d, exist_ok=True)
    write(os.path.join(d, "hold.npz"), clip)


@pytest.mark.parametrize("scene", ["with the grip", "two robots", "one robot"])
@pytest.mark.parametrize("args", [{"grip": True}, {"grip": False}, {}], ids=["with", "without", "before the option"])
def test_evaluation_with_another_grip_than_the_runs(args, scene):
    """ndm-eval's scene has the grip by the command line, so evaluate goes by the checkpoint's run: trained with the grip and
    evaluated without it, or the other way round, it is refused with a ValueError that names --grip, before the scene is used;
    where the two agree the evaluation goes on (a run from before the option had no grip). --group's one-robot scene has none:
    evaluate_group refuses a run with it among its checkpoints."""
    from types import SimpleNamespace

    from ndm_gym.evaluate import evaluate, evaluate_group

    class Reached(Exception):
        pass

    class Scene:  # it says which scene it is; anything else read of it means that the evaluation went on
        device = "cpu"

        def __getattr__(self, name):
            raise AttributeError(name) if name in ("grip", "instance_clip") else Reached(name)  # the one-robot scene has neither

    env, there, trained = Scene(), scene == "with the grip", args.get("grip", False)
    if scene != "one robot":
        env.instance_clip, env.grip = torch.arange(2), object() if there else None
    motion, mdp = SimpleNamespace(names=["a_p1", "a_p2"]), SimpleNamespace(default_q=None)
    before = {"args": {"algo": "supertrack", "goal_frames": 10, "hist": 10, "amp": "none"}}
    ck = {"args": {**before["args"], **args}}
    said = "--grip: .* trained with the grip.* --paired --grip" if trained else "--grip: .* trained without the grip.* without --grip"
    with pytest.raises(Reached) if trained == there else pytest.raises(ValueError, match=said):
        evaluate(env, None, motion, mdp, ck)
    if scene == "one robot":
        for cks in ([before, ck], [ck, before]):
            with pytest.raises(ValueError, match=said) if trained else pytest.raises(Reached):
                evaluate_group(env, None, motion, mdp, cks, 1)


def test_resume_with_another_grip_than_the_runs():
    """train.py --resume goes by the checkpoint's run, too: a run trained with the grip and resumed without it, or the other way
    round, is refused with a ValueError that names --grip (a run from before the option had no grip)."""
    from ndm_gym.algos.blinkmimic import check_resume

    on, off = argparse.Namespace(grip=True), argparse.Namespace(grip=False)
    for ck_args, resumed in ((vars(on), on), (vars(off), off), ({}, off)):
        check_resume(ck_args, resumed)
    for ck_args, resumed in ((vars(off), on), ({}, on), (vars(on), off)):
        with pytest.raises(ValueError, match="--grip"):
            check_resume(ck_args, resumed)


@pytest.mark.skipif(not HAVE_ISAACLAB, reason="ndm_gym.train and ndm_gym.evaluate import Isaac Lab's launcher")
def test_grip_options(monkeypatch, capsys):
    """--grip on the command lines: with two-g1-supertrack's options the training and the evaluation have it (and not without
    it). Without --paired both refuse it with exit 2, and the training refuses it with --eprobe_share, naming the flag."""

    def parse(module, argv):
        monkeypatch.setattr(sys, "argv", [module, *argv])
        return importlib.import_module(f"ndm_gym.{module}").parse_args()

    two_g1 = ["--config", "two-g1-supertrack", "--motion_dir", "clip.npz"]
    evaluation = ["--run_dir", "logs/x", "--motions", "interhuman", "--motion_dir", "clip.npz"]
    assert parse("train", [*two_g1, "--grip"]).grip is True and parse("train", two_g1).grip is False
    assert parse("evaluate", [*evaluation, "--paired", "--grip"]).grip is True and parse("evaluate", evaluation).grip is False
    for module, argv, said in (("train", ["--algo", "supertrack", "--grip"], "(--paired)"), ("evaluate", [*evaluation, "--grip"], "(--paired)"),
                               ("train", [*two_g1, "--grip", "--eprobe_share", "0.1"], "--eprobe_share")):  # fmt: skip
        with pytest.raises(SystemExit) as e:
            parse(module, argv)
        err = capsys.readouterr().err
        assert e.value.code == 2 and "error: --grip: " in err and said in err.split("error: ")[1]


class Array:
    """A stand-in for a Warp array: its values as a tensor (``t``), their address and a numpy view."""

    def __init__(self, t: torch.Tensor):
        self.t, self.ptr, self.numpy = t, t.data_ptr(), t.numpy


def stand_in_scene(monkeypatch, P: int, **other):
    """A ``grip.Grip`` on the CPU: P worlds of a clip of 6 frames, held in frames 2 to 4, attached to stand-ins for Isaac Lab's
    two robots and for the solver, whose buffers ``other`` replaces. Each held hand has one point and is turned its own way in
    each world. Returns the grip, the solver and ``put(gap)``, which places the hands with their points ``gap`` (P,) apart and
    returns the anchors of grips made there, (P, 2, 3): the points' midpoint in each hand's frame."""
    from types import SimpleNamespace as Of

    point = {"right": [0.1, 0.0, 0.0], "left": [0.0, 0.2, 0.0]}
    monkeypatch.setattr(grip, "hand_points", lambda mjcf, side, points: np.array([point[side]]))
    monkeypatch.setitem(sys.modules, "warp", Of(to_torch=lambda a: a.t))
    meta, names = meta_of([("a", {"fps": 50.0, "hold": HOLD})])  # p1's right hand and p2's left
    g = grip.Grip(Of(meta=meta, names=names, clip_start=torch.tensor([0, 6]), clip_len=torch.tensor([6, 6])), P, "cpu")

    links = ["pelvis", "right_rubber_hand", "left_rubber_hand"]
    pose = torch.full((2, P, len(links), 7), 9.0)  # as Isaac Lab gives them: position, quaternion xyzw
    q = torch.nn.functional.normalize(torch.randn(2, P, 4, generator=torch.Generator().manual_seed(0)), dim=-1)  # wxyz
    R, x = quat_to_mat(q), torch.tensor([point["right"], point["left"]])

    def put(gap: list[float]) -> torch.Tensor:
        at = torch.arange(3.0 * P).view(P, 3).repeat(2, 1, 1)
        at[1] += torch.tensor(gap)[:, None] * torch.tensor([0.0, 0.6, 0.8])
        p = at - torch.einsum("rwij,rj->rwi", R, x)
        for r, link in enumerate((1, 2)):
            pose[r, :, link] = torch.cat((p[r], q[r][:, [1, 2, 3, 0]]), -1)
        return torch.einsum("rwji,rwj->wri", R, at.mean(0) - p)

    b = {"neq": 1, "eq_type": mujoco.mjtEq.mjEQ_CONNECT, "eq_active": torch.zeros(P, 1, dtype=torch.bool), "eq_data": torch.zeros(P, 1, 11), **other}
    kind = {"eq_type": b["eq_type"], "eq_objtype": mujoco.mjtObj.mjOBJ_BODY, "eq_obj1id": 5, "eq_obj2id": 40}
    ids = {k: Array(torch.tensor([int(v)])) for k, v in kind.items()}
    solver = Of(mjw_model=Of(neq=b["neq"], eq_data=Array(b["eq_data"]), **ids),
                mjw_data=Of(eq_active=Array(b["eq_active"]), efc=Of(force=Array(torch.zeros(P, 8)))))  # fmt: skip
    robots = [Of(data=Of(body_link_pose_w=Of(torch=pose[r])), find_bodies=lambda name: ([links.index(name)], [name])) for r in range(2)]
    g.attach(Of(backend_manager=Of(_solver=solver)), *robots)
    return g, solver, put


def test_grip_in_a_stand_in_scene(monkeypatch):
    """The class Grip step by step. A grip made at a step's end is written before the next step, anchored in both hands at their
    points' midpoint, and keeps its anchors however far the hands part. Its force is its three rows' norm, 0 where no grip is on.
    Past the cap it lets go, and it stays off within reach until its env resets. The CONNECT's other numbers stay as they were."""
    T, F = True, False
    g, solver, put = stand_in_scene(monkeypatch, 4)
    active, data, force = solver.mjw_data.eq_active.t, solver.mjw_model.eq_data.t, solver.mjw_data.efc.force.t
    data[:, 0, 6:] = 7.0
    frame = torch.tensor([2, 4, 5, 3])  # world 2 is past its hold window

    def step(gap: list[float], rows=(0.0, 0.0, 0.0), ended=(F, F, F, F)) -> tuple:
        """A control step: the grip written, then the hands ``gap`` apart with the forces ``rows`` in every world's rows. The
        step's record as lists, the grip after it, and the anchors of a grip made at its end."""
        g.write()
        anchor = put(gap)
        force[:] = torch.tensor([*rows, 500.0, 0.0, 0.0, 0.0, 0.0])  # the fourth row is another constraint's
        r = g.after(frame, torch.tensor(ended))
        assert torch.allclose(r["grip_gap"], torch.tensor(gap), atol=1e-5)
        return r["grip_on"].tolist(), r["grip_force"].tolist(), r["grip_released"].tolist(), g.on.tolist(), anchor

    # world 0 is near in its window; world 1 too far apart, world 2 past the window, world 3's episode has ended
    *got, made = step([0.03, 0.06, 0.01, 0.03], (60.0, 80.0, 0.0), ended=(F, F, F, T))
    assert got == [[F] * 4, [0.0] * 4, [F] * 4, [T, F, F, F]]
    # on in the next step, at its anchors; 100 N is not past the cap
    *got, _ = step([0.08, 0.06, 0.01, 0.06], (60.0, 80.0, 0.0))
    assert got == [[T, F, F, F], [100.0, 0.0, 0.0, 0.0], [F] * 4, [T, F, F, F]] and active[:, 0].tolist() == got[0]
    g.write()
    assert torch.allclose(data[0, 0, :6], made[0].flatten(), atol=1e-5) and not data[1:, 0, :6].any() and (data[:, 0, 6:] == 7.0).all()
    # past the cap it lets go; then off, though the hands are near
    *got, _ = step([0.04, 0.06, 0.01, 0.06], (60.0, 80.0, 1.0))
    assert got[0] == got[2] == [T, F, F, F] and got[3] == [F] * 4
    *got, _ = step([0.04, 0.06, 0.01, 0.06])
    assert got == [[F] * 4, [0.0] * 4, [F] * 4, [F] * 4] and not active.any()
    # a reset lets go and arms again, in its envs only
    for reset in (lambda: g.reset(torch.tensor([0])), lambda: g.reset_masked(torch.tensor([T, F, F, F]))):
        g.on[:], g.armed[:] = torch.tensor([T, T, F, F]), torch.tensor([F, F, T, T])
        reset()
        assert g.on.tolist() == [F, T, F, F] and g.armed.tolist() == [T, F, T, T]


def test_grip_refuses_another_solver(monkeypatch):
    """``Grip.attach`` takes a model with one CONNECT per world between two bodies, and ``Grip.write`` only the buffers that attach
    viewed: another model, or one that was built again, is refused."""
    for other in ({"neq": 2}, {"eq_active": torch.zeros(3, 1, dtype=torch.bool)}, {"eq_data": torch.zeros(2, 1, 7)}):
        with pytest.raises(ValueError, match="one equality in each of the 2 worlds"):
            stand_in_scene(monkeypatch, 2, **other)
    with pytest.raises(ValueError, match="must be a CONNECT between two bodies"):
        stand_in_scene(monkeypatch, 2, eq_type=mujoco.mjtEq.mjEQ_WELD)
    g, solver, _ = stand_in_scene(monkeypatch, 2)
    g.write()
    solver.mjw_model.eq_data = Array(torch.zeros(2, 1, 11))
    with pytest.raises(RuntimeError, match="the scene's model was rebuilt"):
        g.write()


@pytest.mark.skipif(not HAVE_ISAACLAB, reason="the scene's module imports Isaac Lab")
def test_model_changes_are_one_notice(monkeypatch, caplog):
    """``flush_model_changes``, which the grip's write follows, gives the solver the queued model changes as one notice with all
    their flags, warns of an ignored one once and leaves none queued; without changes there is no notice. Inside a CUDA graph
    capture it refuses them."""
    from types import SimpleNamespace as Of

    from ndm_gym.sim.rigid.isaaclab_mjwarp import flush_model_changes

    notices = []
    manager = Of(_model_changes=set(), _ignored_model_changes={4: "change 4 is ignored"}, _warned_model_changes=set(), _device="cpu",
                 _solver=Of(notify_model_changed=notices.append))  # fmt: skip
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    flush_model_changes(Of(backend_manager=manager))
    assert notices == []
    for _ in range(2):
        manager._model_changes = {1, 4}
        flush_model_changes(Of(backend_manager=manager))
        assert manager._model_changes == set()
    assert notices == [5, 5] and [r.message for r in caplog.records] == ["change 4 is ignored"]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    manager._model_changes = {1}
    with pytest.raises(RuntimeError, match="while the step is being captured"):
        flush_model_changes(Of(backend_manager=manager))
    assert notices == [5, 5]


def run(*cmd: str):
    r = subprocess.run([sys.executable, *cmd], cwd=REPO, capture_output=True, text=True, timeout=1800)
    err = r.stderr[r.stderr.find("Traceback") :] if "Traceback" in r.stderr else r.stderr
    assert r.returncode == 0, r.stdout[-2000:] + err[:4000]
    return r


def work(tmp_path, kind: str, *extra: str) -> dict:
    """This file's worker ``kind`` on the hold pair (``write_hold_pair``); its record."""
    if not (tmp_path / "pair").exists():
        write_hold_pair(tmp_path / "pair")
    out = tmp_path / f"{kind}{''.join(extra)}.json"
    run(os.path.abspath(__file__), "--worker", kind, "--pair", str(tmp_path / "pair"), "--out", str(out), *extra)
    return json.load(open(out))


def hand_poses(env) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The held rubber hand links' poses in the world, (p (P, 3), R (P, 3, 3)) for Robot's and for RobotB's, from Isaac Lab."""
    out = []
    for r, b in ((env.robot, env.grip.body[0]), (env.robot_b, env.grip.body[1])):
        pose = r.data.body_link_pose_w.torch[:, b]
        out.append((pose[:, :3], quat_to_mat(torch.cat((pose[:, 6:7], pose[:, 3:6]), -1))))
    return out


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_grip_layout(tmp_path):
    """The grip's layout in MuJoCo-Warp: evaluation mode, 2 envs on the hold pair at frame 12, env 1's pair moved
    1 m sideways, the simulator stepped directly (so the grip's own writes do not run). With the grip, one CONNECT per world
    between bodies (not sites): Robot's right rubber hand and RobotB's left one. eq_active and eq_data are per world, and
    there are 1,003 constraint rows. World w is env w: MuJoCo's hand positions are within 1 cm of the env's hand links (a
    substep behind them: Newton's link poses are taken after the substep's integration, MuJoCo's before it; the pairs are
    1 m apart). Switched on in world 0 through the views, with its anchors at the hands' nearest points' midpoint, the
    next step has three equality rows there and none in world 1, with a force, and the two anchors within 5 mm. The sim's
    rubber hand links are the MJCF's (so grip.hand_points lie on them). Without the grip: no equality, 1,000 rows."""
    on, off = work(tmp_path, "layout", "--grip"), work(tmp_path, "layout")
    print(on["versions"], {k: on[k] for k in ("xpos_vs_links_m", "anchor_gap_m", "force0", "mjcf_vs_sim_hand_m", "mjcf_vs_sim_hand_rad")})
    assert off["neq"] == 0 and off["efc_force"] == [2, 1000]
    assert on["neq"] == 1 and on["eq_type"] == int(mujoco.mjtEq.mjEQ_CONNECT) and on["eq_objtype"] == int(mujoco.mjtObj.mjOBJ_BODY)
    body1, body2 = on["bodies"]
    assert re.search(r"_Robot_(.*_)?right_rubber_hand$", body1) and re.search(r"_RobotB_(.*_)?left_rubber_hand$", body2), on["bodies"]
    assert on["eq_active"] == ["torch.bool", [2, 1]] and on["eq_data"] == ["torch.float32", [2, 1, 11]] and on["world1_unchanged"]
    assert on["efc_force"] == [2, 1003]
    assert max(on["xpos_vs_links_m"]) < 0.01, on["xpos_vs_links_m"]
    assert on["ne"] == [3, 0] and on["efc_type0"] == [int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)] * 3 and on["efc_id0"] == [0, 0, 0]
    assert np.isfinite(on["force0"]).all() and np.linalg.norm(on["force0"]) > 0
    assert on["anchor_gap_m"] < 0.005, on["anchor_gap_m"]
    assert on["mjcf_vs_sim_hand_m"] < 1e-3 and on["mjcf_vs_sim_hand_rad"] < 1e-2, (on["mjcf_vs_sim_hand_m"], on["mjcf_vs_sim_hand_rad"])


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_grip_holds_in_eager_steps(tmp_path):
    """The grip in evaluation mode's steps, 6 envs on the hold pair (window [10, 40), the hands 2 cm apart), 30 steps of the
    reference's setpoints. Envs 0-2 from frames 0, 8 and 20 (cap 1e9): the grip is on in exactly the steps that start in
    the window, but for each env's first step (an env's first step after a reset is off); env 0 enters the window and env
    2 leaves it. Env 3 from frame 12 with cap 0: released in every step it is gripped, and gripped at least once. Envs 4
    and 5 from frame 12: one robot alone is marked done at step 10, while gripped, env 4's second and env 5's first, and
    their grips are off from that step's end on. While on, the anchors are within 1 cm of each other in the world (95th
    percentile), and the grip's 3 equality rows are there exactly where it is on. Then env 1 is reset while gripped: off and
    armed, the other envs' grips unchanged, and in the next step only env 1's grip is off among the gripped. A probe step
    is refused."""
    r = work(tmp_path, "eager", "--grip")
    start, on, released, done = (np.array(r[k]) for k in ("start", "on", "released", "done"))  # (30 steps, 6 envs)
    assert not done[:, :4].any() and not done[:10].any() and done[10:, 4:].all(), done
    window = (start >= 10) & (start < 40)
    window[0] = False  # each env's first step after its reset
    assert (on[:, :3] == window[:, :3]).all(), (on[:, :3], window[:, :3])
    assert on[:, 3].any() and (released[:, 3] == on[:, 3]).all(), (on[:, 3], released[:, 3])
    assert on[1:11, 4:].all() and not on[11:, 4:].any(), on[:, 4:]
    assert np.percentile(np.array(r["anchor_gap"])[on], 95) < 0.01, np.array(r["anchor_gap"])[on]
    assert (np.array(r["ne"]) == 3 * on).all(), (r["ne"], on)
    reset = r["reset"]
    assert reset["on"][1] is False and reset["armed"][1] is True, reset
    assert all(reset[k][i] == r["before_reset"][k][i] for k in ("on", "armed", "anchor") for i in (0, 2, 3, 4, 5)), (reset, r["before_reset"])
    assert r["next"]["on"] == [True, False, False, False, False, False] and r["next"]["ne"] == [3, 0, 0, 0, 0, 0], r["next"]
    assert "probe" in r["probe"], r["probe"]


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_grip_in_place_is_newtons_route(tmp_path):
    """The grip's in-place write is Newton's own route: evaluation mode, 2 envs, both pairs at their spawn state (the
    reference pose Newton's second anchor comes from). World 0's equality is switched on for a step and, once its second
    robot has been given 0.5 m/s away from the first, off for the next: through Newton's equality_constraint_enabled and
    a CONSTRAINT_PROPERTIES notice, and, from the same state, through the grip's flag, anchors (Newton's) and write. After each
    step the two leave the same eq_active and eq_data, the same equality rows, world 0's 3 while it is on and none once it is off,
    and the same states. The off step is a test of it: with the grip left on, the second robot is held back."""
    r = work(tmp_path, "route", "--grip")
    apart = lambda a, b: np.abs(np.array(a["state"]) - np.array(b["state"])).max()  # noqa: E731
    for newton, in_place, active, rows in zip(r["newton"], r["in_place"], ([[True], [False]], [[False], [False]]), ([3, 0], [0, 0])):
        assert newton["eq_active"] == in_place["eq_active"] == active, (newton["eq_active"], in_place["eq_active"])
        assert newton["eq_data"] == in_place["eq_data"], (newton["eq_data"], in_place["eq_data"])
        assert newton["ne"] == in_place["ne"] == rows, (newton["ne"], in_place["ne"])
        assert apart(newton, in_place) < 1e-4, apart(newton, in_place)
    assert r["left_on"][1]["ne"] == [3, 0] and apart(r["left_on"][1], r["in_place"][1]) > 0.01, apart(r["left_on"][1], r["in_place"][1])


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_grip_rewritten_after_notices(tmp_path):
    """The model changes that rewrite the grip's buffers do not undo it: evaluation mode, 2 envs from frame 12, the
    reference's setpoints, both gripped after 2 steps. A CONSTRAINT_PROPERTIES notice (Newton rewrites eq_active and eq_data
    from its own arrays) and then a BODY_INERTIAL_PROPERTIES one (recomputing MuJoCo's constants resets anchor 2 to the
    reference pose), each queued before a step: after each step the solver's buffers hold the grip's flag and anchors, its
    rows are there, and the grip's views are still the solver's buffers."""
    r = work(tmp_path, "notice", "--grip")
    assert r["gripped"] == [True, True], r["gripped"]
    for case in ("constraint", "inertial"):
        c = r[case]
        assert c["eq_active_is_on"] and c["eq_data_is_anchor"] and c["ne"] == [3, 3] and c["views"], (case, c)


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the scene needs a GPU and Isaac Lab")
def test_grip_steps_eager_and_captured(tmp_path):
    """The grip in the training step, eager and captured: training mode, 6 envs on the hold pair, episodes of at most 12 steps,
    no reset noise, env e's k-th reset at frame (7e + 11k) mod 50 of its clip with fixed joint offsets, the reference's
    setpoints, cap 1e9 in envs 0-3 and 0 in envs 4-5; 30 steps by step() with its resets by index (indexed), by
    step_core and step_tail_masked (masked), and by those as one CUDA graph (graph, train.py --collect_graph
    --reset_masked). In the indexed run, envs 0-3 are gripped in exactly the steps that start in the window [10, 40)
    and are not an episode's first (env 0's first episode ends at frame 12, inside it, and the next starts off), and
    envs 4-5 are released in every step they are gripped, at least once. The masked and graphed runs give the same
    grips, releases and episodes, the states and rewards within test_paired_systems' 5e-3, and the grip's force within
    FORCE_TOL, 1e-3 N: two indexed runs differ by up to 2.5e-4 N in it over these 30 steps, where it reaches 18 N, and by
    up to 3.1e-3 in the states (L40S). After the 30 steps, a model change makes the graphed step refuse to replay."""
    write_hold_pair(tmp_path / "pair")
    recs = {}
    for mode in STEP_RUNS:
        out = tmp_path / f"{mode}.pt"
        run(os.path.abspath(__file__), "--worker", mode, "--pair", str(tmp_path / "pair"), "--out", str(out), "--grip")
        recs[mode] = torch.load(out)
    a = recs["indexed"]
    P = a["grip_on"].shape[1]
    assert int(a["count"].min()) >= 3, "too few resets"
    start = a["f"][:, :P] - a["clip_start"][:P]
    window = (start >= 10) & (start < 40) & (a["ep_step"][:, :P] > 0)
    assert torch.equal(a["grip_on"][:, :4], window[:, :4]), (a["grip_on"][:, :4], window[:, :4])
    assert not a["grip_released"][:, :4].any()
    on, released = a["grip_on"][:, 4:], a["grip_released"][:, 4:]
    assert on.any(0).all() and torch.equal(released, on), (on, released)
    for mode in ("masked", "graph"):
        b = recs[mode]
        for k in ("grip_on", "grip_released", "term", "done", "f", "ep_step", "count"):
            assert torch.equal(b[k], a[k]), (mode, k)
        for k in ("s", "s1", "r"):
            torch.testing.assert_close(b[k], a[k], rtol=5e-3, atol=5e-3, msg=lambda m, k=k, mode=mode: f"{mode} {k}: {m}")
        torch.testing.assert_close(b["grip_force"], a["grip_force"], rtol=0, atol=FORCE_TOL, msg=lambda m, mode=mode: f"{mode} grip_force: {m}")
    assert "the physics model changed after the step was captured" in recs["graph"]["refused"], recs["graph"]["refused"]


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_SIM, reason="the trainer needs a GPU and Isaac Lab")
def test_paired_grip_trains_and_evaluates(tmp_path):
    """--grip in train.py and ndm_gym.evaluate: a paired SuperTrack run on the hold pair with test_paired_systems' systems
    options (the collection step captured with the grip, its episodes reset by mask), 64 robots, 8 iterations, a
    checkpoint every 4: the three graphs captured, no row non-finite, --grip in args.json; the last checkpoint evaluated
    with the grip, both sides' results. Refused, exit 2 with the message naming --grip: without --paired, in both, and in
    train.py with --eprobe_share, whose probe worker builds its scene without the grip."""
    from test_paired_systems import SYSTEMS

    pair, log = tmp_path / "pair", tmp_path / "run"
    # 300 frames, so that --no_sync's draw of the imagination starts (sample_valid_starts_nosync) holds enough with the horizon's
    # 32 frames left; test_shared_state's test_a_short_clip_trains is on 60
    write_hold_pair(pair, T=300, window=(10, 290))
    clips = ["--motions", "interhuman", "--motion_dir", str(pair)]
    args = ["--algo", "supertrack", *clips, "--paired", "--grip", "--num_envs", "64", "--pi_batch", "256", "--wm_batch", "256",
            "--warmup_steps", "16", "--wm_only_iters", "1", "--log_every", "1", "--ckpt_every", "4", *SYSTEMS, "--iterations", "8",
            "--log_dir", str(log)]  # fmt: skip
    r = run("-m", "ndm_gym.train", *args)
    for what in ("one collection step", "the world-model update", "the policy update"):
        assert f"captured {what}" in r.stdout, what
    rows = list(csv.DictReader(open(log / "train_log.csv")))
    assert [int(x["iteration"]) for x in rows] == list(range(1, 9)) and all(x["nonfinite"] == "0" for x in rows)
    assert json.load(open(log / "args.json"))["grip"] is True
    out = tmp_path / "eval.json"
    run("-m", "ndm_gym.evaluate", "--run_dir", str(log), "--ckpt", str(log / "ckpt_000008.pt"), *clips, "--paired", "--grip", "--out_json", str(out))
    res = json.load(open(out))
    assert len(res) == 1 and set(res[0]["per_clip"]) == {"hold_p1", "hold_p2"}, res
    assert all(np.isfinite(v) for v in res[0]["per_clip"].values()), res[0]["per_clip"]
    unpaired, probe = "the grip holds each env's two robots' hands (--paired)", "not with --eprobe_share"
    refused = (
        ("ndm_gym.train", ["--algo", "supertrack"], unpaired),
        ("ndm_gym.evaluate", ["--run_dir", str(log)], unpaired),
        ("ndm_gym.train", ["--algo", "supertrack", "--paired", "--pi_ema", "0.995", "--eprobe_share", "0.15"], probe),
    )
    for script, extra, said in refused:  # the usage line names every option, so the message itself is looked for
        r = subprocess.run([sys.executable, "-m", script, *clips, "--grip", *extra], cwd=REPO, capture_output=True, text=True, timeout=600)
        assert r.returncode == 2 and f"error: --grip: {said}" in r.stderr, (script, extra, r.returncode, r.stderr[-1500:])


def worker(kind: str, pair: str, out: str, use_grip: bool):
    sys.path.insert(0, REPO)
    import warp as wp
    from isaaclab.app import add_launcher_args, launch_simulation

    from ndm_gym.algos.common import reference_setpoints
    from ndm_gym.core.rotations import mat_to_quat
    from ndm_gym.motion.library import MotionLib
    from ndm_gym.motion.sources import interhuman
    from ndm_gym.robots import g1
    from ndm_gym.sim.rigid.isaaclab_mjwarp import PairedTrackingSim, make_sim
    from ndm_gym.state import CONTROL_DT
    from ndm_gym.tasks.tracking import MDP

    p = argparse.ArgumentParser()
    add_launcher_args(p)
    launcher = p.parse_args([])
    torch.manual_seed(0)
    dev = "cuda:0"
    kin = g1.kinematics(dev)
    motion = MotionLib(interhuman.load(pair), kin, dev)
    mdp = MDP(kin, motion, torch.tensor(g1.default_joint_pos_list(), device=dev))
    sim_cfg = make_sim(dev, launcher, paired=True, grip=use_grip)
    res = {}
    with launch_simulation(sim_cfg, launcher), torch.no_grad():
        if kind in STEP_RUNS:  # training mode, 6 envs, episodes of at most 12 steps, the resets from fixed tables
            from newton import ModelFlags

            from ndm_gym.sim.rigid.isaaclab_mjwarp import GraphedStep, motion_pairs

            env = PairedTrackingSim(sim_cfg, 12, motion, mdp, max_episode_steps=12, reset_noise=False, grip=True)
            g, P, n, steps = env.grip, env.P, env.N, 30
            pc = motion_pairs(motion).cpu()  # (2, 1): the hold pair's two sides
            gen = torch.Generator().manual_seed(1)
            u = (7 * torch.arange(P)[:, None] + 11 * torch.arange(steps + 1)[None]) % 50  # env e's k-th reset frame in its clip
            start = motion.clip_start.cpu()
            frames = torch.cat((start[pc[0, 0]] + u, start[pc[1, 0]] + u)).to(dev)  # (2P, resets)
            offsets = (0.02 * torch.rand(P, steps + 1, 29, generator=gen) - 0.01).repeat(2, 1, 1).to(dev)
            ref_u = reference_setpoints(motion, mdp.default_q, env.alpha)
            g.cap = torch.tensor([1e9] * 4 + [0.0] * 2, device=dev)
            count, ar = torch.zeros(n, dtype=torch.long, device=dev), torch.arange(n, device=dev)
            reset, reset_masked = env.reset, env.reset_masked

            def reset_(ids, frames_=None):
                reset(ids, frames[ids, count[ids]])
                env.xi[ids, 1:30] = offsets[ids, count[ids]]
                count[ids] += 1

            def reset_masked_(mask, frames_=None):
                reset_masked(mask, frames[ar, count])
                env.xi[:, 1:30] = torch.where(mask.unsqueeze(-1), offsets[ar, count], env.xi[:, 1:30])
                count.add_(mask.long())

            env.reset, env.reset_masked = reset_, reset_masked_
            env.reset(ar)
            env.refresh()
            a = torch.zeros(n, 29, device=dev)
            keys = ("s", "s1", "r", "term", "done", "f", "ep_step", "grip_on", "grip_released", "grip_force", "grip_gap")

            def masked():
                tr = env.step_tail_masked(env.step_core(a, env.capture_state()))
                return {k: tr[k] for k in keys}

            graphed = GraphedStep(env, masked, resets=True, name="the masked step with the grip")
            rec = {k: [] for k in keys}
            for _ in range(steps):
                a.copy_(ref_u[env.f + 1])
                if kind == "indexed":
                    tr = env.step(a, env.state())
                else:
                    env.robot.data.root_link_vel_w  # current, as GraphedStep makes it before each call
                    tr = graphed() if kind == "graph" else masked()
                for k in keys:
                    rec[k].append(tr[k].cpu())
            rec = {k: torch.stack(v) for k, v in rec.items()}
            rec.update(count=count.cpu(), clip_start=motion.clip_start[env.instance_clip].cpu())
            if kind == "graph":
                env.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
                try:
                    graphed()
                    rec["refused"] = "no error"
                except RuntimeError as e:
                    rec["refused"] = str(e)
            torch.save(rec, out)
            return
        env = PairedTrackingSim(sim_cfg, 12 if kind == "eager" else 4, motion, mdp, eval_mode=True, grip=use_grip)
        solver = env.sim.backend_manager._solver
        m, d, g = solver.mjw_model, solver.mjw_data, env.grip
        res.update(neq=int(m.neq), efc_force=list(d.efc.force.shape))

        def physics():  # the simulator stepped directly, so that the grip's own writes do not run
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(CONTROL_DT)

        if kind == "layout" and use_grip:
            import importlib.metadata

            def version(n):
                try:
                    return importlib.metadata.version(n)
                except importlib.metadata.PackageNotFoundError:
                    return "not found"

            res["versions"] = {n: version(n) for n in ("newton", "mujoco-warp", "isaaclab_newton")}
            b1, b2 = int(m.eq_obj1id.numpy()[0]), int(m.eq_obj2id.numpy()[0])
            res.update(eq_type=int(m.eq_type.numpy()[0]), eq_objtype=int(m.eq_objtype.numpy()[0]),
                       bodies=[solver.mj_model.body(b1).name, solver.mj_model.body(b2).name])  # fmt: skip
            frames = motion.clip_start[env.instance_clip] + 12
            env.reset(torch.arange(env.N, device=dev), frames)
            ref_p, ref_R = motion.ref_state(frames)[:2]
            quat = mat_to_quat(ref_R)
            one = torch.tensor([1], device=dev)
            for r, i in ((env.robot, 1), (env.robot_b, env.P + 1)):  # env 1's pair 1 m sideways
                pose = torch.cat((ref_p[i] + env.scene.env_origins[1] + torch.tensor([0.0, 1.0, 0.0], device=dev), quat[i, 1:4], quat[i, 0:1]))
                r.write_root_link_pose_to_sim_index(root_pose=pose[None], env_ids=one)
            env.refresh()
            physics()  # the constructor's model changes are applied here
            (p1, R1), (p2, R2) = hand_poses(env)
            xpos = wp.to_torch(d.xpos)
            res["xpos_vs_links_m"] = torch.maximum((xpos[:, b1] - p1).norm(dim=-1), (xpos[:, b2] - p2).norm(dim=-1)).tolist()
            _, a, b = grip.nearest(grip.world_points(p1, R1, g.points[0]), grip.world_points(p2, R2, g.points[1]))
            mid = 0.5 * (a + b)
            a1, a2 = grip.to_frame(p1, R1, mid), grip.to_frame(p2, R2, mid)
            eq_active, eq_data = wp.to_torch(d.eq_active), wp.to_torch(m.eq_data)
            res.update(eq_active=[str(eq_active.dtype), list(eq_active.shape)], eq_data=[str(eq_data.dtype), list(eq_data.shape)])
            before = eq_data[1].clone()
            eq_data[0, 0, 0:3], eq_data[0, 0, 3:6] = a1[0], a2[0]
            eq_active[0, 0] = True
            res["world1_unchanged"] = bool(torch.equal(eq_data[1], before)) and not bool(eq_active[1, 0])
            physics()
            res.update(ne=wp.to_torch(d.ne).tolist(), efc_type0=wp.to_torch(d.efc.type)[0, :3].tolist(),
                       efc_id0=wp.to_torch(d.efc.id)[0, :3].tolist(), force0=wp.to_torch(d.efc.force)[0, :3].tolist())  # fmt: skip
            (p1, R1), (p2, R2) = hand_poses(env)
            res["anchor_gap_m"] = float((p1[0] + R1[0] @ a1[0] - p2[0] - R2[0] @ a2[0]).norm())
            # the sim's rubber hand links against the MJCF's, posed by the sim's roots and joints (env 0)
            mj = mujoco.MjModel.from_xml_path(g1.MJCF_PATH)
            mjd = mujoco.MjData(mj)
            dp, da = 0.0, 0.0
            for r, b, s in ((env.robot, g.body[0], g.pair[0]), (env.robot_b, g.body[1], g.pair[1])):
                root = r.data.root_link_pose_w.torch[0].double().cpu().numpy()
                mjd.qpos[:] = mj.qpos0
                mjd.qpos[0:3], mjd.qpos[3:7] = root[0:3], root[[6, 3, 4, 5]]
                for n, q in zip(r.joint_names, r.data.joint_pos.torch[0].double().cpu().numpy()):
                    mjd.qpos[mj.jnt_qposadr[mj.joint(n).id]] = q
                mujoco.mj_kinematics(mj, mjd)
                h = mj.body(f"{grip.SIDES[s]}_rubber_hand").id
                link = r.data.body_link_pose_w.torch[0, b].double().cpu()
                R = quat_to_mat(torch.cat((link[6:7], link[3:6]))).numpy()
                dp = max(dp, float(np.linalg.norm(mjd.xpos[h] - link[:3].numpy())))
                da = max(da, float(np.arccos(np.clip((np.trace(mjd.xmat[h].reshape(3, 3).T @ R) - 1) / 2, -1.0, 1.0))))
            res.update(mjcf_vs_sim_hand_m=dp, mjcf_vs_sim_hand_rad=da)
        elif kind == "eager":  # 6 envs: 0-2 from frames 0, 8, 20; 3-5 from 12: 3 with cap 0, one robot of 4 and 5 done at step 10
            P = env.P
            ref_u = reference_setpoints(motion, mdp.default_q, env.alpha)
            clip0 = motion.clip_start[env.instance_clip]
            env.reset(torch.arange(env.N, device=dev), clip0 + torch.tensor([0, 8, 20, 12, 12, 12], device=dev).repeat(2))
            env.refresh()
            g.cap = torch.tensor([1e9, 1e9, 1e9, 0.0, 1e9, 1e9], device=dev)
            rec = {k: [] for k in ("start", "on", "released", "ne", "anchor_gap", "done")}
            for t in range(30):
                if t == 10:
                    env.done_eval[[P + 4, 5]] = True
                rec["start"].append((env.f[:P] - clip0[:P]).tolist())
                anchor = g.anchor.clone()  # the anchors this step's write puts in the solver
                tr = env.step(ref_u[env.f + 1], env.state())
                (p1, R1), (p2, R2) = hand_poses(env)
                gap = (p1 + (R1 @ anchor[:, 0, :, None])[..., 0] - p2 - (R2 @ anchor[:, 1, :, None])[..., 0]).norm(dim=-1)
                rec["on"].append(tr["grip_on"].tolist()), rec["released"].append(tr["grip_released"].tolist())
                rec["ne"].append(wp.to_torch(d.ne).tolist()), rec["anchor_gap"].append(gap.tolist())
                rec["done"].append((env.done_eval[:P] | env.done_eval[P:]).tolist())

            def state():
                return {"on": g.on.tolist(), "armed": g.armed.tolist(), "anchor": g.anchor.tolist()}

            res.update(rec, before_reset=state())
            env.reset(torch.tensor([1, P + 1], device=dev), clip0[[1, P + 1]] + 12)
            res["reset"] = state()
            tr = env.step(ref_u[env.f + 1], env.state())
            res["next"] = {"on": tr["grip_on"].tolist(), "ne": wp.to_torch(d.ne).tolist()}
            try:
                env.step_probe(ref_u[env.f + 1])
                res["probe"] = "no error"
            except ValueError as e:
                res["probe"] = str(e)
        elif kind == "route":  # Newton's route and the grip's, from the spawn state
            from newton import ModelFlags

            from ndm_gym.sim.rigid.isaaclab_mjwarp import flush_model_changes

            P, ids = env.P, torch.arange(env.P, device=dev)
            enabled = wp.to_torch(env.sim.backend_manager.get_model().mujoco.equality_constraint_enabled)
            k = int(solver.mjc_eq_to_newton_eq.numpy()[0, 0])

            def spawn():
                for r in (env.robot, env.robot_b):
                    pose = r.data.default_root_pose.torch.clone()
                    pose[:, :3] += env.scene.env_origins
                    q = r.data.default_joint_pos.torch.clone()
                    r.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
                    r.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros(P, 6, device=dev), env_ids=ids)
                    r.write_joint_position_to_sim_index(position=q, env_ids=ids)
                    r.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
                    r.set_joint_position_target_index(target=q, env_ids=ids)
                env.refresh()

            def newton(on):  # world 0's equality by Newton's route
                enabled[k] = on
                with wp.ScopedDevice(dev):  # as NewtonManager.step notifies
                    solver.notify_model_changed(ModelFlags.CONSTRAINT_PROPERTIES)

            def in_place(on):  # and by the grip's, as the env's step writes it
                g.on[0] = on
                flush_model_changes(env.sim)
                g.write()

            def step():
                physics()
                return {"eq_active": wp.to_torch(d.eq_active).tolist(), "eq_data": wp.to_torch(m.eq_data).tolist(),
                        "ne": wp.to_torch(d.ne).tolist(), "state": torch.cat([x.flatten(1) for x in env.state()], 1).tolist()}  # fmt: skip

            physics()  # the constructor's model changes
            for route, switch, then in (("newton", newton, False), ("in_place", in_place, False), ("left_on", in_place, True)):
                spawn()
                switch(True)
                res[route] = [step()]
                if switch is newton:
                    g.anchor.copy_(wp.to_torch(m.eq_data)[:, 0, 0:6].reshape(P, 2, 3))
                away = torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]], device=dev).repeat(P, 1)
                env.robot_b.write_root_link_velocity_to_sim_index(root_velocity=away, env_ids=ids)
                env.refresh()
                switch(then)
                res[route].append(step())
        elif kind == "notice":  # both gripped, then a notice queued before each of two steps
            from newton import ModelFlags

            g.cap = 1e9
            ref_u = reference_setpoints(motion, mdp.default_q, env.alpha)
            env.reset(torch.arange(env.N, device=dev), motion.clip_start[env.instance_clip] + 12)
            env.refresh()
            for _ in range(2):
                env.step(ref_u[env.f + 1], env.state())
            res["gripped"] = g.on.tolist()
            for case, flag in (("constraint", ModelFlags.CONSTRAINT_PROPERTIES), ("inertial", ModelFlags.BODY_INERTIAL_PROPERTIES)):
                env.sim.backend_manager.add_model_change(flag)
                env.step(ref_u[env.f + 1], env.state())
                s = env.sim.backend_manager._solver
                ea, ed, ef = (wp.to_torch(a) for a in (s.mjw_data.eq_active, s.mjw_model.eq_data, s.mjw_data.efc.force))
                views = ((g.eq_active, ea), (g.eq_data, ed), (g.efc_force, ef))
                res[case] = {"eq_active_is_on": torch.equal(ea[:, 0], g.step_on) and torch.equal(g.step_on, g.on),
                             "eq_data_is_anchor": torch.equal(ed[:, 0, 0:6], g.anchor.flatten(1)), "ne": wp.to_torch(s.mjw_data.ne).tolist(),
                             "views": all(a.data_ptr() == b.data_ptr() for a, b in views)}  # fmt: skip
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["layout", "eager", "route", "notice", *STEP_RUNS], required=True)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--grip", action="store_true")
    cli = ap.parse_args()
    worker(cli.worker, cli.pair, cli.out, cli.grip)
