"""The partner dance's motion check (benchmarks/g1_partner_dance/motion.py): a recorded evaluation read robot by robot, both robots in
one number by the humanoid task's functions, and a run's recording and record. A small made-up robot; CPU only."""

import json
import os
import sys

import numpy as np
import pytest
from test_partner_dance_round import load, write_run  # tests/ is on the path

from ndm_gym.robots.humanoid import ROBOTS, HumanoidKinematics, HumanoidSpec, load_scene

dance = load("motion")
stop_rule = dance.stop_rule

FOOT = '<geom type="sphere" size="0.005" pos="{x} {y} -0.03"/>'
LEG = """
      <body name="{side}_knee_link" pos="0 {y} 0">
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.03 0.03 0.005"/>
        <joint name="{side}_knee_joint" axis="0 1 0" range="-1 1"/>
        <body name="{side}_ankle_link" pos="0 0 -0.4">
          <inertial pos="0 0 0" mass="1" diaginertia="0.003 0.003 0.001"/>
          <joint name="{side}_ankle_joint" axis="0 1 0" range="-1 1"/>
          {feet}
        </body>
      </body>"""
JOINTS = ("left_knee_joint", "left_ankle_joint", "right_knee_joint", "right_ankle_joint")
SOLE = 0.435  # the pelvis's height with straight legs and both soles on the floor
DT = 0.02


@pytest.fixture(scope="module")
def robot(tmp_path_factory) -> HumanoidSpec:
    """A pelvis with two legs of two hinges, each foot four small spheres as the G1's."""
    feet = "".join(FOOT.format(x=x, y=y) for x in (-0.05, 0.12) for y in (-0.03, 0.03))
    legs = "".join(LEG.format(side=side, y=y, feet=feet) for side, y in (("left", 0.1), ("right", -0.1)))
    path = tmp_path_factory.mktemp("robot") / "robot.xml"
    path.write_text(f"""<mujoco model="robot"><compiler angle="radian" autolimits="true"/><worldbody>
    <body name="pelvis" pos="0 0 1"><freejoint name="floating_base_joint"/><inertial pos="0 0 0" mass="8" diaginertia="0.1 0.1 0.1"/>{legs}
    </body></worldbody></mujoco>""")
    one = (1.0,) * len(JOINTS)
    return HumanoidSpec("robot", str(path), "", JOINTS, ("pelvis",), one, one, one, one, one, "", ("left_ankle_link", "right_ankle_link"))


def yaw(angle: np.ndarray) -> np.ndarray:
    c, s, o = np.cos(angle), np.sin(angle), np.zeros_like(angle)
    return np.stack((c, -s, o, s, c, o, o, o, o + 1), -1).reshape(*angle.shape, 3, 3)


def recorded(steps: int, ends: tuple[int, int] = (None, None), shake: float = 0.0, slide: float = 0.0) -> dict:
    """What ndm-eval --record saves of a pair on the small robot: both stand on the floor with slowly moving knees and turn. p2's
    first joint also shakes at 10 Hz by ``shake`` rad, and p2 slides by ``slide`` m per step. A robot is done from its ``ends`` on."""
    lib = steps + 5  # frames of a clip; the library holds p1's, then p2's
    t = np.arange(2 * lib) % lib
    ref_q = 0.2 * np.sin(2 * np.pi * DT * np.outer(t, [0.5, 0.6, 0.7, 0.8])) + 0.01 * (np.arange(2 * lib) >= lib)[:, None]
    ref_p = np.stack((0.1 * (np.arange(2 * lib) >= lib), 0.0 * t, SOLE - 0.02 + 0.0 * t), -1)
    f = np.stack((np.arange(steps), lib + np.arange(steps)), 1)
    q, root_p, angle = ref_q[f].copy(), ref_p[f].copy(), 0.01 * np.arange(2 * lib)
    q[:, 1, 0] += shake * np.sin(2 * np.pi * 10 * DT * np.arange(steps) + 0.4)
    root_p[:, 1, 0] += slide * np.arange(steps)
    half = angle[f] / 2
    alive = np.stack([np.arange(steps) < (steps if e is None else e) for e in ends], 1)
    return {"names": np.array(["interhuman_1995_p1", "interhuman_1995_p2"]), "root_p": root_p.astype(np.float32),
            "root_quat": np.stack((np.cos(half), 0 * half, 0 * half, np.sin(half)), -1).astype(np.float32), "q": q.astype(np.float32),
            "f": f, "alive": alive, "ref_root_p": ref_p.astype(np.float32), "ref_root_R": yaw(angle).astype(np.float32),
            "ref_q": ref_q.astype(np.float32), "clip_start": np.array([0, lib]), "clip_len": np.array([lib, lib])}  # fmt: skip


def test_each_robots_steps_and_the_references_same_frames():
    """A robot's rows end where it is done, whatever it does afterwards; its reference's are the library's frames that it tracked."""
    rec = recorded(9, ends=(None, 6))
    rec["alive"][8, 1] = True  # not a step of the episode: it had ended
    out = dance.rollouts(rec)
    assert sorted(out) == [f"interhuman_1995_{p}/{k}" for p in ("p1", "p2") for k in ("qpos", "reference_qpos", "terminated_at")]
    p1, p2 = out["interhuman_1995_p1/qpos"], out["interhuman_1995_p2/qpos"]
    assert p1.shape == (9, 11) and p2.shape == (6, 11)
    assert np.array_equal(p2, np.concatenate((rec["root_p"][:6, 1], rec["root_quat"][:6, 1], rec["q"][:6, 1]), 1))
    ref = out["interhuman_1995_p2/reference_qpos"]
    assert np.array_equal(ref[:, :3], rec["ref_root_p"][14:20]) and np.array_equal(ref[:, 7:], rec["ref_q"][14:20])
    assert np.allclose(ref[:, 3:7], rec["root_quat"][:6, 1], atol=1e-6)  # w first; the robots here have the reference's heading
    assert out["interhuman_1995_p1/terminated_at"] == out["interhuman_1995_p2/terminated_at"] == -1


def test_both_robots_are_in_the_numbers(robot):
    """p1 as the reference, p2 shaking and sliding: the run's jerk is the mean of the two robots', its share above 5 Hz their pooled
    power's, its slip the mean over both robots' contacts."""
    rec = recorded(150, shake=0.02, slide=0.003)
    out = dance.measure(rec, robot)
    alone = [dance.measure({**rec, "alive": rec["alive"] & np.array([k == 0, k == 1])}, robot) for k in (0, 1)]
    assert (out["steps"], alone[0]["steps"], alone[1]["steps"]) == (300, 150, 150)
    assert alone[0]["ratio"]["jerk"] == pytest.approx(1.0) and alone[1]["ratio"]["jerk"] > 10 and not alone[1]["passes"] and alone[0]["passes"]
    assert out["policy"]["jerk"] == pytest.approx((alone[0]["policy"]["jerk"] + alone[1]["policy"]["jerk"]) / 2)
    high, total = (sum(a["robots"][0]["policy"][k] for a in alone) for k in ("high", "total"))
    assert out["policy"]["high_share"] == pytest.approx(high / total) and alone[0]["policy"]["high_share"] < out["policy"]["high_share"]
    assert not out["passes"]
    slips, contacts = zip(*((a["policy"]["slip"], a["policy"]["contact"]) for a in alone))
    assert min(contacts) > 0.5 and slips[0] == pytest.approx(alone[0]["reference"]["slip"]) and slips[1] > 1.2 * slips[0]
    assert out["policy"]["slip"] == pytest.approx(np.average(slips, weights=contacts))
    assert out["f_high"] == 5 and [r["robot"] for r in out["robots"]] == ["interhuman_1995_p1", "interhuman_1995_p2"]


def test_the_numbers_are_the_humanoid_checks(robot):
    """The same poses through benchmarks/h1_lafan1_tracking/motion.py itself: every number of the record is the same."""
    rec = recorded(150, shake=0.02, slide=0.003)
    model = load_scene(robot)
    limited, lo, hi = dance.humanoid.joint_limits(model, robot)
    want = dance.humanoid.measure(dance.rollouts(rec), HumanoidKinematics(model, robot, "cpu"), lo, hi, limited, DT)
    out = dance.measure(rec, robot)
    assert {k: out[k] for k in ("steps", "f_high", "policy", "reference", "ratio", "passes")} == {
        k: want[k] for k in ("steps", "f_high", "policy", "reference", "ratio", "passes")}  # fmt: skip


def test_one_pair_is_measured(robot):
    rec = recorded(150)
    with pytest.raises(ValueError, match="one pair"):
        dance.measure({**rec, "alive": np.concatenate([rec["alive"]] * 2, 1)}, robot)
    with pytest.raises(ValueError, match="100 steps"):  # both robots down after 1 s: too short for the spectrum
        dance.measure(recorded(150, ends=(50, 50)), robot)


@pytest.fixture
def run(tmp_path, monkeypatch, robot):
    """A run after its group's step, and the ndm-eval commands made on it: their stand-in writes the recording."""
    monkeypatch.delenv("PY", raising=False)
    monkeypatch.setitem(ROBOTS, "g1", robot)
    calls = []

    def run_eval(cmd):
        calls.append(cmd)
        np.savez_compressed(cmd[cmd.index("--record") + 1], **recorded(150))

    monkeypatch.setattr(stop_rule, "run_eval", run_eval)
    path = write_run(tmp_path, "st_hold_1995_s6", seed=6)
    json.dump({"stop": 6000, "reason": "rule"}, open(os.path.join(path, "stop.json"), "w"))
    return path, calls


def test_a_run_is_recorded_once_at_its_stop(run):
    """One recorded evaluation of the stop's checkpoint with the run's own options; a second call measures that recording again."""
    path, calls = run
    dance.main([path])
    options = stop_rule.eval_options(json.load(open(os.path.join(path, "args.json"))))
    (cmd,) = calls
    assert cmd[:-1] == [sys.executable, "-m", "ndm_gym.evaluate", "--run_dir", path, "--ckpt", f"{path}/ckpt_006000.pt", *options, "--record"]
    assert os.path.exists(os.path.join(path, "ckpt_006000_motion.npz")) and not os.path.exists(cmd[-1])  # under another name until it is whole
    first = open(os.path.join(path, "motion.json")).read()
    rec = json.loads(first)
    assert rec["iteration"] == 6000 and rec["passes"] and rec["steps"] == 300 and str(path) not in first
    os.remove(os.path.join(path, "motion.json"))
    dance.main([path])
    assert len(calls) == 1 and open(os.path.join(path, "motion.json")).read() == first


def test_a_robot_that_falls_at_once_is_named(run, capsys):
    """Down within 2 s it has too few steps for the spectrum: the numbers are the other robot's, and the run's line and record say so."""
    path, calls = run
    np.savez_compressed(os.path.join(path, "ckpt_006000_motion.npz"), **recorded(150, ends=(None, 50)))
    dance.main([path])
    rec = json.load(open(os.path.join(path, "motion.json")))
    assert not calls and rec["short"] == ["interhuman_1995_p2"] and [r["robot"] for r in rec["robots"]] == ["interhuman_1995_p1"]
    assert "left out, down within 2 s: interhuman_1995_p2" in capsys.readouterr().out


def test_a_run_without_a_stop_is_refused_and_a_broken_one_left(run, capsys):
    path, calls = run
    json.dump({"stop": None, "reason": "broken"}, open(os.path.join(path, "stop.json"), "w"))
    dance.main([path])
    assert not calls and not os.path.exists(os.path.join(path, "motion.json")) and "broke" in capsys.readouterr().out
    os.remove(os.path.join(path, "stop.json"))
    with pytest.raises(SystemExit) as e:
        dance.main([path])
    assert "stop.json" in str(e.value) and not calls
