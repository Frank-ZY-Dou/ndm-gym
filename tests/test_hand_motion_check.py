"""tools/hand_motion_check.py's measures on made-up signals and ndm_gym.evaluate_hand's recording of a rollout's targets."""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import hand_motion_check as hmc  # noqa: E402

from ndm_gym.evaluate_hand import rollout  # noqa: E402

DT = 0.02


def test_joint_measures():
    """A slow sine: small acceleration and jerk, no high-frequency share, no limit hits. Noise added: larger acceleration, jerk
    and high-frequency share. Held at a limit for half the steps: that share of the pairs is a hit."""
    t = np.arange(200)[:, None] * DT
    smooth = 0.3 * np.sin(2 * np.pi * 1.0 * t) * np.ones((1, 4))
    lo, hi = -np.ones(4), np.ones(4)
    a = hmc.joint_measures(smooth, DT, 5.0, lo, hi, 0.01)
    assert a["hf_share"] < 1e-3 and a["limit_hits"] == 0.0
    assert abs(a["acc"] - 0.3 * (2 * np.pi) ** 2 / np.sqrt(2)) < 0.05 * a["acc"]  # the RMS of a sine's second derivative
    noisy = smooth + 0.01 * np.random.default_rng(0).standard_normal(smooth.shape)
    b = hmc.joint_measures(noisy, DT, 5.0, lo, hi, 0.01)
    assert b["acc"] > 3 * a["acc"] and b["jerk"] > 10 * a["jerk"] and b["hf_share"] > 100 * a["hf_share"] and b["hf_share"] > 0.1
    held = smooth.copy()
    held[100:, 0] = hi[0]
    assert abs(hmc.joint_measures(held, DT, 5.0, lo, hi, 0.01)["limit_hits"] - 100 / 800) < 1e-9
    assert abs(hmc.change(np.arange(10.0)[:, None] * 0.5) - 0.5) < 1e-12


def test_power_weighted_share():
    """The share above the cutoff per joint and power-weighted, worked by hand: a joint swinging 0.5 rad at 1 Hz and a joint held
    still but for a 0.1 mrad jitter at 10 Hz, each a whole number of cycles over the 100 velocity samples (one frequency bin each).
    The joint mean of the shares is (0 + 1) / 2; the power-weighted share is the jitter's velocity power over both joints', each a
    sine's discrete derivative of amplitude 2 sin(pi f dt) / dt times its own: the still joint weighs as little as it moves."""
    t = np.arange(101)[:, None] * DT
    q = np.concatenate((0.5 * np.sin(2 * np.pi * 1.0 * t), 0.3 + 1e-4 * np.sin(2 * np.pi * 10.0 * t)), axis=1)
    m = hmc.joint_measures(q, DT, 5.0, -np.ones(2), np.ones(2), 0.01)
    amp = lambda f, a: 2 * np.sin(np.pi * f * DT) / DT * a  # noqa: E731
    want = amp(10.0, 1e-4) ** 2 / (amp(1.0, 0.5) ** 2 + amp(10.0, 1e-4) ** 2)
    assert abs(m["hf_share"] - 0.5) < 1e-9 and abs(m["hf_share_power"] - want) < 1e-9 * want and want < 1e-5
    both = hmc.joint_measures(q[:, [1, 1]], DT, 5.0, -np.ones(2), np.ones(2), 0.01)
    assert abs(both["hf_share"] - 1.0) < 1e-9 and abs(both["hf_share_power"] - 1.0) < 1e-9  # one joint's measure: both readings agree
    still = hmc.joint_measures(np.zeros((101, 2)), DT, 5.0, -np.ones(2), np.ones(2), 0.01)
    assert still["hf_share"] == 0.0 and still["hf_share_power"] == 0.0
    # the cutoff itself is not above it: 5 Hz is a bin of the 100 samples, 5.5 Hz (the next) is above, whatever the two joints' mean speed
    sine = lambda f: 0.1 * np.sin(2 * np.pi * f * t) * np.ones((1, 2)) + 0.5 * t  # noqa: E731
    at, over = (hmc.joint_measures(sine(f), DT, 5.0, -np.ones(2), np.ones(2), 0.01) for f in (5.0, 5.5))
    assert at["hf_share"] < 1e-9 and at["hf_share_power"] < 1e-9 and over["hf_share"] > 1 - 1e-9 and over["hf_share_power"] > 1 - 1e-9


def test_share_of_a_one_sided_spectrum():
    """The share above the cutoff from a one-sided spectrum, worked by hand: 100 velocity samples (101 frames, an even number) of a
    1 Hz sine of amplitude b beside an alternation of size a, the highest frequency (25 Hz at 50 Hz). The sine's mean power is
    b**2 / 2, the alternation's a**2: the share above 5 Hz is a**2 / (a**2 + b**2 / 2), 2/3 with a = b (weighing the highest bin as
    the others, its negative twin's power not its own, would read a**2 / (a**2 + b**2 / 4), 0.8). With an odd number of samples
    there is no such bin: the share is the plain ratio of the bins' powers above the cutoff and above zero."""
    n, a, b = 100, 1.0, 1.0
    k = np.arange(n)
    v = a * np.cos(np.pi * k) + b * np.sin(2 * np.pi * 1.0 * k * DT)
    q = np.concatenate([[0.0], np.cumsum(v) * DT])[:, None] * np.ones((1, 2))
    m = hmc.joint_measures(q, DT, 5.0, -10 * np.ones(2), 10 * np.ones(2), 0.01)
    assert abs(m["hf_share"] - 2 / 3) < 1e-9 and abs(m["hf_share_power"] - 2 / 3) < 1e-9
    k = np.arange(220)  # 221 frames (the tool tasks' length): an outside review's two signals, a share of 1/2 and of 1/3 (2/3 and 1/2 before)
    signals = (np.cos(np.pi * k) + np.sqrt(2) * np.sin(2 * np.pi * 4 * k / 220), np.cos(2 * np.pi * k / 220) + 0.5 * np.cos(np.pi * k))
    for v, share in zip(signals, (1 / 2, 1 / 3)):
        q = np.concatenate([[0.0], np.cumsum(v) * DT])[:, None] * np.ones((1, 2))
        m = hmc.joint_measures(q, DT, 5.0, -10 * np.ones(2), 10 * np.ones(2), 0.01)
        assert abs(m["hf_share"] - share) < 1e-9 and abs(m["hf_share_power"] - share) < 1e-9
    q = np.random.default_rng(0).standard_normal((102, 3)).cumsum(0) * 0.01  # 101 velocity samples
    m = hmc.joint_measures(q, DT, 5.0, -10 * np.ones(3), 10 * np.ones(3), 0.01)
    v = np.diff(q, axis=0) / DT
    p = np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(v.shape[0], DT)
    plain = p[f > 5.0].sum(0) / p[f > 0].sum(0)
    assert abs(m["hf_share"] - plain.mean()) < 1e-12 and abs(m["hf_share_power"] - p[f > 5.0].sum() / p[f > 0].sum()) < 1e-12


def test_target_change_from_the_start_pose(monkeypatch, tmp_path):
    """The targets' change per step counts the first step, from the start pose (the actuators' target at the start) to the first
    target, so that a rollout's T - 1 targets give T - 1 steps, as the kinematic reference's T frames do. Worked by hand on a
    stand-in scene, one finger joint after the palm's, T = 5: the policy's targets 0.3 four times from a start at 0 change once by
    0.3, an RMS of 0.15 over the four steps (the targets alone would give 0); the reference pose's targets 0.2, 0.3, 0.4, 0.5 from
    the same start change by 0.2, 0.1, 0.1 and 0.1, an RMS of sqrt(0.07 / 4) (alone, 0.1); the kinematic reference 0, 0.1, ...,
    0.4 changes by 0.1 a step."""
    from ndm_gym.robots.hands import NUM_PALM

    T, J = 5, NUM_PALM + 1

    class Scene:
        def __init__(self, clip):
            self.qadr, self.lo, self.hi = np.arange(J), -np.ones(J), np.ones(J)
            self.fingers, self.palm_hinges, self.tip_hand = np.array([NUM_PALM]), np.arange(3, NUM_PALM), np.zeros(1, int)

        def contacts_and_frames(self, qpos):
            return np.zeros((len(qpos), 1), bool), np.zeros((len(qpos), 1, 3)), np.zeros((len(qpos), 1, 3))

    monkeypatch.setattr(hmc, "Scene", Scene)
    pose = lambda finger: np.concatenate([np.zeros((len(finger), NUM_PALM)), np.asarray(finger, float)[:, None]], 1)  # noqa: E731
    np.savez(tmp_path / "rollout.npz", qpos=pose([0.0, 0.3, 0.3, 0.3, 0.3]), targets=pose([0.3] * 4), actions=pose([0.0] * 4),
             reference_targets_qpos=pose([0.0, 0.2, 0.3, 0.4, 0.5]), reference_targets=pose([0.2, 0.3, 0.4, 0.5]),
             reference_q=pose([0.0, 0.1, 0.2, 0.3, 0.4]), control_dt=DT)  # fmt: skip
    json.dump({"clip": "stand-in", "iteration": 6000}, open(tmp_path / "metrics.json", "w"))
    out = hmc.measure(str(tmp_path), 5.0, 0.01, {})
    assert abs(out["policy"]["target_change"] - 0.15) < 1e-12 and abs(out["reference_targets"]["target_change"] - np.sqrt(0.07 / 4)) < 1e-12
    assert abs(out["reference_kinematic"]["target_change"] - 0.1) < 1e-12 and out["frames"] == T
    (tmp_path / "next").mkdir()  # an outside review's example: the reference's next poses as the targets change as the reference does
    ref = pose([0.0, 0.4, 0.4, 0.4])
    np.savez(tmp_path / "next" / "rollout.npz", qpos=ref, targets=ref[1:], actions=0 * ref[1:], reference_targets_qpos=ref, reference_targets=ref[1:],
             reference_q=ref, control_dt=DT)  # fmt: skip
    json.dump({"clip": "stand-in", "iteration": 6000}, open(tmp_path / "next" / "metrics.json", "w"))
    out = hmc.measure(str(tmp_path / "next"), 5.0, 0.01, {})
    assert abs(out["policy"]["target_change"] - 0.4 / np.sqrt(3)) < 1e-12
    assert abs(out["reference_kinematic"]["target_change"] - 0.4 / np.sqrt(3)) < 1e-12


def test_main_prints_every_measure(monkeypatch, capsys, tmp_path):
    """The table and the JSON lines hold every measure, hf_share_power beside hf_share, as the mean over a label's dirs."""
    part = lambda k: {x: k + i for i, x in enumerate(hmc.KEYS)} | {"action_change": 9.0, "palm_acc": 1.0, "palm_jerk": 2.0}  # noqa: E731
    monkeypatch.setattr(hmc, "measure", lambda path, *a: {"dir": path, "policy": part(0.0 if path == "a" else 1.0), "reference_targets": part(0.0),
                                                          "reference_kinematic": part(0.0)})  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["hand_motion_check.py", "x=a", "x=b", "--json", str(tmp_path / "m.jsonl")])
    hmc.main()
    lines = capsys.readouterr().out.split("\n")
    k = hmc.KEYS.index("hf_share_power")
    assert "hf_share" in hmc.KEYS and lines[1].split()[2 + k] == "hf_share_power"
    policy = next(line for line in lines[2:] if line.startswith("x ") and " policy " in line)
    assert policy.split()[2 + k] == f"{k + 0.5:.3f}"
    out = [json.loads(line) for line in lines if line.startswith("{")]
    assert out[0]["rollout"] == "policy" and out[0]["n"] == 2 and out[0]["hf_share_power"] == k + 0.5
    rows = [json.loads(line) for line in open(tmp_path / "m.jsonl")]
    assert [r["dir"] for r in rows] == ["a", "b"] and rows[1]["policy"]["hf_share_power"] == k + 1.0


def test_slips():
    """Two fingertips touching at every step: a fingertip still in the object's frame has no slip, one moving 1 mm a step has 1
    mm; the object still in the palm's frame has none, moving 2 mm a step 2 mm; no contact: None."""
    T = 10
    touch = np.ones((T, 2), bool)
    tips = np.zeros((T, 2, 3))
    tips[:, 1, 0] = np.arange(T) * 0.001
    obj = np.zeros((T, 3))
    obj[:, 2] = np.arange(T) * 0.002
    s = hmc.slips(touch, tips, obj)
    assert abs(s["fingertip_slip_mm"] - 0.5) < 1e-9 and abs(s["object_slip_mm"] - 2.0) < 1e-9 and s["held_steps"] == T
    none = hmc.slips(np.zeros((T, 2), bool), tips, obj)
    assert none["fingertip_slip_mm"] is None and none["object_slip_mm"] is None


class _Sim:
    """A stand-in simulator: the state is the last target plus a step count; it never terminates."""

    def __init__(self, n, j):
        self.N, self.device, self.x, self.f = n, "cpu", torch.zeros(n, j), torch.zeros(n, dtype=torch.long)
        self.qpos = self.x

    def state(self):
        return self.x.clone()

    def step(self, target, reset=False):
        self.x = target.clone()
        self.qpos = self.x
        self.f = self.f + 1
        return self.x.clone(), torch.zeros(self.N, dtype=torch.bool), None


class _Task:
    def __init__(self, j, frames):
        self.kin = type("K", (), {"num_joints": j})()
        self.ref = type("R", (), {"frames": frames})()

    def setpoint(self, a, f):
        return a + f.unsqueeze(-1).float()


class _Algo:
    def act(self, s, a_prev, f):
        return a_prev + 0.1


def test_rollout_record(monkeypatch):
    """With ``record`` the rollout is the same and its lists hold each step's action and position targets."""
    import ndm_gym.tasks.hand_tracking as ht

    monkeypatch.setattr(ht, "unflatten_state", lambda s: s)
    out = [rollout(_Sim(3, 2), _Algo(), _Task(2, 5), policy=p) for p in (True, False)]
    rec, rec0 = {}, {}
    with_rec = [
        rollout(_Sim(3, 2), _Algo(), _Task(2, 5), policy=True, record=rec),
        rollout(_Sim(3, 2), _Algo(), _Task(2, 5), policy=False, record=rec0),
    ]
    for a, b in zip(out, with_rec, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert len(rec["actions"]) == len(rec["targets"]) == 4 and torch.allclose(rec["actions"][-1], torch.full((3, 2), 0.4))
    assert torch.equal(rec["targets"][2], rec["actions"][2] + 2) and all(
        torch.equal(t, torch.full((3, 2), float(i))) for i, t in enumerate(rec0["targets"])
    )


def test_scene_with_two_hands(monkeypatch):
    """Two XHands: the scene's finger and palm-hinge columns are both hands', each fingertip knows its hand, the object is
    measured in each palm's frame, and a hand holds the object only with two of its own fingertips."""
    import mujoco

    from tests.test_hand_tracking import XHAND_FINGERS, scene_xml

    model = mujoco.MjModel.from_xml_string(scene_xml(XHAND_FINGERS, True, ("right", "left")))
    monkeypatch.setattr(hmc, "load_scene", lambda clip: model)
    sc = hmc.Scene("two_hands")
    per = 6 + sum(XHAND_FINGERS.values())
    assert sc.fingers.tolist() == [*range(6, per), *range(per + 6, 2 * per)] and sc.palm_hinges.tolist() == [3, 4, 5, per + 3, per + 4, per + 5]
    assert sc.tip_hand.tolist() == [0] * 5 + [1] * 5 and len(sc.palm_sites) == 2
    touch, tips_obj, obj_palm = sc.contacts_and_frames(np.tile(model.qpos0, (3, 1)))
    assert touch.shape == (3, 10) and tips_obj.shape == (3, 10, 3) and obj_palm.shape == (3, 2, 3)
    T = 6
    touch = np.zeros((T, 10), bool)
    touch[:, [0, 5]] = True  # one fingertip of each hand: neither holds
    moving = np.zeros((T, 2, 3))
    moving[:, :, 0] = np.arange(T)[:, None] * 0.001
    assert hmc.slips(touch, np.zeros((T, 10, 3)), moving, sc.tip_hand)["object_slip_mm"] is None
    touch[:, 6] = True  # the left hand's two: it holds, the object moving 1 mm a step in its palm's frame
    s = hmc.slips(touch, np.zeros((T, 10, 3)), moving, sc.tip_hand)
    assert abs(s["object_slip_mm"] - 1.0) < 1e-9 and s["held_steps"] == T
