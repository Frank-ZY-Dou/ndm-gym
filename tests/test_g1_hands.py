"""ndm_gym.robots.g1_hands and tools/build_g1_hand_task.py: the hand's mount on the wrist, the yaw helpers, the smoothing
before the lift, a frozen hinge and the walk's resampling."""

import os
import sys

import mujoco
import numpy as np
import pytest

from ndm_gym.robots import g1_hands
from ndm_gym.robots.g1 import MJCF_PATH as G1_MJCF

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from build_g1_hand_task import WALK_FPS, resample  # noqa: E402
from build_g1_wholebody_clip import low_pass, smooth_joints  # noqa: E402
from hoi_motion_check import Feet, mean, measure  # noqa: E402


@pytest.mark.parametrize("side", ["left", "right"])
def test_mount_rotation(side):
    """The fingers along the forearm (the wrist's x), the index's side up (its z), the palm toward the body's middle; a
    mirrored hand's axes are refused."""
    distal, radial = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    palmar = np.cross(distal, radial) * (1 if side == "left" else -1)  # a right palm faces down with the index to the left
    axes = np.stack((distal, radial, palmar), axis=1)
    rotation = g1_hands.mount_rotation(axes, side)
    np.testing.assert_allclose(rotation @ distal, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(rotation @ radial, [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(rotation @ palmar, [0, -1 if side == "left" else 1, 0], atol=1e-12)
    with pytest.raises(ValueError):
        g1_hands.mount_rotation(axes * np.array([1, 1, -1]), side)


def test_yaw():
    for yaw in (-2.5, -0.3, 0.0, 1.2, 3.0):
        assert g1_hands.quat_yaw(np.array(g1_hands.yaw_quat(yaw))) == pytest.approx(yaw)
    tilt = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])  # a small roll keeps the yaw
    assert g1_hands.quat_yaw(g1_hands.pelvis_quat(0.7, tilt)) == pytest.approx(0.7, abs=1e-12)


def test_soften():
    """Smoothed before the lift, the solved joints from it on, a fade between."""
    rng = np.random.default_rng(0)
    solutions = rng.normal(size=(60, 3))
    out = g1_hands.soften(solutions, until=30)
    np.testing.assert_array_equal(out[30:], solutions[30:])
    assert np.abs(np.diff(out[:20], axis=0)).mean() < 0.5 * np.abs(np.diff(solutions[:20], axis=0)).mean()


def test_solid_hands():
    """A hand's links collide as their meshes' convex hulls: one shape per meshed link in place of the clip's own, a contact
    pair with each of the object's shapes with the clip's parameters (the link's, or its palm's where it had none), no pair
    between two links, and unchanged masses."""
    cube = "-1 -1 -1 1 -1 -1 1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1 1 -1 1 1"
    spec = mujoco.MjSpec.from_string(f"""<mujoco><asset><mesh name="palm" vertex="{cube}" scale="0.03 0.04 0.07"/>
      <mesh name="link" vertex="{cube}" scale="0.008 0.01 0.02"/></asset><worldbody>
      <body name="right_hand_base"><inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/><freejoint/>
        <geom type="mesh" mesh="palm" group="1" contype="0" conaffinity="0"/>
        <geom name="collision_hand_right_palm_0" type="box" size="0.01 0.04 0.04" group="3" contype="0" conaffinity="0"/>
        <body name="right_thumb_intermediate" pos="0 0 0.1"><inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/><joint/>
          <geom type="mesh" mesh="link" pos="0 0 0.02" group="1" contype="0" conaffinity="0"/>
          <body name="right_thumb_distal" pos="0 0 0.04"><inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/><joint/>
            <geom type="mesh" mesh="link" group="1" contype="0" conaffinity="0"/>
            <geom name="collision_hand_right_thumb_0" type="capsule" size="0.005 0.02" group="3" contype="0" conaffinity="0"/></body></body></body>
      <body name="right_object" pos="0.045 0 0"><freejoint/><geom name="right_object_0" type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/></body>
      </worldbody><contact><pair name="a" geom1="collision_hand_right_palm_0" geom2="right_object_0" condim="3"/>
      <pair name="b" geom1="collision_hand_right_thumb_0" geom2="right_object_0" condim="4"/>
      <pair name="c" geom1="collision_hand_right_palm_0" geom2="collision_hand_right_thumb_0"/></contact></mujoco>""")
    before = spec.compile()
    assert g1_hands.solid_hands(spec) == 3
    model = mujoco.MjModel.from_xml_string(spec.compile() and spec.to_xml())
    np.testing.assert_allclose(model.body_mass, before.body_mass)
    np.testing.assert_allclose(model.body_inertia, before.body_inertia)
    shapes = {model.geom(g).name: model.body(model.geom_bodyid[g]).name for g in range(model.ngeom) if model.geom(g).name.startswith("collision_hand_")}
    assert sorted(shapes.values()) == ["right_hand_base", "right_thumb_distal", "right_thumb_intermediate"]
    pairs = {model.body(model.geom_bodyid[a]).name: int(dim) for a, dim in zip(model.pair_geom1, model.pair_dim)}
    assert model.npair == 3 and pairs == {"right_hand_base": 3, "right_thumb_intermediate": 3, "right_thumb_distal": 4}
    # the object 25 mm off the palm's box is 5 mm inside the palm as it looks
    depth = []
    for m in (before, model):
        data = mujoco.MjData(m)
        mujoco.mj_forward(m, data)
        depth.append(max((-float(c.dist) for c in data.contact), default=0.0))
    assert depth[0] == 0.0 and depth[1] == pytest.approx(0.005, abs=1e-6)


def test_freeze():
    """A frozen hinge leaves its body where the joint at that angle put it."""
    quat = np.array([0.9, 0.1, 0.2, 0.3]) / np.linalg.norm([0.9, 0.1, 0.2, 0.3])  # unit, as the models' body orientations are
    xml = f"""<mujoco><worldbody><body name="a" pos="0.1 0.2 0.3" quat="{' '.join(map(str, quat))}">
             <joint name="h" axis="0.3 0.4 1" pos="0.05 -0.02 0.1"/><geom size="0.1" pos="0.2 0 0"/></body></worldbody></mujoco>"""
    spec = mujoco.MjSpec.from_string(xml)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[0] = 0.7
    mujoco.mj_kinematics(model, data)
    g1_hands.freeze(spec, "h", "a", 0.7)
    frozen = spec.compile()
    frozen_data = mujoco.MjData(frozen)
    mujoco.mj_kinematics(frozen, frozen_data)
    assert frozen.njnt == 0
    np.testing.assert_allclose(frozen_data.geom_xpos, data.geom_xpos, atol=1e-12)
    np.testing.assert_allclose(frozen_data.geom_xmat, data.geom_xmat, atol=1e-12)


def test_resample():
    """The walk at another rate: its rows at whole frames, interpolated between them, unit quaternions."""
    rng = np.random.default_rng(1)
    quat = rng.normal(size=(10, 4))
    walk = np.concatenate((rng.normal(size=(10, 3)), quat / np.linalg.norm(quat, axis=1, keepdims=True), rng.normal(size=(10, 29))), axis=1)
    out = resample(walk, 2.0, 5, 1.0 / WALK_FPS)
    np.testing.assert_allclose(out[:, 7:], walk[2:7, 7:])
    np.testing.assert_allclose(np.linalg.norm(out[:, 3:7], axis=1), 1.0)
    half = resample(walk, 2.5, 1, 1.0 / WALK_FPS)
    np.testing.assert_allclose(half[0, :3], (walk[2, :3] + walk[3, :3]) / 2)


TEA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "spider", "processed", "gigahand", "inspire", "bimanual", "p36-tea")


@pytest.mark.skipif(not os.path.exists(os.path.join(TEA, "0", "trajectory_kinematic.npz")), reason="the tea clip (tools/download_hand_clips.py)")
@pytest.mark.skipif(not os.path.exists(G1_MJCF), reason="the G1's model (scripts/setup.sh)")
def test_build_and_compile(tmp_path, monkeypatch):
    """The standing G1 task from the tea clip's first 40 frames, on the CPU: its scene compiles, each hand is its arm's seven
    hinges (position servos of stiffness 1,000 on joints of armature 1) then its twelve finger joints, the G1's own shapes
    take no contacts, the kinematics follow MuJoCo's and train_hand builds the task."""
    import torch

    import build_g1_hand_task
    from ndm_gym.robots.hands import HandKinematics, hand_joints, hand_keypoints
    from ndm_gym.train_hand import build

    # the clip's directory and its three parents mirrored (the scene's meshes are relative to them), its trial cut short
    real, task = os.path.dirname(os.path.dirname(os.path.dirname(TEA))), tmp_path / "gigahand"
    for child in ("inspire", "bimanual", "p36-tea", "0"):
        task.mkdir()
        for entry in os.listdir(real):
            if entry != child:
                os.symlink(os.path.join(real, entry), task / entry)
        real, task = os.path.join(real, child), task / child
    task.mkdir()
    task = task.parent
    qpos = np.load(os.path.join(TEA, "0", "trajectory_kinematic.npz"))["qpos"][:40]
    np.savez(task / "0" / "trajectory_kinematic.npz", qpos=qpos)
    out = tmp_path / "g1"
    monkeypatch.setattr(sys, "argv", ["build_g1_hand_task.py", "--clip", str(task / "0"), "--out", str(out)])
    build_g1_hand_task.main()

    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    joints, starts, palm = hand_joints(model)
    assert starts == [0, 19] and len(joints) == 38 == model.nu
    arms = [j for j in joints if j in palm]
    assert len(arms) == 14 and all(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in arms)
    assert all(model.dof_armature[model.jnt_dofadr[j]] == 1.0 for j in arms)
    servos = [a for a in range(model.nu) if int(model.actuator_trnid[a, 0]) in palm]
    assert all(model.actuator_gainprm[a, 0] == 1000.0 and model.actuator_biasprm[a, 1] == -1000.0 for a in servos)
    g1_shapes = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.split("_")[0] in ("pelvis", "torso", "waist")]
    assert g1_shapes and all(model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0 for g in g1_shapes)

    kin = HandKinematics(model, "cpu")
    assert kin.num_hands == 2 and kin.palm_translations == []
    data = mujoco.MjData(model)
    sites = [s for hand in hand_keypoints(model) for s in hand]
    q = kin.q_lo + (kin.q_hi - kin.q_lo) * torch.rand(3, kin.num_joints, generator=torch.Generator().manual_seed(0))
    keypoints, _ = kin.forward(q)
    for i in range(3):
        data.qpos[model.jnt_qposadr[joints]] = q[i].double().numpy()
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(keypoints[i].numpy(), data.site_xpos[sites], atol=1e-4)
    _, _, built = build(str(out / "0"), "cpu")
    assert built.ref.frames > 0 and built.kin.num_joints == 38


def test_smooth_joints():
    """The clip's low-pass: a line and the end values unchanged, half the power at the cutoff, jitter gone; only the named
    joints change, and a quaternion that switches sign comes out as the same rotation with a unit norm."""
    dt, t = 0.02, np.arange(400) * 0.02
    line = np.stack((t, 1 - 2 * t), axis=1)
    np.testing.assert_allclose(low_pass(line, dt, 3.0), line, atol=1e-12)
    wave = lambda hz: np.sin(2 * np.pi * hz * t)[:, None]  # noqa: E731
    gain = lambda hz: np.abs(low_pass(wave(hz), dt, 3.0)[100:300]).max() / np.abs(wave(hz)[100:300]).max()  # noqa: E731
    assert gain(3.0) == pytest.approx(np.sqrt(0.5), abs=0.01) and gain(0.3) > 0.99 and gain(12.0) < 0.01
    for cutoff in (0.0, -1.0, 0.01):  # no low-pass, and a kernel longer than the clip
        with pytest.raises(ValueError):
            low_pass(line, dt, cutoff)
    geom = '<geom size="0.1"/>'
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><joint name="leg"/>{geom}<body><joint name="finger"/>{geom}</body></body>'
        f'<body><freejoint name="object"/>{geom}</body></worldbody></mujoco>')  # fmt: skip
    qpos = np.zeros((len(t), model.nq))
    qpos[:, 0] = qpos[:, 1] = wave(12.0)[:, 0]
    qpos[:, 5], qpos[:, 8] = np.cos(t / 2), np.sin(t / 2)
    qpos[150:, 5:9] *= -1
    out = smooth_joints(model, qpos, ["finger", "object"], dt, 3.0)
    np.testing.assert_array_equal(out[:, 0], qpos[:, 0])
    assert np.abs(out[100:300, 1]).max() < 0.01
    np.testing.assert_allclose(np.linalg.norm(out[:, 5:9], axis=1), 1, atol=1e-12)
    assert np.abs((out[:, 5:9] * qpos[:, 5:9]).sum(1)).min() > 1 - 1e-5


def test_whole_body_motion_check(tmp_path):
    """tools/hoi_motion_check.py: a foot that slides on the ground slips by its step, a rolling or lifted one does not; the
    jerk and the share above the cutoff of a joint's sine; feet of other shapes are refused."""
    ankle = '<body name="{0}_ankle_roll_link" pos="0 {1} 0"><joint name="{0}_ankle_roll_joint" axis="0 1 0"/><geom size="0.1"/></body>'
    xml = f'<mujoco><worldbody><body name="pelvis"><freejoint/><geom size="0.1"/>{ankle.format("left", 1)}{ankle.format("right", -1)}</body></worldbody></mujoco>'
    path = tmp_path / "robot.xml"
    path.write_text(xml)
    names, T, dt = ["left_ankle_roll_joint", "right_ankle_roll_joint"], 200, 0.02
    feet, quat, still = Feet(str(path), names), np.tile([1.0, 0, 0, 0], (T, 1)), np.zeros((T, 2))
    x = 0.01 * np.arange(T)
    root = np.stack([x, 0 * x, 0 * x + 0.1], 1)
    assert feet.slip(root, quat, still, 0.005) == pytest.approx((0.01, 1.0))
    rolling = np.repeat(x[:, None] / 0.1, 2, axis=1)  # the ball turns about y by the distance over its radius
    assert feet.slip(root, quat, rolling, 0.005)[0] < 1e-4
    assert feet.slip(root + [0, 0, 0.1], quat, still, 0.005) == (0.0, 0.0)
    wave = np.sin(2 * np.pi * 10 * dt * np.arange(T))[:, None]
    out = measure({"root_pos": root, "root_quat_wxyz": quat, "joint_pos": np.repeat(wave, 2, axis=1), "object_pos": root}, names, feet, dt, 5.0, 0.005)
    assert set(out) == {"legs", "object", "feet"} and out["legs"]["high_share"] > 0.99 and out["object"]["jerk"] < 1e-6
    assert out["feet"]["pairs"] == 2 * (T - 1)
    short = {**out, "feet": {"slip_mm": 0.0, "contact": 1.0, "pairs": 2}}  # an episode's slip weighs as its steps in contact
    assert mean([out, short])["feet"]["slip_mm"] == pytest.approx(out["feet"]["slip_mm"] * (T - 1) / T)
    path.write_text(xml.replace('<geom size="0.1"/></body>', '<geom type="box" size="0.1 0.1 0.1"/></body>'))
    with pytest.raises(ValueError, match="not spheres"):
        Feet(str(path), names)
