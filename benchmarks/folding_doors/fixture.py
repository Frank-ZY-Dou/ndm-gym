"""Shared Panda setup and Cartesian servo for passive fixtures."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .panda import panda_path

START = np.array([0, 0.35, 0, -1.65, 0, 2.0, np.pi / 4])
SUBSTEPS = 10


def make_model(fixture_name, *, rail_layout=False):
    path = panda_path()
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    root.remove(root.find("keyframe"))
    for body in root.iter("body"):
        body.set("gravcomp", "1")
    # Raise finger stiffness for a loaded grasp. Retain the 0..255 width command and force limit.
    grip = root.find("actuator/general[@name='actuator8']")
    grip.set("gainprm", str(1500 * 0.04 / 255))
    grip.set("biasprm", "0 -1500 -40")
    fixture = ET.parse(Path(__file__).with_name(fixture_name))
    if rail_layout:
        # Only for extracting a reduced MjcfLayout. Never step this model.
        if fixture_name != "trifold.xml":
            raise ValueError("Only the synchronized trifold supports rail reduction")
        frame = fixture.find("worldbody/body[@name='frame']")
        frame.remove(frame.find("body[@name='first']"))
        fixture.getroot().remove(fixture.find("equality"))
    root.find("worldbody").extend(fixture.find("worldbody"))
    if fixture.find("equality") is not None:
        root.find("equality").extend(fixture.find("equality"))
    root.find("option").set("cone", "elliptic")
    root.find("option").set("impratio", "10")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class PandaFixture:
    """50 Hz control. Actions are seven joint position targets and the gripper width command."""

    def __init__(self):
        self.model = make_model(self.fixture)
        self.data = mujoco.MjData(self.model)
        self.dt = SUBSTEPS * self.model.opt.timestep
        self.reset()

    @property
    def travel(self):
        return float(self.data.joint(self.rail).qpos[0])

    def grasped(self):
        handle = self.model.geom("handle").id
        touching = set()
        for contact in self.data.contact:
            if handle in contact.geom and contact.efc_address >= 0:
                other = contact.geom1 if contact.geom2 == handle else contact.geom2
                touching.add(self.model.geom_bodyid[other])
        return all(self.model.body(name).id in touching for name in ("left_finger", "right_finger"))

    def observe(self):
        return np.concatenate((self.data.qpos, self.data.qvel))

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = d.ctrl[:7] = START
        d.qpos[7:9] = 0.025
        mujoco.mj_step(m, d, nstep=250)
        mujoco.mj_forward(m, d)
        if not self.grasped() or abs(self.travel) > 0.001 or np.max(np.abs(d.qvel)) > 0.01:
            raise RuntimeError("Expected a settled two-finger grasp with the fixture closed")
        self.start = d.body("hand").xpos.copy()
        self.rotation = d.body("hand").xmat.reshape(3, 3).copy()
        d.time = 0
        self.held = self.steps = 0
        self.done = False
        return self.observe()

    def set_action(self, action):
        if self.done:
            raise RuntimeError("Reset the completed episode")
        limits = self.model.actuator_ctrlrange
        action = np.asarray(action)
        if action.shape != (8,) or not np.all((action >= limits[:, 0]) & (action <= limits[:, 1])):
            raise ValueError("Expected eight finite Panda targets in actuator range")
        self.data.ctrl[:] = action


def track_x(env, distance, grip=0):
    """One differential IK command at a displacement from the initial hand pose."""
    m, d = env.model, env.data
    hand = m.body("hand").id
    jac = np.empty((6, m.nv))
    target = env.start - [distance, 0, 0]
    angular = 0.5 * np.cross(d.xmat[hand].reshape(3, 3).T, env.rotation.T).sum(axis=0)
    error = np.r_[target - d.xpos[hand], angular]
    mujoco.mj_jacBody(m, d, jac[:3], jac[3:], hand)
    delta = np.linalg.lstsq(jac[:, :7], error, rcond=None)[0]
    return np.r_[d.qpos[:7] + delta, grip]
