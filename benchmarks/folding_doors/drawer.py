"""CPU MuJoCo drawer task and a scripted straight pull for checking contact mechanics."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .panda import panda_path

START = np.array([0, 0.35, 0, -1.65, 0, 2.0, np.pi / 4])
SUBSTEPS = 10


def make_model():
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
    fixture = ET.parse(Path(__file__).with_name("drawer.xml"))
    root.find("worldbody").extend(fixture.find("worldbody"))
    root.find("option").set("cone", "elliptic")
    root.find("option").set("impratio", "10")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Drawer:
    """50 Hz control. Actions are seven joint position targets and the gripper width command."""

    def __init__(self):
        self.model = make_model()
        self.data = mujoco.MjData(self.model)
        self.dt = SUBSTEPS * self.model.opt.timestep
        self.stroke = self.model.joint("slide").range[1]
        self.reset()

    @property
    def travel(self):
        return float(self.data.joint("slide").qpos[0])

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
            raise RuntimeError("Expected a settled two-finger grasp with the drawer closed")
        d.time = 0
        self.held = self.steps = 0
        self.done = False
        return self.observe()

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset the completed episode")
        limits = self.model.actuator_ctrlrange
        action = np.asarray(action)
        if action.shape != (8,) or not np.all((action >= limits[:, 0]) & (action <= limits[:, 1])):
            raise ValueError("Expected eight finite Panda targets in actuator range")
        self.data.ctrl[:] = action
        self.steps += 1
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.held = self.held + 1 if self.travel >= 0.9 * self.stroke else 0
        mujoco.mj_forward(self.model, self.data)
        success = self.held * self.model.opt.timestep >= 0.5
        self.done = success or self.steps * self.dt >= 10
        return self.observe(), float(np.clip(self.travel / self.stroke, 0, 1)), self.done, success


def pull(env, grip=0):
    """Follow a smooth 19.5 cm path with a differential IK servo. Never command the slide."""
    m, d = env.model, env.data
    hand = m.body("hand").id
    start = d.xpos[hand].copy()
    rotation = d.xmat[hand].reshape(3, 3).copy()
    jac = np.empty((6, m.nv))
    while not env.done:
        phase = min((env.steps + 1) * env.dt / 2, 1.0)
        target = start - [0.195 * phase**2 * (3 - 2 * phase), 0, 0]
        angular = 0.5 * np.cross(d.xmat[hand].reshape(3, 3).T, rotation.T).sum(axis=0)
        error = np.r_[target - d.xpos[hand], angular]
        mujoco.mj_jacBody(m, d, jac[:3], jac[3:], hand)
        delta = np.linalg.lstsq(jac[:, :7], error, rcond=None)[0]
        _, progress, _, success = env.step(np.r_[d.qpos[:7] + delta, grip])
        yield d.time, progress, env.grasped(), success


if __name__ == "__main__":
    task = Drawer()
    history = list(pull(task))
    print(f"Travel {100 * task.travel:.2f} cm in {task.data.time:.2f} s, grasp maintained: {all(row[2] for row in history)}")
    if not history[-1][-1]:
        raise SystemExit("Opening failed")
