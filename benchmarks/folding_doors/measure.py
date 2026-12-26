"""Control-rate measurements shared by physical rollouts and scripted references."""

import numpy as np


class ControlSamples:
    def __init__(self):
        self.commands = []
        self.contacts = 0

    def sample(self, env):
        self.commands.append(env.data.ctrl.copy())
        self.contacts += int(env.grasped())

    def summary(self):
        n = len(self.commands)
        if n < 2:
            raise ValueError("Two commands are required to measure a change")
        changes = np.abs(np.diff(self.commands, axis=0))
        return dict(
            samples=n,
            contact_samples=self.contacts,
            contact_fraction=self.contacts / n,
            lost_grasp=self.contacts != n,
            arm_mrad=float(1000 * changes[:, :7].mean()),
            gripper_delta=float(changes[:, 7].mean()),
        )
