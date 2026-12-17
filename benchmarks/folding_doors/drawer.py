"""CPU MuJoCo drawer task and a scripted straight pull for checking contact mechanics."""

import mujoco
import numpy as np

from .fixture import PandaFixture, SUBSTEPS, track_x


class Drawer(PandaFixture):
    fixture = "drawer.xml"
    rail = "slide"

    @property
    def stroke(self):
        return self.model.joint(self.rail).range[1]

    def step(self, action):
        self.set_action(action)
        self.steps += 1
        success = False
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            self.held = self.held + 1 if self.travel >= 0.9 * self.stroke else 0
            success = success or self.held * self.model.opt.timestep >= 0.5
        mujoco.mj_forward(self.model, self.data)
        self.done = success or self.steps * self.dt >= 10
        return self.observe(), float(np.clip(self.travel / self.stroke, 0, 1)), self.done, success


def pull(env, grip=0):
    """Follow a smooth 19.5 cm path with a differential IK servo. Never command the slide."""
    while not env.done:
        phase = min((env.steps + 1) * env.dt / 2, 1.0)
        action = track_x(env, 0.195 * phase**2 * (3 - 2 * phase), grip)
        _, progress, _, success = env.step(action)
        yield env.data.time, progress, env.grasped(), success


if __name__ == "__main__":
    task = Drawer()
    history = list(pull(task))
    print(f"Travel {100 * task.travel:.2f} cm in {task.data.time:.2f} s, grasp maintained: {all(row[2] for row in history)}")
    if not history[-1][-1]:
        raise SystemExit("Opening failed")
