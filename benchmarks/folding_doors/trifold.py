"""Handle-only round trip for a passive, synchronized folding door."""

from math import cos, radians, sin

import mujoco

from .clearance import Aperture, Panel
from .fixture import PandaFixture, SUBSTEPS, track_x

CLOSED, OPEN = radians(12), radians(76)
LENGTH = 0.48
THICKNESS = 0.006
FRAME = Aperture(LENGTH * cos(CLOSED), -0.10, 0.10, 0.005)
STROKE = FRAME.width - LENGTH * cos(OPEN)
# At the open stop the outer face at the tip is the rightmost obstruction.
MAX_GAP = STROKE - THICKNESS / 2 * sin(OPEN) - 2 * FRAME.margin


def panels(data):
    """Hinge centres in the frame plane, from the simulated bodies, not the commanded angle."""
    origin = data.body("frame").xpos[:2]
    points = [data.body(name).xpos[:2] - origin for name in ("first", "middle", "last")]
    points.append(data.site("tip").xpos[:2] - origin)
    return [Panel(tuple(a), tuple(b), THICKNESS) for a, b in zip(points, points[1:])]


class Trifold(PandaFixture):
    fixture = "trifold.xml"
    rail = "rail"

    def step(self, action):
        """Return observation, clear width in cm, fraction of the open stop and timeout."""
        self.set_action(action)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.done = self.steps * self.dt >= 10
        width = FRAME.widest(panels(self.data))
        # MuJoCo joint stops are compliant. Keep the raw width and bound the score.
        return self.observe(), 100 * width, min(1.0, width / MAX_GAP), self.done


def cycle(env, grip=0):
    """Open for 3.2 s, dwell 0.8 s, then reverse without resetting the simulator."""
    for i in range(1, round(8 / env.dt) + 1):
        t = i * env.dt
        u = max(0.0, min(1.0, t / 3.2, (7.2 - t) / 3.2))
        distance = STROKE * u**3 * (10 - 15 * u + 6 * u * u)
        if env.grasped():
            distance += env.start[0] - env.data.body("hand").xpos[0] - env.travel
        _, cm, fraction, _ = env.step(track_x(env, distance, grip))
        yield t, cm, fraction, env.grasped()


if __name__ == "__main__":
    door = Trifold()
    run = list(cycle(door))
    print(f"Open stop {100 * MAX_GAP:.2f} cm, peak {max(row[1] for row in run):.2f} cm, return error {1000 * abs(door.travel):.2f} mm")
    if not all(row[3] for row in run) or min(row[2] for row in run if 3.5 <= row[0] <= 4) < 0.99 or abs(door.travel) > 0.001:
        raise SystemExit("Round trip failed")
