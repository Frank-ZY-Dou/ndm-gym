"""Validation and test conditions of the online comparison: 20 and 20 per fixture, drawn with seed 28 and kept where the scripted controller opens."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import mujoco
import numpy as np

from .drawer import Drawer, pull
from .trifold import MAX_GAP, Trifold, cycle

PATH = Path(__file__).with_name("conditions.json")
SEED, COUNT = 28, 20
SPLITS = ("validation", "test")
ENVS = {"drawer": Drawer, "trifold": Trifold}
MOVING = {"drawer": ("drawer",), "trifold": ("first", "middle", "last", "carriage")}
# The passive rail's own value at the pilot's nominal setting: friction loss in N for the drawer, damping in N s/m for the door.
NOMINAL = {"drawer": 1.0, "trifold": 2.0}
# The pilot's range, 0.5 to 2 times, for the moving bodies' mass and inertia and for the rail's value. Uniform in the logarithm.
FACTORS = {"mass": (0.5, 2.0), "rail": (0.5, 2.0)}


def rail_field(env):
    """The model array that holds the rail's value and the rail's index in it."""
    drawer = isinstance(env, Drawer)
    return (env.model.dof_frictionloss if drawer else env.model.dof_damping), env.model.joint(env.rail).dofadr[0]


@contextmanager
def applied(env, condition):
    """The fixture under one condition. The model's own values return afterwards, also after an error."""
    m, bodies = env.model, [env.model.body(name).id for name in MOVING["drawer" if isinstance(env, Drawer) else "trifold"]]
    field, rail = rail_field(env)
    mass, inertia, value = m.body_mass[bodies].copy(), m.body_inertia[bodies].copy(), field[rail]
    scratch = mujoco.MjData(m)
    try:
        m.body_mass[bodies] = condition["mass"] * mass
        m.body_inertia[bodies] = condition["mass"] * inertia
        field[rail] = condition["rail"]
        mujoco.mj_setConst(m, scratch)
        yield env
    finally:
        m.body_mass[bodies], m.body_inertia[bodies], field[rail] = mass, inertia, value
        mujoco.mj_setConst(m, scratch)


def draw(name, rng):
    """One condition: the mass factor and the rail's value in its own unit, with four digits so that the file holds it exactly."""
    factors = {key: float(np.exp(rng.uniform(np.log(low), np.log(high)))) for key, (low, high) in FACTORS.items()}
    return {"mass": float(f"{factors['mass']:.4g}"), "rail": float(f"{NOMINAL[name] * factors['rail']:.4g}")}


def opens(name, env, condition):
    """Whether the scripted controller opens the fixture with both fingers in contact at every control sample."""
    with applied(env, condition):
        env.reset()
        if name == "drawer":
            history = list(pull(env))
            return bool(history[-1][3] and all(row[2] for row in history))
        widths, contact = [], True
        for t, cm, _, grasped in cycle(env):
            widths.append(cm / 100)
            contact &= grasped
            if t >= 4:
                break
        return bool(contact and min(widths[-25:]) >= 0.9 * MAX_GAP)


def generate():
    """Draws in order; the first 20 that the script opens are for validation, the next 20 for the test."""
    out = {"seed": SEED, "mujoco": mujoco.__version__, "factors": FACTORS, "nominal": NOMINAL}
    for index, (name, env) in enumerate(ENVS.items()):
        rng, env, kept, screened = np.random.default_rng([SEED, index]), env(), [], []
        while len(kept) < COUNT * len(SPLITS):
            condition = draw(name, rng)
            (kept if opens(name, env, condition) else screened).append(condition)
        out[name] = {split: kept[i * COUNT : (i + 1) * COUNT] for i, split in enumerate(SPLITS)} | {"screened_out": screened}
    return out


def load(name, split):
    """The committed conditions of one fixture and split."""
    data = json.loads(PATH.read_text())
    if split not in SPLITS or len(data[name][split]) != COUNT:
        raise ValueError(f"Expected {COUNT} conditions of a split in {SPLITS}")
    return data[name][split]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=PATH)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(generate(), stream, indent=1)
        stream.write("\n")
