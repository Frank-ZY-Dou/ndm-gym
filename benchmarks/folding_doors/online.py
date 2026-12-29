"""Online training of SuperTrack or SuperMimic on the drawer or the three-panel door, from the pilot's start.

One run a call, in one simulated world, on one CPU thread. Every fourth transition is followed by one model and one policy update.
"""

import argparse
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from . import conditions, train_drawer, train_trifold
from .fixture import SUBSTEPS
from .trifold import FRAME, MAX_GAP, panels
from ndm_gym.tasks.robomimic_tracking import SceneKinematics
from ndm_gym.worldmodels.mjcf import MjcfLayout

TASKS = {"drawer": train_drawer.DrawerTask, "trifold": train_trifold.TrifoldTask}
PILOT = (300, 1600, 100)  # model, imitation and imagined policy updates on the demonstration
STEPS = 500  # control steps in an episode of 10 s
VELOCITIES = ("end", "mean")
LIMIT, SOFTNESS = 0.15, 0.015  # m, the library's for hand-object tracking (tasks/hand_tracking.py)
SPEEDS = np.array([2.175] * 4 + [2.61] * 3)  # rad/s, the joint speed limits in the Panda's data sheet. The simulation has none
FIXTURE = {"drawer": "cabinet", "trifold": "frame"}  # the fixture's first body. The robot's bodies come before it
UNSTABLE = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)


@dataclass(frozen=True)
class Budget:
    """The same for both methods. ``every``: transitions per pair of updates; ``interval``: transitions between checkpoints."""

    cap: int = 100_000
    interval: int = 5_000
    every: int = 4
    batch: int = 64
    target: int = 18
    start: tuple = field(default=PILOT)

    def __post_init__(self):
        if self.cap < 1 or self.cap % self.interval or self.interval % self.every:
            raise ValueError("The cap must be a multiple of the interval, and the interval of the transitions per update")


def mean_velocity(q, q1, dt):
    """The velocity that carries q to q1 in one control step."""
    return (q1 - q) / dt


def demonstration(name, env, velocity="end"):
    """The pilot's demonstration. ``mean`` replaces the velocity at the end of each control step by the step's mean."""
    data = (train_drawer if name == "drawer" else train_trifold).prepare(env)
    if velocity == "end":
        return data
    q, v = data["states"].split(10, -1)
    mean = mean_velocity(q[:-1].double(), q[1:].double(), data["layout"]["dt"]).float()
    return {**data, "states": torch.cat((q, torch.cat((v[:1], mean))), -1)}


def hold(states):
    """The reference with its last state held, so that a window can start at every step of an episode."""
    return torch.cat((states, states[-1:].expand(STEPS + 5 - len(states), -1)))


def held_widths(data):
    """The door's reference clearances in m, held like the states. The drawer has none."""
    widths = list(map(float, data.get("widths", [])))
    return widths + widths[-1:] * (STEPS + 5 - len(widths)) or None


class Replay:
    """All transitions in order, the demonstration first. A window is ``horizon`` successive transitions of one episode."""

    def __init__(self, capacity, horizon):
        self.horizon, self.size, self.windows, self.length = horizon, 0, 0, 0
        self.q, self.v, self.q1, self.v1 = (torch.empty(capacity, 10) for _ in range(4))
        self.ctrl, self.previous = (torch.empty(capacity, 8) for _ in range(2))
        self.frame, self.starts = (torch.empty(capacity, dtype=torch.long) for _ in range(2))

    def add(self, q, v, ctrl, q1, v1, previous, frame):
        i = self.size
        for store, value in zip((self.q, self.v, self.ctrl, self.q1, self.v1, self.previous), (q, v, ctrl, q1, v1, previous)):
            store[i] = value
        self.frame[i] = frame
        self.size += 1
        self.length = self.length + 1 if frame else 1
        if self.length >= self.horizon:
            self.starts[self.windows] = self.size - self.horizon
            self.windows += 1

    def sample(self, count, rng):
        """States (horizon + 1, count, 10) twice, controls, and the first state's frame and previous action."""
        start = self.starts[torch.randint(self.windows, (count,), generator=rng)]
        index = start + torch.arange(self.horizon)[:, None]
        q, v = (torch.cat((now[index], after[index[-1:]])) for now, after in ((self.q, self.q1), (self.v, self.v1)))
        return q, v, self.ctrl[index], self.frame[start], self.previous[start]


class Failure:
    """The library's rule for hand-object tracking: a training episode fails once the hand or the fixture is over LIMIT from its reference.

    The simulator's episode ends there. SuperMimic's imagined rewards and value are weighed by the survival before them, as in the
    library's hand-object tracking and in its authors' code. SuperTrack's loss has no reward and no value, so nothing changes in it.
    """

    def __init__(self, env, algo):
        self.body, q = env.data.body("hand"), algo.task.q
        self.kinematics = SceneKinematics(algo.layout, (self.body.id,))
        self.hand, self.travel = self.kinematics(q)[:, 0], q[:, 9]

    def failed(self, travel, frame):
        """In the simulator, after the step to this frame of the reference."""
        hand = np.linalg.norm(self.body.xpos - self.hand[frame].numpy())
        return bool(max(hand, abs(travel - self.travel[frame].item())) > LIMIT)

    def survival(self, q, frame):
        """In imagined states: the probability that neither distance is over the limit, as a sigmoid and differentiable in the positions."""
        hand = torch.linalg.vector_norm(self.kinematics(q)[..., 0, :] - self.hand[frame], dim=-1)
        errors = torch.stack((hand, (q[..., 9] - self.travel[frame]).abs()))
        return (1 - torch.sigmoid((errors - LIMIT) / SOFTNESS)).prod(0)


def model_update(algo, windows):
    q, v, ctrl, _, _ = windows
    loss = algo.wm_loss(q, v, ctrl)
    algo.opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(algo.wm.parameters(), 1.0, error_if_nonfinite=True)
    algo.opt_wm.step()
    return loss.item()


def policy_update(algo, windows):
    q, v, _, frame, previous = windows
    return algo.policy_update((q[0], v[0]), frame, previous)[0].item()


def begin(name, data, method, seed, imitation, actor_lr, budget):
    """The pilot's training on the demonstration, without its imitation updates if ``imitation`` is off."""
    torch.manual_seed(seed)
    layout, states, ctrl = MjcfLayout(**data["layout"]), data["states"], data["ctrl"]
    task = TASKS[name](states, layout.dt, data["start"])
    algo = train_drawer.build(layout, method, task, "cpu")
    q, v, actions = task.q, task.v, (ctrl - task.ctrl_mid) / task.ctrl_half
    previous = torch.cat((torch.zeros_like(actions[:1]), actions[:-1]))
    algo.pi.norm.update(torch.cat((q[:-1], q[1:]), -1))
    algo.wm.update_norms(q[:-1], v[:-1], ctrl, q[1:], v[1:])
    replay, rng = Replay(budget.cap + len(ctrl), algo.horizon), torch.Generator().manual_seed(seed)
    for i in range(len(ctrl)):
        replay.add(q[i], v[i], ctrl[i], q[i + 1], v[i + 1], previous[i], i)
    models, imitations, policies = budget.start
    for _ in range(models):
        model_update(algo, replay.sample(budget.batch, rng))
    for _ in range(imitations if imitation else 0):
        algo.supervised_update(q[:-1], q[1:], actions)
    algo.opt_pi = torch.optim.Adam(algo.pi.parameters(), lr=actor_lr)
    for _ in range(policies):
        policy_update(algo, replay.sample(budget.batch, rng))
    algo.task = TASKS[name](hold(states), layout.dt, data["start"])
    algo.reference_actions = states.new_zeros((algo.task.frames - 1, algo.task.action_dim))
    return algo, replay, rng


class World:
    """One fixture for the training episodes. An episode ends as in the pilot's evaluation: on success or after 10 s."""

    def __init__(self, name):
        self.name, self.env = name, conditions.ENVS[name]()

    def reset(self):
        self.env.reset()
        self.held = self.steps = 0
        return self.state()

    def state(self):
        return self.env.observe() if self.name == "drawer" else train_trifold.reduced(self.env)

    def step(self, target):
        """The state after one control step, whether the episode has ended and whether the fixture is open."""
        env = self.env
        if self.name == "drawer":
            _, _, done, success = env.step(target)
        else:
            env.set_action(target)
            success = False
            for _ in range(SUBSTEPS):
                mujoco.mj_step(env.model, env.data)
                mujoco.mj_fwdPosition(env.model, env.data)
                self.held = self.held + 1 if FRAME.widest(panels(env.data)) >= 0.9 * MAX_GAP else 0
                success |= self.held * env.model.opt.timestep >= 0.5
            mujoco.mj_forward(env.model, env.data)
            self.steps += 1
            done = success or self.steps == STEPS
        if any(env.data.warning[kind].number for kind in UNSTABLE):
            raise FloatingPointError("The simulation became unstable")
        return self.state(), done, bool(success)


def transitions(world, algo, seed, noise, velocity, log, failure=None):
    """Training episodes, one transition at a time: a drawn condition, the live policy and Gaussian exploration.

    Conditions and exploration have their own streams, the same for both methods and with or without imitation.
    With ``failure`` an episode also ends with the first transition that fails.
    """
    drawn, explore = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    task = algo.task
    while True:
        with conditions.applied(world.env, conditions.draw(world.name, drawn)):
            state, previous, frame, done = world.reset(), task.q.new_zeros(8), 0, False
            while not done:
                q, v = task.q.new_tensor(state).split(10)
                with torch.no_grad():
                    action = algo.pi(task.obs((q, v), previous), task.q[frame + 1], algo.reference_actions[frame])
                    action = (action + task.q.new_tensor(noise * explore.standard_normal(8))).clamp(-1, 1)
                    target = task.setpoint(action)
                after, done, success = world.step(target.numpy())
                if velocity == "mean":
                    after = np.r_[after[:10], mean_velocity(state[:10], after[:10], task.dt)]
                q1, v1 = task.q.new_tensor(after).split(10)
                if failure is not None and not done and failure.failed(after[9], frame + 1):
                    done = True
                    log["failed"] += 1
                log["contact_samples"] += world.env.grasped()
                log["episodes"] += done
                log["opened"] += success
                yield q, v, target, q1, v1, previous, frame
                state, previous, frame = after, action, frame + 1


class Motion:
    """How a policy moves, at the control samples of an evaluation: the arm's joint speeds and what touches the fixture beside its handle."""

    def __init__(self, name, env):
        self.env, self.first, self.handle = env, env.model.body(FIXTURE[name]).id, env.model.geom("handle").id
        self.fingers = {env.model.body(side).id for side in ("left_finger", "right_finger")}
        self.speed, self.link, self.finger = 0.0, 0, 0

    def append(self, _):
        """The pilots' evaluation calls this after every control step, where it can record a trajectory."""
        m, d = self.env.model, self.env.data
        self.speed = max(self.speed, float(np.max(np.abs(d.qvel[:7]) / SPEEDS)))
        parts = set()
        for contact in d.contact:
            bodies = sorted((m.geom_bodyid[geom], geom) for geom in contact.geom)
            if contact.efc_address >= 0 and 0 < bodies[0][0] < self.first <= bodies[1][0] and bodies[1][1] != self.handle:
                parts.add(bodies[0][0])
        self.link += bool(parts - self.fingers)
        self.finger += bool(parts & self.fingers)

    def summary(self):
        """The highest speed as a share of its joint's limit, and the samples with the hand or an arm link, and with a finger, on the fixture."""
        return dict(joint_speed=self.speed, link_samples=self.link, finger_samples=self.finger)


def assess(name, env, algo, widths, items, motion=False):
    """The pilot's evaluation, without exploration, under each condition. ``motion`` adds the columns of Motion."""
    rows = []
    for index, condition in enumerate(items):
        watch = Motion(name, env) if motion else None
        with conditions.applied(env, condition):
            if name == "drawer":
                row = train_drawer.evaluate(env, algo, condition["rail"], watch)
                row["opening_cm"] = row.pop("travel_cm")
                row.pop("friction_N")
            else:
                row = train_trifold.evaluate(env, algo, widths, condition["rail"], watch)
                row["opening_cm"] = row.pop("gap_cm")
                row.pop("damping")
        rows.append({"condition": index, **condition, **row, **(watch.summary() if motion else {})})
    return rows


class Table:
    """A CSV file that grows by rows with the same columns."""

    def __init__(self, path):
        self.stream, self.writer = path.open("x", newline=""), None

    def add(self, *rows):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(rows[0]), lineterminator="\n")
            self.writer.writeheader()
        self.writer.writerows(rows)
        self.stream.flush()


def processor():
    """The CPU's model name, as Linux gives it."""
    names = [line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
    return names[0] if names else "unknown"


def run(name, method, seed, output, *, imitation, actor_lr, noise, velocity="end", end_on_failure=False, budget=Budget(), items=None, report=print):
    """Train until ``target`` of the validation conditions open or ``cap`` transitions. Validate and save at 0 and at every interval.

    ``end_on_failure`` changes the training episodes only (Failure). The start, the validation and the test stay as they are.
    """
    if velocity not in VELOCITIES:
        raise ValueError(f"The recorded velocity is one of {VELOCITIES}")
    if noise < 0 or actor_lr <= 0:
        raise ValueError("The exploration must not be negative and the actor rate must be positive")
    items = conditions.load(name, "validation") if items is None else items
    output.mkdir(parents=True, exist_ok=False)
    seconds, clock = dict.fromkeys(("start", "collect", "model", "policy", "validation"), 0.0), time.perf_counter()

    def phase(key):
        nonlocal clock
        now = time.perf_counter()
        seconds[key] += now - clock
        clock = now

    world, checks = World(name), conditions.ENVS[name]()
    data = demonstration(name, checks, velocity)
    algo, replay, rng = begin(name, data, method, seed, imitation, actor_lr, budget)
    failure = Failure(world.env, algo) if end_on_failure else None
    if failure is not None and method == "supermimic":
        algo.survival = failure.survival
    widths = held_widths(data)
    config = dict(fixture=name, method=method, seed=seed, imitation=imitation, actor_lr=actor_lr, noise=noise, velocity=velocity)
    config |= dict(budget=vars(budget), demo_transitions=len(data["ctrl"]), conditions=hashlib.sha256(json.dumps(items).encode()).hexdigest())
    config |= dict(end_on_failure=end_on_failure, cpu=processor(), threads=torch.get_num_threads(), cuda_visible=torch.cuda.is_available())
    config |= dict(torch=torch.__version__, mujoco=mujoco.__version__, numpy=np.__version__)
    (output / "config.json").write_text(json.dumps(config, indent=1))
    phase("start")
    counts = ("episodes", "opened", "contact_samples", *(["failed"] if failure else []))
    new = lambda: dict.fromkeys(counts, 0) | dict(model_loss=0.0, policy_loss=0.0)  # noqa: E731
    log, count, validation = new(), 0, 0
    source = transitions(world, algo, seed, noise, velocity, log, failure)
    checked, trained = Table(output / "validation.csv"), Table(output / "training.csv")
    while True:
        if count % budget.interval == 0:
            rows = assess(name, checks, algo, widths, items)
            validation += sum(row["samples"] for row in rows)
            opened = sum(row["success"] for row in rows)
            checked.add(*({"transitions": count, **row} for row in rows))
            if count:
                trained.add({"transitions": count, **log})
                log.update(new())
            torch.save({**algo.state_dict(), "widths": widths, "transitions": count}, output / f"{count:06d}.pt")
            phase("validation")
            report(json.dumps(dict(transitions=count, opened=opened)), flush=True)
            if opened >= budget.target or count == budget.cap:
                break
        replay.add(*next(source))
        count += 1
        phase("collect")
        if count % budget.every == 0:
            fresh = slice(replay.size - budget.every, replay.size)
            algo.wm.update_norms(replay.q[fresh], replay.v[fresh], replay.ctrl[fresh], replay.q1[fresh], replay.v1[fresh])
            log["model_loss"] += model_update(algo, replay.sample(budget.batch, rng))
            phase("model")
            log["policy_loss"] += policy_update(algo, replay.sample(budget.batch, rng))
            phase("policy")
    source.close()
    done = dict(transitions=count, reached=opened >= budget.target, zero_step=count == 0, opened=opened)
    done |= dict(updates=count // budget.every, validation_transitions=validation, seconds=seconds)
    (output / "done.json").write_text(json.dumps(done, indent=1))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", choices=TASKS, required=True)
    parser.add_argument("--method", choices=train_drawer.METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--imitation", action=argparse.BooleanOptionalAction, required=True, help="Keep or leave out the pilot's imitation updates")
    parser.add_argument("--actor-lr", type=float, default=1e-5, help="The pilot's by default")
    parser.add_argument("--noise", type=float, required=True, help="Standard deviation of the exploration, in units of the normalized action")
    parser.add_argument("--velocity", choices=VELOCITIES, default="end", help="At the control step's end, or its change of position over its length")
    parser.add_argument("--end-on-failure", action="store_true", help=f"End a training episode {100 * LIMIT:.0f} cm from the reference")
    parser.add_argument("--cap", type=int, default=Budget.cap, help="Most online transitions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if mujoco.__version__ != "3.15.0":
        parser.error("Install mujoco==3.15.0")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    options = dict(imitation=args.imitation, actor_lr=args.actor_lr, noise=args.noise, velocity=args.velocity, end_on_failure=args.end_on_failure)
    print(json.dumps(run(args.fixture, args.method, args.seed, args.output, **options, budget=Budget(cap=args.cap))))


if __name__ == "__main__":
    main()
