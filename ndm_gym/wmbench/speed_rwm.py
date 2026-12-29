"""Throughput of RWM's world model in its authors' own code: the step that their training takes in imagination, timed as
``speed_pair.py --single --mode ndm --replay`` times this library's world models.

One call is ``RecurrentDynamics.step`` of https://github.com/leggedrobotics/rsl_rl_rwm (BSD-3-Clause) at the commit below, of 7 December
2026; the tag rwm-v2.0 has moved to a newer commit since. Their ``MBPOPPO`` calls it for every imagined step. Nothing of their code is copied
here: --rsl_rl_rwm names a checkout, and anything but an unchanged one of that commit is refused. The step runs as it does there: in inference
mode, with PyTorch's default precision, nothing compiled, the network in the mode that their training leaves it in.

A step goes from the state and the action to the next state, as in the other rows. The state is 68 numbers of the G1, seen from the robot
as in the authors' examples: the root's height, the direction of gravity, the joint angles, the root's linear and angular velocity, the
joint velocities. They do not say where the robot stands and which way it faces. So two rows are written, with the same network, start
states and setpoints:

- ``rwm_single_*``: the authors' step as they wrote it, on their ``EuclideanStateRepresentation``, the flat vector of these numbers;
- ``rwm_single_*_pose``: the horizontal position and the heading are moved too, by the predicted velocities (``move_pose``). A policy that
  follows a motion in the room needs them.

The function also asks a task, through the authors' extension point, for rewards, terminations, observations and the next goals; the other
rows hold none of these, so ``state_only_task`` answers at once, with constants. What the function does by itself stays inside: the
normalization, the recurrent network, the heads of all ensemble members, the choice of one member, the label's sigmoid, the check that the
state stays within the replay's range, the action history and the members' disagreement.

The network has the sizes of the authors' G1 examples: two GRU layers of 256, heads of 128 and five ensemble members, as offline; online
they use one (--members 1). --checkpoint takes the weights from a file of their trainer, --replay the start states and setpoints from
recorded windows, as speed_pair's --replay. --fresh needs neither file: new weights and, without --replay, drawn states and setpoints. A
step runs the same operators on the same sizes either way (tests/test_speed_rwm.py).

The workload is that of speed_pair's --replay: every segment starts from its windows' first states, here with an empty history, as the
authors' code starts a state right after a reset; the warm-up and the synchronization are the same, and restarts are not timed. The replay
holds the windows, whose states give the range of the check. Beside its time a row says how many operators a step runs one after the other,
views included (counted in one more step after the timing), and how many of them this library's code asks for. In the authors' step that is
one, which takes the step's setpoint.

--row times the same step at the sizes of another task (``ROWS``) and prints what docs/speed.md's table "RWM on four more tasks" holds: the
milliseconds, their median, least and most, and the operators. Weights, states and actions are drawn: it needs no recording, no trained weights
and no simulator. The second step that it times also moves, by the predicted velocities, what a policy needs in the room, with the operators of
the step behind the table:

- ``door``, ``transport``: the network predicts every position. The places in the room, the arm's slide and the six objects, are set by their
  velocities (``move_places``);
- ``stick``, ``quadrotor``: the network predicts no horizontal position and no heading. The pose lies beside it and is moved (``PoseBeside``).

Run: ``python -m ndm_gym.wmbench.speed_rwm --rsl_rl_rwm rsl_rl_rwm --fresh --out speed_rwm.csv``; another task:
``python -m ndm_gym.wmbench.speed_rwm --rsl_rl_rwm rsl_rl_rwm --row transport`` (their code also needs ``pip install tensordict tensorboard``)
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import os
import statistics
import subprocess
import sys
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ndm_gym.core.rotations import mat_to_6d, skew, so3_exp
from ndm_gym.robots.g1 import NUM_J
from ndm_gym.state import CONTROL_DT, XI_DIM, unflatten_state
from ndm_gym.state import STATE_DIM as RECORDED_DIM
from ndm_gym.wmbench.speed_pair import gpu_driver, replay_schedule, replay_windows, segment_lengths, timed_segments

COLUMNS = "pair,mode,envs,robots,steps,seconds,robot_steps_per_s,pair_steps_per_s,ms_per_step,amp,gpu,driver,peak_mem_gb,detail"  # speed_pair's
COMMIT = "5d9688892099b10b30a2860e2179d5b74f867a8a"  # leggedrobotics/rsl_rl_rwm, 7 December 2026
PARTS = (1, 3, NUM_J, 3, 3, NUM_J)  # the state's parts, in the order named above
STATE_DIM, NUM_LABELS = sum(PARTS), 1  # the label: the termination
NETWORK = {"rnn_type": "gru", "rnn_hidden_dim": 256, "rnn_num_layers": 2, "hidden_dims": (128,), "label_hidden_dims": (128,)}  # their G1 examples'
HISTORY, WINDOW, MARGIN = 32, 8, 5.0  # steps before a prediction and fitted at once, the check's margin: their online G1 example's
# The new velocity's share in a control step's motion. The simulator takes four steps in it and moves by the velocity at the end of each: for a
# velocity that changes evenly over them, (1 + 2 + 3 + 4) / 16.
NEW = 0.625


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rsl_rl_rwm", type=str, required=True, help=f"a checkout of github.com/leggedrobotics/rsl_rl_rwm at commit {COMMIT}")
    p.add_argument("--checkpoint", type=str, default=None, help="a checkpoint of the authors' trainer, whose world model is timed (with --replay)")
    p.add_argument("--replay", type=str, default=None, help="the recorded windows, as speed_pair's --replay")
    p.add_argument("--fresh", action="store_true", help="new weights instead of --checkpoint's and, without --replay, drawn states and setpoints")
    p.add_argument("--members", type=int, default=None, help="--fresh: ensemble members (default 5; a checkpoint has its own)")
    p.add_argument("--row", type=str, default=None, choices=ROWS, help="time another task's sizes instead, with drawn weights and states")
    p.add_argument("--num_envs", type=int, default=None, help="imagined robots (default 4096); --row: worlds (default the table's)")
    p.add_argument("--repeats", type=int, default=None, help="--row: timed runs (default 3); the median, the least and the most are printed")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--warm_seconds", type=float, default=1.0, help="after --warmup, keep stepping this many seconds (wmbench/warm.py)")
    p.add_argument("--replay_windows", type=int, default=8192)
    p.add_argument("--replay_len", type=int, default=32)
    p.add_argument("--replay_seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0", help="cpu: for tests; its rows name no GPU")
    p.add_argument("--out", type=str, default=None, help="the file to which the G1's two rows are added; --row only prints")
    args = p.parse_args(argv)
    if args.row is None and (args.out is None or args.repeats is not None):
        p.error("without --row: --out is needed, and --repeats has no meaning (each of the two rows is one timed run)")
    if args.row is not None and any(x is not None for x in (args.checkpoint, args.replay, args.out)):
        p.error("--row draws its weights and states and only prints: not with --checkpoint, --replay or --out")
    args.fresh, args.repeats = args.fresh or args.row is not None, 3 if args.repeats is None else args.repeats
    if args.num_envs is None:
        args.num_envs = 4096 if args.row is None else ROWS[args.row].worlds
    if min(args.num_envs, args.steps, args.repeats, args.replay_windows, args.replay_len) < 1 or min(args.warmup, args.warm_seconds) < 0:
        p.error("--num_envs, --steps, --repeats, --replay_windows and --replay_len are positive, --warmup and --warm_seconds not negative")
    if args.fresh == (args.checkpoint is not None):
        p.error("give --checkpoint (with --replay) or --fresh")
    if args.checkpoint is not None and (args.replay is None or args.members is not None):
        p.error("--checkpoint needs --replay, the recorded windows, and has its own number of members")
    args.members = 5 if args.members is None else args.members
    if args.members < 1:
        p.error("--members is positive")
    return args


def authors_code(checkout: str) -> str:
    """Lets ``import rsl_rl`` find the authors' package in ``checkout``, which must be an unchanged checkout of COMMIT, and returns the file of
    the timed step, by its name and sha256."""

    def git(*words: str) -> str:
        r = subprocess.run(["git", "--no-optional-locks", "-C", checkout, *words], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"--rsl_rl_rwm {checkout}: {r.stderr.strip()}")
        return r.stdout.strip()

    if git("rev-parse", "HEAD") != COMMIT or not os.path.samefile(git("rev-parse", "--show-toplevel"), checkout):
        raise ValueError(
            f"--rsl_rl_rwm {checkout}: not a checkout of github.com/leggedrobotics/rsl_rl_rwm at {COMMIT}; in a clone of it, run: "
            f"git checkout {COMMIT}"
        )
    changed = git("status", "--porcelain")
    if changed:
        raise ValueError(f"--rsl_rl_rwm {checkout} is changed: {changed.splitlines()[0]}")
    if "rsl_rl" in sys.modules:
        raise RuntimeError(f"another rsl_rl is already imported: {sys.modules['rsl_rl'].__file__}")
    sys.path.insert(0, os.path.abspath(checkout))
    from rsl_rl.extensions.recurrent_dynamics import RecurrentDynamics

    path = os.path.realpath(inspect.getsourcefile(RecurrentDynamics.step))
    if not path.startswith(os.path.realpath(checkout) + os.sep):
        raise RuntimeError(f"rsl_rl comes from {path}, not from {checkout}")
    with open(path, "rb") as f:
        return f"rsl_rl_rwm {COMMIT[:12]} {os.path.basename(path)} {hashlib.sha256(f.read()).hexdigest()[:16]}"


def load_weights(path: str) -> tuple[dict, int, str]:
    """The world model's weights in a checkpoint of the authors' trainer, its number of ensemble members and the file's sha256."""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "world_model_state_dict" not in saved:
        raise ValueError(f"--checkpoint {path}: no world_model_state_dict, so not of RWM's trainer")
    weights = saved["world_model_state_dict"]
    return weights, len({k.split(".")[1] for k in weights if k.startswith("mean_heads.")}), digest


def in_room(R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A vector seen from the root, in the room's axes; with ``R.mT`` the other way round."""
    return (R @ x.unsqueeze(-1)).squeeze(-1)


def network_state(S) -> torch.Tensor:
    """The 68 numbers of a recorded state ``S = (p, R, v, w, q, qd)`` (ndm_gym/state.py)."""
    p, R, v, w, q, qd = S
    return torch.cat((p[..., 2:3], -R[..., 2, :], q, in_room(R.mT, v), in_room(R.mT, w), qd), -1)


def with_pose(xi: torch.Tensor, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """The context of the step that moves the pose: the simulator's (friction and the like) and the root's position and rotation."""
    return torch.cat((xi, p, mat_to_6d(R)), -1)


def load_windows(args) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The windows' states (windows, steps + 1, STATE_DIM), their setpoints (windows, steps, NUM_J) and the context at their first state: recorded
    ones, or drawn without --replay."""
    n, length = args.replay_windows, args.replay_len
    if args.replay is None:
        g = torch.Generator().manual_seed(args.replay_seed)
        s, a, xi = (torch.randn(size, generator=g).to(args.device) for size in ((n, length + 1, RECORDED_DIM), (n, length, NUM_J), (n, XI_DIM)))
    else:
        win = replay_windows(args.replay, n, length, args.replay_seed, args.device, full=True)
        s, a, xi = torch.cat((win["s0"].unsqueeze(1), win["s1"]), 1), win["a"], win["xi"]
    S = unflatten_state(s)
    return network_state(S), a, with_pose(xi, S[0][:, 0], S[1][:, 0])


def mat_from_6d(x: torch.Tensor) -> torch.Tensor:
    """The rotation of ``mat_to_6d``'s six numbers, its first two columns, made orthonormal (Gram-Schmidt)."""
    columns = x.reshape(x.shape[:-1] + (3, 2))
    a, b = columns[..., 0], columns[..., 1]
    a = F.normalize(a, dim=-1, eps=1e-8)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1, eps=1e-8)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), dim=-1)


def turn_between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The smallest rotation that takes the unit vector a to the unit vector b. Opposite vectors have none: not finite."""
    K = skew(torch.cross(a, b, dim=-1))
    return torch.eye(3, device=a.device, dtype=a.dtype) + K + K @ K / (1 + (a * b).sum(-1))[..., None, None]


def advance_pose(p, R, v, w, down1, v1, w1, dt: float = CONTROL_DT, new: float = NEW) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The root's position, rotation and linear velocity in the room after a control step. Before it: ``p``, ``R``, ``v`` in the room, the angular
    velocity ``w`` seen from the root. After it, all seen from the root: gravity's direction, the linear and the angular velocity. The step takes
    ``dt`` seconds; ``new``: the new velocity's share.

    The angular velocities turn R; the smallest turn then gives it the predicted direction of gravity. So the tilt is the network's own prediction,
    and the velocities give only the heading. The position follows the linear velocities at the step's two ends."""
    turned = R @ so3_exp(dt * (new * w1 + (1 - new) * w))
    up1 = -down1 / down1.norm(dim=-1, keepdim=True)
    R1 = turned @ turn_between(up1, turned[..., 2, :])  # the third row: the up axis seen from the root before the correction
    v1 = in_room(R1, v1)
    return p + dt * (new * v1 + (1 - new) * v), R1, v1


def placed(flat: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The whole state (p, R, v, w, q, qd) of the 68 numbers, with the pose that the context holds."""
    _, _, q, v, w, qd = flat.split(PARTS, -1)
    p, R = context[..., XI_DIM : XI_DIM + 3], mat_from_6d(context[..., XI_DIM + 3 :])
    return p, R, in_room(R, v), in_room(R, w), q, qd


def move_pose(S: tuple[torch.Tensor, ...], old: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The whole state after ``S`` and, as its seventh part, the 68 numbers with which the network goes on. ``old``: the 68 of ``S``; ``new``: the 68
    that the network predicts, of which the height gives way to the moved position's."""
    _, down, q, v, w, qd = new.split(PARTS, -1)
    moved = advance_pose(*S[:3], old.split(PARTS, -1)[4], down, v, w)
    there = torch.isfinite(moved[0]).all(-1, keepdim=True)  # gravity exactly opposite to before: no smallest turn, the root stays where it is
    p, v = (torch.where(there, a, b) for a, b in ((moved[0], S[0]), (moved[2], S[2])))
    R = torch.where(there[..., None], moved[1], S[1])
    return p, R, v, in_room(R, w), q, qd, torch.cat((p[..., 2:3], new[..., 1:]), -1)


class StateWithPose:
    """The authors' ``StateRepresentation`` of the step that moves the pose: (p, R, v, w, q, qd) as everywhere in this library and, as the seventh
    part, the 68 numbers for the network. These alone do not say the first four parts: NaN, until ``move_pose`` sets them."""

    def unflatten(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        _, _, q, _, _, qd = flat.split(PARTS, -1)
        unknown = flat.new_full((6, *flat.shape[:-1], 3), torch.nan)
        return unknown[0], unknown[1:4].movedim(0, -1), unknown[4], unknown[5], q, qd, flat

    def features(self, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return state[6]


def state_only_task(robots: int, device: str, pose: bool = False):
    """The task given to the authors' step: their flat state, the last action alone as history, and constants for what the other rows do not hold
    (rewards, terminations, observations, the next goals). ``pose``: the horizontal position and the heading are moved too; the context hands them on."""
    from rsl_rl.env.differentiable_task import DifferentiableTask, EuclideanStateRepresentation

    zeros = torch.zeros(robots, device=device)

    class StateOnlyTask(DifferentiableTask):
        representation = EuclideanStateRepresentation(STATE_DIM)
        action_history_length = 1
        num_labels = NUM_LABELS

        def actor_obs(self, state, goal, context, prev_actions):
            return {"policy": zeros}

        def reward(self, state, actions, next_state, goal, prev_actions, labels=None):
            return zeros

        def termination_prob(self, next_state, goal, labels=None):
            return zeros

        def advance(self, next_state, goal, context):
            return goal, context

    class PoseTask(StateOnlyTask):
        representation = StateWithPose()

        def post_dynamics(self, state, next_state, labels, actions, context):
            return move_pose(placed(state[6], context), state[6], next_state[6])

        def advance(self, next_state, goal, context):
            return goal, with_pose(context[..., :XI_DIM], *next_state[:2])

    return PoseTask() if pose else StateOnlyTask()


def build_dynamics(task, states: torch.Tensor, actions: torch.Tensor, members: int, weights: dict | None, device: str, margin: float = MARGIN):
    """The authors' ``RecurrentDynamics`` with ``weights`` (None: new ones). Its replay holds the windows, one a column, written through its own
    ``observe``: the step reads the states' range from it, which it widens by ``margin`` for its check."""
    from rsl_rl.extensions.recurrent_dynamics import RecurrentDynamics, RecurrentWorldModel
    from tensordict import TensorDict

    n, length = actions.shape[:2]
    groups = {name: [name] for name in ("state", "goal", "context", "labels")}
    model = {"class_name": RecurrentWorldModel, "ensemble_size": members, **NETWORK}
    capacity = n * max(length, HISTORY + WINDOW)  # the smallest it takes
    dynamics = RecurrentDynamics(task, groups, states[:, 0], actions.shape[-1], model, history_length=HISTORY, window_length=WINDOW,
                                 state_bound_margin=margin, replay_buffer_capacity=capacity, device=device)  # fmt: skip
    if weights is not None:
        dynamics.world_model.load_state_dict(weights, strict=True)
    dynamics.world_model.train()  # as MBPOPPO.train_mode leaves it for the updates and the imagination
    never, none, labels = (torch.zeros(size, device=device) for size in ((n,), (n, 1), (n, task.num_labels)))
    for t in range(length):
        start = TensorDict({"state": states[:, t], "goal": none, "context": none, "actions": actions[:, t]}, batch_size=[n])
        after = TensorDict({"state": states[:, t + 1], "labels": labels}, batch_size=[n])
        dynamics.observe(start, after, after, never.bool())
        dynamics.advance()
    return dynamics


class ImaginedSegments:
    """The timed calls: ``restart(k)`` sets the start of segment k, ``step(j)`` is the authors' step with the window's setpoint j. ``beside``: a
    second part of the windows' first states, which the network does not read."""

    def __init__(self, dynamics, states: torch.Tensor, actions: torch.Tensor, context: torch.Tensor, schedule: torch.Tensor,
                 beside: torch.Tensor | None = None) -> None:  # fmt: skip
        self.dynamics, self.states, self.windows, self.context, self.schedule = dynamics, states[:, 0], actions, context, schedule
        self.beside, self.rollout, self.actions = beside, None, None

    def restart(self, k: int) -> None:
        from rsl_rl.extensions.recurrent_dynamics import RecurrentRolloutState

        d, sel = self.dynamics, self.schedule[k]
        robots, model = len(sel), d.world_model
        self.actions = self.windows[sel].transpose(0, 1).contiguous()
        none = self.actions.new_zeros(robots, 0, 1)
        beside = () if self.beside is None else (self.beside[sel],)
        self.rollout = RecurrentRolloutState(
            state=(*(part.contiguous() for part in d.task.representation.unflatten(self.states[sel])), *beside),
            goal=self.actions.new_zeros(robots, 1),
            context=self.context[sel],
            action_history=self.actions.new_zeros(robots, d.task.action_history_length, d.num_actions),
            hidden_state=model.encode_history(none.expand(-1, -1, len(model.state_mean)), none.expand(-1, -1, d.num_actions)),
            model_ids=torch.randint(model.ensemble_size, (robots,), device=self.actions.device),
            observations=None,
        )

    def step(self, j: int) -> None:
        self.rollout = self.dynamics.step(self.rollout, self.actions[j])[0]


def time_segments(calls: ImaginedSegments, lengths: list[int], warmup: int, warm_seconds: float, sync) -> float:
    """The seconds of the segments (``speed_pair.timed_segments``), in inference mode as MBPOPPO's imagination, once around the loop."""
    with torch.inference_mode():
        return timed_segments(calls.step, calls.restart, lengths, warmup, warm_seconds, sync=sync)


def count_operators(calls: ImaginedSegments) -> tuple[int, int]:
    """The operators that one step runs one after the other, views included; and how many of them this library's code asks for: of the files of
    this library and of the authors' package, the innermost one on the way to the operator is this library's."""
    from torch.utils._python_dispatch import TorchDispatchMode

    library = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    authors = f"{os.sep}rsl_rl{os.sep}"

    class Count(TorchDispatchMode):
        n = ours = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.n += 1
            frame = sys._getframe(1)
            while frame and not (frame.f_code.co_filename.startswith(library) or authors in frame.f_code.co_filename):
                frame = frame.f_back
            self.ours += frame is not None and frame.f_code.co_filename.startswith(library)
            return func(*args, **(kwargs or {}))

    with torch.inference_mode():
        calls.restart(0)
        with Count() as count:
            calls.step(0)
    return count.n, count.ours


def describe(dynamics) -> str:
    """The sizes of the world model that was timed."""
    w, heads, labels = dynamics.world_model, *("x".join(map(str, NETWORK[key])) for key in ("hidden_dims", "label_hidden_dims"))
    return (f"{sum(p.numel() for p in w.parameters()) / 1e6:.2f} M parameters state {len(w.state_mean)} actions {dynamics.num_actions} "
            f"labels {dynamics.task.num_labels} {NETWORK['rnn_type']} {w.rnn.num_layers}x{w.rnn.hidden_size} members {w.ensemble_size} "
            f"heads {heads} label heads {labels if dynamics.task.num_labels else 'none'} history {dynamics.history_length} "
            f"margin {dynamics.state_bound_margin}")  # fmt: skip


def processor() -> str:
    with open("/proc/cpuinfo") as f:
        return next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), "unknown")


class Row(NamedTuple):
    """A task of --row: the sizes at which RWM was fitted to it.

    Its state in the room is a vector: per free body the place (3) and the first two columns of the rotation, row by row (6); the joints'
    positions; the velocities, a free body's six being its linear velocity in the room and its angular velocity seen from the body."""

    worlds: int  # the table's
    actions: int
    bodies: int  # free ones
    joints: int  # hinges and slides
    dt: float  # a step, in seconds
    substeps: int  # the simulator's steps in it
    # Either the network predicts this vector, and the places in it are each a first column, their velocities' first column and how many;
    places: tuple[tuple[int, int, int], ...] = ()
    # or it predicts what is seen from the one free body: the parts and their widths.
    seen: dict[str, int] | None = None

    @property
    def velocities(self) -> int:
        """The first velocity's column."""
        return 9 * self.bodies + self.joints

    @property
    def room(self) -> int:
        """The numbers of the state in the room."""
        return self.velocities + 6 * self.bodies + self.joints

    @property
    def state(self) -> int:
        """The numbers of the network's state."""
        return sum(self.seen.values()) if self.seen else self.room

    @property
    def new(self) -> float:
        """The new velocity's share in a step's motion, by ``NEW``'s rule."""
        return (self.substeps + 1) / (2 * self.substeps)


ROWS = {
    # an arm with a hand, a door and its latch: 30 joints, of which the first is the arm's slide on the world
    "door": Row(worlds=16384, actions=28, bodies=0, joints=30, dt=0.01, substeps=5, places=((0, 30, 1),)),
    # two arms with grippers and six objects; of the velocities the 18 joints' come first
    "transport": Row(worlds=4096, actions=18, bodies=6, joints=18, dt=0.05, substeps=25, places=tuple((9 * i, 90 + 6 * i, 3) for i in range(6))),
    # one free body, whose velocities come first
    "stick": Row(worlds=4096, actions=41, bodies=1, joints=41, dt=0.01, substeps=5,
                 seen={"height": 1, "down": 3, "joints": 41, "velocity": 3, "rates": 3, "joint_velocities": 41}),
    "quadrotor": Row(worlds=4096, actions=4, bodies=1, joints=0, dt=0.01, substeps=4,
                     seen={"down": 3, "joints": 0, "velocity": 3, "rates": 3, "joint_velocities": 0}),
}  # fmt: skip
ROW_MARGIN = 0.5  # the check's margin in these fits: the authors' offline G1 example's


def move_places(row: Row, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """The predicted state ``new``, each of its places in the room set by its velocities at the step's two ends; ``old``: the state before."""
    state, dt, share = new.clone(), row.dt, row.new
    for place, velocity, n in row.places:
        p, v = slice(place, place + n), slice(velocity, velocity + n)
        state[..., p] = old[..., p] + dt * (share * new[..., v] + (1 - share) * old[..., v])
    return state


def mat_from_columns(x: torch.Tensor) -> torch.Tensor:
    """``mat_from_6d`` by plain divisions, as in the table's step: the guard against a column of zeros would add four operators."""
    columns = x.unflatten(-1, (3, 2))
    a, b = columns[..., 0], columns[..., 1]
    a = a / a.norm(dim=-1, keepdim=True)
    b = b - (a * b).sum(-1, keepdim=True) * a
    b = b / b.norm(dim=-1, keepdim=True)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


class PoseBeside:
    """A row whose network reads and predicts what is seen from the free body: gravity's direction (``down``), the body's linear velocity and its
    ``rates``, the joints and, over a floor, the height. The body's pose is in the state in the room, which lies beside these numbers."""

    def __init__(self, row: Row, device: str) -> None:
        ends = itertools.accumulate(row.seen.values())
        self.row, self.at = row, {name: slice(end - n, end) for (name, n), end in zip(row.seen.items(), ends)}
        self.joints = torch.arange(row.velocities + 6, row.room, device=device)  # the joints' velocities in the state in the room

    def body(self, room: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The body's place, rotation, linear velocity in the room and rates."""
        v = self.row.velocities
        return room[..., :3], mat_from_columns(room[..., 3:9]), room[..., v : v + 3], room[..., v + 3 : v + 6]

    def read(self, room: torch.Tensor) -> torch.Tensor:
        """The network's numbers of a state in the room."""
        p, R, v, w = self.body(room)
        parts = {"height": p[..., 2:], "down": -R[..., 2, :], "joints": room[..., 9 : self.row.velocities], "velocity": in_room(R.mT, v), "rates": w,
                 "joint_velocities": room[..., self.joints]}  # fmt: skip
        return torch.cat([parts[name] for name in self.at], -1)

    def move(self, room: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One step on from ``room`` by the network's prediction ``new``: the numbers with which the network goes on, its own but for the height,
        which is the moved place's; and the state in the room."""
        got, v = {name: new[..., columns] for name, columns in self.at.items()}, self.row.velocities
        p, R, linear = advance_pose(*self.body(room), got["down"], got["velocity"], got["rates"], self.row.dt, self.row.new)
        pose = {"place": p[..., :2], "height": p[..., 2:], "heading": R[..., 0, :]}  # the table's step takes all three; at most the height is read
        fed = got | {name: x for name, x in pose.items() if name in got}
        turn, velocities = R[..., :2].flatten(-2), torch.cat((linear, got["rates"]), -1)
        after = torch.cat((p, turn, got["joints"], new.new_empty(*new.shape[:-1], 6 + len(self.joints))), -1)
        after[..., v : v + 6] = velocities
        after[..., self.joints] = got["joint_velocities"]
        return torch.cat([fed[name] for name in self.at], -1), after


def draw_windows(row: Row, args) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``load_windows`` for a row, always drawn: the network's states, the actions and, in place of the context, the first states in the room."""
    n, length, g = args.replay_windows, args.replay_len, torch.Generator().manual_seed(args.replay_seed)
    room, actions = (torch.randn(size, generator=g).to(args.device) for size in ((n, length + 1, row.room), (n, length, row.actions)))
    return PoseBeside(row, args.device).read(room) if row.seen else room, actions, room[:, 0]


def row_task(row: Row, worlds: int, device: str, moved: bool):
    """``state_only_task`` at a row's sizes and without a label. ``moved``: the places or the pose are moved too. The pose is handed on in a second
    part of the state, which the network does not read."""
    from rsl_rl.env.differentiable_task import EuclideanStateRepresentation

    task = state_only_task(worlds, device)
    task.representation, task.num_labels = EuclideanStateRepresentation(row.state), 0
    if moved and row.seen:
        beside = PoseBeside(row, device)
        task.post_dynamics = lambda state, new, labels, actions, context: beside.move(state[1], new[0])
    elif moved:
        task.post_dynamics = lambda state, new, labels, actions, context: (move_places(row, state[0], new[0]),)
    return task


def time_row(args, code: str) -> None:
    """--row: prints both steps of a task, each with its milliseconds and its operators, and then what was timed. Every timed run has a warm-up of
    its own."""
    row, dev, cuda = ROWS[args.row], args.device, args.device.startswith("cuda")
    states, actions, room = draw_windows(row, args)
    lengths = segment_lengths(args.steps, args.replay_len)
    schedule = replay_schedule(args.replay_windows, args.num_envs, len(lengths), dev)
    sync = torch.cuda.synchronize if cuda else lambda: None
    for moved in (False, True):
        torch.manual_seed(0)  # for both steps the same new weights and the same choice of members
        dynamics = build_dynamics(row_task(row, args.num_envs, dev, moved), states, actions, args.members, None, dev, ROW_MARGIN)
        calls = ImaginedSegments(dynamics, states, actions, actions.new_zeros(len(actions), 0), schedule, room if moved and row.seen else None)
        ms = [1e3 * time_segments(calls, lengths, args.warmup, args.warm_seconds, sync) / args.steps for _ in range(args.repeats)]
        operators, ours = count_operators(calls)
        what = "the authors' step" if not moved else "the pose moved too" if row.seen else "the places moved too"
        print(f"[speed_rwm] {args.row}, {args.num_envs} worlds, {what}: {statistics.median(ms):.3f} ms per step ({min(ms):.3f} to {max(ms):.3f}), "
              f"{operators} PyTorch operations, {ours} of them this library's", flush=True)  # fmt: skip
    b, gpu = torch.backends, torch.cuda.get_device_name() if cuda else "none"
    print(f"[speed_rwm] median (least to most) of {args.repeats} timed runs of {args.steps} steps | RWM v2.0 {describe(dynamics)} | authors' step "
          f"{code} eager tf32 matmul {b.cuda.matmul.allow_tf32} cudnn {b.cudnn.allow_tf32} | new weights (seed 0) | windows drawn: "
          f"{args.replay_windows} of {args.replay_len} steps (seed {args.replay_seed}), segments {lengths}, restarts untimed | warm "
          f"{args.warm_seconds:g} s | GPU {gpu} | torch {torch.__version__} | {processor()}", flush=True)  # fmt: skip


def main(argv=None):
    args = parse_args(argv)
    dev, cuda = args.device, args.device.startswith("cuda")
    if cuda and torch.device(dev).index is not None:
        torch.cuda.set_device(dev)  # the waits, the peak of the memory, the card's name and its driver are those of the current device
    code = authors_code(args.rsl_rl_rwm)
    if args.row is not None:
        return time_row(args, code)
    weights, members, source = None, args.members, "new weights (seed 0)"
    if args.checkpoint is not None:
        weights, members, digest = load_weights(args.checkpoint)
        source = f"{os.path.basename(args.checkpoint)} {digest[:16]}"
    states, actions, context = load_windows(args)
    lengths = segment_lengths(args.steps, args.replay_len)
    schedule = replay_schedule(args.replay_windows, args.num_envs, len(lengths), dev)
    name = "drawn" if args.replay is None else os.path.basename(args.replay)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for pose in (False, True):
        torch.manual_seed(0)  # in both rows the same new weights and the same choice of members
        dynamics = build_dynamics(state_only_task(args.num_envs, dev, pose), states, actions, members, weights, dev)
        calls = ImaginedSegments(dynamics, states, actions, context, schedule)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        sec = time_segments(calls, lengths, args.warmup, args.warm_seconds, torch.cuda.synchronize if cuda else lambda: None)
        gpu, driver, mem = "none", "none", 0.0
        if cuda:
            gpu, mem = torch.cuda.get_device_name(), torch.cuda.max_memory_allocated() / 2**30
            driver = gpu_driver("GPU-" + str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid))
        b, (operators, ours) = torch.backends, count_operators(calls)
        what = "with the horizontal position and the heading" if pose else "the state as the authors keep it"
        detail = (f"RWM v2.0 {describe(dynamics)} | authors' step {code} eager tf32 matmul {b.cuda.matmul.allow_tf32} cudnn {b.cudnn.allow_tf32} | "
                  f"state and action to the next state, {what} | {source} | windows {name}: {args.replay_windows} of {args.replay_len} steps (seed "
                  f"{args.replay_seed}), segments {lengths}, restarts untimed | runs {sec:.4f} | warm {args.warm_seconds:g} s | "
                  f"operators {operators}, of this library {ours} | torch {torch.__version__} | {processor()}")  # fmt: skip
        rate, mode = args.num_envs * args.steps / sec, f"rwm_single_{'drawn' if args.replay is None else 'replay'}{'_pose' if pose else ''}"
        row = (f"{name},{mode},{args.num_envs},{args.num_envs},{args.steps},{sec:.4f},{rate:.1f},{rate:.1f},{1e3 * sec / args.steps:.3f},none,{gpu},"
               f"{driver},{mem:.2f},{detail}")  # fmt: skip
        new = not os.path.exists(args.out)
        with open(args.out, "a") as f:
            f.write((COLUMNS + "\n" if new else "") + row + "\n")
        print(f"[speed_rwm] {mode} {args.num_envs} envs: {rate:,.0f} env-steps/s, {1e3 * sec / args.steps:.3f} ms per step ({detail})", flush=True)


if __name__ == "__main__":
    main()
