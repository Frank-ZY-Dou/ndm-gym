"""PMM's real-time locomotion on the CPU, from PMM's own code: its released networks (the motion generator G, the tracking
policy pi and the learned world model W, exported to ONNX for its web demo) drive the Geno character from a joystick.

PMM ([physicalizing/PMM](https://github.com/physicalizing/PMM), MIT, the PMM authors) is the submodule
``third_party/pmm`` at the commit this repository pins (``bash benchmarks/pmm_locomotion/download.sh`` checks it out and
checks the files' SHA-256 sums). Its offline loop, ``inference/pmm_infer`` (numpy, onnxruntime, MuJoCo CPU), is imported as it is;
this module only loads it, compiles the MuJoCo model from PMM's MJCF (``assets/geno_scene.xml``) with the simulation
options of its export, and steps one character from an input: a joystick script, a stream of key presses or a route.
Nothing of ``ndm_gym`` is used.

Modes: ``physics`` (G plans, pi executes the plan in MuJoCo at 240 Hz, G continues from the simulated character),
``wm`` (pi with W in place of the simulator) and ``kinematic`` (G alone). Models: ``ours`` (G trained in the loop with pi
and W, PMM's model) and ``baseline`` (G trained alone on motion capture; kinematic only). The control step is 60 Hz.
"""

import importlib.util
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PMM = os.path.join(REPO, "third_party", "pmm")
SCENE = os.path.join(PMM, "assets", "geno_scene.xml")
ROUTES = os.path.join(PMM, "eval", "routes")  # the paper's evaluation routes (bench_s2000-2002: the whole-system table)
GOLDEN = os.path.join(PMM, "inference", "test", "golden_web.npz")  # the browser demo's own run of a 10 s input
MODES = ("physics", "wm", "kinematic")
CTRL_HZ = 60
GAITS = ("walk", "run", "sprint")


def _require():
    if not os.path.isfile(os.path.join(PMM, "inference", "pmm_infer", "core.py")):
        raise FileNotFoundError(f"{PMM}: PMM is not checked out; run bash benchmarks/pmm_locomotion/download.sh")
    inference = os.path.join(PMM, "inference")
    if inference not in sys.path:
        sys.path.insert(0, inference)


def pmm_module(name: str):
    """PMM's module ``name`` (``pmm_infer.core``, ``pmm_infer.session``, ...), or one of its scripts in ``inference/``
    (``run``, ``parity``), imported from the submodule."""
    _require()
    if name.startswith("pmm_infer"):
        return importlib.import_module(name)
    key = f"pmm_inference_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(PMM, "inference", f"{name}.py"))
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


def task_metrics():
    """PMM's whole-system metrics (``eval/metrics/task.py``: numpy only), imported from the submodule."""
    _require()
    spec = importlib.util.spec_from_file_location("pmm_eval_task", os.path.join(PMM, "eval", "metrics", "task.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def geno_model():
    """Geno's MuJoCo model compiled from PMM's MJCF with the simulation options its export wrote into the browser's binary
    model (240 Hz, implicit-fast, Newton, 10 iterations): PMM's offline loop does the same when the binary, written by
    MuJoCo 3.17.0, does not load."""
    import mujoco

    models = pmm_module("pmm_infer.models")
    m = mujoco.MjModel.from_xml_path(SCENE)
    for k, v in models.sim_options(mujoco).items():
        setattr(m.opt, k, v)
    return m


class Demo:
    """PMM's networks and tables for the characters ``chars`` (session names: ``physics``, ``wm``, ``kinematic``, ``base``):
    ``meta`` (the export's meta.json), ``L`` (pmm_infer.core.Loco), ``start`` (the standing start), ``infer`` (onnxruntime
    sessions on ``threads`` threads) and ``mj`` (the mujoco module, or None without a physics character)."""

    def __init__(self, chars=("physics",), threads: int = 1):
        unknown = set(chars) - {"physics", "wm", "kinematic", "base"}
        if unknown or not chars:
            raise ValueError(f"characters must be among physics, wm, kinematic, base; got {list(chars)}")
        models, core = pmm_module("pmm_infer.models"), pmm_module("pmm_infer.core")
        with open(os.path.join(models.EXPORT, "meta.json")) as f:
            self.meta = json.load(f)
        physics = "physics" in chars
        if physics:
            import mujoco as mj

            self.mj = mj
        else:
            self.mj = None
        self.L = core.Loco(self.meta, geno_model() if physics else None)
        self.start = models.load_start(self.meta, models.read_bytes(os.path.join(models.EXPORT, self.meta["files"]["start"])))
        roles = tuple(r for r, need in (("ours", set(chars) - {"base"}), ("base", {"base"} & set(chars))) if need)
        self.infer = models.OnnxInfer(self.meta, models.EXPORT, roles, policy=bool({"physics", "wm"} & set(chars)), wm="wm" in chars,
                                      threads=threads)  # fmt: skip
        self.chars = tuple(chars)

    def noise(self, seed: int):
        """G's noise stream of seed ``seed``, as the web demo draws it (seed 0 there)."""
        meta = self.meta
        return pmm_module("pmm_infer.core").NormalSource(seed, meta["g"]["J_bank"], meta["K"] + meta["F"])

    @property
    def leg(self) -> float:
        """Geno's leg (thigh + shin, m): the unit of the routes' coordinates."""
        L = self.L
        return float(np.linalg.norm(L.k_off[L.body_names.index("LeftLeg")]) + np.linalg.norm(L.k_off[L.body_names.index("LeftFoot")]))


def session_char(mode: str, model: str) -> str:
    """The session's character for ``--mode`` and ``--model``; the baseline is a kinematic generator only."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if model not in ("ours", "baseline"):
        raise ValueError(f"model must be ours or baseline, got {model!r}")
    if model == "baseline":
        if mode != "kinematic":
            raise ValueError("the baseline is a kinematic generator (no tracker of its own): use mode kinematic")
        return "base"
    return mode


# ---- inputs: each gives the held stick, gait and facing at time t (s); the route gives G's path condition instead


class ScriptInput:
    """Timed joystick events (PMM's format: ``{"t": 3, "stick": [1, 0], "gait": "run"}``, ``{"t": 5, "facing": 90}``,
    ``{"t": 8, "end": true}``; stick x = right, y = forward), or the name of one of PMM's built-in scripts (tour, walk,
    run, sprint, turns, stop, idle, sharp)."""

    def __init__(self, events, name: str = "script"):
        control = pmm_module("pmm_infer.control")
        if isinstance(events, str):
            if events not in control.SCRIPTS:
                raise ValueError(f"no script {events!r}; PMM's scripts: {sorted(control.SCRIPTS)}")
            name, events = events, control.SCRIPTS[events]
        for e in events:
            if "gait" in e and e["gait"] not in GAITS:
                raise ValueError(f"gait must be one of {GAITS}, got {e['gait']!r}")
            if "stick" in e and (len(e["stick"]) != 2 or max(abs(float(x)) for x in e["stick"]) > 1):
                raise ValueError(f"stick must be [x, y] within [-1, 1], got {e['stick']}")
        self.script = control.InputScript(list(events), name)
        self.name, self.end = name, self.script.end

    @property
    def events(self) -> list:
        return self.script.events

    def at(self, t: float) -> dict:
        self.script.due(t)
        return {"stick": list(self.script.stick), "gait": self.script.gait, "facing": self.script.facing}


# GLFW key codes, as mujoco.viewer's key_callback receives them
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME = 262, 263, 264, 265, 266, 267, 268
STICK_KEYS = {KEY_UP: [0.0, 1.0], KEY_DOWN: [0.0, -1.0], KEY_LEFT: [-1.0, 0.0], KEY_RIGHT: [1.0, 0.0], KEY_HOME: [0.0, 0.0]}
KEY_HELP = "arrows: move (held until another arrow), Home: stop, Page Up / Page Down: faster / slower gait (walk, run, sprint)"


class KeyInput(ScriptInput):
    """Key presses turned into the scripts' events, stamped with the time they arrive: an arrow sets the stick to its
    direction until another arrow or Home (stop), Page Up / Page Down step the gait through walk, run and sprint. The
    events go through ScriptInput's own path, so a stream of presses and the script of the events it made drive the
    character identically (tests/test_pmm_locomotion.py feeds synthetic presses)."""

    def __init__(self):
        super().__init__([{"t": 0.0, "stick": [0.0, 0.0], "gait": "walk"}], "keyboard")
        self.gait = "walk"

    def press(self, key: int, t: float) -> dict | None:
        """The event of the key ``key`` pressed at ``t`` s (applied at the next control step at or after ``t``), or None
        for a key without one."""
        if key in STICK_KEYS:
            event = {"t": t, "stick": list(STICK_KEYS[key])}
        elif key in (KEY_PAGE_UP, KEY_PAGE_DOWN):
            i = min(max(GAITS.index(self.gait) + (1 if key == KEY_PAGE_UP else -1), 0), len(GAITS) - 1)
            self.gait = GAITS[i]
            event = {"t": t, "gait": self.gait}
        else:
            return None
        if self.events and t < self.events[-1]["t"]:
            raise ValueError(f"a key at {t} s after one at {self.events[-1]['t']} s")
        self.events.append(event)
        return event


class RouteInput:
    """A route (PMM's ``eval/routes/*.npz`` or ``inference/routes/*.npz``: xz and facing at 30 fps in leg units) as G's path
    condition at every block, through PMM's own ``Route`` (``inference/run.py``). ``anchor="demo"``: relative to the
    route's own pivot row at every block, as in training and the paper's whole-system evaluation (``eval/rollout.py``'s
    default); ``"world"``: relative to the character's actual pivot, so that G catches up with the route. ``hop``: plan
    frames per block (PMM's session plans every 3, 0.1 s)."""

    def __init__(self, path: str, demo: Demo, anchor: str = "demo", hop: int = 3):
        if anchor not in ("demo", "world"):
            raise ValueError(f"anchor must be demo or world, got {anchor!r}")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self.route = pmm_module("run").Route(path, demo.leg, demo.meta["K"], demo.meta["F"], hop)
        self.name, self.anchor = self.route.name, anchor
        self.end = self.route.n_eval / 30

    def at(self, t: float) -> dict:
        return {"stick": [0.0, 0.0], "gait": "walk", "facing": None}

    def cond(self, blk: int, pivot_bvh_xz):
        return [self.route.cond(blk, pivot_bvh_xz if self.anchor == "world" else None)]


class Runner:
    """One character of ``demo`` (``char``: a session character) driven by ``source``, one 60 Hz control step per tick,
    in the order of PMM's ``inference/run.py``: the input at the step's time, then (on a block boundary) the route's
    condition, then the session's tick (the controller, G's plan, pi, and MuJoCo or W)."""

    def __init__(self, demo: Demo, char: str, source, seed: int = 0):
        if char not in demo.chars:
            raise ValueError(f"the demo was loaded for {demo.chars}, not {char!r}")
        session = pmm_module("pmm_infer.session")
        self.demo, self.source, self.char = demo, source, char
        self.ses = session.Session(demo.L, demo.infer, demo.start, show=[char], noise=demo.noise(seed), mujoco=demo.mj)
        if isinstance(source, RouteInput) and source.route.hop != self.ses.hop:
            raise ValueError(f"the route was read for blocks of {source.route.hop} plan frames, the session plans every {self.ses.hop}")
        self.k = self.blk = 0

    @property
    def state(self) -> dict:
        return self.ses.rt.chars[0].state

    def tick(self) -> dict:
        """One control step; the command it gave (PMM's: planned, label, setpoint, vel, direction)."""
        inp = self.source.at(self.k / CTRL_HZ)
        conds = None
        if self.ses.j == 0:
            if isinstance(self.source, RouteInput):
                h = self.ses.rt.chars[0].hist_root[-1]  # the plan's pivot (G frame: BVH x, y, z)
                conds = self.source.cond(self.blk, [h[0], h[2]])
            self.blk += 1
        cmd = self.ses.tick(inp, conds)
        self.k += 1
        self.inp = inp
        return cmd

    def qpos(self) -> np.ndarray:
        """the character's MuJoCo qpos (76: root position, root quaternion, 69 hinges)"""
        return self.demo.L.qpos(self.state)

    def plan_qpos(self) -> np.ndarray:
        """G's plan at this step (the reference pi tracks), as a qpos"""
        c = self.ses.rt.chars[0]
        return self.demo.L.qpos(self.demo.L.ref_state(c.ref, self.ses.j_step + 1))

    @property
    def fell(self) -> bool:
        return bool(self.ses.rt.chars[0].fell)


def rollout(demo: Demo, char: str, source, seconds: float, seed: int = 0) -> dict:
    """``seconds`` of ``source`` driving ``char``; per 60 Hz frame (frame 0 = the start): qpos, plan_qpos (G's plan),
    body_pos / body_quat (the 24 bodies, MuJoCo world, z up), fell (PMM's own rule: root below 0.25 m or tipped over),
    stick and gait; falls (the times of the session's falls; the character stands up 1.5 s after one), and the wall time
    of the steps."""
    rot = pmm_module("pmm_infer.rot")
    L, run = demo.L, Runner(demo, char, source, seed)
    n = int(round(seconds * CTRL_HZ))
    qpos, plan, fell, stick, gait = np.zeros((n + 1, 76)), np.zeros((n + 1, 76)), np.zeros(n + 1, bool), np.zeros((n + 1, 2)), ["walk"]
    qpos[0] = plan[0] = run.qpos()
    states = [run.state]
    t0 = time.time()
    for k in range(n):
        run.tick()
        qpos[k + 1], plan[k + 1], fell[k + 1] = run.qpos(), run.plan_qpos(), run.fell
        stick[k + 1] = run.inp["stick"]
        gait.append(run.inp["gait"])
        states.append(run.state)
    wall = time.time() - t0
    P, R = zip(*[L.fk({**s, "v": np.zeros(3), "w": np.zeros(3), "qd": np.zeros(L.NJ)})[:2] for s in states])
    return dict(fps=np.float32(CTRL_HZ), qpos=qpos.astype(np.float32), plan_qpos=plan.astype(np.float32), body_names=np.array(L.body_names),
                body_pos=np.array(P, np.float32), body_quat=rot.mats_to_quats(np.array(R)).astype(np.float32), fell=fell,
                falls=np.array([f"{t:.2f}" for t, _ in run.ses.falls]), stick=stick.astype(np.float32), gait=np.array(gait),
                wall_s=np.float64(wall), seconds=np.float64(n / CTRL_HZ))  # fmt: skip


def first_fall_frame(fell: np.ndarray) -> int:
    """the first frame PMM's own rule marks fallen, or -1"""
    w = np.nonzero(fell)[0]
    return int(w[0]) if len(w) else -1


def route_metrics(rec: dict, source: RouteInput) -> dict:
    """PMM's whole-system metrics (eval/metrics/task.py) of one character on a one-minute route, with that file's
    definitions: scored up to the first fall (the common rule on the pelvis and the head, or PMM's own), on 30 fps rows
    (row r = frame 2r), the command the route's positions relative to the start. A first fall under PMM's own rule at
    frame k (frame 0 the start) is row k // 2, as eval/rollout.py records it (fell_row), and rows 1 .. k // 2 - 1 are
    scored, as task.py's cell_rows scores them. Keys: fall (0 or 1), t1_A_wu (Deliv.), t4_A (Cover.), win_cm_geno (Path,
    cm), t2_A_eH (Dist., statures), latency_s, ff (the scored rows)."""
    task = task_metrics()
    T = 1800
    if len(rec["qpos"]) < 2 * T + 1 or len(source.route.xz) < T + 1:
        raise ValueError("the whole-system metrics need a 60 s rollout on a route of at least 60 s")
    names = list(rec["body_names"])
    q = rec["qpos"].astype(np.float64)
    x = np.stack([q[0 : 2 * T + 1 : 2, 1], q[0 : 2 * T + 1 : 2, 0]], -1)  # rows 0..1800, MuJoCo xy -> BVH xz
    E = np.zeros((T, task.HEAD + 1, 3))
    E[:, task.PEL] = rec["body_pos"][2 : 2 * T + 1 : 2, names.index("Hips")]
    E[:, task.HEAD] = rec["body_pos"][2 : 2 * T + 1 : 2, names.index("Head")]
    ff_c = task.first_fall(E)
    k = first_fall_frame(rec["fell"][: 2 * T + 1])
    ff_n = max(k // 2 - 1, 0) if k >= 0 else T
    ff = min(ff_c, ff_n)
    c = source.route.xz[: T + 1].astype(np.float64)
    m = task.t_metrics(x, c, ff, T, task.H_GENO)
    m.update(fall=float(ff < T), ff=ff, win_cm_geno=task.win_path(x, ff, c), latency_s=task.latency(x, c, ff))
    return {k: float(v) for k, v in m.items()}


def system_summary(cells: list[dict]) -> dict:
    """PMM's system values (eval/summarize.py): each cell's value (task.cell_value: Fall per minute, the mean of the other
    metrics, the median latency; one character per cell here), then the plain mean over the cells."""
    task = task_metrics()
    values = [{k: task.cell_value([{**c, "minutes": 1.0}], k) for k in task.KEYS} for c in cells]
    return {k: float(np.mean([v[k] for v in values])) for k in task.KEYS}
