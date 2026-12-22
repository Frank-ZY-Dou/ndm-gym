"""The partner dance's grip (benchmarks/g1_partner_dance/README.md, "Grip"): a ball joint (MuJoCo's CONNECT) between the
two robots' held hands, one per world, switched on while the reference holds them (its hold windows, which
tools/join_hands.py writes into the clips' record) and their surfaces are within NEAR of each other, and let go when its
force passes CAP or the env resets.

The rules are plain torch here: the held pair and the hold frames from the clips' ``meta``, the switch and the release
(``update``), and the hands' nearest points, between the hands' surface points (``hand_points``, tools/pair_hand_gap.py's
at POINTS vertices per mesh) placed by the rubber hands' poses. ``Grip`` puts them in the two-robot scene
(isaaclab_mjwarp.PairedTrackingSim's ``grip``): it adds the CONNECTs to the scene's model and switches them through the
solver's own buffers. The module imports torch and numpy only; MuJoCo, Warp and Newton are imported where they are
needed (the MJCF's points, the scene)."""

from __future__ import annotations

import re

import numpy as np
import torch

from ...core.rotations import quat_to_mat
from ...robots.g1 import MJCF_PATH
from ...state import CONTROL_DT

NEAR = 0.05  # m: the held hands' surface gap within which a hold window's grip switches on
CAP = 100.0  # N: the grip lets go when its force passes this, about 30% of the G1's weight (327 N)
ROWS = 3  # constraint rows of one CONNECT, added to njmax
POINTS = 64  # vertices per mesh of each hand's surface (tools/pair_hand_gap.py's --points)
SIDES = ("left", "right")


def _hold(meta: dict | None, name: str) -> dict:
    hold = (meta or {}).get("hold")
    if not hold:
        raise ValueError(f"clip {name} has no hold record: the grip takes clips joined by tools/join_hands.py")
    return hold


def held_pair(meta: list[dict], names: list[str]) -> tuple[int, int]:
    """(p1's hand, p2's hand) as indices into SIDES, from every clip's ``meta["hold"]["pair"]`` (``["p1 right", "p2 left"]``
    gives (1, 0)). Every clip must hold the same pair of hands."""
    pairs = {}
    for m, n in zip(meta, names):
        pair = _hold(m, n).get("pair")
        try:
            (r1, s1), (r2, s2) = (h.split() for h in pair)
            if (r1, r2) != ("p1", "p2"):
                raise ValueError
            key = (SIDES.index(s1), SIDES.index(s2))
        except (AttributeError, TypeError, ValueError):
            raise ValueError(f'clip {n}: its hold pair {pair!r} is not ["p1 <left|right>", "p2 <left|right>"]') from None
        pairs.setdefault(key, n)
    if len(pairs) != 1:
        held = ", ".join(f"p1 {SIDES[a]} and p2 {SIDES[b]} ({n} among them)" for (a, b), n in pairs.items())
        raise ValueError(f"the clips hold different pairs of hands ({held}): the grip takes one pair of hands per run")
    return next(iter(pairs))


def hold_frames(meta: list[dict], names: list[str], clip_start: torch.Tensor, clip_len: torch.Tensor) -> torch.Tensor:
    """(F,) bool over the motion library's frames, on ``clip_start``'s device: True inside each clip's hold windows
    (``meta["hold"]["windows"]``, [start, end) in the clip's own frames). The clips must be at 50 Hz by their record, as
    the windows count the clip's own frames and the library resamples other rates; a pair's two sides must have the same
    windows. A step's new frame stays in its own clip (``MotionLib.clip_end``, a clip's last frame, is inclusive)."""
    starts, lens = clip_start.tolist(), clip_len.tolist()
    hold = torch.zeros(int(sum(lens)), dtype=torch.bool)
    of_pair = {}
    for i, (m, n) in enumerate(zip(meta, names)):
        rec = _hold(m, n)
        fps = m.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or abs(fps * CONTROL_DT - 1) > 1e-9:
            got = "no fps" if fps is None else f"{fps!r} fps"
            raise ValueError(f"clip {n}'s record gives {got}: the grip's hold windows count the frames of clips at 50 Hz, the control rate "
                             "(the motion library resamples other rates)")  # fmt: skip
        wins = rec.get("windows")
        if not isinstance(wins, list):
            raise ValueError(f"clip {n}: its hold record has no windows")
        for w in wins:
            if not (isinstance(w, (list, tuple)) and len(w) == 2 and all(type(x) is int for x in w) and 0 <= w[0] < w[1]):
                raise ValueError(f"clip {n}: hold window {w!r} is not [start, end) in frames")
            if w[1] > lens[i]:
                raise ValueError(f"clip {n}: hold window [{w[0]}, {w[1]}) is past its {lens[i]} frames")
            hold[starts[i] + w[0] : starts[i] + w[1]] = True
        key = m.get("pair", n)
        if key in of_pair and of_pair[key] != wins:
            raise ValueError(f"pair {key}'s two sides have different hold windows: {of_pair[key]} and {wins}")
        of_pair.setdefault(key, wins)
    return hold.to(clip_start.device)


def update(on: torch.Tensor, armed: torch.Tensor, hold: torch.Tensor, gap: torch.Tensor, force: torch.Tensor, near: float = NEAR,
           cap: float | torch.Tensor = CAP) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The grip's next state per world, from its state ``on``, ``armed``, whether the reference holds the hands
    (``hold``), their surface gap and the grip's force: (on, armed, released, new). A grip on stays on while the reference
    holds the hands, however far apart they are, until its force passes ``cap`` (over it, not at it), which releases it
    and disarms it until the hands have been farther apart than ``near``. A grip off and armed switches on (new) while
    the reference holds the hands and they are within ``near``."""
    released = on & (force > cap)
    stay = on & ~released & hold
    armed = (armed & ~released) | (gap > near)
    new = ~stay & armed & hold & (gap <= near)
    return stay | new, armed, released, new


def world_points(p: torch.Tensor, R: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """The points ``X`` (n, 3), fixed in a frame, in the world for each of the frame's poses ``p`` (W, 3), ``R``
    (W, 3, 3): (W, n, 3)."""
    return X @ R.transpose(-1, -2) + p[:, None]


def to_frame(p: torch.Tensor, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The world points ``x`` (W, 3) in the frames of poses ``p`` (W, 3), ``R`` (W, 3, 3): R^T (x - p)."""
    return ((x - p)[:, None] @ R)[:, 0]


def nearest(A: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The least distance between each world's points ``A`` (W, n, 3) and ``B`` (W, m, 3), exact over the points, and the
    two points at it: (W,), (W, 3), (W, 3)."""
    # from the differences, exact where the hands meet, through a (W, n, m, 3) array: 1.4 ms and 0.4 GB for 2048 worlds'
    # 128 by 128 points on an L40S, where torch.cdist's exact mode (a CUDA block per distance) took 33 ms
    d = torch.linalg.vector_norm(A[:, :, None] - B[:, None], dim=-1)
    gap, k = d.flatten(1).min(1)
    w = torch.arange(A.shape[0], device=A.device)
    return gap, A[w, k // B.shape[1]], B[w, k % B.shape[1]]


def hand_points(mjcf: str, side: str, points: int = POINTS, frame: str = "rubber_hand") -> np.ndarray:
    """Hand ``side``'s surface as tools/pair_hand_gap.py takes it, (n, 3) in the frame of ``{side}_rubber_hand`` (``frame``
    ``"rubber_hand"``, the default) or of ``{side}_wrist_yaw_link`` (``"wrist_yaw_link"``): the vertices of the visual
    meshes (group 1, or every mesh without them) of ``{side}_wrist_yaw_link`` and the bodies below it, which are welded to
    it, at most ``points`` per mesh by the tool's stride."""
    import mujoco

    if side not in SIDES:
        raise ValueError(f"side {side!r} is not one of {SIDES}")
    if frame not in ("rubber_hand", "wrist_yaw_link"):
        raise ValueError(f'frame {frame!r} is not "rubber_hand" or "wrist_yaw_link"')
    if points < 1:
        raise ValueError(f"points {points} must be at least 1")
    m = mujoco.MjModel.from_xml_path(mjcf)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    wrist, hand = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{b}") for b in ("wrist_yaw_link", "rubber_hand"))
    if wrist < 0 or hand < 0:
        raise ValueError(f"{mjcf}: no body {side}_wrist_yaw_link or {side}_rubber_hand")

    def below(b: int) -> bool:
        while b > 0:
            if b == wrist:
                return True
            b = int(m.body_parentid[b])
        return False

    hands = [b for b in range(m.nbody) if below(b)]
    if hand not in hands or any(m.body_jntnum[b] for b in hands if b != wrist):
        raise ValueError(f"{mjcf}: {side}_rubber_hand and the other bodies below {side}_wrist_yaw_link must be welded to it")
    meshes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    X = []
    for g in [g for g in meshes if m.geom_group[g] == 1] or meshes:
        if int(m.geom_bodyid[g]) in hands:
            i = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            X.append(v[:: max(1, -(-len(v) // points))].astype(np.float64) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    if not X:
        raise ValueError(f"{mjcf}: no mesh vertices on {side}_wrist_yaw_link or below it")
    body = hand if frame == "rubber_hand" else wrist
    return (np.concatenate(X) - d.xpos[body]) @ d.xmat[body].reshape(3, 3)


class Grip:
    """The grip of the two-robot scene's P envs, one world each: a CONNECT per world between Robot's held rubber hand (p1's,
    instances 0..P-1) and RobotB's (p2's), added disabled to each world's builder (``add``, Isaac Lab's per-world hook)
    and switched through the solver's own buffers, which ``attach`` views once the model is built. The clips are checked
    here, before the scene is built: one held pair, hold windows within their clips, at 50 Hz.

    State per env, updated in place: ``on``, whether the grip is on; ``armed``, whether it may switch on (not after a
    release past ``cap``, until the hands have parted beyond NEAR); ``step_on``, the flag the next physics step gets;
    ``anchor`` (P, 2, 3), anchor 1 in p1's hand frame and anchor 2 in p2's. ``pair``: the held hands (``held_pair``);
    ``points``: their surface points in their rubber hands' frames, on the device; ``hold`` (F,): the hold frames."""

    def __init__(self, motion, P: int, device: str, mjcf: str = MJCF_PATH, points: int = POINTS, cap: float | torch.Tensor = CAP):
        self.pair = held_pair(motion.meta, motion.names)
        self.hold = hold_frames(motion.meta, motion.names, motion.clip_start, motion.clip_len)
        self.P, self.cap = P, cap
        self.points = tuple(torch.tensor(hand_points(mjcf, SIDES[s], points), dtype=torch.float32, device=device) for s in self.pair)
        self.on = torch.zeros(P, dtype=torch.bool, device=device)
        self.armed = torch.ones(P, dtype=torch.bool, device=device)
        self.step_on = torch.zeros(P, dtype=torch.bool, device=device)
        self.anchor = torch.zeros(P, 2, 3, device=device)
        self.body = None  # (Robot's, RobotB's) link index of the held hands, found by attach
        self.eq_active = self.eq_data = self.efc_force = None  # the solver's buffers, viewed by attach
        self._manager = self._robots = self._ptrs = None  # the physics manager, the two robots, the buffers' addresses (attach)

    def add(self, builder, world: int, pos, quat) -> None:
        """Isaac Lab's per-world builder hook (``isaaclab_newton.cloner.newton_builder_world_hook``), run as each world is
        built: adds world ``world``'s grip, a disabled CONNECT from Robot's held rubber hand to RobotB's, its anchor at the
        first's origin (the switch writes both anchors). The world's pose, ``pos`` and ``quat``, is not needed."""
        from newton._src.solvers.mujoco import add_equality_connect  # Newton 1.8.0.dev0 exports it from no public module

        ids = []
        for robot, side in zip(("Robot", "RobotB"), self.pair):
            pattern = rf"(^|/){robot}/(.*/)?{SIDES[side]}_rubber_hand$"
            hits = [b for b, w in enumerate(builder.body_world) if w == world and re.search(pattern, builder.body_label[b])]
            if len(hits) != 1:
                raise ValueError(f"world {world} has {len(hits)} bodies labelled {pattern}: the grip holds one hand of each robot")
            ids.append(hits[0])
        add_equality_connect(builder, ids[0], ids[1], enabled=False, label=f"grip_{world}")

    def attach(self, sim, robot, robot_b) -> None:
        """Views the solver's buffers that the grip writes and reads, once the scene's model is built (after
        ``sim.reset()``): ``eq_active`` (W, 1), ``eq_data`` (W, 1, 11) and the constraint rows' forces ``efc_force``
        (W, njmax), W = P worlds; and finds the held hands' links in ``robot`` and ``robot_b``. Refuses any other layout
        than one CONNECT per world between two bodies."""
        import mujoco
        import warp as wp

        solver = sim.backend_manager._solver
        m, d = solver.mjw_model, solver.mjw_data
        eq_active, eq_data, force = wp.to_torch(d.eq_active), wp.to_torch(m.eq_data), wp.to_torch(d.efc.force)
        W = self.P
        layout = (int(m.neq), eq_active.dtype, tuple(eq_active.shape), eq_data.dtype, tuple(eq_data.shape), force.dim(), force.shape[0])
        if layout != (1, torch.bool, (W, 1), torch.float32, (W, 1, 11), 2, W):
            raise ValueError(f"the grip needs one equality in each of the {W} worlds, eq_active (W, 1) bool, eq_data (W, 1, 11) float32 and "
                             f"efc.force (W, njmax): the solver has (neq, eq_active, eq_data, efc.force's dims and worlds) {layout}")  # fmt: skip
        kind = tuple(int(a.numpy()[0]) for a in (m.eq_type, m.eq_objtype, m.eq_obj1id, m.eq_obj2id))
        if kind[:2] != (mujoco.mjtEq.mjEQ_CONNECT, mujoco.mjtObj.mjOBJ_BODY) or min(kind[2:]) < 1 or kind[2] == kind[3]:
            raise ValueError(f"the grip's equality must be a CONNECT between two bodies: its (type, object type, body 1, body 2) are {kind}")
        body = []
        for r, side in zip((robot, robot_b), self.pair):
            ids, names = r.find_bodies(f"{SIDES[side]}_rubber_hand")
            if len(ids) != 1:
                raise ValueError(f"the robot has {len(ids)} links named {SIDES[side]}_rubber_hand ({names}): the grip holds one")
            body.append(int(ids[0]))
        self.body = tuple(body)
        self.eq_active, self.eq_data, self.efc_force = eq_active, eq_data, force
        self._manager, self._robots = sim.backend_manager, (robot, robot_b)
        self._ptrs = (d.eq_active.ptr, m.eq_data.ptr, d.efc.force.ptr)

    def write(self) -> None:
        """The grip's flag and anchors into the solver for the next physics step, in place: ``step_on`` and ``eq_active``
        from ``on``, ``eq_data``'s two anchors from ``anchor``. Refuses if the solver's buffers are no longer the ones
        ``attach`` viewed (a host-side check of their addresses)."""
        s = self._manager._solver
        if (s.mjw_data.eq_active.ptr, s.mjw_model.eq_data.ptr, s.mjw_data.efc.force.ptr) != self._ptrs:
            raise RuntimeError("the solver's equality and constraint buffers are not the ones the grip viewed: the scene's model was rebuilt")
        self.step_on.copy_(self.on)
        self.eq_active[:, 0].copy_(self.on)
        self.eq_data[:, 0, 0:6].copy_(self.anchor.flatten(1))

    def hands(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """The held rubber hands' link poses in the world, (p (P, 3), R (P, 3, 3)) for p1's and for p2's."""
        out = []
        for r, b in zip(self._robots, self.body):
            pose = r.data.body_link_pose_w.torch[:, b]  # position, quaternion xyzw
            out.append((pose[:, :3], quat_to_mat(torch.cat((pose[:, 6:7], pose[:, 3:6]), -1))))
        return out

    def after(self, f1: torch.Tensor, ended: torch.Tensor) -> dict:
        """After a physics step: the grip's force where it was on (the norm of its 3 rows' forces, the step's last
        substep's), the held hands' surface gap and nearest points from their links' poses, and the next step's grip
        (``update``: the reference holds the hands at side 0's frames ``f1`` (P,), unless the env's episode has ``ended``
        (P,)), a new grip anchored at its hands' nearest points' midpoint, fixed in each hand. Returns grip_on (this step's),
        grip_force, grip_released and grip_gap, (P,) each."""
        (p1, R1), (p2, R2) = self.hands()
        gap, a, b = nearest(world_points(p1, R1, self.points[0]), world_points(p2, R2, self.points[1]))
        force = torch.where(self.step_on, self.efc_force[:, 0:ROWS].norm(dim=-1), 0.0)
        on, armed, released, new = update(self.on, self.armed, self.hold[f1] & ~ended, gap, force, cap=self.cap)
        mid = 0.5 * (a + b)
        anchor = torch.stack((to_frame(p1, R1, mid), to_frame(p2, R2, mid)), 1)
        self.anchor.copy_(torch.where(new[:, None, None], anchor, self.anchor))
        self.on.copy_(on)
        self.armed.copy_(armed)
        return {"grip_on": self.step_on.clone(), "grip_force": force, "grip_released": released, "grip_gap": gap}

    def reset(self, envs: torch.Tensor) -> None:
        """The envs ``envs`` reset: their grips off and armed. Off for the next step too, since the reset hands' poses are
        recomputed only in that step's physics; the step's end can switch them on."""
        self.on.index_fill_(0, envs, False)
        self.armed.index_fill_(0, envs, True)

    def reset_masked(self, mask: torch.Tensor) -> None:
        """``reset`` of the envs where ``mask`` (P,) holds, without host-side ids (capturable)."""
        self.on.masked_fill_(mask, False)
        self.armed.masked_fill_(mask, True)
