"""Programmatic MuJoCo multi-body scenes for the RigidFormer and MLP contact benchmark (``benchmarks/multibody_contact/``).

The three scenes use native MuJoCo on CPU. Their XML is generated without external assets.

1. ``domino_cascade``: ``N`` rigid dominos standing along a randomized curved arc with randomized spacing,
   first-domino impulse, and permuted token slots. Supports arbitrary ``n_bodies`` (train ``N=8``, zero-shot ``N=14``).
2. ``rigid_pile``: ``N`` heterogeneous rigid boxes, cylinders, and spheres with randomized shapes, dimensions,
   masses, initial drops, and permuted token slots colliding in a bounded arena (train ``N=8``, zero-shot ``N=14``).
3. ``clutter_push_mpc``: Actuated 2-D cylindrical pusher + target block + ``N - 1`` movable clutter blocks on a bounded
   table (train ``N=6`` blocks + 1 pusher = 7 tokens; zero-shot ``N=10`` blocks + 1 pusher = 11 tokens), providing
   both randomized interaction data collection and a real MuJoCo :class:`ClutterPushEnv` for closed-loop CEM MPC.

All three scenes emit uniform per-body token trajectories:
- ``q``: ``(T+1, N_tokens, 9)`` = ``[pos(3), rot6d(6)]`` (first 2 columns of the world rotation matrix)
- ``v``: ``(T+1, N_tokens, 9)`` = backward finite difference ``(q[t] - q[t-1]) / dt`` (zero at ``t=0``)
- ``cond``: ``(T+1, N_tokens, cond_dim)`` = per-token geometry/mass/role/boundary conditioning
- ``dynamic_mask``: ``(N_tokens,)`` boolean mask (``True`` for all simulated rigid bodies, including the force-limited
  actuated pusher in ``clutter_push_mpc``)
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np


def _body_q9(data: mujoco.MjData, body_ids: list[int]) -> np.ndarray:
    """Extract ``(N, 9)`` = ``[xpos(3), xmat_col0(3), xmat_col1(3)]`` for listed MuJoCo bodies."""
    n = len(body_ids)
    out = np.empty((n, 9), dtype=np.float32)
    for i, bid in enumerate(body_ids):
        out[i, :3] = data.xpos[bid]
        mat = data.xmat[bid].reshape(3, 3)
        out[i, 3:6] = mat[:, 0]
        out[i, 6:9] = mat[:, 1]
    return out


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def _euler_quat(rng: np.random.Generator) -> tuple[float, float, float, float]:
    u1, u2, u3 = rng.random(3)
    s1, s2 = math.sqrt(1.0 - u1), math.sqrt(u1)
    t1, t2 = 2.0 * math.pi * u2, 2.0 * math.pi * u3
    return (s2 * math.cos(t2), s1 * math.sin(t1), s1 * math.cos(t1), s2 * math.sin(t2))


# ---------------------------------------------------------------------------
# 1. Domino Cascade (curved/spaced chain + permuted token slots + variable N)
# ---------------------------------------------------------------------------


def collect_domino_cascade_episode(
    seed: int,
    *,
    n_bodies: int = 8,
    n_steps: int = 80,
    dt: float = 0.02,
    substeps: int = 5,
    permute_slots: bool = True,
) -> dict[str, Any]:
    """Simulate one randomized curved domino cascade and return token trajectory dict."""
    rng = np.random.default_rng(seed)
    hx, hy, hz = 0.015, 0.055, 0.11  # thin tall domino (half-extents)
    spacing = float(rng.uniform(0.105, 0.140))
    curvature = float(rng.uniform(-0.18, 0.18))  # rad turning angle per domino
    base_yaw = float(rng.uniform(-math.pi, math.pi))
    origin_x = float(rng.uniform(-0.35, 0.35))
    origin_y = float(rng.uniform(-0.35, 0.35))
    kick_speed = float(rng.uniform(1.2, 2.2))
    friction = float(rng.uniform(0.35, 0.70))

    # Build dominos and simulate MuJoCo strictly in canonical chain order; permute only the emitted token axis
    poses = []
    px, py, heading = origin_x, origin_y, base_yaw
    for _ in range(n_bodies):
        poses.append((px, py, hz + 0.001, heading))
        heading += curvature
        px += spacing * math.cos(heading)
        py += spacing * math.sin(heading)

    body_xml = []
    masses = []
    for chain_idx in range(n_bodies):
        x, y, z, yaw = poses[chain_idx]
        mass = float(rng.uniform(0.08, 0.14))
        masses.append(mass)
        qw, qx, qy, qz = _yaw_quat(yaw)
        body_xml.append(
            f'<body name="dom_{chain_idx}" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">'
            f'<freejoint name="fj_{chain_idx}"/>'
            f'<geom type="box" size="{hx} {hy} {hz}" mass="{mass:.4f}" friction="{friction:.3f} 0.01 0.001" '
            f'solref="0.008 1" solimp="0.92 0.96 0.001"/>'
            f"</body>"
        )

    sim_dt = dt / substeps
    xml = (
        f'<mujoco model="domino_cascade"><option timestep="{sim_dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast"/>'
        f'<worldbody><geom name="floor" type="plane" size="5 5 0.1" friction="{friction:.3f} 0.01 0.001"/>'
        f'{"".join(body_xml)}</worldbody></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"dom_{i}") for i in range(n_bodies)]

    # Apply forward push to the first domino in the canonical chain (dom_0)
    mujoco.mj_forward(model, data)
    jadr = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fj_0")]
    dir_x, dir_y = math.cos(base_yaw), math.sin(base_yaw)
    data.qvel[jadr : jadr + 3] = [kick_speed * dir_x, kick_speed * dir_y, 0.0]
    # Angular tilt around the domino's local y-axis to tip it cleanly toward domino #1
    data.qvel[jadr + 3 : jadr + 6] = [-2.5 * dir_y, 2.5 * dir_x, 0.0]

    qs_canon = np.empty((n_steps + 1, n_bodies, 9), dtype=np.float32)
    qs_canon[0] = _body_q9(data, body_ids)
    for t in range(1, n_steps + 1):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        qs_canon[t] = _body_q9(data, body_ids)

    vs_canon = np.zeros_like(qs_canon)
    vs_canon[1:] = (qs_canon[1:] - qs_canon[:-1]) / dt
    cond_static = np.zeros((n_bodies, 5), dtype=np.float32)
    cond_static[:, 0] = hx
    cond_static[:, 1] = hy
    cond_static[:, 2] = hz
    cond_static[:, 3] = np.asarray(masses, dtype=np.float32)
    cond_static[:, 4] = friction
    cond_canon = np.broadcast_to(cond_static[None, :, :], (n_steps + 1, n_bodies, 5)).copy()

    perm_rng = np.random.default_rng((int(seed), 1))
    order = perm_rng.permutation(n_bodies) if permute_slots else np.arange(n_bodies)
    qs = qs_canon[:, order, :].copy()
    vs = vs_canon[:, order, :].copy()
    cond = cond_canon[:, order, :].copy()
    dyn = np.ones((n_bodies,), dtype=bool)
    return {
        "q": qs,
        "v": vs,
        "cond": cond,
        "dynamic_mask": dyn,
        "dt": np.float32(dt),
        "meta": {
            "scene": "domino_cascade",
            "n_bodies": n_bodies,
            "spacing": spacing,
            "curvature": curvature,
            "token_order": order.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# 2. Rigid Pile (heterogeneous shapes in bounded arena + permuted slots + variable N)
# ---------------------------------------------------------------------------


def _max_penetration(data: mujoco.MjData) -> float:
    """Return maximum interpenetration depth (positive m) across all active MuJoCo contacts (0.0 if none)."""
    max_pen = 0.0
    for i in range(int(data.ncon)):
        d = float(data.contact[i].dist)
        if d < 0.0:
            max_pen = max(max_pen, -d)
    return max_pen


def collect_rigid_pile_episode(
    seed: int,
    *,
    n_bodies: int = 8,
    n_steps: int = 80,
    dt: float = 0.02,
    substeps: int = 5,
    arena_half: float = 0.45,
    permute_slots: bool = True,
) -> dict[str, Any]:
    """Simulate ``n_bodies`` heterogeneous boxes/cylinders/spheres dropping & colliding in a bounded arena."""
    rng = np.random.default_rng(seed)
    friction = float(rng.uniform(0.30, 0.65))
    wall_h = 0.25
    wall_t = 0.03
    wh = arena_half + wall_t
    walls_xml = (
        f'<geom name="w_px" type="box" pos="{wh:.4f} 0 {wall_h:.4f}" size="{wall_t} {wh:.4f} {wall_h}" friction="{friction:.3f} 0.01 0.001"/>'
        f'<geom name="w_nx" type="box" pos="{-wh:.4f} 0 {wall_h:.4f}" size="{wall_t} {wh:.4f} {wall_h}" friction="{friction:.3f} 0.01 0.001"/>'
        f'<geom name="w_py" type="box" pos="0 {wh:.4f} {wall_h:.4f}" size="{wh:.4f} {wall_t} {wall_h}" friction="{friction:.3f} 0.01 0.001"/>'
        f'<geom name="w_ny" type="box" pos="0 {-wh:.4f} {wall_h:.4f}" size="{wh:.4f} {wall_t} {wall_h}" friction="{friction:.3f} 0.01 0.001"/>'
    )
    sim_dt = dt / substeps

    # Generate non-overlapping initial drop positions in layers and verify zero penetration via mj_forward
    cols = max(2, math.ceil(math.sqrt(min(n_bodies, 9))))
    span = arena_half - 0.135
    xs_grid = np.linspace(-span, span, cols)
    ys_grid = np.linspace(-span, span, cols)
    model = None
    data = None
    specs: list[Any] = []
    cond_static = np.zeros((n_bodies, 8), dtype=np.float32)
    for _attempt in range(32):
        specs = []
        for i in range(n_bodies):
            layer = i // (cols * cols)
            idx_in = i % (cols * cols)
            gx, gy = idx_in % cols, idx_in // cols
            x = float(xs_grid[gx] + rng.uniform(-0.02, 0.02))
            y = float(ys_grid[gy] + rng.uniform(-0.02, 0.02))
            z = float(0.115 + layer * 0.23 + rng.uniform(0.0, 0.03))
            kind = int(rng.integers(0, 3))  # 0=box, 1=cylinder, 2=sphere
            if kind == 0:
                s = rng.uniform(0.038, 0.062, size=3)
                geom_str = f'type="box" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}"'
                ext = (float(s[0]), float(s[1]), float(s[2]))
            elif kind == 1:
                r = float(rng.uniform(0.038, 0.058))
                hh = float(rng.uniform(0.040, 0.065))
                geom_str = f'type="cylinder" size="{r:.4f} {hh:.4f}"'
                ext = (r, r, hh)
            else:
                r = float(rng.uniform(0.042, 0.062))
                geom_str = f'type="sphere" size="{r:.4f}"'
                ext = (r, r, r)
            mass = float(rng.uniform(0.15, 0.45))
            quat = _euler_quat(rng)
            v_init = rng.uniform(-0.45, 0.45, size=3)
            v_init[2] = float(rng.uniform(-0.4, 0.1))
            specs.append((kind, geom_str, ext, mass, (x, y, z), quat, v_init))

        # Simulate strictly in canonical grid/layer order so ordered and permuted arms share identical physics
        body_xml = []
        cond_static.fill(0.0)
        for i, (kind, geom_str, ext, mass, pos, quat, _) in enumerate(specs):
            body_xml.append(
                f'<body name="obj_{i}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}" '
                f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}">'
                f'<freejoint name="fj_{i}"/>'
                f'<geom {geom_str} mass="{mass:.4f}" friction="{friction:.3f} 0.01 0.001" '
                f'solref="0.01 1" solimp="0.9 0.95 0.001"/>'
                f"</body>"
            )
            cond_static[i, kind] = 1.0  # one-hot shape kind [0..2]
            cond_static[i, 3:6] = ext
            cond_static[i, 6] = mass
            cond_static[i, 7] = friction

        xml = (
            f'<mujoco model="rigid_pile"><option timestep="{sim_dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast"/>'
            f'<worldbody><geom name="floor" type="plane" size="5 5 0.1" friction="{friction:.3f} 0.01 0.001"/>'
            f'{walls_xml}{"".join(body_xml)}</worldbody></mujoco>'
        )
        cand_model = mujoco.MjModel.from_xml_string(xml)
        cand_data = mujoco.MjData(cand_model)
        mujoco.mj_forward(cand_model, cand_data)
        if _max_penetration(cand_data) <= 1e-4:
            model = cand_model
            data = cand_data
            break
    if model is None or data is None:
        raise RuntimeError(f"Failed to sample overlap-free rigid_pile initial state (seed={seed}, n_bodies={n_bodies})")
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}") for i in range(n_bodies)]
    for i, (_, _, _, _, _, _, v_init) in enumerate(specs):
        jadr = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fj_{i}")]
        data.qvel[jadr : jadr + 3] = v_init

    qs_canon = np.empty((n_steps + 1, n_bodies, 9), dtype=np.float32)
    qs_canon[0] = _body_q9(data, body_ids)
    for t in range(1, n_steps + 1):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        qs_canon[t] = _body_q9(data, body_ids)

    vs_canon = np.zeros_like(qs_canon)
    vs_canon[1:] = (qs_canon[1:] - qs_canon[:-1]) / dt
    cond_canon = np.broadcast_to(cond_static[None, :, :], (n_steps + 1, n_bodies, 8)).copy()

    perm_rng = np.random.default_rng((int(seed), 1))
    order = perm_rng.permutation(n_bodies) if permute_slots else np.arange(n_bodies)
    qs = qs_canon[:, order, :].copy()
    vs = vs_canon[:, order, :].copy()
    cond = cond_canon[:, order, :].copy()
    dyn = np.ones((n_bodies,), dtype=bool)
    return {
        "q": qs,
        "v": vs,
        "cond": cond,
        "dynamic_mask": dyn,
        "dt": np.float32(dt),
        "meta": {"scene": "rigid_pile", "n_bodies": n_bodies, "arena_half": arena_half, "token_order": order.tolist()},
    }


# ---------------------------------------------------------------------------
# 3. Clutter Push MPC (Actuated Pusher + Target Block + Clutter Blocks)
# ---------------------------------------------------------------------------


class ClutterPushEnv:
    """Real MuJoCo multi-object tabletop pushing environment for closed-loop CEM MPC.

    Token ordering:
    - Token ``0``: force-limited actuated cylindrical pusher (``slide`` x/y joints with bounded velocity actuators,
      ``dynamic_mask = True``); commanded 2-D velocity ``action = (vx, vy)`` in ``[-max_speed, max_speed]^2`` is
      provided in ``cond[..., 0, 6:8]`` so the world model predicts full momentum exchange without mocap pinch
      explosions.
    - Tokens ``1 .. n_blocks``: movable rigid blocks (``dynamic_mask = True``), sorted in canonical spatial ``(x, y)``
      order when ``permute_slots=False`` and permuted only on the emitted token axis via ``default_rng((seed, 1))``
      when ``permute_slots=True`` so both arms simulate the exact same physical episode, target block, and goal.
      Crucially, the world-model dynamics input treats ALL movable blocks symmetrically (no target-slot leak).
    """

    def __init__(
        self,
        *,
        n_blocks: int = 6,
        dt: float = 0.04,
        substeps: int = 8,
        arena_half: float = 0.45,
        pusher_radius: float = 0.045,
        block_half: float = 0.045,
        max_speed: float = 0.65,
        goal_radius: float = 0.08,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.n_tokens = self.n_blocks + 1
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.arena_half = float(arena_half)
        self.pusher_radius = float(pusher_radius)
        self.block_half = float(block_half)
        self.max_speed = float(max_speed)
        self.goal_radius = float(goal_radius)

        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.body_ids: list[int] = []
        self.token_order = np.arange(self.n_tokens, dtype=np.int64)
        self.pusher_pos = np.zeros(2, dtype=np.float64)
        self.target_slot = 1
        self.goal_xy = np.zeros(2, dtype=np.float64)
        self.cond_static = np.zeros((self.n_tokens, 8), dtype=np.float32)
        self.dynamic_mask = np.ones((self.n_tokens,), dtype=bool)
        self._prev_q: np.ndarray | None = None

    def reset(self, seed: int, *, permute_slots: bool = True) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        friction = 0.35
        r_p = self.pusher_radius
        bh = self.block_half
        # Keep rotated cube corners strictly inside arena walls and bodies strictly separated (> 2 * sqrt(2) * bh)
        lim = self.arena_half - math.sqrt(2.0) * bh - 0.025
        min_sep = max(0.145, 3.2 * max(r_p, bh))

        wall_h = 0.12
        wall_t = 0.03
        wh = self.arena_half + wall_t
        walls_xml = (
            f'<geom name="w_px" type="box" pos="{wh:.4f} 0 {wall_h:.4f}" size="{wall_t} {wh:.4f} {wall_h}" friction="0.2 0.01 0.001"/>'
            f'<geom name="w_nx" type="box" pos="{-wh:.4f} 0 {wall_h:.4f}" size="{wall_t} {wh:.4f} {wall_h}" friction="0.2 0.01 0.001"/>'
            f'<geom name="w_py" type="box" pos="0 {wh:.4f} {wall_h:.4f}" size="{wh:.4f} {wall_t} {wall_h}" friction="0.2 0.01 0.001"/>'
            f'<geom name="w_ny" type="box" pos="0 {-wh:.4f} {wall_h:.4f}" size="{wh:.4f} {wall_t} {wall_h}" friction="0.2 0.01 0.001"/>'
        )
        p_lim = self.arena_half - r_p - 0.005
        pusher_xml = (
            f'<body name="pusher" pos="0 0 {r_p + 0.0005:.5f}">'
            f'<joint name="px" type="slide" axis="1 0 0" limited="true" range="{-p_lim:.4f} {p_lim:.4f}" damping="0.5"/>'
            f'<joint name="py" type="slide" axis="0 1 0" limited="true" range="{-p_lim:.4f} {p_lim:.4f}" damping="0.5"/>'
            f'<geom type="cylinder" size="{r_p:.4f} {r_p:.4f}" mass="0.80" friction="0.25 0.01 0.001" '
            f'solref="0.015 1" solimp="0.9 0.95 0.001"/></body>'
        )
        act_xml = (
            '<actuator>'
            '<velocity name="vx" joint="px" kv="12.0" forcerange="-8.0 8.0"/>'
            '<velocity name="vy" joint="py" kv="12.0" forcerange="-8.0 8.0"/>'
            '</actuator>'
        )
        sim_dt = self.dt / self.substeps

        # Sample non-overlapping 2-D placements and verify zero MuJoCo penetration in canonical (x, y) block order
        model = None
        data = None
        canon_target_idx = 0
        cond_static_canon = np.zeros((self.n_tokens, 8), dtype=np.float32)
        for _restart in range(64):
            pts: list[np.ndarray] = []
            ok_place = True
            for _ in range(self.n_tokens):
                placed = False
                for _attempt in range(400):
                    cand = rng.uniform(-lim, lim, size=2)
                    if all(float(np.linalg.norm(cand - p)) >= min_sep for p in pts):
                        pts.append(cand)
                        placed = True
                        break
                if not placed:
                    ok_place = False
                    break
            if not ok_place:
                continue

            pusher_pos = pts[0].copy()
            # Deterministic canonical spatial order: blocks sorted by XML-precision initial (x, y)
            block_pts = sorted(pts[1:], key=lambda p: (round(float(p[0]), 5), round(float(p[1]), 5)))
            cand_target_idx = int(rng.integers(0, self.n_blocks))

            # Sample a goal strictly inside [0.22, 0.42] m from the physical target block's start position
            tgt_start = block_pts[cand_target_idx]
            goal_xy: np.ndarray | None = None
            for _ in range(500):
                cand = rng.uniform(-lim + 0.04, lim - 0.04, size=2)
                d = float(np.linalg.norm(cand - tgt_start))
                if 0.22 <= d <= 0.42:
                    goal_xy = cand
                    break
            if goal_xy is None:
                continue

            blocks_xml = []
            cand_cond = np.zeros((self.n_tokens, 8), dtype=np.float32)
            # [is_pusher, is_block, r_xy, hz, mass, fric, act_x, act_y]
            cand_cond[0, :6] = [1.0, 0.0, r_p, r_p, 0.80, friction]
            for i, bxy in enumerate(block_pts):
                mass = 0.25
                yaw = float(rng.uniform(-math.pi, math.pi))
                qw, qx, qy, qz = _yaw_quat(yaw)
                blocks_xml.append(
                    f'<body name="blk_{i}" pos="{bxy[0]:.5f} {bxy[1]:.5f} {bh + 0.0005:.5f}" '
                    f'quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">'
                    f'<freejoint name="fj_{i}"/>'
                    f'<geom type="box" size="{bh:.4f} {bh:.4f} {bh:.4f}" mass="{mass:.4f}" '
                    f'friction="{friction:.3f} 0.01 0.001" solref="0.015 1" solimp="0.9 0.95 0.001"/></body>'
                )
                cand_cond[i + 1, :6] = [0.0, 1.0, bh, bh, mass, friction]

            xml = (
                f'<mujoco model="clutter_push"><option timestep="{sim_dt:.6f}" gravity="0 0 -9.81" integrator="implicitfast"/>'
                f'<worldbody><geom name="floor" type="plane" size="5 5 0.1" friction="{friction:.3f} 0.01 0.001"/>'
                f'{walls_xml}{pusher_xml}{"".join(blocks_xml)}</worldbody>{act_xml}</mujoco>'
            )
            cand_model = mujoco.MjModel.from_xml_string(xml)
            cand_data = mujoco.MjData(cand_model)
            cand_data.qpos[0] = pusher_pos[0]
            cand_data.qpos[1] = pusher_pos[1]
            mujoco.mj_forward(cand_model, cand_data)
            if _max_penetration(cand_data) <= 1e-4:
                model = cand_model
                data = cand_data
                self.pusher_pos = pusher_pos
                self.goal_xy = goal_xy
                canon_target_idx = cand_target_idx
                cond_static_canon = cand_cond
                break

        if model is None or data is None:
            raise RuntimeError(
                f"Failed to sample overlap-free ClutterPushEnv initial state and valid goal in [0.22, 0.42] m "
                f"(seed={seed}, n_blocks={self.n_blocks}, min_sep={min_sep:.4f})"
            )

        self.model = model
        self.data = data
        canon_block_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"blk_{i}") for i in range(self.n_blocks)]
        perm_rng = np.random.default_rng((int(seed), 1))
        block_order = perm_rng.permutation(self.n_blocks) if permute_slots else np.arange(self.n_blocks)
        self.token_order = np.concatenate(([0], 1 + block_order)).astype(np.int64)
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pusher")] + [
            canon_block_ids[int(i)] for i in block_order
        ]
        self.target_slot = 1 + int(np.where(block_order == canon_target_idx)[0][0])
        self.cond_static = cond_static_canon[self.token_order].copy()
        q0 = _body_q9(self.data, self.body_ids)
        self._prev_q = q0.copy()
        return q0, np.zeros_like(q0)

    def step(self, action_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None and self.data is not None and self._prev_q is not None
        act = np.clip(np.asarray(action_xy, dtype=np.float64).reshape(2), -self.max_speed, self.max_speed)
        self.data.ctrl[0] = act[0]
        self.data.ctrl[1] = act[1]
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.pusher_pos = self.data.xpos[self.body_ids[0]][:2].copy()
        q_now = _body_q9(self.data, self.body_ids)
        v_now = (q_now - self._prev_q) / self.dt
        self._prev_q = q_now.copy()
        return q_now, v_now

    def target_dist(self) -> float:
        assert self.data is not None
        p_tgt = self.data.xpos[self.body_ids[self.target_slot]][:2]
        return float(np.linalg.norm(p_tgt - self.goal_xy))

    def success(self) -> bool:
        return self.target_dist() <= self.goal_radius


def collect_clutter_push_episode(
    seed: int,
    *,
    n_blocks: int = 6,
    n_steps: int = 70,
    dt: float = 0.04,
    permute_slots: bool = True,
) -> dict[str, Any]:
    """Collect one contact-rich tabletop pushing episode using a randomized block-seeking controller."""
    env = ClutterPushEnv(n_blocks=n_blocks, dt=dt)
    rng = np.random.default_rng(seed + 99991)
    q0, v0 = env.reset(seed, permute_slots=permute_slots)
    qs = np.empty((n_steps + 1, env.n_tokens, 9), dtype=np.float32)
    vs = np.empty((n_steps + 1, env.n_tokens, 9), dtype=np.float32)
    cond = np.broadcast_to(env.cond_static[None, :, :], (n_steps + 1, env.n_tokens, env.cond_static.shape[-1])).copy()
    qs[0], vs[0] = q0, v0

    # Pick random physical blocks (in canonical index space) so ordered & permuted arms run identical sweeps
    inv_order = np.argsort(env.token_order)
    aim_slot = int(inv_order[1 + int(rng.integers(0, n_blocks))])
    push_dir = rng.normal(size=2)
    push_dir /= max(float(np.linalg.norm(push_dir)), 1e-6)
    for t in range(1, n_steps + 1):
        if t % 18 == 0:
            aim_slot = int(inv_order[1 + int(rng.integers(0, n_blocks))])
            push_dir = rng.normal(size=2)
            push_dir /= max(float(np.linalg.norm(push_dir)), 1e-6)
        p_push = qs[t - 1, 0, :2]
        p_blk = qs[t - 1, aim_slot, :2]
        to_blk = p_blk - p_push
        dist = float(np.linalg.norm(to_blk))
        if dist > 0.13:
            act = (to_blk / max(dist, 1e-6)) * env.max_speed * 0.9
        else:
            act = (0.55 * (to_blk / max(dist, 1e-6)) + 0.45 * push_dir) * env.max_speed
        act = np.clip(act + rng.normal(0.0, 0.12, size=2), -env.max_speed, env.max_speed)
        cond[t - 1, 0, 6:8] = act.astype(np.float32)
        qs[t], vs[t] = env.step(act)

    return {
        "q": qs,
        "v": vs,
        "cond": cond,
        "dynamic_mask": env.dynamic_mask.copy(),
        "dt": np.float32(dt),
        "meta": {
            "scene": "clutter_push_mpc",
            "n_blocks": n_blocks,
            "arena_half": env.arena_half,
            "token_order": env.token_order.tolist(),
        },
    }


__all__ = [
    "ClutterPushEnv",
    "collect_clutter_push_episode",
    "collect_domino_cascade_episode",
    "collect_rigid_pile_episode",
]
