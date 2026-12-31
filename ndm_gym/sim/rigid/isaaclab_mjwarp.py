"""Motion-tracking simulator on Isaac Lab 3 (kit-less, Newton physics with the MuJoCo-Warp solver).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`ndm_gym.tasks.tracking`, and resets episodes to
reference-motion states drawn by return-based bin sampling (paper Appendix D.1).
"""

from __future__ import annotations

from .. import require_simulator

require_simulator(__name__)  # a clear error, before the imports below, where the simulator is not installed

import contextlib
import logging

import torch
import warp as wp
from isaaclab_newton.cloner import newton_builder_world_hook
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from ...core.rotations import mat_to_quat, quat_to_mat, so3_exp
from ...motion.library import MotionLib
from ...robots.g1 import DEFAULT_JOINT_POS, G1_JOINT_NAMES, USD_PATH, action_scale, kd, kp, motor_of
from ...robots.objects import ObjectSpec
from ...state import CONTROL_DT
from ...tasks.tracking import MDP
from .grip import ROWS, Grip
from .reset_stats import bin_ema, bin_ema_w, mix_failures, mix_focus, previous_bins


def flatten_states(*states) -> list[torch.Tensor]:
    """``ndm_gym.state.flatten_state`` of each robot state ``S`` and ``flatten_object`` of each object state ``So``
    (told apart by their length) with one quaternion conversion for all: mat_to_quat works row by row, so each result
    is bit for bit the one of its own call."""
    q = mat_to_quat(torch.cat([s[1].reshape(-1, 3, 3) for s in states]))
    out, i = [], 0
    for s in states:
        n = s[1].shape[:-2].numel()
        out.append(torch.cat((s[0], q[i:i + n].view(*s[1].shape[:-2], 4), *s[2:]), -1))
        i += n
    return out


# ---------------------------------------------------------------- simulation steps as CUDA graphs
# A function of the scene (Isaac Lab writes and reads, Newton physics, torch math, no host synchronization) is captured
# once and replayed: the same kernels on the same buffers, so the results are those of running it. A replay skips the
# function's Python side, which the caller restores: before_replay and after_replay for the simulation's, and state
# kept in fixed tensors updated in place.
def _capture_stream(sim) -> torch.cuda.Stream:
    """Warp's stream as a torch stream: torch's and Warp's work of a capture on one stream."""
    return torch.cuda.ExternalStream(wp.get_stream(sim.device).cuda_stream, device=sim.device)


def on_capture_stream(sim, fn):
    """``fn()`` run eagerly on the stream ``capture_step`` records on (the warm-up a capture needs first: cuBLAS
    workspaces, lazily allocated buffers)."""
    cap = _capture_stream(sim)
    cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap):
        out = fn()
    torch.cuda.current_stream().wait_stream(cap)
    return out


def capture_step(sim, fn):
    """``fn()`` captured in a CUDA graph: torch's capture on Warp's stream with Warp's registered as external, so that
    MuJoCo-Warp's solver loops become conditional nodes; Newton's own physics graph is replaced by its kernels for the
    capture. Returns the graph, ``fn``'s outputs (graph memory: every replay rewrites them) and Warp's record of the
    capture (to be kept alive with the graph)."""
    mgr = sim.backend_manager
    stream = wp.get_stream(sim.device)
    newton_graph, mgr._graph = mgr._graph, None
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=_capture_stream(sim), capture_error_mode="thread_local"):
            wp.capture_begin(stream=stream, external=True, capture_mode=wp.CaptureMode.THREAD_LOCAL)
            try:
                out = fn()
            finally:
                record = wp.capture_end(stream=stream)
    finally:
        mgr._graph = newton_graph
    return graph, out, record


def before_replay(sim):
    """What sim.step does first that a replay cannot: apply pending model changes (refused: they need a new capture)
    and the forward kinematics of the envs written since the last step (run here, as sim.step would)."""
    mgr = sim.backend_manager
    if mgr._model_changes:
        raise RuntimeError("the physics model changed after the step was captured")
    if mgr.kinematics_dirty:
        sim.forward()


def flush_model_changes(sim) -> None:
    """Applies now what sim.step applies first, the model changes queued since the last step (isaaclab_newton 10.0.0,
    NewtonManager.step, newton_manager.py:727-738): one notify_model_changed with all their flags, the ignored ones
    warned of once, then none queued. The grip writes the solver's equality buffers after it (PairedTrackingSim's
    ``grip``), so that a notice, which rewrites them from Newton's arrays, does not undo its flag and anchors. Refused
    with changes queued inside a CUDA graph capture, whose replays would not apply them."""
    mgr = sim.backend_manager
    if not mgr._model_changes:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the physics model changed while the step is being captured: its replays would not apply the change")
    log = logging.getLogger(type(mgr).__module__)
    with wp.ScopedDevice(mgr._device):
        flags = 0
        for change in mgr._model_changes:
            if change in mgr._ignored_model_changes and change not in mgr._warned_model_changes:
                log.warning(mgr._ignored_model_changes[change])
                mgr._warned_model_changes.add(change)
            flags |= change
        mgr._solver.notify_model_changed(flags)
        mgr._model_changes = set()


def after_replay(sim, scene, dt: float, n: int):
    """The Python side of n (sim.step, scene.update(dt)) that a replay skips: the assets' simulation timestamps (their
    lazily derived quantities compare against them) and the simulation's counters."""
    mgr = sim.backend_manager
    for _ in range(n):
        for asset in (*scene.articulations.values(), *scene.rigid_objects.values()):
            asset.data._sim_timestamp += dt
        sim._physics_step_count += 1
        mgr._sim_time += dt


class GraphedStep:
    """A step function ``fn`` of the scene (no host synchronization, its state in fixed tensors) stepped as one CUDA
    graph, as evaluate --graph steps: the first call eager, the second on the capture stream, the third captured, later
    calls replayed. ``resets``: ``fn`` resets environments by mask writes (TrackingSim.reset_masked), so the captured
    sim.step runs Isaac Lab's forward(): at every replay, the solver reset and forward kinematics of the environments the
    previous replay reset, as an eager step after a reset runs them. Returns ``fn``'s outputs (after the first two calls,
    graph memory that every replay rewrites). ``dt``, ``substeps``: the step's (sim.step, scene.update(dt)) pairs, whose
    Python side a replay skips."""

    def __init__(self, env, fn, resets: bool, name: str, dt: float = CONTROL_DT, substeps: int = 1):
        self.env, self.fn, self.resets, self.name, self.dt, self.substeps = env, fn, resets, name, dt, substeps
        self.calls, self.graph, self.out, self.record = 0, None, None, None

    def __call__(self):
        import time

        env = self.env
        self.calls += 1
        env.robot.data.root_link_vel_w  # recomputed if stale, as state() decides
        if self.calls == 1:
            return self.fn()
        if self.calls == 2:
            return on_capture_stream(env.sim, self.fn)
        before_replay(env.sim)
        first = self.graph is None
        if first:
            if self.resets:  # forward() runs on this flag (Isaac Lab sets it for writes captured in a graph: here after the step)
                env.sim.backend_manager.transforms_may_change_on_graph_replay = True
            t0 = time.time()
            self.graph, self.out, self.record = capture_step(env.sim, self.fn)
            print(f"captured {self.name} in {time.time() - t0:.1f} s", flush=True)
        self.graph.replay()
        if not first:
            after_replay(env.sim, env.scene, self.dt, self.substeps)
        return self.out


def lazy_now(data, name: str):
    """Isaac Lab asset data's lazily derived quantity ``name`` (e.g. root_link_vel_w) recomputed now, by the property's
    own code. Inside a capture Isaac Lab refuses the property, since a replay skips its timestamp check; marked stale
    first, its kernel is recorded and every replay recomputes it."""
    getattr(data, "_" + name).timestamp = -1.0
    return getattr(type(data), name).fget.__wrapped__(data)


def write_root_link_velocity_mask(robot, root_velocity: torch.Tensor, env_mask):
    """Isaac Lab's ``write_root_link_velocity_to_sim_mask`` (the same kernel and invalidation) with the root link velocity's
    own buffer as the output instead of the property, which Isaac Lab refuses inside a CUDA graph capture (its timestamp
    guard): capturable (TrackingSim.reset_masked)."""
    from isaaclab_newton.assets import kernels as shared_kernels

    d = robot.data
    if d._root_link_vel_w.data is None:
        raise RuntimeError("the root link velocity's buffer is not allocated yet: read robot.data.root_link_vel_w once first")
    wp.launch(
        shared_kernels.set_root_link_velocity_to_sim_mask,
        dim=root_velocity.shape[0],
        inputs=[root_velocity, d._sim_bind_body_com_pos_b, d.root_link_pose_w, env_mask, d._num_bodies],
        outputs=[d._root_link_vel_w.data, d.root_com_vel_w, d.body_com_acc_w],
        device=robot.device,
    )
    d._reset_velocity(env_mask=env_mask, from_com=False)


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    acts = {}
    for name in G1_JOINT_NAMES:
        effort, vel, arm = motor_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=kp(arm),
            damping=kd(arm),
            armature=arm,
        )
    return acts


G1_CFG = ArticulationCfg(
    # USD generated by tools/urdf_to_mjcf.py + tools/mjcf_to_usd.py (the kit-less importers cannot
    # register PhysxSchema inside a running Isaac Lab process, so conversion is a separate step).
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        variants={"Physics": "mujoco"},
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")


def object_cfg(spec: ObjectSpec) -> RigidObjectCfg:
    """The interacted object as a free rigid cuboid with its nominal (evaluation) mass and friction."""
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CuboidCfg(
            size=spec.size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=spec.mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=spec.friction, dynamic_friction=spec.friction),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.5 * spec.size[2])),
    )


@configclass
class ObjectSceneCfg(TrackingSceneCfg):
    """The tracking scene with one interacted object (human-object interaction)."""

    obj: RigidObjectCfg = None


@configclass
class PairSceneCfg(TrackingSceneCfg):
    """The tracking scene with a second G1 (two-person clips). Within an env the two robots collide, as bodies of two
    articulations do; each robot's self-collisions stay off. The second robot spawns away from the first; resets place
    both."""

    robot_b = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/RobotB", init_state=replace(G1_CFG.init_state, pos=(2.0, 0.0, 0.76)))


def make_sim(device: str, args, paired: bool = False, njmax: int | None = None, grip: bool = False) -> SimulationContext:
    """``paired``: the two-robot scene (PairSceneCfg), with room for twice the constraints and contacts per env. ``njmax``
    (train.py's --njmax, XMimic): the constraint rows per env instead of the scene's; a world that needs more loses the rest.
    ``grip`` (the two-robot scene's, ``PairedTrackingSim(grip=True)``): its CONNECT's rows added to them."""
    if grip and not paired:
        raise ValueError("the grip holds the two robots' hands: it needs the two-robot scene (paired)")
    rows, nconmax = (1000, 256) if paired else (500, 128)
    rows = (njmax or rows) + (ROWS if grip else 0)
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=rows, nconmax=nconmax, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True),
        num_substeps=4,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


class TrackingSim:
    """Batched G1 motion-tracking simulator.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from :func:`make_sim`.
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True, eval_friction: float | None = None, eval_payload: float = 0.0,
                 obj: ObjectSpec | None = None, fail_reset: float = 0.0, bin_fix: bool = False):
        """``fail_reset``, ``bin_fix``: train.py's options of those names (reset_stats)."""
        if motion.has_object != (obj is not None) or (obj is not None and obj.name != motion.obj_name):
            raise ValueError(f"the scene's object ({obj.name if obj else None}) must be the motion library's ({motion.obj_name})")
        if obj is not None and not getattr(mdp, "uses_object", False):
            raise ValueError("a scene with an object needs a task that scores the object (uses_object = True)")
        self.device = sim_cfg.device
        self.sim = SimulationContext(sim_cfg)
        if obj is None:
            self.scene = instantiate(TrackingSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True))
        else:
            self.scene = instantiate(ObjectSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True, obj=object_cfg(obj)))
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.obj_spec = obj
        self.object = self.scene["obj"] if obj is not None else None
        assert list(self.robot.joint_names) == G1_JOINT_NAMES, self.robot.joint_names
        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        if not eval_mode and (eval_friction is not None or eval_payload):
            raise ValueError("eval_friction and eval_payload change the evaluation's dynamics; they need eval_mode")
        self.eval_friction = 1.0 if eval_friction is None else eval_friction  # evaluation: the same friction everywhere
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos.torch[0].clone()
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], device=dev)
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]

        # ---- sim context xi = [friction, joint offsets(29), torso com offset(3)] ----
        self.xi = torch.zeros(self.N, 33, device=dev)
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = self.eval_friction
            if eval_payload:  # extra mass on the torso, inertia unchanged; not part of xi (training never varies the mass)
                mass = self.robot.data.body_mass.torch[:, self.torso_id].clone() + eval_payload
                self.robot.set_masses_index(masses=mass.unsqueeze(1), body_ids=[self.torso_id])
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
            self.robot.set_coms_index(coms=(default_com + com).unsqueeze(1), body_ids=[self.torso_id])
        self._apply_friction()

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 29, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = mdp.max_step_reward / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # optional (InstantTrack, BlinkMimic): a share of the resets one bin before recent failure points, from each bin's
        # termination rate (--fail_reset); a step's episodes of one bin averaged in the bin statistics (--bin_fix)
        if not 0 <= fail_reset < 1 or (eval_mode and (fail_reset or bin_fix)):
            raise ValueError(f"fail_reset {fail_reset} must be in [0, 1); fail_reset and bin_fix change training resets only")
        self.fail_reset, self.bin_fix = fail_reset, bin_fix
        if fail_reset > 0:
            self.bin_fail = torch.zeros(motion.num_bins, device=dev)
            self.bin_prev = previous_bins(motion)
        # --eprobe_share (algos/eprobe.py): a reset distribution mixed in (set_focus); use_static_focus keeps it in fixed tensors
        self.focus_q, self.focus_share, self.focus_static, self.focus_share_t = None, 0.0, False, None
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reward_fn = mdp.reward  # the step's reward without an object; train.py --compile_eager sets its compiled version
        self._mask_buf = self._mask_wp = None  # reset_masked's environment mask, a fixed buffer and its Warp view
        self.reset(torch.arange(self.N, device=dev))

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        # ground shapes (body == -1): lowest friction of the range, since MuJoCo takes the max of a pair
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else self.eval_friction

    def _apply_friction(self):
        self._mu_view[:] = self.xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def state(self, vel=None):
        """``vel``: the root link velocity to read instead of Isaac Lab's property, which a CUDA graph capture refuses
        (step(inplace=True) and evaluate --graph pass the property's own buffer, recomputed or current)."""
        d = self.robot.data
        pose = d.root_link_pose_w.torch  # read at once: the position difference and the quaternion are new tensors
        vel = (d.root_link_vel_w if vel is None else vel).torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # Isaac Lab 3 uses xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def capture_state(self):
        """``state`` inside train.py's collection graph (GraphedCollector): the root velocity's buffer, made current before
        each replay (GraphedStep)."""
        return self.state(self.robot.data._root_link_vel_w.data)

    def object_state(self):
        """The object's state ``So = (p, R, v, w)``, positions relative to the environment origin."""
        d = self.object.data
        pose = d.root_link_pose_w.torch
        vel = d.root_link_vel_w.torch.clone()
        quat = pose[:, 3:7]  # xyzw
        return pose[:, :3] - self.scene.env_origins, quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1)), vel[:, :3], vel[:, 3:6]

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg advances only where it holds (the eager
        reset samples only when an episode ended)."""
        m = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            probs = mix_failures(probs, self.bin_fail, self.bin_prev, self.fail_reset)
        if self.focus_static:  # a captured reset reads the fixed tensors (share 0 leaves probs as they are)
            probs = mix_focus(probs, self.focus_q, self.focus_share_t)
        elif self.focus_q is not None and self.focus_share > 0:
            probs = mix_focus(probs, self.focus_q, self.focus_share)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        last = m.clip_end[m.bin_clip[bins]]
        end = torch.minimum(start + 50, last)  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        # a clip of 50 k + 1 frames has a last bin of one frame, its last: a start there would step past the clip, so it
        # starts one frame earlier (no LAFAN1 clip has such a length, so their resets are unchanged)
        return torch.minimum(f, last - 1), bins

    def set_focus(self, q: torch.Tensor, share: float):
        """--eprobe_share (algos/eprobe.py): this share of the training resets drawn from the distribution ``q`` over bins
        (after use_static_focus: written into its fixed tensors, without a host read)."""
        if self.eval_mode:
            raise ValueError("set_focus changes training resets only")
        if self.focus_static:
            self.focus_q.copy_(q), self.focus_share_t.fill_(share)
        else:
            self.focus_q, self.focus_share = q, share

    def use_static_focus(self):
        """Keep the focus in fixed device tensors that set_focus updates in place (share 0 until the first focus), so that a
        reset captured in a CUDA graph follows it (BlinkMimic's use_static_focus)."""
        q = torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device) if self.focus_q is None else self.focus_q.clone()
        share = torch.full((), self.focus_share, device=self.device)
        self.focus_q, self.focus_share_t, self.focus_static = q, share, True

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.motion.frame_bin[frames]
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat[:, 1:4], quat[:, 0:1]), -1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        if self.object is not None:
            po, Ro, vo, wo = (x.clone() for x in m.ref_object(frames))
            if self.reset_noise:  # as HDMI: +-5 cm horizontally, +-0.1 rad about the vertical
                po = po + torch.stack((torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                                       torch.zeros(n, device=dev)), -1)  # fmt: skip
                Ro = so3_exp(torch.stack((torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.empty(n, device=dev).uniform_(-0.1, 0.1)), -1)) @ Ro
            oq = mat_to_quat(Ro)
            opose = torch.cat((po + self.scene.env_origins[env_ids], oq[:, 1:4], oq[:, 0:1]), -1)
            self.object.write_root_link_pose_to_sim_index(root_pose=opose, env_ids=env_ids)
            self.object.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((vo, wo), -1), env_ids=env_ids)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: a scalar assignment by index copies it to the device and syncs
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        if not self.eval_mode:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(env_ids)

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """``reset`` of the environments where ``mask`` holds, as fixed-size masked writes of all of them (Isaac Lab's mask
        writes, no host-side ids), so that it can be captured in a CUDA graph (train.py --reset_masked). The other
        environments are left unchanged; the reset ones get the values reset() would give them for the same frames and
        random draws (draws are made for all environments, so the random stream differs). ``frames`` (N,): the frames to
        reset to (a test's), sampled otherwise. The robot's scene reset is not needed: its implicit actuators keep no state
        and no external wrench is applied."""
        if self.eval_mode or self.object is not None:
            raise ValueError("reset_masked is the training reset without an object")
        N, dev, m = self.N, self.device, self.motion
        if self._mask_buf is None:
            self._mask_buf = torch.zeros(N, dtype=torch.bool, device=dev)
            self._mask_wp = wp.from_torch(self._mask_buf, dtype=wp.bool)
        self._mask_buf.copy_(mask)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=mask.any())
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:  # reset()'s draws, for every environment
            p = p + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.05, 0.05), torch.empty(N, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(N, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.1, 0.1), torch.empty(N, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(N, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.5, 0.5), torch.empty(N, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(N, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.52, 0.52), torch.empty(N, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(N, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        pose = torch.cat((p + self.scene.env_origins, quat[:, 1:4], quat[:, 0:1]), -1)
        mk = self._mask_wp
        self.robot.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mk)
        write_root_link_velocity_mask(self.robot, torch.cat((v, w), -1), mk)
        self.robot.write_joint_position_to_sim_mask(position=q, env_mask=mk)
        self.robot.write_joint_velocity_to_sim_mask(velocity=qd, env_mask=mk)
        self.robot.set_joint_position_target_mask(target=q, env_mask=mk)
        self.f.copy_(torch.where(mask, frames, self.f))
        self.ep_step.masked_fill_(mask, 0)
        self.a_prev.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.start_bin.copy_(torch.where(mask, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(mask, 0.0)
        self.ep_ret.masked_fill_(mask, 0.0)
        offsets = torch.empty(N, 29, device=dev).uniform_(-0.01, 0.01)
        self.xi[:, 1:30] = torch.where(mask.unsqueeze(-1), offsets, self.xi[:, 1:30])

    def refresh(self):
        """Propagate written states so that ``state()`` is consistent after a reset."""
        self.sim.forward() if hasattr(self.sim, "forward") else None
        self.scene.update(0.0)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor, S: tuple | None = None, inplace: bool = False) -> dict:
        """One control step with setpoints ``a``. ``S``: ``state()`` if the caller has just read it (the same values,
        one read fewer); None reads it here. ``inplace`` (evaluate --graph; evaluation mode, the caller's S, no object):
        the frame counter, episode step and previous action are updated in place, not replaced, and the state after the
        step recomputes the root velocity by Isaac Lab's own code (lazy_now), so that the step can run in a CUDA graph
        (the same values)."""
        if inplace and (not self.eval_mode or S is None or self.object is not None):
            raise ValueError("inplace steps are for evaluation without an object, with the state passed")
        S = self.state() if S is None else S
        So = self.object_state() if self.object is not None else None
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        target = self.default_q + xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state(lazy_now(self.robot.data, "root_link_vel_w")) if inplace else self.state()
        So1 = self.object_state() if self.object is not None else None
        f1 = f + 1
        if So1 is None:
            r, terms = self.reward_fn(S1, f1, a, a_prev, terms=True)
            term = self.mdp.termination(S1, f1)
        else:
            r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True, So=So1)
            term = self.mdp.termination(S1, f1, So=So1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        flat = flatten_states(S, S1) if So is None else flatten_states(S, S1, So, So1)  # one quaternion conversion for all
        out = {
            "s": flat[0], "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flat[1], "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        if So is not None:
            out["o"], out["o1"] = flat[2], flat[3]
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        if inplace:
            self.f.copy_(f1)
            self.ep_step.copy_(ep_step + 1)
            self.a_prev.copy_(a)
        else:
            self.f = f1
            self.ep_step = ep_step + 1
            self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:  # the termination rate of the bin each episode ended in; bins no episode ends in fade out
                fb = self.motion.frame_bin[f[ids]]
                self.bin_fail.mul_(0.999)
                if self.bin_fix:
                    self.bin_fail.copy_(bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.mdp.max_step_reward)
            self.reset(ids)
        return out


    def step_probe(self, a: torch.Tensor) -> dict:
        """``step(a, S, inplace=True)`` for a probe sweep (algos.eprobe, --eprobe_lean), which reads the step's termination
        test and nothing else of it: the same simulator step, frame counter, episode step, previous action and evaluation
        flags, in place. Not computed: the step's reward (its forward kinematics: about 2,000 tensor operations a step
        where the reward is not compiled), the transition's flattened states and the episode's returns, which keep their
        values. Returns {"term"}."""
        if not self.eval_mode or self.object is not None:
            raise ValueError("step_probe is the evaluation step without an object")
        f1 = self.f + 1
        clip_end = self.motion.clip_end[self.motion.clip_id[self.f]]
        target = self.default_q + self.xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state(lazy_now(self.robot.data, "root_link_vel_w"))
        term = self.mdp.termination(S1, f1)
        done = term | (f1 >= clip_end) | (self.ep_step + 1 >= self.max_episode_steps)
        self.f.copy_(f1)
        self.ep_step.add_(1)
        self.a_prev.copy_(a)
        self.failed_eval |= term & ~self.done_eval
        self.done_eval |= done
        return {"term": term}

    # ------------------------------------------------------------------ the training step as a CUDA graph (train.py --collect_graph)
    def step_core(self, a: torch.Tensor, S: tuple) -> dict:
        """TrackingSim's training step up to the episode ends, with the caller's state ``S``: f, ep_step and a_prev are
        updated in place and the state after the step recomputes the root velocity by Isaac Lab's own code (lazy_now), so the
        step has no host synchronization and can run in a CUDA graph (train.py --collect_graph). The same values as step's."""
        if self.eval_mode or self.object is not None:
            raise ValueError("step_core is the training step without an object")
        f, xi, a_prev, ep_step = self.f.clone(), self.xi.clone(), self.a_prev.clone(), self.ep_step.clone()
        target = self.default_q + xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.state(lazy_now(self.robot.data, "root_link_vel_w"))
        f1 = f + 1
        r, terms = self.reward_fn(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        flat = flatten_states(S, S1)
        out = {
            "s": flat[0], "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flat[1], "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f.copy_(f1)
        self.ep_step.copy_(ep_step + 1)
        self.a_prev.copy_(a)
        return out


    def step_tail(self, out: dict) -> dict:
        """The episode ends of a training step (bin statistics, resets with host-side ids), as step() does them."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:
                fb = self.motion.frame_bin[f[ids]]
                self.bin_fail.mul_(0.999)
                if self.bin_fix:
                    self.bin_fail.copy_(bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.mdp.max_step_reward)
            self.reset(ids)
        return out


    def step_tail_masked(self, out: dict) -> dict:
        """step_tail without host-side ids (capturable; train.py --reset_masked): the bin statistics of the ended
        episodes and reset_masked. With --bin_fix the averaging is weighted by done; without it the ended episodes' values
        are written by index into the statistics extended by one discarded slot that the other environments write to (one
        arbitrary episode per bin kept, as step_tail's index_put_). Instead of per-episode tensors, ``out`` gets n_done and
        the sums ep_len_sum and ep_ret_norm_sum over the ended episodes."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        nb = self.motion.num_bins

        def put(stat, bins, value):  # stat[bins[done]] = value[done], fixed size: the others go to the slot nb
            ext = torch.cat((stat, stat.new_zeros(1)))
            ext.index_put_((torch.where(done, bins, nb),), value)
            return ext[:nb]

        if self.bin_fix:
            self.bin_G.copy_(bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        else:
            self.bin_G.copy_(put(self.bin_G, self.start_bin, 0.8 * self.bin_G[self.start_bin] + 0.2 * G))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            if self.bin_fix:
                self.bin_fail.copy_(bin_ema_w(bf, fb, term.float(), dw, 0.9))
            else:
                self.bin_fail.copy_(put(bf, fb, 0.9 * bf[fb] + 0.1 * term.float()))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * self.mdp.max_step_reward) * dw).sum()
        self.reset_masked(done)
        return out

def motion_pairs(motion: MotionLib) -> torch.Tensor:
    """(2, pairs) clip ids of each two-person clip's sides (``meta`` "pair" and "side", ``motion.sources.interhuman``),
    in the order of their first sides; every clip must be one side of one complete pair, both sides of equal length."""
    sides = {}
    for i, meta in enumerate(motion.meta):
        if not meta or "pair" not in meta or meta.get("side") not in (0, 1):
            raise ValueError(f"clip {motion.names[i]} is not one side of a two-person clip")
        if (meta["pair"], meta["side"]) in sides:
            raise ValueError(f"pair {meta['pair']} has two clips for side {meta['side']}")
        sides[(meta["pair"], meta["side"])] = i
    pairs = sorted((p for p, s in sides if s == 0), key=lambda p: sides[(p, 0)])
    if sorted(pairs) != sorted(p for p, s in sides if s == 1):
        raise ValueError("every pair needs both sides")
    ids = torch.tensor([[sides[(p, s)] for p in pairs] for s in (0, 1)])
    if not torch.equal(motion.clip_len[ids[0]].cpu(), motion.clip_len[ids[1]].cpu()):
        raise ValueError("a pair's two sides have different lengths")
    return ids


def pair_bins(motion: MotionLib, pair_clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pairs' reset bins: every first side's bin, the second side's bin at the same time (equal lengths: the same
    bins) and the frame offset from the first side's clip to the second's."""
    ba, bb, off = [], [], []
    for ca, cb in pair_clips.T.tolist():
        a, b = (motion.bin_clip == ca).nonzero().squeeze(-1), (motion.bin_clip == cb).nonzero().squeeze(-1)
        assert len(a) == len(b), (ca, cb)
        ba.append(a), bb.append(b), off.append(torch.full_like(a, int(motion.clip_start[cb] - motion.clip_start[ca])))
    return torch.cat(ba), torch.cat(bb), torch.cat(off)


def previous_pair_bins(motion: MotionLib, pbin_a: torch.Tensor) -> torch.Tensor:
    """Each pair bin's previous pair bin in its pair (``pair_bins``' order: a pair's first-side bins in clip order); a
    pair's first bin maps to itself (``previous_bins`` over the pair bins)."""
    k = torch.arange(len(pbin_a), device=pbin_a.device)
    prev = (k - 1).clamp(min=0)
    return torch.where((k > 0) & (motion.bin_clip[pbin_a[prev]] == motion.bin_clip[pbin_a]), prev, k)


# a robot's state beyond this (m from the env's origin, m/s, rad, rad/s) is a diverged simulation's: the bound of
# algos.hoi_guard and algos.muscle_guard, far above a healthy step's values (the G1's joint speed limits are 20-37 rad/s)
STATE_BOUND = 1e3


class PairedTrackingSim(TrackingSim):
    """Two G1s per env, each tracking its own side of a two-person clip, in one scene where they collide
    (:class:`PairSceneCfg`). The rest of the pipeline sees 2P tracking instances: instance i < P is env i's first robot
    (side 1 of its pair), instance P + i its second (side 2). A pair resets together, to one frame of one two-person clip
    (return-based bin sampling over the first sides' bins, a bin weighing the mean of its two sides' returns), and in
    training an episode ends for both robots when either terminates or times out, or when the env's physics diverges
    (``drop_diverged``). Reward and termination are each robot's own (``tasks.tracking``); each robot's sim context
    (friction, joint offsets, torso CoM) is drawn on its own.
    Evaluation plays each instance to its own end or termination, the other robot still stepping.

    Must be constructed inside ``launch_simulation(sim_cfg, ...)`` with ``sim_cfg`` from ``make_sim(..., paired=True)``
    (and ``grip=True`` with the grip).
    """

    def __init__(self, sim_cfg, num_envs: int, motion: MotionLib, mdp: MDP, gamma: float = 0.99, eval_mode: bool = False,
                 max_episode_steps: int = 500, reset_noise: bool = True, eval_friction: float | None = None, eval_payload: float = 0.0,
                 fail_reset: float = 0.0, bin_fix: bool = False, grip: bool = False):
        """``fail_reset``, ``bin_fix``: train.py's options of those names, over the pairs' bins (``sample_frames``). ``grip``:
        the partner dance's grip between each env's held hands (``grip.Grip``, ``env.grip``; None without it)."""
        if not 0 <= fail_reset < 1 or (eval_mode and (fail_reset or bin_fix)):
            raise ValueError(f"fail_reset {fail_reset} must be in [0, 1); fail_reset and bin_fix change training resets only")
        if num_envs % 2:
            raise ValueError(f"num_envs counts tracking instances, two per env: {num_envs} is odd")
        if motion.has_object:
            raise ValueError("the two-robot scene has no object")
        self.pair_clips = motion_pairs(motion).to(sim_cfg.device)  # (2, pairs)
        self.device = sim_cfg.device
        self.P = num_envs // 2
        self.grip = Grip(motion, self.P, self.device) if grip else None  # the clips checked before the scene is built
        self.sim = SimulationContext(sim_cfg)
        with newton_builder_world_hook(self.grip.add) if grip else contextlib.nullcontext():  # the grip's CONNECT in each world
            self.scene = instantiate(PairSceneCfg(num_envs=self.P, env_spacing=0.0, replicate_physics=True))
            self.sim.reset()
        self.robot, self.robot_b = self.scene["robot"], self.scene["robot_b"]
        if grip:
            self.grip.attach(self.sim, self.robot, self.robot_b)
        self.obj_spec, self.object = None, None
        assert list(self.robot.joint_names) == G1_JOINT_NAMES == list(self.robot_b.joint_names), (self.robot.joint_names, self.robot_b.joint_names)
        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        if not eval_mode and (eval_friction is not None or eval_payload):
            raise ValueError("eval_friction and eval_payload change the evaluation's dynamics; they need eval_mode")
        self.eval_friction = 1.0 if eval_friction is None else eval_friction
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev, P = self.device, self.P
        self.default_q = self.robot.data.default_joint_pos.torch[0].clone()
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], device=dev)
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]
        assert self.robot_b.find_bodies("torso_link")[0][0] == self.torso_id

        # ---- sim context xi = [friction, joint offsets(29), torso com offset(3)], per instance ----
        self.xi = torch.zeros(self.N, 33, device=dev)
        self._setup_friction()
        if eval_mode:
            self.xi[:, 0] = self.eval_friction
            if eval_payload:
                for r in (self.robot, self.robot_b):
                    mass = r.data.body_mass.torch[:, self.torso_id].clone() + eval_payload
                    r.set_masses_index(masses=mass.unsqueeze(1), body_ids=[self.torso_id])
        else:
            self.xi[:, 0] = torch.empty(self.N, device=dev).uniform_(0.3, 1.2)
            com = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-0.025, 0.025),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                    torch.empty(self.N, device=dev).uniform_(-0.05, 0.05),
                ),
                -1,
            )
            self.xi[:, 30:33] = com
            for r, c in ((self.robot, com[:P]), (self.robot_b, com[P:])):
                default_com = r.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
                r.set_coms_index(coms=(default_com + c).unsqueeze(1), body_ids=[self.torso_id])
        self._apply_friction()

        self.pbin_a, self.pbin_b, self.pbin_off = pair_bins(motion, self.pair_clips)

        # ---- episode bookkeeping, per instance ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, 29, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = mdp.max_step_reward / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((len(self.pbin_a),), 1.0 / len(self.pbin_a), device=dev)
        self.n_diverged = torch.zeros((), dtype=torch.long, device=dev)  # training episodes ended by drop_diverged
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reward_fn = mdp.reward
        self._mask_buf = self._mask_wp = None  # reset_masked's env mask (P,), a fixed buffer and its Warp view
        # --fail_reset: each robot's termination rate per bin, as TrackingSim keeps it (step, step_tail_masked; --bin_fix: a
        # step's episodes of one bin averaged), mixed into the pairs' reset distribution at the pair bins before the failures
        self.fail_reset, self.bin_fix = fail_reset, bin_fix
        if fail_reset > 0:
            self.bin_fail = torch.zeros(motion.num_bins, device=dev)
            self.pbin_prev = previous_pair_bins(motion, self.pbin_a)
        # --eprobe_share (algos/eprobe.py): a reset distribution over the pair bins mixed in (set_focus, use_static_focus)
        self.focus_q, self.focus_share, self.focus_static, self.focus_share_t = None, 0.0, False, None
        self.reset(torch.arange(self.N, device=dev))

    @property
    def instance_clip(self) -> torch.Tensor:
        """(2P,) the clip each instance plays from its first frame in evaluation: env i's robots play pair i (the pairs
        cycle when there are more envs than pairs)."""
        k = torch.arange(self.P, device=self.device) % self.pair_clips.shape[1]
        return torch.cat((self.pair_clips[0, k], self.pair_clips[1, k]))

    # ------------------------------------------------------------------ friction
    def _setup_friction(self):
        super()._setup_friction()  # the first robots' shapes and the ground
        self._mu_view_b = wp.to_torch(self.robot_b._root_view.get_attribute("shape_material_mu", self.sim.backend_manager.get_model())[:, 0])

    def _apply_friction(self):
        self._mu_view[:] = self.xi[: self.P, :1]
        self._mu_view_b[:] = self.xi[self.P :, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def _robot_state(self, r, vel=None):
        """``vel``: the root link velocity to read instead of Isaac Lab's property (capture_state)."""
        d = r.data
        pose = d.root_link_pose_w.torch
        vel = (d.root_link_vel_w if vel is None else vel).torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def state(self, vel=None):
        """Both robots' states, the first robots' rows first (instances 0..P-1, then P..2P-1). ``vel``: the two robots' root
        link velocities to read instead of Isaac Lab's properties, a pair (a probe sweep's CUDA graph passes the properties'
        own buffers, recomputed or current: TrackingSim.state's ``vel``)."""
        va, vb = (None, None) if vel is None else vel
        return tuple(torch.cat(x) for x in zip(self._robot_state(self.robot, va), self._robot_state(self.robot_b, vb)))

    def capture_state(self):
        """``state`` inside train.py's collection graph (GraphedCollector): both robots' root velocities recomputed by Isaac
        Lab's own code (lazy_now), which its property refuses inside a capture; the same values."""
        S = (self._robot_state(r, lazy_now(r.data, "root_link_vel_w")) for r in (self.robot, self.robot_b))
        return tuple(torch.cat(x) for x in zip(*S))

    def object_state(self):
        raise ValueError("the two-robot scene has no object")

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """n pairs' start frames and bins: (first sides' frames, second sides' frames, their bins, their bins);
        TrackingSim's sampling over the first sides' bins, a bin's return the mean of its two sides' (--fail_reset: a bin's
        failures either side's, ``previous_pair_bins``; --eprobe_share: the focus over the pair bins). ``gate``
        (reset_masked): a 0-dim bool; the running average bin_w_avg advances only where it holds."""
        m = self.motion
        G = 0.5 * (self.bin_G[self.pbin_a] + self.bin_G[self.pbin_b])
        soft = torch.softmax(-25.0 * G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        nb = len(self.pbin_a)
        probs = 0.5 / nb + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:  # a pair bin's failures: either side's termination rate at that time
            probs = mix_failures(probs, self.bin_fail[self.pbin_a] + self.bin_fail[self.pbin_b], self.pbin_prev, self.fail_reset)
        if self.focus_static:  # --eprobe_share: TrackingSim.sample_frames' focus, over the pair bins
            probs = mix_focus(probs, self.focus_q, self.focus_share_t)
        elif self.focus_q is not None and self.focus_share > 0:
            probs = mix_focus(probs, self.focus_q, self.focus_share)
        k = torch.multinomial(probs, n, replacement=True)
        bins = self.pbin_a[k]
        start = m.bin_start[bins]
        last = m.clip_end[m.bin_clip[bins]]
        end = torch.minimum(start + 50, last)
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        f = torch.minimum(f, last - 1)
        return f, f + self.pbin_off[k], bins, self.pbin_b[k]

    def set_focus(self, q: torch.Tensor, share: float):
        """TrackingSim.set_focus with ``q`` a distribution over the pair bins (``pair_bins``' order)."""
        if q.shape != self.pbin_a.shape:
            raise ValueError(f"the two-robot scene's focus is over its {len(self.pbin_a)} pair bins, not {tuple(q.shape)}")
        super().set_focus(q, share)

    def use_static_focus(self):
        """TrackingSim.use_static_focus over the pair bins."""
        nb = len(self.pbin_a)
        q = torch.full((nb,), 1.0 / nb, device=self.device) if self.focus_q is None else self.focus_q.clone()
        share = torch.full((), self.focus_share, device=self.device)
        self.focus_q, self.focus_share_t, self.focus_static = q, share, True

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        """``env_ids``: instances. Without ``frames`` they must be both robots of each of their envs, which reset together
        to a sampled frame; with ``frames``, each instance to its frame (evaluation: each robot from its clip's start)."""
        if len(env_ids) == 0:
            return
        dev, P = self.device, self.P
        if frames is None:
            envs = env_ids[env_ids < P]
            if len(env_ids) != 2 * len(envs) or not torch.equal(torch.sort(env_ids[env_ids >= P]).values - P, torch.sort(envs).values):
                raise ValueError("an env's two robots reset together")
            fa, fb, ba, bb = self.sample_frames(len(envs))
            env_ids, frames, bins = torch.cat((envs, envs + P)), torch.cat((fa, fb)), torch.cat((ba, bb))
        else:
            bins = self.motion.frame_bin[frames]
        n = len(env_ids)
        m = self.motion
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            p = p + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.05, 0.05), torch.empty(n, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(n, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.1, 0.1), torch.empty(n, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.5, 0.5), torch.empty(n, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(n, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(n, device=dev).uniform_(-0.52, 0.52), torch.empty(n, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(n, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        for r, sel, off in ((self.robot, env_ids < P, 0), (self.robot_b, env_ids >= P, P)):
            k = sel.nonzero().squeeze(-1)
            if len(k) == 0:
                continue
            e = env_ids[k] - off
            pose = torch.cat((p[k] + self.scene.env_origins[e], quat[k, 1:4], quat[k, 0:1]), -1)
            r.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=e)
            r.write_root_link_velocity_to_sim_index(root_velocity=torch.cat((v[k], w[k]), -1), env_ids=e)
            r.write_joint_position_to_sim_index(position=q[k], env_ids=e)
            r.write_joint_velocity_to_sim_index(velocity=qd[k], env_ids=e)
            r.set_joint_position_target_index(target=q[k], env_ids=e)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        if not self.eval_mode:
            self.xi[env_ids, 1:30] = torch.empty(n, 29, device=dev).uniform_(-0.01, 0.01)
        self.scene.reset(torch.unique(env_ids % P))
        if self.grip is not None:
            self.grip.reset(torch.unique(env_ids % P))

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """``reset`` of the instances where ``mask`` (2P,) holds, whose two halves are equal (an env's robots reset
        together, as the training step ends their episodes), as fixed-size masked writes of all envs (Isaac Lab's mask
        writes, no host-side ids), so that it can be captured in a CUDA graph (train.py --reset_masked); the other envs are
        left unchanged. The reset ones get the values reset() gives for the same frames and random draws, which are made
        for all envs in reset's order (another random stream). ``frames`` (2P,): the start frames (a test's), sampled
        otherwise. The robots' scene reset is not needed: their implicit actuators keep no state and no external wrench is
        applied."""
        if self.eval_mode:
            raise ValueError("reset_masked is the training reset")
        dev, P, N, m = self.device, self.P, self.N, self.motion
        if self._mask_buf is None:
            self._mask_buf = torch.zeros(P, dtype=torch.bool, device=dev)
            self._mask_wp = wp.from_torch(self._mask_buf, dtype=wp.bool)
        self._mask_buf.copy_(mask[:P])
        if frames is None:
            fa, fb, ba, bb = self.sample_frames(P, gate=mask.any())
            frames, bins = torch.cat((fa, fb)), torch.cat((ba, bb))
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:  # reset()'s draws, for every instance
            p = p + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.05, 0.05), torch.empty(N, device=dev).uniform_(-0.05, 0.05),
                 torch.empty(N, device=dev).uniform_(-0.01, 0.01)), -1)  # fmt: skip
            rv = torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.1, 0.1), torch.empty(N, device=dev).uniform_(-0.1, 0.1),
                 torch.empty(N, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            R = so3_exp(rv) @ R
            v = v + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.5, 0.5), torch.empty(N, device=dev).uniform_(-0.5, 0.5),
                 torch.empty(N, device=dev).uniform_(-0.2, 0.2)), -1)  # fmt: skip
            w = w + torch.stack(
                (torch.empty(N, device=dev).uniform_(-0.52, 0.52), torch.empty(N, device=dev).uniform_(-0.52, 0.52),
                 torch.empty(N, device=dev).uniform_(-0.78, 0.78)), -1)  # fmt: skip
            q = q + torch.empty_like(q).uniform_(-0.1, 0.1)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        quat = mat_to_quat(R)
        mk = self._mask_wp
        for r, sl in ((self.robot, slice(0, P)), (self.robot_b, slice(P, N))):
            pose = torch.cat((p[sl] + self.scene.env_origins, quat[sl, 1:4], quat[sl, 0:1]), -1)
            r.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mk)
            write_root_link_velocity_mask(r, torch.cat((v[sl], w[sl]), -1), mk)
            r.write_joint_position_to_sim_mask(position=q[sl], env_mask=mk)
            r.write_joint_velocity_to_sim_mask(velocity=qd[sl], env_mask=mk)
            r.set_joint_position_target_mask(target=q[sl], env_mask=mk)
        self.f.copy_(torch.where(mask, frames, self.f))
        self.ep_step.masked_fill_(mask, 0)
        self.a_prev.masked_fill_(mask.unsqueeze(-1), 0.0)
        self.start_bin.copy_(torch.where(mask, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(mask, 0.0)
        self.ep_ret.masked_fill_(mask, 0.0)
        offsets = torch.empty(N, 29, device=dev).uniform_(-0.01, 0.01)
        self.xi[:, 1:30] = torch.where(mask.unsqueeze(-1), offsets, self.xi[:, 1:30])
        if self.grip is not None:
            self.grip.reset_masked(mask[:P])

    # ------------------------------------------------------------------ step
    def drop_diverged(self, S: tuple, S1: tuple) -> tuple[tuple, torch.Tensor]:
        """A training step's next state, from the state before it ``S`` and the simulator's after it ``S1``, and (2P,) which
        robots are in an env whose physics diverged in it: a value of either robot's state is not finite or beyond
        STATE_BOUND. Both robots of such an env keep their states before the step, as in hand_sim's step, and the step
        ends their episode as terminated. So no diverged state reaches the replay, the normalizers or the start frames'
        statistics, where one NaN would stop the whole training (sample_frames' multinomial). MuJoCo-Warp does not
        reset a bad state itself; the env's reset does, with its solver state (Isaac Lab's NewtonManager.forward).
        ``n_diverged`` counts these episodes."""
        ok = (torch.cat([x.flatten(1) for x in S1], -1).abs() <= STATE_BOUND).all(-1)  # NaN fails the comparison
        bad = ~(ok[: self.P] & ok[self.P :]).repeat(2)
        self.n_diverged += bad[: self.P].sum()
        return tuple(torch.where(bad.view(-1, *(1,) * (x.dim() - 1)), x0, x) for x0, x in zip(S, S1)), bad

    def step_core(self, a: torch.Tensor, S: tuple) -> dict:
        """The training step up to the episode ends, with the caller's state ``S`` (TrackingSim.step_core for the two-robot
        scene): f, ep_step and a_prev updated in place, the state after the step read by capture_state, so the step has no
        host synchronization and can run in a CUDA graph (train.py --collect_graph). The same values as step's, the grip's
        too (written before the physics, its next state after the step's end; step_tail_masked's reset_masked resets it)."""
        if self.eval_mode:
            raise ValueError("step_core is the training step")
        P = self.P
        f, xi, a_prev, ep_step = self.f.clone(), self.xi.clone(), self.a_prev.clone(), self.ep_step.clone()
        target = self.default_q + xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target[:P])
        self.robot_b.set_joint_position_target_index(target=target[P:])
        self.scene.write_data_to_sim()
        if self.grip is not None:  # as step's: the queued model changes first, refused inside a capture
            flush_model_changes(self.sim)
            self.grip.write()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1, diverged = self.drop_diverged(S, self.capture_state())
        f1 = f + 1
        r, terms = self.reward_fn(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1) | diverged
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        own = term | timeout
        done = (own[:P] | own[P:]).repeat(2)
        flat = flatten_states(S, S1)
        out = {
            "s": flat[0], "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flat[1], "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f.copy_(f1)
        self.ep_step.copy_(ep_step + 1)
        self.a_prev.copy_(a)
        if self.grip is not None:  # as step's, before the resets (step_tail_masked's)
            out.update(self.grip.after(f1[:P], done[:P]))
        return out

    def step_probe(self, a: torch.Tensor) -> dict:
        """TrackingSim.step_probe for the two-robot scene (algos.eprobe, --eprobe_lean): both robots' setpoints, the state
        after the step read by capture_state, each robot's termination test and end (evaluation: its own). Returns {"term"}."""
        if not self.eval_mode:
            raise ValueError("step_probe is the evaluation step")
        if self.grip is not None:
            raise ValueError("the probe sweeps have no grip (train.py refuses --grip with --eprobe_share)")
        P = self.P
        f1 = self.f + 1
        clip_end = self.motion.clip_end[self.motion.clip_id[self.f]]
        target = self.default_q + self.xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target[:P])
        self.robot_b.set_joint_position_target_index(target=target[P:])
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.capture_state()
        term = self.mdp.termination(S1, f1)
        done = term | (f1 >= clip_end) | (self.ep_step + 1 >= self.max_episode_steps)
        self.f.copy_(f1)
        self.ep_step.add_(1)
        self.a_prev.copy_(a)
        self.failed_eval |= term & ~self.done_eval
        self.done_eval |= done
        return {"term": term}

    def step_tail_masked(self, out: dict) -> dict:
        """The episode ends of a training step without host-side ids (capturable; train.py --reset_masked): each robot's bin
        return written by index into the statistics extended by one discarded slot that the other instances write to (one
        arbitrary episode per bin kept, as step's index_put_), and reset_masked. ``out`` gets n_done and the sums
        ep_len_sum and ep_ret_norm_sum over the ended episodes (TrackingSim.step_tail_masked's). --bin_fix and --fail_reset as
        TrackingSim.step_tail_masked keeps them, per robot: a robot whose partner ended the episode counts as not terminated."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        nb = self.motion.num_bins
        if self.bin_fix:
            self.bin_G.copy_(bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        else:
            ext = torch.cat((self.bin_G, self.bin_G.new_zeros(1)))
            ext.index_put_((torch.where(done, self.start_bin, nb),), 0.8 * self.bin_G[self.start_bin] + 0.2 * G)
            self.bin_G.copy_(ext[:nb])
        if self.fail_reset > 0:  # each robot's termination rate in the bin its episode ended in
            fb = self.motion.frame_bin[f]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            if self.bin_fix:
                self.bin_fail.copy_(bin_ema_w(bf, fb, term.float(), dw, 0.9))
            else:
                ext = torch.cat((bf, bf.new_zeros(1)))
                ext.index_put_((torch.where(done, fb, nb),), 0.9 * bf[fb] + 0.1 * term.float())
                self.bin_fail.copy_(ext[:nb])
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * self.mdp.max_step_reward) * dw).sum()
        self.reset_masked(done)
        return out

    def step(self, a: torch.Tensor, S: tuple | None = None, inplace: bool = False) -> dict:
        """One control step of both robots with setpoints ``a`` (2P, 29), the first robots' rows first. In training an
        env's episode ends for both robots when either terminates or times out (``done``; ``term`` stays each robot's).
        ``inplace`` (evaluation mode, the caller's S; a probe sweep's CUDA graph, algos.eprobe): the frame counter, episode
        step and previous action updated in place, and the state after the step read by capture_state (TrackingSim.step's
        ``inplace``; the same values)."""
        if inplace and (not self.eval_mode or S is None):
            raise ValueError("inplace steps are for evaluation, with the state passed")
        P = self.P
        S = self.state() if S is None else S
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        target = self.default_q + xi[:, 1:30] + self.alpha * a
        self.robot.set_joint_position_target_index(target=target[:P])
        self.robot_b.set_joint_position_target_index(target=target[P:])
        self.scene.write_data_to_sim()
        if self.grip is not None:  # the queued model changes first: a notice rewrites the equality buffers from Newton's arrays
            flush_model_changes(self.sim)
            self.grip.write()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
        S1 = self.capture_state() if inplace else self.state()
        diverged = False
        if not self.eval_mode:
            S1, diverged = self.drop_diverged(S, S1)
        f1 = f + 1
        r, terms = self.reward_fn(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1) | diverged
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        own = term | timeout
        done = (own[:P] | own[P:]).repeat(2)
        flat = flatten_states(S, S1)
        out = {
            "s": flat[0], "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flat[1], "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        if inplace:
            self.f.copy_(f1)
            self.ep_step.copy_(ep_step + 1)
            self.a_prev.copy_(a)
        else:
            self.f = f1
            self.ep_step = ep_step + 1
            self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= own
            if self.grip is not None:  # a pair's grip off once either robot is done, and for good
                out.update(self.grip.after(f1[:P], self.done_eval[:P] | self.done_eval[P:]))
            return out
        if self.grip is not None:  # before the resets: an ended episode's grip does not switch on
            out.update(self.grip.after(f1[:P], done[:P]))
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # each robot's bin return estimate; a robot whose partner ended the episode bootstraps as truncated
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:  # each robot's termination rate in the bin its episode ended in (TrackingSim.step's)
                fb = self.motion.frame_bin[f[ids]]
                self.bin_fail.mul_(0.999)
                if self.bin_fix:
                    self.bin_fail.copy_(bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.mdp.max_step_reward)
            self.reset(ids)
        return out
