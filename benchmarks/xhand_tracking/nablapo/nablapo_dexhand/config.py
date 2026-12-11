"""DexHandConfig: the [task] section of the dexhand family (one floating hand and one object along a SPIDER clip).

The reward, termination, action and reset defaults are ndm-gym's hand-object tracking task (``tasks.hand_tracking``,
``robots.hands``, ``sim.rigid.hand_sim``), so that its results compare with ndm-gym's SuperTrack and SuperMimic rows."""

from dataclasses import dataclass

from nablapo.config.schema import group, opt


@dataclass(frozen=True)
class DexHandReward:
    """Weights and kernel widths of ndm-gym's tracking reward; each step's reward is multiplied by the control
    timestep 0.02 s."""
    keypoint: float = opt(1.0, "exp(-mean over the palm and fingertip sites of the squared position error / "
                               "keypoint_std^2)", bitwise=True)
    keypoint_std: float = opt(0.04, "m", min=1e-6, bitwise=True)
    finger: float = opt(0.5, "exp(-RMS finger joint error^2 / finger_std^2)", bitwise=True)
    finger_std: float = opt(0.4, "rad", min=1e-6, bitwise=True)
    palm_ori: float = opt(0.5, "exp(-palm rotation angle^2 / palm_ori_std^2)", bitwise=True)
    palm_ori_std: float = opt(0.4, "rad", min=1e-6, bitwise=True)
    object_pos: float = opt(2.0, "exp(-object position error^2 / object_pos_std^2)", bitwise=True)
    object_pos_std: float = opt(0.04, "m", min=1e-6, bitwise=True)
    object_ori: float = opt(1.0, "exp(-object rotation angle^2 / object_ori_std^2)", bitwise=True)
    object_ori_std: float = opt(0.5, "rad", min=1e-6, bitwise=True)
    action_rate: float = opt(-0.05, "mean over the joints of the squared change of the squashed action", bitwise=True)
    target_rate: float = opt(0.0, "ndm-gym's target-rate penalty (train_hand --target_rate_w): minus this times the "
                                  "mean over the joints of (scale x the squashed action's change / the joint's kernel "
                                  "width)^2; 0: off", min=0.0, bitwise=True)


@dataclass(frozen=True)
class DexHandTermination:
    object_pos: float = opt(0.15, "end the episode when the object is this far from its reference (m)", min=0.0,
                            bitwise=True)
    palm: float = opt(0.15, "end the episode when the palm site is this far from its reference (m)", min=0.0,
                      bitwise=True)


@dataclass(frozen=True)
class DexHandSuccess:
    """The evaluation's success: no termination over the clip and the object within final_object_pos of its last
    reference position (ndm-gym's evaluate_hand)."""
    final_object_pos: float = opt(0.05, "m", min=0.0)


@dataclass(frozen=True)
class DexHandReset:
    """Start states: the reference's hand pose (its joints perturbed by joint_noise, normal, clipped to the joint
    ranges) and the object's reference pose (its horizontal position perturbed by object_noise, uniform), at rest or
    at the reference velocities. Training draws start frames from `frames`."""
    frames: str = opt("rest", "start frames: first (frame 0 only, as ndm-gym), rest (the frames before the object "
                              "leaves its rest pose by more than rest_tol) or all", choices=("first", "rest", "all"),
                      bitwise=True)
    rest_tol: float = opt(0.005, "m: the object's distance from its first reference position up to which a frame "
                                 "counts as at rest", min=0.0, bitwise=True)
    velocity: str = opt("zero", "start velocities: zero (at rest, as ndm-gym) or ref (the reference's)",
                        choices=("zero", "ref"), bitwise=True)
    joint_noise: float = opt(0.02, "standard deviation of the joints' start perturbation (rad, m)", min=0.0,
                             bitwise=True)
    object_noise: float = opt(0.005, "half width of the object's horizontal start perturbation (m)", min=0.0,
                              bitwise=True)
    noise: str = opt("on", "perturb training starts", choices=("on", "off"), bitwise=True)


@dataclass(frozen=True)
class DexHandConfig:
    family: str = opt("dexhand", "task family", choices=("dexhand",))
    clip: str = opt("", "the clip's trial directory, <data>/processed/<dataset>/<robot>/<side>/<task>/<trial> "
                        "(relative: to $SPIDER_DIR)", bitwise=True)
    solver_iterations: int = opt(20, "Newton iterations of the physics solver per 10 ms step (SPIDER's hands: 20)",
                                 min=1, bitwise=True)
    max_contacts: int = opt(96, "contact capacity per world of the engine (contacts beyond it are dropped and "
                                "counted)", min=8, bitwise=True)
    max_rows: int = opt(512, "constraint-row capacity per world of the engine", min=16, bitwise=True)
    engine_clamp_kv: int = opt(1, "engine: actuator-damping rule of force-clamped actuators in the backward (1: "
                                  "exact)", choices=(0, 1), bitwise=True)
    engine_normal: int = opt(0, "engine: derivative rule of the self-contact normal (0: exact)", choices=(0, 1, 2, 3),
                             bitwise=True)
    engine_cone_mu: float = opt(0.0, "engine: the backward's contact-gradient surrogate, a central-path relaxation of "
                                     "the contact rows' slope with this barrier ((m/s^2)^2; 0: off). The forward is "
                                     "unchanged; either surrogate needs its own library build", min=0.0, bitwise=True)
    engine_impulse_clip: float = opt(0.0, "engine: the backward's clip of each contact's partials to this impulse (N s "
                                          "per 10 ms step; 0: off)", min=0.0, bitwise=True)
    goal_frames: int = opt(5, "reference frames ahead in the goal (ndm-gym's --goal_frames)", min=1, bitwise=True)
    palm_translation_scale: float = opt(0.03, "m of palm target offset per unit of squashed action", min=0.0,
                                        bitwise=True)
    palm_rotation_scale: float = opt(0.3, "rad of palm target offset per unit of squashed action", min=0.0,
                                     bitwise=True)
    finger_scale: float = opt(0.4, "rad of finger target offset per unit of squashed action", min=0.0, bitwise=True)
    squash: str = opt("tanh", "policy output to action: tanh (ndm-gym's policy), clip (to [-1, 1], the gradient "
                              "passed straight through) or none", choices=("tanh", "clip", "none"), bitwise=True)
    bin_seconds: float = opt(0.2, "length of the reset-space bins of the reset sampler (s)", min=0.02, bitwise=True)
    reward: DexHandReward = group(DexHandReward, "reward weights")
    termination: DexHandTermination = group(DexHandTermination, "termination tests")
    success: DexHandSuccess = group(DexHandSuccess, "evaluation success")
    reset: DexHandReset = group(DexHandReset, "start states")
