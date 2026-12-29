"""Training loop for HDMI's human-object interaction tasks (docs/hoi_design.md): collect in HDMISim under HDMI's
training conditions -> fit the scene's neural dynamics model on replay windows -> policy update through imagined
rollouts (ndm_gym.algos.hoi_algos). The schedule and the algorithms' settings are LAFAN1's (ndm_gym.train's arguments);
those that only LAFAN1 training implements are refused unless left at their defaults (UNSUPPORTED).

Every collection step is guarded against non-finite or diverged simulator states (ndm_gym.algos.hoi_guard): a flagged
env is terminated and reset, its transition enters the replay sanitized and stays out of the model's windows and the
normalizers. Each log row counts the flagged envs and the skipped updates; a run stops at a log row, before writing a
checkpoint, when they or the parameters are out of bounds (hoi_guard.check). ``last.pt`` holds what ``--resume``
continues from: the networks with their normalizers, the optimizers' states and SuperTrack's loss weights. The replay is
not saved; a resumed run refills it with ``--warmup_steps`` of collection, as a new run starts, and continues its log.

Of ndm_gym.train's speed options and BlinkMimic's (algos.blinkmimic), off by default, HOI training implements these (the
others are refused, SPEED_UNSUPPORTED): --fused_adam; the policy average (--pi_ema), Muon (--pi_opt, --wm_opt), the
policy's learning-rate multiplier ramped to 1 by a deadline (--pi_lr_mult, --lr_decay_by, --lr_decay_len),
failure-focused resets over the clip's start frames (--fail_reset, --bin_fix; sim.rigid.reset_stats.FailureResets); the
systems options --no_sync (the updates without host synchronization, algos.hoi_algos), --update_graphs (captured as CUDA
graphs once the replay is full, --graph_early at once), --collect_graph with --reset_masked (a collection step with its
episode ends as one CUDA graph, GraphedCollector) and --ckpt_light (periodic checkpoints of the deployed policy only,
written by a background thread; with --last_every_min the full last.pt too, every that many minutes of training).

Run: ``python -m ndm_gym.train_hoi --config hoi-supermimic --task move_suitcase --log_dir logs/<run>`` (a named
configuration, ndm_gym.configs: the reported runs' options; or ``--algo`` with options)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

from ndm_gym.train import add_train_args

WINDOW_KEYS = ("s", "s1", "o", "o1", "u", "ctx", "f_eef", "f_feet", "done", "bad")
LOG_COLUMNS = ("iteration", "wall_h", "wm_loss", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival", "sim_r", "ep_len", "term_frac",
               "it_per_s", "lr", "peak_mem_gb", "nonfinite_envs", "wm_skipped", "pi_skipped")  # fmt: skip
# ndm_gym.train's arguments that HOI training does not implement (LAFAN1's tricks, data, losses and samplers; rf_fused_rope:
# HOIRigidFormerNet always uses the fused rotation; the G1 RigidFormer's anchor RoPE); each is refused unless at its
# default. tests/test_hoi_training.py checks that every argument is either implemented or here.
UNSUPPORTED = ("pi_updates", "st_no_root_terms", "st_no_task_regs", "st_substeps", "st_balance_w", "imag_start_perturb", "bptt_clip_k", "wm_bptt_fp32",
               "imag_fail_starts", "imag_fail_window", "sm_residual", "st_com", "st_quad_w", "st_fail_margin", "goal_frames", "hist",
               "rf_no_tree_bias", "rf_no_rope", "rf_rope_detach", "wm_sample", "wm_prio_alpha", "wm_fail_windows", "wm_fail_window", "st_wm_loss",
               "reward_std_scale", "no_critic", "motion_dir", "rf_fused_rope", "rf_anchors", "rf_anchor_mode", "rf_rope_center",
               "motions", "paired", "grip", "shared_state", "rf_merge", "rf_readout_hidden", "rf_readout_per_token")  # fmt: skip
# ndm_gym.train's speed options and BlinkMimic's options that HOI training does not implement, refused unless at their
# defaults: LAFAN1's CUDA graphs of compiled parts (HOI's model update replays one already; --update_graphs captures whole
# updates), its compiled kinematics and kernels (HOI's collection and imagination are compiled), the critic's and the world
# model's fused or compiled steps, RigidFormer kernels and the read-out's folded heads, goal options; the --algo blinkmimic
# preset; the mirror augmentation (an HOI scene is not left-right symmetric: the object, its hinge side, one-handed contacts);
# LAFAN1 SuperMimic's semi-implicit world model and foot-contact reward (HDMI's reward has its own contact terms);
# --lr_decay_ret, a threshold on LAFAN1's normalized episode return, which HOI's log does not have; the evaluation-guided
# resets (an HDMI task is one clip, whose start frames the training resets cover uniformly, and whose failure points
# --fail_reset follows). tests/test_hoi_systems.py checks that every one of those options is either implemented or here.
SPEED_UNSUPPORTED = ("combo_kernels", "compile_eager", "compile_norms", "contact_reward", "critic_compile", "critic_cudagraphs", "critic_fused",
                     "elementwise_3x3", "eprobe_async", "eprobe_decay", "eprobe_every", "eprobe_graph", "eprobe_lead_max", "eprobe_lead_min",
                     "eprobe_lean", "eprobe_restarts", "eprobe_share", "eprobe_start", "eprobe_tile", "eprobe_win", "fk_fused", "goal_table",
                     "lr_decay_ret", "pi_cudagraphs", "pi_encode_once", "preset", "ref_contact_fix", "rf_bptt_keep_blocks", "rf_bptt_keep_qkvg",
                     "rf_bwd_fuse_norm", "rf_fit_keep_ops", "rf_fused_inputs", "rf_fused_readout", "rf_fused_train", "rf_readout_fold_heads",
                     "st_wm_fused", "wm_cudagraphs", "wm_mirror", "wm_structured")  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from ndm_gym.algos.blinkmimic import add_blinkmimic_args
    from ndm_gym.train import add_speed_args

    parser = argparse.ArgumentParser()
    add_train_args(parser)
    add_speed_args(parser)
    add_blinkmimic_args(parser)
    parser.add_argument("--task", type=str, required=True, help="one of ndm_gym.tasks.hdmi_tasks.TASKS")
    parser.add_argument("--st_contact_force", action="store_true",
                        help="supertrack: the contact term is HDMI's contact reward as an error (distance and the predicted force's shortfall), "
                        "not the distance alone")  # fmt: skip
    parser.add_argument("--st_obj_w", type=float, default=1.0,
                        help="supertrack: the object's terms (position, orientation or hinge angle, contact) times this after calibration")  # fmt: skip
    parser.add_argument("--st_contact_w", type=float, default=1.0,
                        help="supertrack: the contact term times this after calibration (and --st_obj_w)")
    parser.add_argument("--st_contact_all", action="store_true",
                        help="supertrack --st_contact_force: where the task's contact reward counts the best end effector (roll_ball-hand), "
                        "the contact term is the mean over the end effectors, as HDMI's lost-contact termination counts them (every one "
                        "must touch); on the other tasks nothing changes")  # fmt: skip
    parser.add_argument("--st_contact_lead", type=int, default=0,
                        help="supertrack --st_contact_force: the contact term's distance part also counts over the frames before a contact "
                        "phase, where one of the reference's future flags up to this many frames ahead (2, 8, 16 or 32) is on: HDMI's "
                        "lost-contact run starts at the phase's first step, and the end effector should be there by then (0: off)")  # fmt: skip
    parser.add_argument("--st_obj_tail", type=int, default=0,
                        help="supertrack: the world model predicts the object this many steps past the imagined window with the robot held "
                        "on its reference, and the object's pose terms of those steps (position and orientation, or a hinge's angle) join "
                        "the loss at a window step's weight, on one rollout in eight: where a passive object comes to rest after the hand "
                        "has left it (0: off)")  # fmt: skip
    parser.add_argument("--st_task_weights", action="store_true",
                        help="supertrack: no calibration; each term weighs the slope at zero error of the task's own rewards on its quantity "
                        "(HDMI's weight / sigma; the contact reward's weight x gain) per imagined step, and a failed step costs the task's full "
                        "tracking score; --st_obj_w and --st_contact_w still multiply")  # fmt: skip
    parser.add_argument("--st_obj_imag_noise", type=float, default=0.0,
                        help="supertrack: Gaussian noise (m/s, rad/s) on the imagined object's velocities after every imagined step")  # fmt: skip
    parser.add_argument("--st_vel_terms", action="store_true",
                        help="supertrack: three more terms, the L1 errors of the velocities HDMI's tracking group tracks (its keypoints' linear "
                        "and angular velocities, its tracked joints' velocities), calibrated as the others")  # fmt: skip
    parser.add_argument("--st_task_penalties", action="store_true",
                        help="supertrack: HDMI's loco and feet penalties (survival left out) as a cost at the reward's ratio to its full tracking "
                        "score, as LAFAN1's SuperTrack; with --st_task_weights at HDMI's own weights, the units its terms are in")  # fmt: skip
    parser.add_argument("--st_ref_replay", type=float, default=0.0,
                        help="supertrack: DiffMimic's demonstration replay in the imagined window: a rollout whose keypoints are on average "
                        "more than this many metres from the reference continues from the reference's state (0: off)")  # fmt: skip
    parser.add_argument("--st_fail_instant", action="store_true",
                        help="supertrack: the failure penalty on each imagined step's soft exceedance of HDMI's termination thresholds, without "
                        "HDMI's run of consecutive steps (whose penalty has no gradient until a run nears its length)")  # fmt: skip
    parser.add_argument("--st_fail_run_long", action="store_true",
                        help="supertrack --st_fail_instant: the termination terms whose run of consecutive steps is longer than the imagined "
                        "window (min_steps > --horizon) keep HDMI's run rule, counted on from the recorded run; the instant rule only where "
                        "HDMI can end an episode within the window")  # fmt: skip
    parser.add_argument("--st_fail_contact_soft", action="store_true",
                        help="supertrack --st_fail_instant: lost contact's failure probability is its run's, as HDMI's rule, with a gradient: "
                        "the soft exceedance of a continuous error (distance to the contact target, force) and the run's length a Markov chain "
                        "over the imagined steps; where the run is longer than --horizon nothing changes")  # fmt: skip
    parser.add_argument("--st_fail_contact_frc", type=float, default=0.0,
                        help="supertrack --st_fail_contact_soft: the imagined rule's force threshold in N in the place of HDMI's (0: HDMI's, "
                        "1 N on its tasks); the world model's predicted forces are a few newtons where nothing touches, and the simulator's "
                        "termination keeps HDMI's threshold")  # fmt: skip
    parser.add_argument("--pi_fixed_joints", type=str, default="",
                        help="a regular expression of joint names whose actions follow the reference, the policy's residual on them "
                        "zeroed (a body prior with the fingers given)")  # fmt: skip
    parser.add_argument("--init", type=str, default=None,
                        help="start from this run's world model, policy and critic (a last.pt), not its optimizers' states")
    parser.add_argument("--init_zero_joints", type=str, default="",
                        help="with --init: the policy's last layer zeroed for these joints' actions (a regular expression)")
    parser.add_argument("--priv_obs", action="store_true",
                        help="the policy also reads HDMI's privileged observation group, as HDMI's PPO teacher does (both algorithms)")  # fmt: skip
    parser.add_argument("--wm_obj_rel_w", type=float, default=0.0,
                        help="both: the world model's loss also weighs the object's open-loop error by how far the object really moved "
                        "in the window (worldmodels.hoi.HOIWorldModel's obj_rel_w), this many times (0: off)")  # fmt: skip
    parser.add_argument("--sim_contact_manifold", action="store_true",
                        help="both: the simulator gives a pair of convex shapes several contact points in the place of one (MuJoCo-Warp's "
                        "multiccd; hdmi_sim's module docstring), as PhysX's manifolds do: a flat object rests on its supports; the run's "
                        "evaluations use it too")  # fmt: skip
    parser.add_argument("--sim_solid_props", action="store_true",
                        help="both: the task's solid props (HDMITaskCfg.solid_props: topple's two platforms) get depth below their tops, in the "
                        "place of PhysX's continuous collision detection (hdmi_sim's module docstring): a fast board or foot does not pass "
                        "through a 4 cm plate; nothing for the other tasks; the run's evaluations use it too")  # fmt: skip
    parser.add_argument("--rew_contact_w", type=float, default=1.0,
                        help="supermimic: the task's contact reward (HDMI's eef_contact_exp, or roll_ball-hand's eef_contact_exp_max) weighs "
                        "this many times HDMI's weight in the training reward; the evaluations' rewards stay HDMI's (1: HDMI's weight)")  # fmt: skip
    parser.add_argument("--st_explore_shift", type=float, default=0.0,
                        help="both, the collection: in a share of the environments (--st_explore_share) the policy reads the robot "
                        "moved by a slowly varying planar offset of this RMS size in metres, at most 0.4 m (ObservationShift), so that it steps off its "
                        "reference by about as much and the replay holds states beside the reference (bodies in a moving object's way); "
                        "rewards, terminations, the replay and the world model's data stay the simulator's (0: off)")  # fmt: skip
    parser.add_argument("--st_explore_share", type=float, default=0.25,
                        help="--st_explore_shift: the share of the environments that explore (the first ones)")
    parser.add_argument("--st_explore_tau", type=float, default=50.0,
                        help="--st_explore_shift: the offset's correlation time in control steps (50: 1 s)")
    parser.add_argument("--st_explore_dir", type=str, default="random", choices=["random", "object"],
                        help="--st_explore_shift: the offset's direction, random (the Ornstein-Uhlenbeck process in the plane) or object (its size, pointed from the robot's reference root towards the object's reference position, so that the robot steps towards the object)")  # fmt: skip
    parser.add_argument("--reset_frame0", type=float, default=0.0,
                        help="both: the share of the training resets that start at the clip's first frame, as evaluation does, the others "
                        "as HDMI's reset (and --fail_reset) draws them (0: off)")  # fmt: skip
    add_launcher_args(parser)
    from ndm_gym import configs

    configs.add_config_arg(parser)
    try:  # --config: a named configuration's options first
        argv = configs.expand(sys.argv[1:] if argv is None else list(argv), "train_hoi")
    except ValueError as e:
        parser.error(str(e))
    args = parser.parse_args(argv)
    if args.algo not in ("supertrack", "supermimic"):
        parser.error(f"--algo {args.algo}: HOI training has SuperTrack and SuperMimic")
    st_options = (("st_contact_force", False), ("st_obj_w", 1.0), ("st_obj_imag_noise", 0.0), ("st_vel_terms", False), ("st_task_penalties", False),
                  ("st_late_w", 0.0), ("st_ref_replay", 0.0), ("st_fail_instant", False), ("st_fail_run_long", False), ("st_contact_w", 1.0),
                  ("st_fail_contact_soft", False), ("st_task_weights", False), ("st_contact_all", False), ("st_contact_lead", 0), ("st_obj_tail", 0),
                  ("st_fail_contact_frc", 0.0))  # fmt: skip
    for name, off in st_options:
        if getattr(args, name) != off and args.algo != "supertrack":
            parser.error(f"--{name} is an option of --algo supertrack")
    if args.st_obj_w <= 0 or args.st_obj_imag_noise < 0 or args.st_ref_replay < 0:
        parser.error("--st_obj_w must be > 0, --st_obj_imag_noise and --st_ref_replay >= 0")
    if args.st_fail_run_long and not args.st_fail_instant:
        parser.error("--st_fail_run_long selects --st_fail_instant's terms: needs --st_fail_instant")
    if args.st_task_weights:
        from ndm_gym.algos.hoi_algos import HOISuperTrack

        on = [k for k in HOISuperTrack.TASK_WEIGHTS_REFUSE if getattr(args, k)]
        if on:
            parser.error(f"--st_task_weights sets the terms' weights itself: not with --{', --'.join(on)}")
    if args.st_contact_w <= 0:
        parser.error("--st_contact_w must be > 0")
    if args.st_contact_all and not args.st_contact_force:
        parser.error("--st_contact_all sets --st_contact_force's term: needs --st_contact_force")
    if args.st_obj_tail < 0:
        parser.error(f"--st_obj_tail must be >= 0, got {args.st_obj_tail}")
    if args.st_contact_lead and not args.st_contact_force:
        parser.error("--st_contact_lead sets --st_contact_force's term: needs --st_contact_force")
    if args.st_contact_lead not in (0, 2, 8, 16, 32):
        parser.error(f"--st_contact_lead must be one of the reference's future frames 2, 8, 16, 32 (0: off), got {args.st_contact_lead}")
    if args.rew_contact_w <= 0:
        parser.error("--rew_contact_w must be > 0")
    if args.rew_contact_w != 1 and args.algo != "supermimic":
        parser.error("--rew_contact_w sets the training reward, supermimic's: supertrack has --st_contact_w")
    if args.st_fail_contact_soft and not args.st_fail_instant:
        parser.error("--st_fail_contact_soft sets one of --st_fail_instant's terms: needs --st_fail_instant")
    if args.st_fail_contact_frc < 0:
        parser.error(f"--st_fail_contact_frc must be >= 0, got {args.st_fail_contact_frc}")
    if args.st_fail_contact_frc and not args.st_fail_contact_soft:
        parser.error("--st_fail_contact_frc sets --st_fail_contact_soft's rule: needs --st_fail_contact_soft")
    if args.st_explore_shift < 0:
        parser.error(f"--st_explore_shift must be >= 0 (0: off), got {args.st_explore_shift}")
    if not args.st_explore_shift and (args.st_explore_share != parser.get_default("st_explore_share")
                                      or args.st_explore_tau != parser.get_default("st_explore_tau") or args.st_explore_dir != "random"):  # fmt: skip
        parser.error("--st_explore_share, --st_explore_tau and --st_explore_dir set --st_explore_shift's offset: needs --st_explore_shift")
    if not 0 < args.st_explore_share <= 1 or args.st_explore_tau < 1:
        parser.error(f"--st_explore_share must be in (0, 1] and --st_explore_tau >= 1, got {args.st_explore_share}, {args.st_explore_tau}")
    if not 0 < args.bptt_decay <= 1:
        parser.error("--bptt_decay must be in (0, 1]")
    if args.clips:
        parser.error("--clips selects LAFAN1 clips; an HDMI task has its own clip")
    if args.init_zero_joints and not args.init:
        parser.error("--init_zero_joints zeroes rows of the policy --init loads: give --init")
    for name in UNSUPPORTED + SPEED_UNSUPPORTED:
        if getattr(args, name) != parser.get_default(name):
            parser.error(f"--{name} is an option of LAFAN1 training (ndm_gym.train) that HOI training does not implement")
    # the speed and BlinkMimic options implemented, with LAFAN1's constraints (algos.blinkmimic.check_args)
    if not 0 <= args.pi_ema < 1:
        parser.error(f"--pi_ema must be in [0, 1), got {args.pi_ema}")
    if args.wm_opt == "muon" and args.wm_backbone != "mlp":
        parser.error("--wm_opt muon: the MLP world model only")
    if args.wm_obj_rel_w < 0:
        parser.error(f"--wm_obj_rel_w must be >= 0 (0: off), got {args.wm_obj_rel_w}")
    if args.pi_lr_mult <= 0 or args.lr_decay_len < 1 or args.lr_decay_by < 0:
        parser.error("--pi_lr_mult > 0, --lr_decay_len >= 1, --lr_decay_by >= 0")
    if args.lr_decay_by and args.pi_lr_mult == 1:
        parser.error("--lr_decay_by ramps --pi_lr_mult, which is 1")
    if not 0 <= args.fail_reset < 1 or (args.bin_fix and not args.fail_reset):
        parser.error("--fail_reset in [0, 1); --bin_fix averages --fail_reset's statistic (HDMI's reset keeps no other)")
    if not 0 <= args.reset_frame0 < 1:
        parser.error(f"--reset_frame0 must be in [0, 1), got {args.reset_frame0}")
    if args.no_sync and not args.fused_adam:
        parser.error("--no_sync skips a non-finite update on the device, with the fused Adam: needs --fused_adam")
    if args.no_sync and args.pi_rollout_clip > 0:
        parser.error("--no_sync: not with --pi_rollout_clip (it reads the device on the host)")
    if args.update_graphs and not args.no_sync:
        parser.error("--update_graphs captures the updates written without host synchronization: needs --no_sync")
    if args.graph_early and not args.update_graphs:
        parser.error("--graph_early needs --update_graphs")
    if args.collect_graph != args.reset_masked or (args.collect_graph and not args.graph_early):
        parser.error("--collect_graph and --reset_masked go together (HOI's collection graph holds the episode ends) and need --graph_early")
    if args.last_every_min is not None and not args.ckpt_light:
        parser.error("--last_every_min needs --ckpt_light (without it, every periodic checkpoint writes the full last.pt)")
    if args.last_every_min is not None and not args.last_every_min > 0:
        parser.error(f"--last_every_min must be > 0, got {args.last_every_min}")
    return args


def task_functions(task, groups: tuple) -> tuple:
    """The collection's task step and post-reset observations (main compiles them) of the HDMITask ``task``, to what the
    collection reads: the observation ``groups`` the policy reads, rewards and terminations (HDMI's privileged group and
    per-term values are left out, unless the policy reads the group), and the guard (hoi_guard.nonfinite), which
    terminates a flagged env and zeroes its rewards; their observation noise is drawn outside (task.draw_noise), so that
    it is the same random stream as without compilation. ``shift`` (N, 3) (--st_explore_shift, ObservationShift): the observations are those of the robot moved by -shift
    (tasks.hdmi.shifted_robot), the rest of the step unchanged; without it the step is as before."""
    import torch

    from ndm_gym.algos.hoi_guard import nonfinite
    from ndm_gym.tasks.hdmi import shifted_robot

    def step_task(x, noise, a, t, shift=None):
        o = task.step(x, noise) if shift is None else task.step(x, noise, obs_x=shifted_robot(x, shift))
        obs = {k: o.obs[k] for k in groups}
        failed, record = nonfinite(x, obs, a, t)
        bad = failed.any(-1)
        return obs, torch.where(bad.unsqueeze(-1), 0.0, o.reward), o.terminated | bad, bad, failed, record

    def reset_obs(x, noise):
        return {k: v for k, v in task.observations(x, noise).items() if k in groups}

    return step_task, reset_obs


class ObservationShift:
    """train_hoi --st_explore_shift (the collection, either algorithm): the policy of the first round(share x N) environments reads the
    robot moved by -g d (tasks.hdmi.shifted_robot), d (N, 3) a planar Ornstein-Uhlenbeck offset per environment with a
    correlation time of ``tau`` control steps and an RMS size ``size`` (each axis' standard deviation size / sqrt 2), shortened
    to at most CAP (0.4 m, below HDMI's 0.5 m thresholds on the torso's and the bodies' position errors), and g in
    [0, 1] a gate that closes by 1/16 a step while the reference flags a contact within the frames the observations read (up
    to 33 ahead) and opens by as much otherwise, so that an exploring robot is back on its reference for a contact phase; d and
    g start at zero with every episode. Tracking its reference, the policy steps off it by about g d, so that the replay holds
    states beside the reference (a body in a moving object's way) and not only those of a policy on it. Rewards, terminations,
    the transitions and so the world model's data stay the simulator's. With ``toward_object`` (--st_explore_dir object) the
    offset keeps d's size and points from the robot's reference root towards the object's reference position (``toward``),
    so that the exploring robots step towards the object. The state is held in fixed tensors updated in place, which the
    collection's CUDA graph (--collect_graph) captures."""

    GATE_STEP = 1.0 / 16
    CAP = 0.4  # m

    def __init__(self, num_envs: int, size: float, share: float, tau: float, device, toward_object: bool = False):
        import math

        import torch

        self.n_on = round(share * num_envs)
        self.on = (torch.arange(num_envs, device=device) < self.n_on).float()
        self.rho = math.exp(-1.0 / tau)
        self.kick = math.sqrt(1.0 - self.rho**2) * size / math.sqrt(2.0)
        self.d = torch.zeros(num_envs, 3, device=device)
        self.g = torch.zeros(num_envs, device=device)
        self.toward_object = toward_object

    def advance(self, contact_ahead, toward=None):
        """One control step (``contact_ahead`` (N,) bool; ``toward`` (N, 3), the object's reference position less the robot's
        reference root, read with toward_object): d and g in place; returns the shift (N, 3) of this step's observations."""
        import torch

        self.d[:, :2].copy_(self.rho * self.d[:, :2] + self.kick * torch.randn_like(self.d[:, :2]))
        self.g.copy_((self.g + torch.where(contact_ahead, -self.GATE_STEP, self.GATE_STEP)).clamp(0.0, 1.0))
        cap = (self.CAP / self.d.norm(dim=-1).clamp(min=1e-6)).clamp(max=1.0)
        if not self.toward_object:
            return self.d * (self.g * self.on * cap).unsqueeze(-1)
        u = torch.nn.functional.pad(toward[:, :2], (0, 1))  # planar, z = 0
        u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return u * (self.d.norm(dim=-1) * self.g * self.on * cap).unsqueeze(-1)

    def reset(self, done):
        """The ended episodes' offsets and gates back to zero."""
        keep = (~done).float()
        self.d.mul_(keep.unsqueeze(-1))
        self.g.mul_(keep)

    def deviation(self, x) -> tuple:
        """The robots' planar distance from their reference roots (HDMIInput ``x``: after the step, against frame f_{n-1}), the
        mean over the exploring environments and over the others (0 where there are none)."""
        dev = (x.now.root_pos - x.ref.body_pos[:, 0, 0])[:, :2].norm(dim=-1)
        off = 1.0 - self.on
        return (dev * self.on).sum() / self.on.sum().clamp(min=1.0), (dev * off).sum() / off.sum().clamp(min=1.0)


def collect_step(env, task, algo, buffer, fns: tuple, state: dict, ep_len, monitor, stats: dict, args, iteration: int, shift=None):
    """One eager collection step (``fns``: the task step, post-reset observations and sanitize_transition): the policy's
    normalizers, action and noise, HDMISim's step, HDMI's task step with the guard, the transition into the replay and the
    model's normalizers, the ended episodes reset by index (one host synchronization). Updates ``state`` (observations,
    previous HDMIState, step counts), ``ep_len`` and ``stats`` in place. ``shift`` (an ObservationShift, --st_explore_shift): the step's observations of the shifted robot, and its deviations into ``stats``."""
    import torch

    from ndm_gym.algos.hoi_algos import task_record
    from ndm_gym.wmbench.collect_hoi import merge_states

    task_step, task_obs, sanitize = fns
    before, rec, q_prev = env.before_step(), task_record(task), task.joint_pos_priv[:, 0]
    algo.update_pi_norms(state["obs"])
    a = algo.act(state["obs"], env.t)
    a = a + args.action_noise * torch.randn_like(a)
    x, truncated = env.step(a, state["prev"])
    if shift is None:
        new_obs, reward, terminated, bad, failed, record = task_step(x, task.draw_noise(), a, before["t"])
    else:  # --st_explore_shift
        d = shift.advance(x.ref_next.contact.flatten(1).any(-1), x.ref.obj_pos[:, 0] - x.ref.body_pos[:, 0, 0])
        new_obs, reward, terminated, bad, failed, record = task_step(x, task.draw_noise(), a, before["t"], d)
        dev, dev0 = shift.deviation(x)
        stats["explore_dev"].append(dev), stats["explore_dev0"].append(dev0)
    monitor.step(bad, failed, record)
    tr = env.transition(before, a, x, terminated, truncated)
    tr.update(rec)
    tr = sanitize(tr, bad, q_prev)
    buffer.add(tr)
    algo.update_wm_norms(tr)
    done = terminated | truncated
    if shift is not None:
        shift.reset(done)
    ep_len.add_(1)
    state["steps"] += 1
    state["sim_steps"] += args.num_envs
    stats["r"].append(reward.sum(-1).mean())
    stats["term"].append(terminated.float().sum()), stats["done"].append(done.float().sum())
    state["obs"], state["prev"] = new_obs, x.now
    if monitor.dumped:
        any_done = bool(done.any())
    else:  # the run's first flagged env is written out at the step's synchronization
        any_done, event = torch.stack((done.any(), monitor.captured)).tolist()
        if event:
            monitor.dump(iteration)
    if any_done:
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        stats["ep_len"].append(ep_len[ids].mean())
        ep_len[ids] = 0
        if env.fail_resets is not None:  # --fail_reset: where the ended episodes failed
            env.fail_resets.record(before["t"][ids], terminated[ids])
        env.reset(ids)
        env.refresh()
        state["prev"] = merge_states(done, state["prev"], env.read())
        task.reset(ids, state["prev"])
        fresh = task_obs(env.reset_input(state["prev"]), task.draw_noise(push=False))
        state["obs"] = {k: torch.where(done.view(-1, *([1] * (v.dim() - 1))), fresh[k], v) for k, v in state["obs"].items()}


class GraphedCollector:
    """train_hoi --collect_graph --reset_masked: one collection step with its episode ends as one CUDA graph
    (isaaclab_mjwarp.GraphedStep): the policy's normalizers, its action and noise, HDMISim's control step, HDMI's task
    step with the guard, the transition into the replay (at its device-side write head) and the model's normalizers, then
    the masked resets of the ended episodes (HDMISim.reset_masked, HDMITask.reset_masked) and the observations after
    them. The eager loop's computations on the loop's state kept in fixed tensors (the observations, the previous
    HDMIState, the task's state, the episode lengths); the resets' random draws are made for all envs. A call returns the
    step's guard flags and record (for the NonfiniteMonitor, outside the graph) and its statistics on the device, with
    --st_explore_shift (``shift``, an ObservationShift, whose state the graph updates) the step's deviations from the reference."""

    def __init__(self, env, task, algo, buffer, task_step, task_obs, sanitize, state: dict, ep_len, args, shift=None):
        from ndm_gym.sim.rigid.isaaclab_mjwarp import GraphedStep
        from ndm_gym.tasks.hdmi import DECIMATION, PHYSICS_DT

        self.env, self.task, self.algo, self.buffer, self.args, self.ep_len = env, task, algo, buffer, args, ep_len
        self.shift = shift
        self.task_step, self.task_obs, self.sanitize = task_step, task_obs, sanitize
        self.obs = {k: v.clone() for k, v in state["obs"].items()}
        self.prev = type(state["prev"])(*(None if v is None else v.clone() for v in state["prev"]))
        self.task_state = {k: getattr(task, k).clone() for k in task.STATE}
        self.bind()
        env.capture_reads = True
        # the core runs the masked resets' forward kinematics itself (HDMISim.refresh): the captured physics steps need none
        self.step = GraphedStep(env, self.core, False, "one collection step (--collect_graph)", dt=PHYSICS_DT, substeps=DECIMATION)

    def bind(self):
        """The task reads its state from the fixed tensors."""
        for k, v in self.task_state.items():
            setattr(self.task, k, v)

    def core(self) -> dict:
        import torch

        from ndm_gym.algos.hoi_algos import task_record
        from ndm_gym.wmbench.collect_hoi import merge_states

        env, task, algo, args = self.env, self.task, self.algo, self.args
        self.bind()
        before, rec, q_prev = env.before_step(), task_record(task), task.joint_pos_priv[:, 0]
        algo.update_pi_norms(self.obs)
        a = algo.act(self.obs, env.t)
        a = a + args.action_noise * torch.randn_like(a)
        x, truncated = env.step_captured(a, self.prev)
        if self.shift is None:
            new_obs, reward, terminated, bad, failed, record = self.task_step(x, task.draw_noise(), a, before["t"])
        else:  # --st_explore_shift
            d = self.shift.advance(x.ref_next.contact.flatten(1).any(-1), x.ref.obj_pos[:, 0] - x.ref.body_pos[:, 0, 0])
            new_obs, reward, terminated, bad, failed, record = self.task_step(x, task.draw_noise(), a, before["t"], d)
        tr = env.transition(before, a, x, terminated, truncated)
        tr.update(rec)
        tr = self.sanitize(tr, bad, q_prev)
        self.buffer.add_device(tr)
        algo.update_wm_norms(tr)
        done = terminated | truncated
        self.ep_len.add_(1)
        n = done.sum()
        out = {"bad": bad, "failed": failed, "record": record, "r": reward.sum(-1).mean(), "term": terminated.float().sum(), "done": n.float(),
               "ep_len": torch.where(n > 0, torch.where(done, self.ep_len, 0.0).sum() / n.clamp(min=1), float("nan"))}  # NaN: no episode ended
        if self.shift is not None:  # --st_explore_shift
            out["explore_dev"], out["explore_dev0"] = self.shift.deviation(x)
            self.shift.reset(done)
        self.ep_len.masked_fill_(done, 0.0)
        if env.fail_resets is not None:  # --fail_reset: where the ended episodes failed
            env.fail_resets.record_masked(before["t"], terminated, done)
        env.reset_masked(done)
        env.refresh()
        prev = merge_states(done, x.now, env.read())
        task.reset_masked(done, prev)
        fresh = self.task_obs(env.reset_input(prev), task.draw_noise(push=False))
        for k, v in new_obs.items():
            self.obs[k].copy_(torch.where(done.view(-1, *([1] * (v.dim() - 1))), fresh[k], v))
        for dst, src in zip(self.prev, prev):
            if dst is not None:
                dst.copy_(src)
        for k, v in self.task_state.items():
            v.copy_(getattr(task, k))
        self.bind()
        return out

    def __call__(self) -> dict:
        import torch

        with torch.no_grad():
            out = self.step()
            self.buffer.advance_host()
        return {k: v.clone() for k, v in out.items()}


def main() -> None:
    args = parse_args()

    import torch

    import ndm_gym.core.nets as nets
    from ndm_gym.algos.blinkmimic import Graphed, PolicyLR, check_resume, reset_kwargs
    from ndm_gym.algos.common import lr_at, set_lr
    from ndm_gym.algos.hoi_algos import GUARD_FIELDS, HOI_ALGOS, policy_groups, sanitize_transition, task_fields
    from ndm_gym.algos.hoi_guard import NonfiniteMonitor, check, guard_terms, record_layout
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.core.normalizer import RunningNorm
    from ndm_gym.sim.rigid.hdmi_sim import HDMISim, make_hdmi_sim
    from ndm_gym.tasks.hdmi import HDMITask, contact_reward, contact_reward_cfg
    from ndm_gym.tasks.hdmi_tasks import TASKS
    from ndm_gym.train import LightCheckpoints, last_due

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    nets.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    RunningNorm.no_sync = args.no_sync  # --no_sync: the normalizers' freeze test on the device (the critic's; the others are masked_update's)
    dev = "cuda:0"
    extra = ("replay_frac",) if args.st_ref_replay > 0 else ()  # --st_ref_replay: the replaced fraction of imagined steps
    # --st_explore_shift: the robots' planar distance from their reference roots, the exploring environments' and the others'
    explore = ("explore_dev", "explore_dev0") if args.st_explore_shift else ()
    columns = LOG_COLUMNS + extra + explore
    log_path, header = os.path.join(args.log_dir, "train_log.csv"), ",".join(columns)
    resume_ck = None
    if args.resume:
        resume_ck = torch.load(args.resume, map_location=dev, weights_only=False)
        if "opt_wm" not in resume_ck:
            raise ValueError(f"--resume {args.resume}: no optimizer states; a run's last.pt holds them")
        for k in ("task", "algo"):
            if resume_ck["args"][k] != getattr(args, k):
                raise ValueError(f"--resume: the checkpoint's {k} is {resume_ck['args'][k]!r}, this run's {getattr(args, k)!r}")
        # the optimizers' settings are loaded with their state, and the policy average with the networks
        if resume_ck["args"].get("fused_adam", False) != args.fused_adam or resume_ck["args"].get("update_graphs", False) != args.update_graphs:
            raise ValueError("--resume: --fused_adam and --update_graphs must match the checkpoint's run")
        if resume_ck["args"].get("st_task_weights", False) != args.st_task_weights:  # the loss balancer's weights are part of the run's state
            raise ValueError("--resume: --st_task_weights must match the checkpoint's run")
        check_resume(resume_ck["args"], args)
    if os.path.exists(log_path):
        if resume_ck is None:
            raise ValueError(f"{log_path} exists: continue that run with --resume (its last.pt) or use another --log_dir")
        with open(log_path) as f:
            if f.readline().strip() != header:
                raise ValueError(f"{log_path} has other columns than {header!r}; continue in another --log_dir")
    os.makedirs(args.log_dir, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)
    cfg = contact_reward_cfg(TASKS[args.task], args.rew_contact_w)  # TASKS' own where the option is off
    if cfg is not TASKS[args.task]:
        kind, _ = contact_reward(cfg)
        print(f"--rew_contact_w {args.rew_contact_w:g}: the training reward's {kind} weighs {args.rew_contact_w:g} times HDMI's weight", flush=True)
    sim_cfg = make_hdmi_sim(dev, contact_manifold=args.sim_contact_manifold)
    with launch_simulation(sim_cfg, args):
        frame0 = {"frame0": args.reset_frame0} if args.reset_frame0 else {}  # --reset_frame0
        env = HDMISim(sim_cfg, cfg, args.num_envs, **reset_kwargs(args), **frame0, solid_props=args.sim_solid_props)  # --fail_reset, --bin_fix
        task = HDMITask(cfg, args.num_envs, env.joint_limits, env.robot_mass, noise=True, device=dev)
        algo = HOI_ALGOS[args.algo](args, env, dev)
        if args.st_fail_run_long:  # the terms it keeps on HDMI's run rule (a task without one: the option changes nothing)
            kept = [f"{n} ({int(m)} steps)" for n, m in zip(task.term_names, task.term_min_steps.tolist()) if m > args.horizon]
            print("--st_fail_run_long: " + (", ".join(kept) or f"no term's run is longer than --horizon {args.horizon}"), flush=True)
        if args.st_contact_all:
            what = ("the contact term is the mean over the end effectors (the task's contact reward counts the best one)" if algo.contact_every
                    else "the task's contact reward counts every end effector: unchanged")  # fmt: skip
            print("--st_contact_all: " + what, flush=True)
        if args.st_obj_tail:
            print(f"--st_obj_tail: the object read {algo.obj_tail} steps past the window on {algo.tail_rollouts} of {algo.B} rollouts", flush=True)
        if args.st_fail_contact_soft:
            cs = algo.contact_soft
            frc = " (--st_fail_contact_frc, in the place of HDMI's threshold)" if args.st_fail_contact_frc else ""
            print("--st_fail_contact_soft: " + (f"a run of {cs[1]} steps, {cs[2]:g} m, {cs[3]:g} N{frc}" if cs is not None else
                                                f"lost contact's run is longer than --horizon {args.horizon}: unchanged"), flush=True)  # fmt: skip
        if args.wm_obj_rel_w:
            print(f"--wm_obj_rel_w: the world model's loss with the object's relative error, weight {algo.wm.obj_rel_w:g}", flush=True)
        pi_lr = PolicyLR(args)  # --pi_lr_mult
        start_it, wall_offset = 0, 0.0
        if args.init and resume_ck is None:
            algo.init_from(torch.load(args.init, map_location=dev, weights_only=False), args.init_zero_joints)
        if resume_ck is not None:
            algo.load_state_dict(resume_ck)
            pi_lr.load_state_dict(resume_ck)
            start_it, wall_offset = resume_ck["iteration"], resume_ck["wall_time"]
            del resume_ck
        fields = {**env.transition_fields(), **task_fields(len(task.term_names)), **GUARD_FIELDS}
        # --no_sync: no window priorities, which HOI training never samples by (their upkeep reduces the whole replay at every step)
        buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, fields=fields, priorities=not args.no_sync)
        buffer.window_keys = WINDOW_KEYS
        if args.update_graphs:  # sampling bounds on the device (--graph_early: the fill level too; --collect_graph: the write head)
            buffer.use_device_ptr(device_size=args.graph_early)
        modules = {"wm": algo.wm, "pi": algo.pi, "critic": getattr(algo, "critic", None), "bal": getattr(algo, "bal", None)}

        # the collection's task step and post-reset observations (task_functions), compiled: a few fused kernels instead of
        # hundreds of eager ones per control step
        step_task, reset_obs = task_functions(task, policy_groups(args.priv_obs))
        task_step, task_obs, sanitize = torch.compile(step_task), torch.compile(reset_obs), torch.compile(sanitize_transition)
        all_ids = torch.arange(args.num_envs, device=dev)
        prev = env.read()
        task.reset(all_ids, prev)
        x0 = env.reset_input(prev)
        obs = task_obs(x0, task.draw_noise(push=False))
        a0 = torch.zeros(args.num_envs, task.body.num_actions, device=dev)
        monitor = NonfiniteMonitor(args.log_dir, record_layout(x0, obs, a0), [n for n, _, _ in guard_terms(x0, obs)], args.num_envs, dev)
        state = {"obs": obs, "prev": prev, "steps": 0, "sim_steps": 0}  # steps: collection steps since the last log row; sim_steps: env-steps
        stats = {k: [] for k in ("r", "ep_len", "term", "done") + explore}
        ep_len = torch.zeros(args.num_envs, device=dev)
        shift = None
        if args.st_explore_shift:  # the exploring environments' observations of the shifted robot (ObservationShift)
            shift = ObservationShift(args.num_envs, args.st_explore_shift, args.st_explore_share, args.st_explore_tau, dev,
                                     toward_object=args.st_explore_dir == "object")  # fmt: skip
            print(f"--st_explore_shift: {shift.n_on} of {args.num_envs} environments read the robot moved by an offset of "
                  f"{args.st_explore_shift:g} m RMS, correlation time {args.st_explore_tau:g} steps, direction {args.st_explore_dir}", flush=True)  # fmt: skip

        graphed = None
        if args.collect_graph:  # one collection step with its episode ends as a CUDA graph (GraphedCollector)
            graphed = GraphedCollector(env, task, algo, buffer, task_step, task_obs, sanitize, state, ep_len, args, shift)

        @torch.no_grad()
        def collect(n_steps: int, iteration: int):
            if graphed is not None:
                for _ in range(n_steps):
                    out = graphed()
                    monitor.step(out["bad"], out["failed"], out["record"])
                    state["steps"] += 1
                    state["sim_steps"] += args.num_envs
                    for k in ("r", "term", "done", "ep_len") + explore:  # ep_len NaN: no episode ended at the step
                        stats[k].append(out[k])
                return
            for _ in range(n_steps):
                collect_step(env, task, algo, buffer, (task_step, task_obs, sanitize), state, ep_len, monitor, stats, args, iteration, shift)

        collect(args.warmup_steps, start_it)
        if args.no_sync:  # the updates without host synchronization; --update_graphs: as CUDA graphs once the replay is full
            if args.update_graphs:
                full = (lambda: True) if args.graph_early else (lambda: buffer.size == buffer.T)  # noqa: E731
                wm_update_ns = Graphed(lambda: algo.wm_update_graphable(buffer), full, "the world-model update")
                pi_update_ns = Graphed(lambda: algo.policy_update_graphable(buffer),
                                       lambda: full() and (algo.pi_avg is None or int(algo.pi_avg.n_averaged) > 0), "the policy update")  # fmt: skip
            else:
                wm_update_ns, pi_update_ns = lambda: algo.wm_update_graphable(buffer), lambda: algo.policy_update_graphable(buffer)  # noqa: E731
        light = LightCheckpoints() if args.ckpt_light else None
        log_f = open(log_path, "a")
        if os.path.getsize(log_path) == 0:  # a resumed run continues its log without a second header
            log_f.write(header + "\n")
        t_start, t_log, step_acc = time.time() - wall_offset, time.time(), 0.0
        hours_left = sorted(h for h in args.ckpt_hours if h > wall_offset / 3600)
        last_time = wall_offset  # --last_every_min: the training time (s) of the last full last.pt (or of the start or resume point)
        profile = bool(int(os.environ.get("HOI_PROFILE", "0")))  # time collection, model and policy updates (synchronized)

        def tick():
            if profile:
                torch.cuda.synchronize()
            return time.time()

        def save_last(iteration: int) -> dict:
            """The full checkpoint, which --resume continues from, as last.pt (written whole, then renamed); returns it."""
            ck = {**algo.state_dict(), **pi_lr.state_dict(), "iteration": iteration, "wall_time": time.time() - t_start, "args": vars(args),
                  "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
            last = os.path.join(args.log_dir, "last.pt")
            torch.save(ck, last + ".tmp")
            os.replace(last + ".tmp", last)
            return ck

        agg = {k: [] for k in ("wm", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival") + extra}
        for it in range(start_it, args.iterations):
            if args.lr_decay_hours is not None:
                lr = lr_at((time.time() - t_start) / 3600, args.lr, args.lr_decay_hours)
            else:
                lr = lr_at(it, args.lr, args.lr_decay_iters)
            for o in algo.optimizers:
                set_lr(o, lr)
            if args.wm_lr is not None:
                set_lr(algo.opt_wm, lr * args.wm_lr / args.lr)
            if pi_lr.on:
                set_lr(algo.opt_pi, lr * pi_lr.at(it))
            step_acc += 1.0 / args.utd
            n = int(step_acc)
            step_acc -= n
            t0 = tick()
            collect(n, it + 1)
            t1 = tick()
            for _ in range(args.wm_batches):
                if args.no_sync:  # a skipped update's value is NaN, left out of the log's mean
                    loss, ok = wm_update_ns()
                    agg["wm"].append(torch.where(ok, loss, float("nan")))
                    continue
                loss = algo.wm_update(buffer)
                if loss is not None:  # None: skipped (non-finite gradient), counted in wm_skipped
                    agg["wm"].append(loss)
            t2 = tick()
            if it >= args.wm_only_iters:
                if args.no_sync:
                    n_avg0 = int(algo.pi_avg.n_averaged) if algo.pi_avg is not None else 0
                    *vals, ok = pi_update_ns()  # with the policy average's step
                    if algo.pi_avg is not None and int(algo.pi_avg.n_averaged) == n_avg0:
                        algo.pi_avg.n_averaged += 1  # a step without a host read does not advance the host-side counter
                    for k, v in zip(algo.graph_keys, vals):
                        agg[k].append(torch.where(ok, v, float("nan")))
                else:
                    out = algo.policy_update(buffer)
                    algo.update_pi_avg()  # --pi_ema
                    if not out.pop("skipped"):
                        for k, v in out.items():
                            agg[k].append(v)
                if profile:
                    t3 = tick()
                    print(f"[prof] collect {1e3 * (t1 - t0):.0f} ms ({n} steps) | model {1e3 * (t2 - t1):.0f} ms | policy {1e3 * (t3 - t2):.0f} ms", flush=True)
            checked = False
            if (it + 1) % args.log_every == 0:
                if graphed is not None:  # the steps' values read at once, ep_len's NaN (no episode ended at the step) left out
                    if not monitor.dumped and bool(monitor.captured):  # the run's first flagged env, recorded at its step
                        monitor.dump(it + 1)
                    stats = {k: torch.stack(xs).tolist() if xs else [] for k, xs in stats.items()}
                    stats["ep_len"] = [v for v in stats["ep_len"] if v == v]
                if args.no_sync:  # the window's values read at once, the skipped updates' NaN left out
                    agg = {k: [v for v in torch.stack(xs).tolist() if v == v] if xs else [] for k, xs in agg.items()}
                    short = int(algo.short_starts)
                    if short:
                        raise RuntimeError(f"iteration {it + 1}: {short} policy updates drew fewer than --pi_batch valid imagination starts among "
                                           "twice as many candidates (HOIAgent.starts_nosync); no checkpoint written")  # fmt: skip
                mean = lambda xs: float(sum(float(v) for v in xs) / len(xs)) if xs else None  # noqa: E731  None: no value in the window
                ips = args.log_every / (time.time() - t_log)
                t_log = time.time()
                term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
                n_bad, (wm_skipped, wm_run), (pi_skipped, pi_run) = monitor.take(), algo.wm_skips.take(), algo.pi_skips.take()
                row = [it + 1, (time.time() - t_start) / 3600, mean(agg["wm"]), mean(agg["pi_loss"]), mean(agg["v_loss"]), mean(agg["imag_r"]),
                       mean(agg["pi_gradnorm"]), mean(agg["imag_survival"]), mean(stats["r"]), mean(stats["ep_len"]), term_frac, ips, lr,
                       torch.cuda.max_memory_allocated() / 2**30, n_bad, wm_skipped, pi_skipped]  # fmt: skip
                row += [mean(agg[k]) for k in extra]
                row += [mean(stats[k]) for k in explore]  # --st_explore_shift
                log_f.write(",".join("" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
                log_f.flush()
                fmt = lambda v, spec: "-" if v is None else format(v, spec)  # noqa: E731
                print(f"it {it + 1} | {row[1]:.3f} h | wm {fmt(row[2], '.4f')} | pi {fmt(row[3], '.4f')} v {fmt(row[4], '.4f')} "
                      f"imag_r {fmt(row[5], '.4f')} surv {fmt(row[7], '.3f')} | sim_r {fmt(row[8], '.4f')} ep_len {fmt(row[9], '.1f')} "
                      f"term {term_frac:.2f} | {ips:.2f} it/s, peak {row[13]:.1f} GB | nonfinite {n_bad}, skipped {wm_skipped} model / "
                      f"{pi_skipped} policy", flush=True)  # fmt: skip
                check(it + 1, modules, n_flagged=n_bad, env_steps=state["steps"] * args.num_envs, skipped={"model": wm_run, "policy": pi_run})
                checked, state["steps"] = True, 0
                msg = pi_lr.observe(it + 1, None)  # --lr_decay_by's deadline
                if msg:
                    print(msg, flush=True)
                stats = {k: [] for k in stats}
                agg = {k: [] for k in agg}
            trained_h = (time.time() - t_start) / 3600
            out_of_time = args.max_hours is not None and trained_h >= args.max_hours
            marks = [h for h in hours_left if trained_h >= h]
            final_ck = it + 1 == args.iterations or out_of_time
            if (it + 1) % args.ckpt_every == 0 or final_ck or marks:
                if not checked:  # never a checkpoint with a non-finite parameter or normalizer
                    check(it + 1, modules)
            if light is not None and not final_ck and ((it + 1) % args.ckpt_every == 0 or marks):  # --ckpt_light: the deployed policy only
                wall = time.time() - t_start
                light.save(algo, it + 1, wall, state["sim_steps"], args)
                if last_due(wall, last_time, args.last_every_min):  # --last_every_min: the full last.pt too
                    save_last(it + 1)
                    last_time = wall
                    print(f"last.pt at it {it + 1} ({wall / 60:.1f} min of training, --last_every_min)", flush=True)
            elif (it + 1) % args.ckpt_every == 0 or final_ck or marks:
                ck = save_last(it + 1)
                small = {k: ck[k] for k in ("wm", "pi", "critic", "iteration", "wall_time", "args") if k in ck}
                path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
                torch.save(small, path + ".tmp")
                os.replace(path + ".tmp", path)
            for h in marks:
                hours_left.remove(h)
                print(f"checkpoint at {h:g} h of training: it {it + 1}", flush=True)
            if out_of_time:
                print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
                break
        if light is not None:
            light.close()


if __name__ == "__main__":
    main()
