"""Training loop for hand-object tracking on one SPIDER clip (docs/tasks/hand.md): collect in HandSim -> fit the world
model on replay windows -> policy update through imagined rollouts (ndm_gym.algos.hand_algos). The schedule and the
algorithm's settings are LAFAN1's (ndm_gym.train's arguments) with the defaults of HAND_DEFAULTS; those that hand training
does not implement are refused unless left at their defaults (UNSUPPORTED).

An iteration is one control step of every world, ``--wm_batches`` world-model steps and, after ``--wm_only_iters``,
one policy and critic update. Writes ``train_log.csv``, ``args.json`` and ``last.pt`` to ``--log_dir``, with
``--phase_times`` also ``phase_times.csv``: the time of each of an iteration's phases, the device synchronized at every
boundary, a row per log row and a summary at the end (hand_fast.PhaseTimes; a slower run, the same results). ``last.pt``
holds what ``--resume`` continues from: the networks with their normalizers and the optimizers' states. The replay is not
saved; a resumed run refills it with ``--warmup_steps`` of collection, as a new run starts, and continues its log.

Systems options (ndm_gym.algos.hand_fast, off by default): ``--fused_adam``, ``--reset_masked``, ``--no_sync`` (an iteration
without host-device synchronization), ``--collect_graph`` and ``--update_graphs`` (the collection step and the updates as
CUDA graphs), ``--compile_eager`` (the collection's forward kinematics compiled), ``--pi_opt muon``, ``--wm_opt muon``,
``--pi_ema`` and ``--pi_lr_mult``; engineering options (``--compile_updates``, ``--compile_collect``, ``--compile_rollout``,
``--mix_order_reductions``, ``--autotune_gemm`` and others: hand_fast's docstring). ``HAND_PROFILE=1`` prints each part's time with every log row.
``--layout AL | AWL`` (ndm_gym.algos.hand_layout, off by default): the iteration's steps on two or three GPUs at once, each on
the others' results of the previous iteration.

Run: ``python -m ndm_gym.train_hand --clip data/spider/processed/<dataset>/xhand/right/<task>/0 --log_dir logs/<run>``
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import json
import os
import time

from ndm_gym.train import add_train_args

LOG_COLUMNS = ("iteration", "wall_h", "sim_steps", "wm_loss", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival", "sim_r", "object_mm",
               "ep_len", "term_frac", "it_per_s", "lr")  # fmt: skip
DEVICE = "cuda:0"  # the simulator's and the networks'; the tests run the loop on the CPU with a stand-in for the simulator
# ndm_gym.train's defaults that hand training replaces: one clip of a few seconds in 2048 worlds
HAND_DEFAULTS = {"algo": "supermimic", "num_envs": 2048, "iterations": 20_000, "lr_decay_iters": 20_000, "buffer_steps": 256, "warmup_steps": 32,
                 "wm_only_iters": 300, "horizon": 16, "goal_frames": 5, "wm_hidden": [1024, 1024, 1024], "wm_batches": 4, "amp": "none"}  # fmt: skip
# ndm_gym.train's arguments that hand training does not implement (SuperTrack's, LAFAN1's tricks, data, samplers and the
# RigidFormer's options); each is refused unless at its default. tests/test_hand_tracking.py checks that every argument
# is either implemented or here.
UNSUPPORTED = ("st_no_root_terms", "st_no_task_regs", "st_substeps", "st_balance_w", "imag_start_perturb", "bptt_clip_k",
               "pi_rollout_clip", "wm_bptt_fp32", "imag_fail_starts", "imag_fail_window", "sm_residual", "st_com", "st_quad_w",
               "st_late_w", "st_fail_margin", "utd", "hist", "wm_input_noise", "wm_smooth_w", "wm_smooth_eps", "wm_smooth_dirs",
               "wm_backbone", "rf_dim", "rf_layers", "rf_heads", "rf_registers", "rf_no_tree_bias", "rf_no_rope", "rf_rope_detach",
               "rf_fused_rope", "rf_anchors", "rf_anchor_mode", "rf_rope_center", "rf_merge", "rf_readout_hidden", "rf_readout_per_token",
               "wm_sample", "wm_prio_alpha", "wm_fail_windows",
               "wm_fail_window", "st_wm_loss", "wm_lr", "no_critic", "pi_updates", "lr_decay_hours", "ckpt_hours", "motion_dir", "motions",
               "paired", "grip", "shared_state", "clips")  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from ndm_gym.algos.hand_fast import add_hand_fast_args, check_hand_fast_args, check_noise_free, noise_free_on
    from ndm_gym.algos.hand_layout import add_hand_layout_args, check_hand_layout_args

    parser = argparse.ArgumentParser()
    add_train_args(parser)
    add_hand_fast_args(parser)  # the systems options
    add_hand_layout_args(parser)  # --layout
    parser.add_argument("--clip", type=str, required=True, help="a SPIDER trial directory (.../<task>/<trial>)")
    parser.add_argument("--target_rate_w", type=float, default=0.0,
                        help="both algorithms: a cost per step of this weight times the mean over the joints of the policy's part of the "
                        "targets' change over the joint's kernel width, squared (0: off)")  # fmt: skip
    parser.add_argument("--noise_free_frac", type=float, default=0.0,
                        help="both algorithms: this fraction of the worlds (the first round(f N)) collect without the exploration noise "
                        "(--action_noise) throughout, so that the policy's own states reach the replay (hand_fast.NoiseFree; 0: off)")  # fmt: skip
    parser.add_argument("--st_vel_terms", action="store_true",
                        help="supertrack: also the L1 errors of the joints' velocities and of the object's linear and angular velocity")  # fmt: skip
    parser.add_argument("--st_obj_w", type=float, default=1.0,
                        help="supertrack: the object's position and rotation terms weigh this many times their calibrated weight")  # fmt: skip
    parser.add_argument("--st_unit_scales", action="store_true",
                        help="supertrack: terms of one unit share a calibrated weight: the fingertips' positions about the palm and the "
                        "object's position weigh per metre as the keypoints' positions, the object's rotation per radian as the palm's")  # fmt: skip
    parser.add_argument("--st_task_weights", action="store_true",
                        help="supertrack: no calibration; each of the task's five tracked quantities weighs, per unit of error, the task's reward "
                        "weight over its kernel's width (not with --st_vel_terms or --st_unit_scales)")  # fmt: skip
    parser.add_argument("--st_cost_mean", action="store_true",
                        help="supertrack, with --st_task_weights: the target-rate costs (--target_rate_w) enter the loss as their mean over the "
                        "imagined window, as the tracking terms do, so that a cost weighs against them as in the task's reward (default: "
                        "their sum over the window, 16 times that at the default horizon)")  # fmt: skip
    for action in parser._actions:
        if action.dest == "algo":
            action.required = False
    parser.set_defaults(**HAND_DEFAULTS)
    from ndm_gym import configs

    configs.add_config_arg(parser)
    try:  # --config: a named configuration's options first
        argv = configs.expand(sys.argv[1:] if argv is None else list(argv), "train_hand")
    except ValueError as e:
        parser.error(str(e))
    args = parser.parse_args(argv)
    if args.algo not in ("supertrack", "supermimic"):
        parser.error("hand training implements --algo supertrack and --algo supermimic")
    st_only = {"st_vel_terms": False, "st_obj_w": 1.0, "st_unit_scales": False, "st_task_weights": False, "st_cost_mean": False,
               **{k: parser.get_default(k) for k in ("st_reg", "st_imag_noise", "st_fail_w", "st_no_imag_r")}}  # fmt: skip
    sm_only = {k: parser.get_default(k) for k in ("gamma", "lam", "critic_epochs", "critic_minibatches",  # its critic and return
                                                  "sm_reuse_input")}  # fmt: skip
    if args.algo == "supermimic":
        for name, default in st_only.items():
            if getattr(args, name) != default:
                parser.error(f"--{name} is SuperTrack's option")
    else:
        for name, default in sm_only.items():
            if getattr(args, name) != default:
                parser.error(f"--{name} is SuperMimic's option here")
    if args.algo == "supertrack" and args.st_task_weights and (args.st_vel_terms or args.st_unit_scales):
        parser.error("--st_task_weights weighs the task's five tracked quantities: not with --st_vel_terms or --st_unit_scales")
    if args.st_cost_mean and not args.st_task_weights:  # the mean is the tracking terms' scale under the task's weights only
        parser.error("--st_cost_mean takes the tracking terms' scale from --st_task_weights: give both")
    if noise_free_on(args):
        try:
            check_noise_free(args)
        except ValueError as e:
            parser.error(str(e))
    for name in UNSUPPORTED:
        if getattr(args, name) != parser.get_default(name):
            parser.error(f"--{name} is an option of LAFAN1 training (ndm_gym.train) that hand training does not implement")
    try:
        check_hand_fast_args(args)
        check_hand_layout_args(args)
    except ValueError as e:
        parser.error(str(e))
    return args


def smoothing(args: argparse.Namespace) -> dict:
    """The task's target-rate weight from --target_rate_w (tasks.hand_tracking.RewardCfg; {}: off)."""
    if getattr(args, "target_rate_w", 0.0) < 0:
        raise ValueError(f"--target_rate_w >= 0, got {args.target_rate_w}")
    return {"w_target_rate": float(args.target_rate_w)} if getattr(args, "target_rate_w", 0.0) else {}


def build(clip: str, device: str, reward_std_scale: float = 1.0, smooth: dict | None = None):
    """The scene, kinematics and task of a clip; ``smooth``: the task's target-rate weight (``smoothing``)."""
    from ndm_gym.motion.sources.spider import load_reference, load_scene
    from ndm_gym.robots.hands import HandKinematics
    from ndm_gym.state import CONTROL_DT
    from ndm_gym.tasks.hand_tracking import HandTask, RewardCfg, build_reference

    model = load_scene(clip)
    kin = HandKinematics(model, device)
    ref = build_reference(load_reference(clip, model, CONTROL_DT), kin, device)
    cfg = RewardCfg().scaled(reward_std_scale)
    if smooth:
        cfg = dataclasses.replace(cfg, **smooth)
    return model, kin, HandTask(kin, ref, cfg)


def main() -> None:
    args = parse_args()

    import torch

    import ndm_gym.core.nets as nets
    from ndm_gym.algos import hand_fast
    from ndm_gym.algos.blinkmimic import PolicyLR
    from ndm_gym.algos.common import lr_at, set_lr
    from ndm_gym.algos.hand_algos import HAND_ALGOS, WINDOW_KEYS, replay_fields
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.core.normalizer import RunningNorm
    from ndm_gym.sim.rigid.hand_sim import HandSim
    from ndm_gym.tasks.hand_tracking import unflatten_state

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.elementwise_3x3 or args.combo_kernels:  # inductor's settings, before anything is compiled (ndm_gym.train's options)
        from ndm_gym.train import combo_kernels, elementwise_3x3_products

        if args.elementwise_3x3:
            elementwise_3x3_products()
        if args.combo_kernels:
            combo_kernels()
    if args.mix_order_reductions:  # inductor's settings too (algos.hand_fast)
        hand_fast.mix_order_reductions()
    if args.autotune_gemm:
        hand_fast.autotune_gemm()
    torch.manual_seed(args.seed)
    nets.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    RunningNorm.no_sync = args.no_sync  # --no_sync: the normalizers' freeze test on the device, their statistics written in place
    dev = DEVICE
    os.makedirs(args.log_dir, exist_ok=True)
    log_path, header = os.path.join(args.log_dir, "train_log.csv"), ",".join(LOG_COLUMNS)
    resume_ck = torch.load(args.resume, map_location=dev, weights_only=False) if args.resume else None
    if resume_ck is not None:
        hand_fast.check_resume(resume_ck["args"], args)
    if os.path.exists(log_path):
        if resume_ck is None:
            raise ValueError(f"{log_path} exists: continue that run with --resume (its last.pt) or use another --log_dir")
        with open(log_path) as f:
            if f.readline().strip() != header:
                raise ValueError(f"{log_path} has other columns than {header!r}; continue in another --log_dir")
    with open(os.path.join(args.log_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    smooth = smoothing(args)
    more = {"smooth": smooth} if smooth else {}  # passed only when on (the default call is build(clip, device, reward_std_scale))
    model, kin, task = build(args.clip, dev, args.reward_std_scale, **more)
    sim = HandSim(model, task, args.num_envs, dev, stagger=True)
    algo = HAND_ALGOS[args.algo](args, kin, task, dev)
    average = hand_fast.PolicyAverage(algo.pi, args.pi_ema) if args.pi_ema > 0 else None  # --pi_ema
    pi_lr = PolicyLR(args)  # --pi_lr_mult
    start_it, wall_offset = 0, 0.0
    if resume_ck is not None:
        algo.load_state_dict(resume_ck if average is None else average.resume(resume_ck))
        pi_lr.load_state_dict(resume_ck)
        start_it, wall_offset = resume_ck["iteration"], resume_ck["wall_time"]
        del resume_ck
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, fields=replay_fields(task), priorities=False)
    buffer.window_keys = WINDOW_KEYS
    if args.collect_graph or args.update_graphs:  # the graphs read the replay's write head and fill level on the device
        buffer.use_device_ptr(device_size=True)
    N = args.num_envs
    a_prev = torch.zeros(N, kin.num_joints, device=dev)
    ep_len = torch.zeros(N, device=dev)
    acc = {k: torch.zeros((), device=dev) for k in ("r", "steps", "done", "term", "ep_len", "object_err")}
    noise_free = hand_fast.NoiseFree(args, N, dev) if hand_fast.noise_free_on(args) else None  # --noise_free_frac

    @torch.no_grad()
    def collect():
        nonlocal a_prev
        s, f = sim.state(), sim.f.clone()
        S = unflatten_state(s)
        if noise_free is None:
            a = algo.act(S, a_prev, f, noise=args.action_noise)
        else:  # the default step's draws, times the multiplier per world
            a = algo.act(S, a_prev, f, noise=args.action_noise, z=noise_free.noise(a_prev))
        u = task.setpoint(a, f)
        s1, term, done = sim.step(u, reset=not args.reset_masked)
        if args.reset_masked:  # the ended worlds reset by masked writes, the draws made for all worlds
            sim.reset_masked(done)
        S1, f1 = unflatten_state(s1), task.ref.next_frame(f)
        fk1 = kin.forward(S1[0])
        algo.update_wm_norms(S, S1, u)
        buffer.add({"s": s, "s1": s1, "u": u, "a_prev": a_prev, "f": f, "done": done})
        ep_len.add_(1)
        acc["r"] += task.reward(S1, fk1, f1, a, a_prev).sum() / task.max_step_reward
        acc["object_err"] += task.errors(S1, fk1, f1)["object_pos"].sum()
        acc["steps"] += N
        acc["done"] += done.sum()
        acc["term"] += term.sum()
        acc["ep_len"] += ep_len[done].sum()
        ep_len[done] = 0
        a_prev = torch.where(done.unsqueeze(-1), torch.zeros_like(a), a)

    if args.no_sync:  # the same step without a host read; --collect_graph: as one CUDA graph (hand_fast.Collector)
        collect = hand_fast.Collector(sim, task, algo, buffer, args, noise_free=noise_free)
        acc = collect.acc
    # the iteration's updates; --update_graphs: each as a CUDA graph; --pi_ema: the average's step with the policy's
    wm_update, policy_update = hand_fast.update_functions(algo, buffer, args, average)
    timers = None
    if os.environ.get("HAND_PROFILE", "0") == "1":  # each part's time per call, the device synchronized around it, with every log row
        timers = collect, wm_update, policy_update = [hand_fast.Timed(f) for f in (collect, wm_update, policy_update)]
    split = None
    if args.layout != "1GPU":  # --layout: the iteration's steps on two or three GPUs at once, each on the others' previous results
        from ndm_gym.algos import hand_layout

        split, average = hand_layout.build(args, algo, buffer, lambda d: build(args.clip, d, args.reward_std_scale, **more)[1:])
        print(split.describe(), flush=True)
        algo = split.algo  # what the loop reads from here on, each from its owner (the collection step keeps the actor's agent);
        # the one-GPU updates above are not called

    def save_last(iteration: int):
        ck = {**algo.state_dict(), **pi_lr.state_dict(), "iteration": iteration, "wall_time": time.time() - t_start, "sim_steps": iteration * N,
              "args": vars(args)}  # fmt: skip
        if average is not None:  # --pi_ema: 'pi' is the average (the policy evaluated), 'pi_live' the trained policy
            ck = average.checkpoint(ck)
        if args.no_sync:  # the checkpoint's tensors to the host in one transfer per dtype, not one each
            ck = hand_fast.to_host(ck)
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)

    for _ in range(args.warmup_steps):
        collect()
    if split is not None:  # --layout: the updates on their devices, from the warm-up's replay
        wm_update, policy_update = hand_layout.update_functions(split, average)
    exchange = split.exchange if split is not None else None
    log_f = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        log_f.write(header + "\n")
    t_log = time.time()
    t_start = t_log - wall_offset
    agg = {k: [] for k in ("wm_loss", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival")}
    it = start_it
    phases = None
    if args.phase_times:  # each phase's time per iteration, the device synchronized at every boundary (hand_fast.PhaseTimes)
        if split is None:
            phases = hand_fast.PhaseTimes(args, algo, dev, resumed=bool(args.resume))
        else:  # every device of the layout synchronized, the exchange timed apart
            phases = hand_fast.PhaseTimes(args, split.learner, dev, resumed=bool(args.resume), devices=split.devices)
            exchange = phases.timed("exchange", exchange)
        collect, wm_update, policy_update = [phases.timed(k, f) for k, f in (("collect", collect), ("wm", wm_update), ("policy", policy_update))]
    for it in range(start_it + 1, args.iterations + 1):
        lr = lr_at(it, args.lr, args.lr_decay_iters)
        for opt in algo.optimizers:
            set_lr(opt, lr)
        if pi_lr.on:  # --pi_lr_mult
            set_lr(algo.opt_pi, lr * pi_lr.at(it - 1))
        collect()
        agg["wm_loss"].append(wm_update())
        if it > args.wm_only_iters and (split is None or split.ready):  # --layout: from the learner's first batch on
            for k, x in zip(("pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival"), policy_update(), strict=True):
                agg[k].append(x)
        if exchange is not None:  # --layout: the next batch drawn; batch, world model, normalizers and policy cross the devices
            exchange()
        if it % args.log_every == 0:
            nan = torch.full((), float("nan"), device=dev)
            vals = torch.stack([*(torch.stack(agg[k]).mean().to(dev) if agg[k] else nan for k in agg), acc["done"], acc["r"] / acc["steps"],
                                acc["object_err"] / acc["steps"], acc["ep_len"], acc["term"]]).tolist()  # fmt: skip
            # (the row's values above in one read of the device)
            means, (n_done, sim_r, object_err, ep_sum, n_term) = vals[: len(agg)], vals[len(agg) :]
            done, now = max(n_done, 1.0), time.time()
            row = [it, (now - t_start) / 3600, it * N, *means, sim_r, 1000 * object_err, ep_sum / done, n_term / done,
                   args.log_every / (now - t_log), lr]  # fmt: skip
            log_f.write(",".join(f"{x:.6g}" for x in row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={x:.4g}" for k, x in zip(LOG_COLUMNS, row, strict=True)), flush=True)
            if timers is not None:
                print("[prof] collect {:.1f} ms | model {:.1f} ms | policy {:.1f} ms".format(*(t.take() for t in timers)), flush=True)
            msg = pi_lr.observe(it, row[LOG_COLUMNS.index("sim_r")])  # --lr_decay_ret's trigger
            if msg:
                print(msg, flush=True)
            t_log = now
            for xs in agg.values():
                xs.clear()
            for x in acc.values():
                x.zero_()
            if phases is not None:  # --phase_times: the row's time
                phases.lap("log")
        if it % args.ckpt_every == 0:
            save_last(it)
            if phases is not None:
                phases.lap("ckpt")
        if phases is not None:  # the iteration's end: the rest of its time is the host's; a row of phase_times.csv with a log row
            phases.end(it)
        if args.max_hours is not None and time.time() - t_start > args.max_hours * 3600:
            break
    save_last(it)
    if phases is not None:  # the summary: each phase's mean over iterations 1,001 to 3,000 (a shorter or resumed run: its second half)
        print(phases.finish(), flush=True)


if __name__ == "__main__":
    main()
