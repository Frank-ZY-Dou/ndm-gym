"""Training loop for tool use with the KUKA arm and the Sharpa hand on a DexToolBench task (docs/tasks/sharpa_tool.md):
collect in SharpaSim -> fit the world model on replay windows -> policy update through imagined rollouts
(ndm_gym.algos.sharpa_algos). The loop, the schedule and the systems options are robomimic training's (ndm_gym.train_robomimic)
with the defaults of SHARPA_DEFAULTS; ndm_gym.train's arguments that this training does not implement are refused unless
left at their defaults (train_hand.UNSUPPORTED), and so are hand_fast's options that it does not implement (NOT_HERE).

The task is SimToolReal's (tasks.sharpa_tool): its reward, its goal advance after ``success_steps`` steps near the goal,
and its tolerance curriculum: the goal tolerance starts at ``--tolerance`` (0.075 m) and is multiplied by
``--tol_increment`` (0.9), down to ``--target_tolerance`` (0.01 m), whenever ``--tol_interval`` iterations have passed
since the last change and the worlds' last ended episodes reached ``--tol_threshold`` goals on average (SimToolReal's
TerminationCfg). The scene is ``benchmarks/sharpa_tool_use/build_scene.py``'s: by default the strike table for
``swing_down`` (the nail under the strikes) and the table without the nail for ``swing_side``.

An iteration is one control step of every world, ``--wm_batches`` world-model steps and, after ``--wm_only_iters``, one
policy (and critic) update. Writes ``train_log.csv``, ``args.json`` and ``last.pt`` to ``--log_dir`` (``--ckpt_keep``:
also ``ckpt_<iteration>.pt`` at every ``--ckpt_every``). ``--resume`` continues from a run's ``last.pt``; the replay is
not saved, so every start, a resume too, refills it with ``--warmup_steps`` control steps before its first iteration.

The interaction count (``sim_steps``, logged and saved in every checkpoint) is every control step of every world: the
iterations' and every start's warmup, carried across ``--resume``. SimToolReal's training (rl_games) counts its frames
the same way, every step of every environment, carried in its checkpoints (``frame``), so the conditions' budgets are
measured alike (benchmarks/sharpa_tool_use/README.md, "Conditions").

Run: ``python -m ndm_gym.train_sharpa --tool claw_hammer --task swing_down --log_dir logs/<run>``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from ndm_gym.train import add_train_args

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS, TASKS = ("claw_hammer", "mallet_hammer"), ("swing_down", "swing_side")
LOG_COLUMNS = ("iteration", "wall_h", "sim_steps", "wm_loss", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival", "sim_r",
               "goal_frac", "lifted_frac", "ep_len", "term_frac", "goals_per_kstep", "nail_steps", "struck_per_kstep", "imp_recall", "imp_false_pos",
               "imp_err_jmin", "tol", "it_per_s", "lr")  # fmt: skip
INT_COLUMNS = ("iteration", "sim_steps")  # written whole: a count of 82,051,072 is not 8.20511e+07


def check_resume(ck: dict, args) -> None:
    """Refuse to resume from the checkpoint ``ck`` with ``args`` when its sim_steps predate counting every warmup (how many
    warmups it left out is unknown if it was resumed before), or when an option of RESUME_MATCH differs."""
    if not ck.get("sim_steps_with_warmup", False):
        raise ValueError("--resume: the checkpoint predates counting every warmup in sim_steps, which cannot be recovered "
                         "if it was resumed before; start a new run")  # fmt: skip
    for k in RESUME_MATCH:
        ran = ck["args"][k] if k in ck["args"] else RESUME_ADDED[k]
        if ran != getattr(args, k):
            raise ValueError(f"--resume: --{k} must match the checkpoint's run ({ran!r})")


def log_line(row) -> str:
    """A train_log.csv row: the counts as integers, the rest to six significant digits."""
    return ",".join(f"{int(x):d}" if k in INT_COLUMNS else f"{x:.6g}" for k, x in zip(LOG_COLUMNS, row, strict=True))


# ndm_gym.train's defaults that this training replaces
SHARPA_DEFAULTS = {"algo": "supermimic", "num_envs": 4096, "iterations": 20_000, "lr_decay_iters": 20_000, "buffer_steps": 256,
                   "warmup_steps": 32, "wm_only_iters": 300, "horizon": 16, "goal_frames": 3, "wm_hidden": [1024, 1024, 1024],
                   "wm_batches": 4, "amp": "none"}  # fmt: skip
RESUME_MATCH = ("algo", "tool", "task", "strike", "fused_adam", "update_graphs", "pi_opt", "wm_opt", "pi_ema", "arm_moving_average")
RESUME_ADDED = {"strike": False}  # RESUME_MATCH's options added after the first runs: a checkpoint without one ran at this
# hand_fast's options this training does not implement: hand training's own (train_robomimic.HAND_ONLY) and the collection's
# (its simulator steps with masked resets and a synchronization around the physics)
NOT_HERE = ("compile_updates", "compile_collect", "compile_rollout", "sm_reuse_input", "st_no_imag_r", "wm_palm_fk", "phase_times",
            "no_sync", "collect_graph", "compile_eager", "reset_masked")  # fmt: skip


def default_scene(tool: str, task: str) -> str:
    table = "strike_table" if task == "swing_down" else "plain_table"
    return os.path.join(REPO, "data", "sharpa_tool_use", f"{tool}_{table}.xml")


def default_goals(tool: str, task: str) -> str:
    return os.path.join(REPO, "data", "simtoolreal", "dextoolbench", "trajectories", "hammer", tool, f"{task}.json")


def parse_args(argv: list[str] | None = None):
    from ndm_gym.algos.hand_fast import add_hand_fast_args, check_hand_fast_args
    from ndm_gym.train_hand import UNSUPPORTED

    parser = argparse.ArgumentParser()
    add_train_args(parser)
    add_hand_fast_args(parser)  # the systems options
    parser.add_argument("--tool", type=str, required=True, choices=TOOLS)
    parser.add_argument("--task", type=str, required=True, choices=TASKS)
    parser.add_argument("--scene", type=str, default=None,
                        help="build_scene.py's MJCF (default: data/sharpa_tool_use/<tool>_strike_table.xml for swing_down, "
                        "<tool>_plain_table.xml for swing_side)")  # fmt: skip
    parser.add_argument(
        "--goals",
        type=str,
        default=None,
        help="the DexToolBench task's JSON (default: data/simtoolreal/dextoolbench/trajectories/hammer/<tool>/<task>.json)",
    )
    parser.add_argument("--strike", action="store_true",
                        help="the strike's rule, goal gate and terms (swing_down on the strike table; ToolTask's StrikeSpec), "
                        "with ImpulseModel's impulse in imagination")  # fmt: skip
    parser.add_argument("--goal_timeout", type=int, default=600, help="control steps without reaching a goal that end an episode (10 s)")
    parser.add_argument("--z_offset", type=float, default=0.03, help="the tool's start above the task's start pose (m)")
    parser.add_argument("--xy_noise", type=float, default=0.1, help="the tool's start shift in x and y, uniform (m; SimToolReal's 0.1)")
    parser.add_argument("--z_noise", type=float, default=0.02, help="the tool's start raised by up to this, uniform (m; SimToolReal's)")
    parser.add_argument("--arm_noise", type=float, default=0.1, help="the arm joints' start shift, uniform (rad; SimToolReal's)")
    parser.add_argument("--hand_noise", type=float, default=0.1, help="the hand joints' start shift, uniform (rad; SimToolReal's)")
    parser.add_argument("--arm_moving_average", type=float, default=1.0, help="SimToolReal's arm moving average (its default 0.1)")
    parser.add_argument("--tolerance", type=float, default=0.075, help="the goal tolerance at the start (m, times 1.5 on the keypoints)")
    parser.add_argument("--target_tolerance", type=float, default=0.01, help="the curriculum's floor (m)")
    parser.add_argument("--tol_increment", type=float, default=0.9)
    parser.add_argument("--tol_interval", type=int, default=3000, help="iterations between the curriculum's changes")
    parser.add_argument("--tol_threshold", type=float, default=3.0, help="the mean goals of the last episodes that lower the tolerance")
    parser.add_argument("--nconmax", type=int, default=128, help="MuJoCo-Warp's contacts per world")
    parser.add_argument("--njmax", type=int, default=1024, help="MuJoCo-Warp's constraint rows per world")
    parser.add_argument("--ckpt_keep", action="store_true", help="also keep ckpt_<iteration>.pt at every --ckpt_every (the policy and its arguments)")
    for action in parser._actions:
        if action.dest == "algo":
            action.required = False
    parser.set_defaults(**SHARPA_DEFAULTS)
    from ndm_gym import configs

    configs.add_config_arg(parser)
    try:  # --config: a named configuration's options first
        argv = configs.expand(sys.argv[1:] if argv is None else list(argv), "train_sharpa")
    except ValueError as e:
        parser.error(str(e))
    args = parser.parse_args(argv)
    if args.algo not in ("supertrack", "supermimic"):
        parser.error("Sharpa tool-use training implements --algo supertrack and --algo supermimic")
    st_only = {k: parser.get_default(k) for k in ("st_reg", "st_imag_noise", "st_fail_w")}
    sm_only = {k: parser.get_default(k) for k in ("bptt_decay", "gamma", "lam", "critic_epochs", "critic_minibatches")}
    for name, default in (st_only if args.algo == "supermimic" else sm_only).items():
        if getattr(args, name) != default:
            parser.error(f"--{name} is {'SuperTrack' if args.algo == 'supermimic' else 'SuperMimic'}'s option here")
    for name in UNSUPPORTED:
        if getattr(args, name) != parser.get_default(name):
            parser.error(f"--{name} is an option of LAFAN1 training (ndm_gym.train) that Sharpa tool-use training does not implement")
    for name in NOT_HERE:
        if getattr(args, name) != parser.get_default(name):
            parser.error(f"--{name} is a systems option (ndm_gym.algos.hand_fast) that Sharpa tool-use training does not implement")
    if args.reward_std_scale != 1.0:
        parser.error("--reward_std_scale: SimToolReal's reward has no kernel widths")
    if args.goal_timeout < 2 or not 0 < args.arm_moving_average <= 1:
        parser.error("--goal_timeout >= 2, --arm_moving_average in (0, 1]")
    if not 0 < args.target_tolerance <= args.tolerance or not 0 < args.tol_increment <= 1 or args.tol_interval < 1:
        parser.error("0 < --target_tolerance <= --tolerance, 0 < --tol_increment <= 1, --tol_interval >= 1")
    if min(args.z_offset, args.xy_noise, args.z_noise, args.arm_noise, args.hand_noise) < 0:
        parser.error("the start's offsets and noise are >= 0")
    try:
        check_hand_fast_args(args)
    except ValueError as e:
        parser.error(str(e))
    args.scene = args.scene or default_scene(args.tool, args.task)
    args.goals = args.goals or default_goals(args.tool, args.task)
    return args


def build(scene_path: str, goals_path: str, device: str, arm_moving_average: float = 1.0, tolerance: float = 0.075, success_steps: int = 10,
          strike: bool = False, strike_scene: str | None = None, strike_gate: bool = True):  # fmt: skip
    """The compiled scene, its task (tasks.sharpa_tool.ToolTask) and the task's start pose. ``strike``: with the strike
    (a StrikeSpec from the nail and the strike goals of ``strike_scene``, by default the scene; J_min the tool's mass times
    J_MIN_SPEED); ``strike_gate``: ToolCfg's."""
    import mujoco

    from ndm_gym.robots.sharpa_scene import J_MIN_SPEED, SharpaScene, load_goals, nail_top, striking_point
    from ndm_gym.tasks.sharpa_tool import StrikeSpec, ToolCfg, ToolKinematics, ToolTask
    from ndm_gym.worldmodels.mjcf import MjcfLayout

    model = mujoco.MjModel.from_xml_path(scene_path)
    scene = SharpaScene.from_model(model)
    start, goals = load_goals(goals_path)
    kin = ToolKinematics(MjcfLayout.from_model(model), (scene.palm_body, *scene.tip_bodies)).to(device)
    cfg = ToolCfg(arm_moving_average=float(arm_moving_average), success_steps=int(success_steps), strike_gate=bool(strike_gate))
    spec = None
    if strike:
        sm = model if strike_scene is None else mujoco.MjModel.from_xml_path(strike_scene)
        ss = SharpaScene.from_model(sm)
        spec = StrikeSpec(tuple(float(x) for x in striking_point(sm, ss, goals)), tuple(float(x) for x in nail_top(sm, ss)),
                          tuple(ss.strike_goals), ss.tool_mass * J_MIN_SPEED)  # fmt: skip
    return model, ToolTask(scene, kin, goals, cfg, tolerance=tolerance, device=device, strike=spec), start


def main(argv: list[str] | None = None):
    args = parse_args(argv)

    import torch

    import ndm_gym.core.nets as nets
    from ndm_gym.algos import hand_fast
    from ndm_gym.algos.blinkmimic import PolicyLR
    from ndm_gym.algos.common import lr_at, set_lr
    from ndm_gym.algos.sharpa_algos import ACC_KEYS, SHARPA_ALGOS, WINDOW_KEYS, collect_step, replay_fields
    from ndm_gym.buffer import ReplayBuffer
    from ndm_gym.sim.rigid.sharpa_sim import SharpaSim

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.elementwise_3x3 or args.combo_kernels:  # inductor's settings, before anything is compiled (as train_hand)
        from ndm_gym.train import combo_kernels, elementwise_3x3_products

        if args.elementwise_3x3:
            elementwise_3x3_products()
        if args.combo_kernels:
            combo_kernels()
    if args.mix_order_reductions:
        hand_fast.mix_order_reductions()
    if args.autotune_gemm:
        hand_fast.autotune_gemm()
    torch.manual_seed(args.seed)
    nets.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    dev = "cuda:0"
    os.makedirs(args.log_dir, exist_ok=True)
    log_path, header = os.path.join(args.log_dir, "train_log.csv"), ",".join(LOG_COLUMNS)
    resume_ck = torch.load(args.resume, map_location=dev, weights_only=False) if args.resume else None
    if resume_ck is not None:
        check_resume(resume_ck, args)
    if os.path.exists(log_path):
        if resume_ck is None:
            raise ValueError(f"{log_path} exists: continue that run with --resume (its last.pt) or use another --log_dir")
        with open(log_path) as f:
            if f.readline().strip() != header:
                raise ValueError(f"{log_path} has other columns than {header!r}; continue in another --log_dir")
    with open(os.path.join(args.log_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    model, task, start = build(args.scene, args.goals, dev, args.arm_moving_average, args.tolerance, strike=args.strike)
    sim = SharpaSim(model, task, start, args.num_envs, dev, nconmax=args.nconmax, njmax=args.njmax, goal_timeout=args.goal_timeout,
                    z_offset=args.z_offset, xy_noise=args.xy_noise, z_noise=args.z_noise, arm_noise=args.arm_noise,
                    hand_noise=args.hand_noise, stagger=True)  # fmt: skip
    algo = SHARPA_ALGOS[args.algo](args, model, task, dev, substeps=sim.substeps)
    average = hand_fast.PolicyAverage(algo.pi, args.pi_ema) if args.pi_ema > 0 else None  # --pi_ema
    pi_lr = PolicyLR(args)  # --pi_lr_mult
    start_it, wall_offset, tol_changed, tol = 0, 0.0, 0, args.tolerance  # tol: the task's tolerance (task.tol) on the host
    N = args.num_envs
    sim_steps = 0  # every control step of every world, warmups included (the module's docstring)
    if resume_ck is not None:
        algo.load_state_dict(resume_ck if average is None else average.resume(resume_ck))
        pi_lr.load_state_dict(resume_ck)
        start_it, wall_offset = resume_ck["iteration"], resume_ck["wall_time"]
        tol = resume_ck["tol"]
        task.tol.fill_(tol)
        tol_changed = resume_ck["tol_changed"]
        sim_steps = resume_ck["sim_steps"]
        del resume_ck
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, fields=replay_fields(task), priorities=False)
    buffer.window_keys = WINDOW_KEYS
    if args.update_graphs:  # the graphs read the replay's write head and fill level on the device
        buffer.use_device_ptr(device_size=True)
    acc = {k: torch.zeros((), device=dev) for k in ACC_KEYS}
    last_goals = torch.zeros(N, dtype=torch.long, device=dev)

    def collect():
        nonlocal sim_steps
        collect_step(sim, task, algo, buffer, args, acc, last_goals)
        sim_steps += N

    wm_update, policy_update = hand_fast.update_functions(algo, buffer, args, average)

    def save(iteration: int, keep: bool = False):
        ck = {**algo.state_dict(), **pi_lr.state_dict(), "iteration": iteration, "wall_time": time.time() - t_start, "sim_steps": sim_steps,
              "sim_steps_with_warmup": True, "tol": tol, "tol_changed": tol_changed, "args": vars(args)}  # fmt: skip
        if average is not None:  # --pi_ema: 'pi' is the average (the policy evaluated), 'pi_live' the trained policy
            ck = average.checkpoint(ck)
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        if keep:  # what evaluate_sharpa reads of a checkpoint
            torch.save(
                {k: ck[k] for k in ("pi", "wm", "iteration", "wall_time", "sim_steps", "tol", "args")},
                os.path.join(args.log_dir, f"ckpt_{iteration:06d}.pt"),
            )

    for _ in range(args.warmup_steps):
        collect()
    log_f = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        log_f.write(header + "\n")
    t_log = time.time()
    t_start = t_log - wall_offset
    agg = {k: [] for k in ("wm_loss", "pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival")}
    it = start_it
    for it in range(start_it + 1, args.iterations + 1):
        lr = lr_at(it, args.lr, args.lr_decay_iters)
        for opt in algo.optimizers:
            set_lr(opt, lr)
        if pi_lr.on:  # --pi_lr_mult
            set_lr(algo.opt_pi, lr * pi_lr.at(it - 1))
        collect()
        agg["wm_loss"].append(wm_update())
        if it > args.wm_only_iters:
            for k, x in zip(("pi_loss", "v_loss", "imag_r", "pi_gradnorm", "imag_survival"), policy_update(), strict=True):
                agg[k].append(x)
        if it - tol_changed >= args.tol_interval and tol > args.target_tolerance:  # SimToolReal's tolerance curriculum
            if last_goals.float().mean().item() >= args.tol_threshold:
                tol = max(tol * args.tol_increment, args.target_tolerance)
                task.tol.fill_(tol)
                tol_changed = it
                print(f"[curriculum] iteration {it}: the goal tolerance is {tol:.4f} m", flush=True)
        if it % args.log_every == 0:
            nan = torch.full((), float("nan"), device=dev)
            vals = torch.stack([*(torch.stack(agg[k]).mean() if agg[k] else nan for k in agg), *(acc[k] for k in ACC_KEYS)]).tolist()
            means, a = vals[: len(agg)], dict(zip(ACC_KEYS, vals[len(agg) :], strict=True))
            done, now = max(a["done"], 1.0), time.time()
            row = [it, (now - t_start) / 3600, sim_steps, *means, a["r"] / a["steps"], a["ep_goals"] / done, a["ep_lifted"] / done,
                   a["ep_len"] / done, a["term"] / done, 1000 * a["reached"] / a["steps"], a["hit_steps"] / a["steps"], tol,
                   args.log_every / (now - t_log), lr]  # fmt: skip
            row[LOG_COLUMNS.index("struck_per_kstep") : LOG_COLUMNS.index("struck_per_kstep")] = [
                1000 * a["struck"] / a["steps"],
                *algo.imp_stats.tolist(),
            ]
            log_f.write(log_line(row) + "\n")
            log_f.flush()
            print(" ".join(f"{k}={x:.4g}" for k, x in zip(LOG_COLUMNS, row, strict=True)), flush=True)
            if sim.contact_overflow():
                print(f"[warning] the contact list is full ({sim.naconmax}): raise --nconmax", flush=True)
            msg = pi_lr.observe(it, row[LOG_COLUMNS.index("sim_r")])  # --lr_decay_ret's trigger
            if msg:
                print(msg, flush=True)
            t_log = now
            for xs in agg.values():
                xs.clear()
            for x in acc.values():
                x.zero_()
        if it % args.ckpt_every == 0:
            save(it, keep=args.ckpt_keep)
        if args.max_hours is not None and time.time() - t_start > args.max_hours * 3600:
            break
    save(it)


if __name__ == "__main__":
    main()
