"""Wuji-MJLab scene and collector. Import the optional simulator only when used."""

import copy
import dataclasses
from pathlib import Path

import torch

from ..tasks.wuji_pen_spin import GROUP, JOINTS, digest, features, reference_commands, residual
from ..worldmodels.mjcf import MjcfLayout


def make_env(recipe, worlds, device, training, *, replay=False):
    from mjlab.envs import ManagerBasedRlEnv
    from wuji_mjlab.tasks.pen_spin.config.wuji_hand2.env_cfgs import wuji_hand2_pen_spin_env_cfg

    cfg = wuji_hand2_pen_spin_env_cfg(play=True)
    cfg.scene.num_envs = worlds
    cfg.seed = 40703
    cfg.auto_reset = training and not replay
    motion = cfg.commands["motion"]
    motion.debug_vis = False
    motion.recipe_path = str(recipe)
    if training:
        motion.trajectory_sampling_mode = "adaptive"
        motion.adaptive_sampling_uniform_mix = 1.0
        motion.first_frame_hold_prob = 0.15
        native = wuji_hand2_pen_spin_env_cfg(play=False)
        if replay:
            motion.adaptive_sampling_uniform_mix = native.commands["motion"].adaptive_sampling_uniform_mix
            motion.first_frame_hold_s = native.commands["motion"].first_frame_hold_s
        limits = native.terminations
        for key in ("object_position_error", "object_orientation_error"):
            cfg.terminations[key] = limits[key]
    return ManagerBasedRlEnv(cfg, device=device)


def add_scene_args(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scene", type=Path, help="Exported scene directory (default data/wuji_pen_spin/scene)")
    source.add_argument("--assets", type=Path, help="Use the original Wuji-MJLab environment and raw assets")


def create_env(args, worlds, device, training):
    if args.assets is not None:
        return make_env(verify_assets(args.assets), worlds, device, training, replay=training)
    from .wuji_pen_spin_warp import PenCollector

    return PenCollector(args.scene or Path("data/wuji_pen_spin/scene"), worlds, device, training)


def fixed_layout(env):
    if hasattr(env, "motion"):
        return pen_layout(env.model, JOINTS, 0.02)
    motion = env.command_manager.get_term("motion")
    if motion.cfg.fixed_wrist_pose_w is None:
        raise ValueError("Expected a fixed wrist")
    return pen_layout(env.sim.mj_model, motion.joint_names, env.step_dt)


def pen_layout(source, joints, dt):
    # Wrist mocap is constant in play. Derive only the joint/servo layout from
    # a copy with a fixed mount. The simulator's model is left intact.
    model = copy.copy(source)
    names = [model.joint(i).name for i in range(model.njnt)]
    if names != ["object/cube_freejoint", *("robot/" + n for n in joints)] or list(model.actuator_trnid[:, 0]) != list(range(1, 21)):
        raise ValueError("Unexpected pen joint or actuator layout")
    if tuple(joints) != JOINTS:
        raise ValueError("Unexpected Wuji joint order")
    if abs(dt - 0.02) > 1e-9 or model.nmocap != 1:
        raise ValueError("Expected a fixed wrist and 50 Hz commands")
    model.body_mocapid[:] = -1
    return dataclasses.replace(MjcfLayout.from_model(model), dt=dt)


def physical_state(env):
    if hasattr(env, "motion"):
        return env.state()
    from mjlab.utils.lab_api.math import quat_apply_inverse
    from wuji_mjlab.tasks.pen_spin.mdp.observations import object_pose_wrist_local

    # MuJoCo uses world linear and body angular velocity for a free joint.
    velocity = env.sim.data.qvel
    wrist = env.scene["robot"].data.root_link_quat_w
    v = torch.cat((quat_apply_inverse(wrist, velocity[:, :3]), velocity[:, 3:]), -1)
    q = torch.cat((object_pose_wrist_local(env), env.sim.data.qpos[:, 7:]), -1)
    return q, v


@torch.no_grad()
def collect(env, agent, obs, replay, tables, rng, steps):
    native = hasattr(env, "motion")
    motion = env.motion if native else env.command_manager.get_term("motion")
    action = None if native else env.action_manager.get_term("joint_pos")
    errors, resets = [], []
    for _ in range(steps):
        q, v = physical_state(env)
        ema, prev = (env.ema.clone(), env.previous.clone()) if native else (action._processed_actions.clone(), action._raw_actions.clone())
        step, start, end = motion.time_steps.clone(), motion.trajectory_starts, motion.trajectory_ends
        command = reference_commands(tables[0], start, end, step, agent.lookahead)
        x = torch.cat((obs["policy"], command[:, 89:]), -1) if agent.lookahead else obs["policy"]
        errors.append((features(q, v, command, prev) - x).abs().amax())
        raw = agent.pi.from_input(x) + agent.args.action_noise * torch.randn(prev.shape, device=agent.dev, generator=rng)
        ctrl = command[:, :20] + residual(ema, raw)
        obs, _, term, timeout, _ = env.step(raw)
        q1, v1 = physical_state(env)
        errors.append((ctrl - (env.ctrl if native else action._targets)).abs().amax())
        done = term | timeout
        valid = torch.isfinite(torch.cat((q, v, ctrl, q1, v1), -1)).all(-1)
        errors.append((~valid).float().amax())
        replay.add(
            dict(q=q, v=v, q1=q1, v1=v1, ctrl=ctrl, ema=ema, prev=prev, step=step, start=start, end=end, done=done, terminated=term, valid=valid)
        )
        train = slice(replay.train_end)
        agent.wm.update_norms(q[train], v[train], ctrl[train], q1[train], v1[train])
        agent.pi.norm.update(features(q, v, command, prev))
        ids = done.nonzero().flatten()
        resets.append(len(ids))
        if len(ids):
            obs, _ = env.reset(env_ids=ids)
    error = float(torch.stack(errors).amax())
    if not error < 1e-5:
        raise ValueError(f"Invalid transition or observation/target mismatch {error}")
    return obs, sum(resets)


REVISION = "26b99c6338641e8edc17caf87922e6e1767121fa"
RELEASE = "wuji-mjlab-v2026.9.27-assets"
INDEX_SHA256 = "2c3e081f62ee8939ad6770000bb32e126d1385400acd30e2b1a5edbb34ec0733"
RECIPE_SHA256 = "ae10e8a860cbfa941e64ede9df4327863d1123af461b0b08b2edc38486a5116a"


def verify_assets(root):
    """Reject mismatched simulator code, a stale catalog link or changed motion files."""
    import importlib.util
    import json
    import subprocess

    source = root / "wuji-mjlab"
    package = source / "src/wuji_mjlab"
    catalog = root / RELEASE / "pen_spin/data"
    clips = catalog / "rawdata/clips" / GROUP
    recipe = catalog / "recipe" / (GROUP + ".json")
    if not recipe.is_file() or not (source / ".git").exists():
        raise FileNotFoundError("Prepare Wuji assets with bash benchmarks/wuji_pen_spin/setup.sh")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Expected an unmodified Wuji-MJLab v2026.9.27 checkout")
    spec = importlib.util.find_spec("wuji_mjlab")
    if spec is None or not spec.origin or Path(spec.origin).resolve().parent != package.resolve():
        raise ImportError(f"Put {source / 'src'} first on PYTHONPATH")
    if not (package / "tasks/pen_spin/data/rawdata").samefile(catalog / "rawdata"):
        raise ValueError("The installed Wuji catalog differs from --assets")
    index = clips / "index.json"
    if digest(recipe) != RECIPE_SHA256 or digest(index) != INDEX_SHA256:
        raise ValueError("Unexpected Wuji motion recipe or index")
    for clip in json.loads(index.read_text())["clips"]:
        if digest(clips / clip["file"]) != clip["sha256"]:
            raise ValueError(f"Motion checksum mismatch for {clip['file']}")
    return recipe.resolve()
