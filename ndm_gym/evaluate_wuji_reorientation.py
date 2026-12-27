"""Score Wuji Hand 2 cube reorientation with the official CPU evaluator or the NDM Gym Warp collector."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .algos.wuji_reorientation_algos import ALGO, LEGACY_HORIZONS, NATIVE_FORMAT, WujiHandSuperMimic, load_checkpoint
from .tasks.wuji_reorientation import TASK
from .tasks.wuji_reorientation_reference import REVISION, check_file, digest, verify_reference


def _read_checkpoint(checkpoint, sha256, manifest):
    check_file(checkpoint, sha256)
    state = load_checkpoint(checkpoint)
    if manifest is not None:
        metadata = {key: state.get(key) for key in ("format_version", "iteration", "sim_steps")}
        config = state["config"]
        for key in ("task", "algo", "horizon", "seed", "scene_sha256", "wuji_revision"):
            metadata[key] = config.get(key)
        for key, value in metadata.items():
            if key in manifest and manifest[key] != value:
                raise ValueError(f"Checkpoint {key} does not match run manifest")
    return state


def export(checkpoint, out, sha256, *, manifest=None):
    state = _read_checkpoint(checkpoint, sha256, manifest)
    actor = WujiHandSuperMimic.actor_from_checkpoint(state)
    policy = torch.jit.trace(actor, torch.zeros(1, 207))
    out.mkdir(parents=True, exist_ok=False)
    path = out / "policy.pt"
    policy.save(str(path))
    meta = {key: state[key] for key in ("format_version", "config", "iteration", "sim_steps", "wall_seconds")}
    meta.update(source_sha256=sha256, policy_sha256=digest(path))
    (out / "source.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


def export_onnx(policy, out):
    import onnxruntime as ort

    actor = torch.jit.load(str(policy), map_location="cpu").eval()
    x = torch.linspace(-1., 1., 207)[None]
    out.mkdir(parents=True, exist_ok=False)
    model = out / "policy.onnx"
    torch.onnx.export(actor, x, model, input_names=["obs"], output_names=["action"], opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"obs": x.numpy()})[0]
    np.testing.assert_allclose(actual, actor(x).detach().numpy(), rtol=1e-4, atol=1e-4)
    config = dict(history_len=3, action_scale=.5, ema_alpha=.3, warmup_time_s=.4, ctrl_dt=.02, sim_dt=.01,
                  actor_sha256=digest(policy))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return model


def evaluate(policy, seed, trials, output):
    verify_reference()
    from wuji_mjlab.tasks.reorient.tooling.eval_core import EvalConfig, run_eval

    if trials < 1:
        raise ValueError("At least one native trial is required")
    policy = policy.resolve(strict=True)
    config_sha = digest(policy.with_name("config.json"))
    np.random.seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "result.json"
    result = run_eval(EvalConfig(onnx_path=policy, num_trials=trials, hand="hand2", no_viewer=True, json_output=path))
    payload = result.to_json()
    payload.update(seed=seed, revision=REVISION, config_sha256=config_sha, policy_sha256=digest(policy))
    if len(result.trials) != trials:
        raise RuntimeError(f"Native evaluator completed {len(result.trials)} of {trials} trials")
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="run directory containing ndm_run.json")
    source.add_argument("--checkpoint", type=Path, help="individual NDM Gym Wuji hand checkpoint")
    p.add_argument("--sha256", help="required with --checkpoint, read from the manifest with --run")
    p.add_argument("--out", type=Path, required=True, help="new directory for the policy and results")
    p.add_argument("--backend", choices=("official", "ndm"), default="official")
    p.add_argument("--scene", type=Path, help="NDM Gym exported scene (default data/wuji_reorientation/scene)")
    p.add_argument("--num-envs", type=int, default=1, help="parallel worlds per seed on the ndm backend")
    p.add_argument("--seeds", type=int, nargs="+", default=[43100, 43200], help="one independent run per seed")
    p.add_argument("--trials", type=int, default=100, help="successive targets per world and seed")
    args = p.parse_args(argv)
    if (args.checkpoint is None) != (args.sha256 is None):
        p.error("supply --checkpoint and --sha256 together, or just --run")
    if args.num_envs < 1 or (args.backend == "official" and (args.scene is not None or args.num_envs != 1)):
        p.error("expected positive --num-envs and --backend ndm for scene selection or parallel worlds")
    if args.trials < 1 or len(set(args.seeds)) != len(args.seeds) or any(not 0 <= i < 2**32 for i in args.seeds):
        p.error("expected positive --trials and distinct uint32 --seeds")
    return args


def outcome_counts(trials):
    counts = dict(success=0, drop=0, timeout=0)
    for trial in trials:
        status = trial["status"]
        if status not in counts:
            raise ValueError(f"Unknown Wuji outcome {status}")
        counts[status] += 1
    return counts


def summarize_worlds(events, before, after, trials):
    """First N completed trials per world. A fast world never contributes more trials."""
    rows = []
    for w in range(events.shape[1]):
        ends = np.flatnonzero(events[:, w])[:trials]
        if len(ends) < trials:
            raise RuntimeError(f"World {w} has an incomplete sequence")
        start = 0
        for number, end in enumerate(ends.tolist(), 1):
            angles = after[start:end + 1, w]
            initial = before[start, w]
            if not np.isfinite(initial) or not np.isfinite(angles).all():
                raise ValueError("Nonfinite orientation error")
            steps = end + 1 - start
            status = {1: "success", 2: "drop", 3: "timeout"}[int(events[end, w])]
            rows.append(dict(world=w, trial=number, status=status, steps=steps, seconds=.02 * steps,
                             initial_deg=float(initial), min_deg=float(angles.min()), final_deg=float(angles[-1])))
            start = end + 1
    return rows


def _error_deg(task, state, goal):
    cosine = ((task.orientation(state) * goal).sum((-2, -1)) - 1) * .5
    return cosine.clamp(-1, 1).acos().rad2deg()


@torch.no_grad()
def rollout_ndm(actor, env, trials, output):
    """Use the training collector and deterministic actions. Save world zero for inspection."""
    from .core.rotations import mat_to_quat

    completed = torch.zeros(env.worlds, device=env.device, dtype=torch.long)
    events, before, after, trace = [], [], [], []
    for step in range(env.limit * trials):
        tr = env.step(actor(env.obs))
        # Success changes only the goal. Drops and timeouts additionally reset the hand.
        event = torch.where(tr["f"], 2, torch.where(tr["done"], 3, (env.timer == 0).long()))
        events.append(event)
        completed.add_(event != 0)
        before.append(_error_deg(env.task, tr["s"], tr["goal"]))
        after.append(_error_deg(env.task, tr["s1"], tr["goal"]))
        trace.append(torch.cat((tr["s1"][0], tr["goal"][0].flatten(), tr["u"][0])))
        if step % 16 == 15 and (completed >= trials).all():
            break
    env.check()
    ends, start_deg, end_deg = [torch.stack(values).cpu().numpy() for values in (events, before, after)]
    if not np.array_equal(np.bincount(ends.ravel(), minlength=4)[1:], env.counts.cpu().numpy()):
        raise RuntimeError("Recorded trials disagree with the Warp collector")
    rows = summarize_worlds(ends, start_deg, end_deg, trials)
    length = sum(r["steps"] for r in rows[:trials])
    x, goal, u = torch.stack(trace[:length]).split((58, 9, 20), dim=-1)
    pos = x[:, 40:43] @ env.task.palm.T + env.task.origin
    qpos = torch.cat((x[:, :20], pos, mat_to_quat(env.task.orientation(x))), -1)
    np.savez_compressed(output / "world_0.npz", qpos=qpos.cpu().numpy(), ctrl=u.cpu().numpy(),
                        goal_wxyz=mat_to_quat(goal.view(-1, 3, 3)).cpu().numpy(), event=ends[:length, 0],
                        error_deg=end_deg[:length, 0])
    return rows, len(events) * env.worlds


def score_ndm(args, checkpoint, sha, manifest):
    from .sim.wuji_reorientation import CubeCollector, verify_scene

    state = _read_checkpoint(checkpoint, sha, manifest)
    scene = args.scene or Path("data/wuji_reorientation/scene")
    scene_sha = digest(scene / "scene.json")
    if state["config"].get("scene_sha256") != scene_sha:
        raise ValueError("Training scene checksum is missing or differs from the evaluation scene")
    verify_scene(scene)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("NDM evaluation requires exactly one visible CUDA GPU")
    actor = WujiHandSuperMimic.actor_from_checkpoint(state).to("cuda:0")
    args.out.mkdir(parents=True, exist_ok=False)
    sequences = []
    for seed in args.seeds:
        output = args.out / str(seed)
        output.mkdir()
        torch.manual_seed(seed)
        env = CubeCollector(scene, args.num_envs)
        rows, simulated = rollout_ndm(actor, env, args.trials, output)
        del env
        result = dict(seed=seed, trials=rows, scene_sha256=scene_sha, checkpoint_sha256=sha)
        (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        sequences.append(dict(seed=seed, **outcome_counts(rows), scored_steps=sum(r["steps"] for r in rows),
                              simulated_steps=simulated))
    count = args.num_envs * args.trials * len(args.seeds)
    return dict(backend="ndm", algo=state["config"]["algo"], horizon=state["config"]["horizon"],
                format_version=state["format_version"], iteration=state["iteration"],
                sim_steps=state["sim_steps"], training_seed=state["config"]["seed"], sha256=sha, scene_sha256=scene_sha,
                num_envs=args.num_envs, trials_per_env=args.trials, trials=count, sequences=sequences,
                success_rate=sum(s["success"] for s in sequences) / count)


def score(args):
    checkpoint, sha = args.checkpoint, args.sha256
    manifest = None
    if args.run is not None:
        manifest = json.loads((args.run / "ndm_run.json").read_text())
        expected = dict(task=TASK, checkpoint="model_final.pt", format_version=NATIVE_FORMAT, wuji_revision=REVISION)
        if manifest.get("algo") not in (ALGO, *LEGACY_HORIZONS) or any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected Wuji run manifest")
        checkpoint, sha = args.run / manifest["checkpoint"], manifest["sha256"]
    if args.backend == "ndm":
        summary = score_ndm(args, checkpoint, sha, manifest)
    else:
        summary = score_official(args, checkpoint, sha, manifest)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def score_official(args, checkpoint, sha, manifest):
    meta = export(checkpoint, args.out, sha, manifest=manifest)
    native = args.out / "native"
    model = export_onnx(args.out / "policy.pt", native)
    sequences = []
    for seed in args.seeds:
        result = evaluate(model, seed, args.trials, native / str(seed))
        sequences.append(dict(seed=seed, **outcome_counts(result["trials"])))
    total = sum(s["success"] for s in sequences)
    trials = len(sequences) * args.trials
    summary = dict(backend="official", algo=meta["config"]["algo"], horizon=meta["config"]["horizon"],
                   format_version=meta["format_version"],
                   iteration=meta["iteration"], sim_steps=meta["sim_steps"],
                   training_seed=meta["config"]["seed"], sha256=sha, wuji_revision=REVISION,
                   trials=trials, success_rate=total / trials, sequences=sequences)
    return summary


def main():
    torch.set_num_threads(1)
    print(json.dumps(score(parse_args())))


if __name__ == "__main__":
    main()
