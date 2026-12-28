# Wuji Hand 2 pen spinning

One right hand tracks a free pen at 50 Hz with a fixed wrist. Each episode follows one of
nine Wuji continuous multi-axis clips. The [standalone collector](../../ndm_gym/sim/wuji_pen_spin_warp.py)
runs an exported scene in MuJoCo Warp. It uses four 5 ms substeps per command and
resets individual worlds after recording their terminal transitions. NDM Gym supplies the
[hand policy updates](../../ndm_gym/algos/wuji_pen_spin_algos.py),
[MJCF world model](../../ndm_gym/worldmodels/mjcf.py), [replay and training loop](../../ndm_gym/algos/wuji_pen_spin_learner.py)
and [scoring](../../ndm_gym/tasks/wuji_pen_spin_score.py). Both algorithms train from scratch.

## Setup

Run from the repository root on Linux with Git, curl, unzip, sha256sum and Pixi.
The [setup script](setup.sh) pins Wuji-MJLab v2026.9.27, verifies the archive and
extracts just the selected recipe, motion group and notices. Set `WUJI_PEN_BUNDLE`
to an existing release ZIP to reuse a download. Keep assets and outputs outside version control.

```bash
bash benchmarks/wuji_pen_spin/setup.sh
wuji="$PWD/data/wuji_pen_spin/wuji-mjlab"
(cd "$wuji" && pixi install --locked)
refpy="$wuji/.pixi/envs/default/bin/python"
export MUJOCO_GL=egl WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
assets="$PWD/data/wuji_pen_spin"
scene="$assets/scene"
PYTHONPATH="$wuji/src:$PWD" "$refpy" -m benchmarks.wuji_pen_spin.reference.export_scene --assets "$assets" --out "$scene"
python -m pip install -e '.[hand]'
root=logs/wuji_pen_spin/warp
```

Run the exporter once in the pinned Wuji Pixi environment. It writes an MJCF,
meshes, textures, all nine clips (8,918 frames) and a SHA-256 manifest to a new
directory. Only this directory is needed for standalone training and evaluation.
Keep the source bundle and notices for checks against the original clips.
The standalone commands use the NDM Gym Python 3.12+ environment with MuJoCo
and MuJoCo Warp 3.15.0 and Warp 1.17.0.

## Commands

Expose one allocated CUDA device. Each command writes a new directory. For a short
installation check, run four iterations with two world-model-only iterations.
This checks collection, model and policy updates, checkpoint loading and evaluation.

```bash
python -m ndm_gym.train_wuji_pen_spin --scene "$scene" --out "$root/smoke" --num-envs 64 \
    --iterations 4 --wm-only-iters 2 --save-interval 2
python -m ndm_gym.evaluate_wuji_pen_spin --scene "$scene" --run "$root/smoke" --out "$root/smoke/eval"
```

The default schedules use 2,048 environments, seed 42 and five future reference
frames. To train both methods and check that their evaluations use paired starts, run

```bash
for method in hand-supertrack hand-supermimic; do
    run="$root/$method"
    python -m ndm_gym.train_wuji_pen_spin --scene "$scene" --algo "$method" --out "$run"
    python -m ndm_gym.evaluate_wuji_pen_spin --scene "$scene" --run "$run" --out "$run/eval"
done
python -m benchmarks.wuji_pen_spin.audit --assets data/wuji_pen_spin \
    "$root/hand-supertrack/eval" "$root/hand-supermimic/eval" > "$root/paired.csv"
```

Use `--lookahead 0` for the current-frame control (155 inputs). The default appends
five changes in reference joint angles and pen endpoints (285 inputs). The preview
stops at the last frame of each clip. SuperTrack fits accelerations and minimizes
tracking costs. SuperMimic fits increments and uses a critic to estimate the return
beyond the imagined horizon. Both sample world-model windows from NDM Gym replay.
Use `--no-graphs` for eager world-model updates.

The trainer writes `config.json`, `metrics.jsonl`, periodic `model_<iteration>.pt` files
and `model_final.pt` with model, normalizer and optimizer states. The final manifest
`ndm_run.json` records the checkpoint SHA-256. The evaluator verifies this digest
before loading the final policy.

## Evaluation

Read `summary.completed_two` in `report.json` for the success count. The evaluator uses
seed 40703 and 48 starts repeating nine training clips. It checks the 49-command
initial hold, then counts projected net turns in the reference direction. Success
requires crossing two turns at least once and tracking through the final command.
The first center error above 50 mm or directed shaft error above 60° ends a trial.
`clip_ends` counts every full trajectory, including any that miss the turn target.
The audit above re-scores `traces.npz` against the source clips and checks paired starts.

## Check the export

Use one allocated GPU. The first command records the original 48 evaluation and
48 training resets at seed 40703 and one step with prescribed actions. The next
two commands replay them in the exported scene, first with the same solver and
then with the standard NDM Gym environment.

```bash
fixtures=logs/wuji_pen_spin/fixtures
PYTHONPATH="$wuji/src:$PWD" "$refpy" -m benchmarks.wuji_pen_spin.reference.check_scene --fixtures "$fixtures" --assets "$assets"
PYTHONPATH="$wuji/src:$PWD" "$refpy" -m benchmarks.wuji_pen_spin.reference.check_scene --fixtures "$fixtures" --scene "$scene"
python -m benchmarks.wuji_pen_spin.reference.check_scene --fixtures "$fixtures" --scene "$scene"
PEN_SCENE="$scene" python -m pytest -q tests/test_wuji_pen_warp.py
```

The checks require matching clip IDs, command indices, termination and timeout flags.
The absolute tolerances are 2e-6 for positions, observations and control targets and
5e-5 for reset velocities. The script reports the successor differences separately.
Contact resolution can change with the solver version and GPU reduction order.
Run the paired trace audit within one backend.

The Warp collector reserves 128 EPA horizon edges for convex contacts. The pinned
Warp versions read this allocation size from a module constant. The collector
restores it immediately after CUDA graph capture, including on errors. Iteration
limits retain the Wuji settings. Capacity overflows raise before publishing a
checkpoint or evaluation report.
