# Multi-body contact benchmark

Code for the [multi-body contact results](../../docs/multibody_contact.md): a token-level Transformer-based network
structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196); `MultiBodyRigidFormer`,
`ndm_gym/worldmodels/multibody_rf.py`) beside a flat MLP (`MultiBodyMLP`) on three procedural MuJoCo scenes, with
zero-shot evaluation at larger object counts and closed-loop CEM MPC.

| file | contents |
|---|---|
| `mj_scenes.py` | `domino_cascade`, `rigid_pile` and `clutter_push_mpc` (force-limited pusher), episode collection, slot permutation |
| `train_and_eval.py` | training of both models for a fixed number of steps or until the validation error stops falling, open-loop 8/16/32-frame RMSE, zero-shot transfer to more objects, CEM MPC with the scripted `heuristic` and the `true_sim` CEM reference controllers |
| [`results.md`](results.md) | every seed and every compared cell of the published runs |

Both models get the same episodes, floor and arena-wall proximity channels, multi-step rollout loss, minibatch stream,
optimizer, stopping rule and seed. The Transformer omits absolute `x, y` from its token features
(`translation_mode="xy"`); the MLP receives them (`translation_mode="none"`).

## Quick start (CPU development run)

Run from the repository root. Development seed offsets (`3000/4000/5000`) are the default; evaluation offsets
`>= 13000` require `--reportable`, which refuses a dirty or missing git checkout.

```bash
MUJOCO_GL=disable OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m benchmarks.multibody_contact.train_and_eval \
  --scenes domino_cascade rigid_pile clutter_push_mpc \
  --train-eps 48 --val-eps 8 --test-eps 16 \
  --steps 400 --batch 32 --window 8 --lr 2e-3 --eval-every 100 \
  --rf-dim 64 --rf-layers 2 --rf-heads 4 \
  --mlp-hidden 384 384 384 \
  --mpc-episodes 10 --mpc-steps 65 --mpc-horizon 16 --mpc-knots 4 \
  --mpc-candidates 64 --mpc-cem-iters 3 \
  --device cpu --out-json logs/multibody_dev/result.json
```

- `--ordered-slots`: canonical slot order instead of a random permutation per episode.
- `--train-n 14` (or `10`): train directly on 14 dominoes or piled objects, or on 10 blocks in the pushing scene.
- `--mpc-refs-only`: only the scripted `heuristic` and the `true_sim` CEM reference controllers, on CPU.
- `--rf-contact-radius none`: the Transformer without the contact cutoff.
- `--plateau-patience P --plateau-min-gain G --plateau-min-steps M --anneal-steps A`: a constant learning rate until, at an
  evaluation from step M on, the best of the last P validation errors is not G (relative) below the best before them, or
  until `--steps`; then a cosine anneal to 0.05 × the rate over A steps. The lowest-validation checkpoint is kept.
  Without these options the rate follows one cosine over `--steps`.
- `--record-curves`: at every evaluation, the wall time, the evaluation's own time (`eval_s` = `val_s` + `test_s`), the
  learning rate, the phase and the test error. The test error never selects a checkpoint or stops a run.
- `--zs-n 14 20 32`: the Transformer zero-shot at each of these object counts, in place of the scene's one larger count.
  On the pushing scene, `--zs-n` without `--mpc-zs-n` runs no zero-shot planning.
- `--mpc-zs-n 10 14`: closed-loop planning on the Transformer zero-shot at these block counts.

The options above default to off; the script then computes and writes exactly what it did before them.

## Settings for the reported runs

Each model used the same 96 training and 16 validation episodes. Both searched learning rates of
`1e-3`, `2e-3` and `4e-3`. The Transformer varied width (96 or 128) and contact radius (0.40 or 0.55 m)
with three layers and four heads. The MLP varied width (512 or 768) and depth (three or four hidden layers).
The minimum 16-frame validation RMSE on seed 0, at 2,000 steps, selected one of the 12 settings for each model and scene.
All selected contact radii were 0.55 m and all selected MLP learning rates were `1e-3`.

| scene | Transformer width | Transformer learning rate | MLP hidden widths |
|---|---:|---:|---|
| `domino_cascade` | 96 | `2e-3` | `768 768 768` |
| `rigid_pile` | 128 | `1e-3` | `512 512 512` |
| `clutter_push_mpc` | 96 | `4e-3` | `512 512 512` |

## Reproducing the published numbers

All runs use the fixed object order, seeds 0–4 and one visible GPU each, on a clean checkout (`--reportable`).
Both models train under one rule: from step 2,000 on, a run stops when the best of its last 5 validation errors
(every 100 steps) is not 1 % below the best before them, at most 20,000 steps; a 1,000-step anneal follows.
Each run writes its own folder under `logs/`, which git ignores, so the checkout stays clean for the next run.
The checkpoints share file names.

```bash
COMMON="--ordered-slots --reportable --train-eps 96 --val-eps 16 --test-eps 24 --train-seed-offset 1000 --val-seed-offset 2000
  --batch 64 --window 12 --eval-every 100 --steps 20000 --plateau-patience 5 --plateau-min-gain 0.01 --anneal-steps 1000
  --plateau-min-steps 2000 --record-curves"
MPC="--mpc-seed-offset 15000 --mpc-episodes 60 --mpc-steps 65 --mpc-horizon 16 --mpc-knots 4 --mpc-candidates 64 --mpc-cem-iters 3"
declare -A MODEL=(
  [domino_cascade]="--rf-lr 2e-3 --mlp-lr 1e-3 --rf-dim 96 --rf-layers 3 --rf-heads 4 --mlp-hidden 768 768 768"
  [rigid_pile]="--rf-lr 1e-3 --mlp-lr 1e-3 --rf-dim 128 --rf-layers 3 --rf-heads 4 --mlp-hidden 512 512 512"
  [clutter_push_mpc]="--rf-lr 4e-3 --mlp-lr 1e-3 --rf-dim 96 --rf-layers 3 --rf-heads 4 --mlp-hidden 512 512 512"
)
declare -A LARGER=([domino_cascade]="14 20 32" [rigid_pile]="14 20 32" [clutter_push_mpc]="10 14 20")
declare -A RF_N=([domino_cascade]=14 [rigid_pile]=14 [clutter_push_mpc]=10)
run() { python -m benchmarks.multibody_contact.train_and_eval "$@" $MPC --device cuda; }

for s in 0 1 2 3 4; do
  for scene in domino_cascade rigid_pile clutter_push_mpc; do
    zs="--zs-n ${LARGER[$scene]}"; [ $scene = clutter_push_mpc ] && zs="$zs --mpc-zs-n 10 14"
    # 1. both models at the training count (8 / 8 / 6); the Transformer zero-shot at the larger counts, open loop and planning
    run --scenes $scene --nets rigidformer mlp --seed $s $COMMON --test-seed-offset 13000 --zs-seed-offset 14000 $zs \
      ${MODEL[$scene]} --rf-contact-radius 0.55 --out-json logs/multibody/${scene}_s$s/result.json
    # 2. the cutoff ablation: the same Transformer without the cutoff
    run --scenes $scene --nets rigidformer --seed $s $COMMON --test-seed-offset 13000 --zs-seed-offset 14000 $zs \
      ${MODEL[$scene]} --rf-contact-radius none --out-json logs/multibody/${scene}_nocut_s$s/result.json
    # 3. the MLP trained at each larger count, tested on the zero-shot episodes (planning at 10 and 14 blocks)
    for n in ${LARGER[$scene]}; do
      mpc=""; [ $scene = clutter_push_mpc ] && [ $n = 20 ] && mpc="--skip-mpc"
      run --scenes $scene --nets mlp --seed $s $COMMON --train-n $n --test-seed-offset 14000 --skip-zero-shot $mpc \
        ${MODEL[$scene]} --rf-contact-radius 0.55 --out-json logs/multibody/${scene}_mlp_n${n}_s$s/result.json
    done
    # 4. the Transformer trained at the larger count (14 / 14 / 10; planning at 10 blocks)
    run --scenes $scene --nets rigidformer --seed $s $COMMON --train-n ${RF_N[$scene]} --test-seed-offset 14000 --skip-zero-shot \
      ${MODEL[$scene]} --rf-contact-radius 0.55 --out-json logs/multibody/${scene}_rf_n${RF_N[$scene]}_s$s/result.json
  done
done

# 5. the reference controllers on CPU: the scripted heuristic and CEM on MuJoCo, on the same 60 episodes
for n in 6 10 14; do
  python -m benchmarks.multibody_contact.train_and_eval --scenes clutter_push_mpc --mpc-refs-only --reportable --ordered-slots \
    --train-n $n --skip-zero-shot $MPC --device cpu --out-json logs/multibody/refs_n$n/result.json
done
```

Wall time per run on one NVIDIA A100-SXM4-40GB (the references: on an Intel Xeon Platinum 8357B), including data
collection, evaluation and planning, min–max over the five seeds (time to the target, not engineered):

| run | `domino_cascade` | `rigid_pile` | `clutter_push_mpc` |
|---|---|---|---|
| 1. both models, training count | 13.0–15.6 min | 10.7–13.1 min | 49.3–53.2 min |
| 2. without the cutoff | 7.1–13.1 min | 7.3–13.9 min | 38.0–41.7 min |
| 3. MLP at each larger count | 2.2–3.5 min | 2.1–2.9 min | 4.7–4.9 min (10, 14 blocks), 2.3–2.4 min (20) |
| 4. Transformer at the larger count | 11.3–18.4 min | 8.9–9.2 min | 20.5–25.1 min |
| 5. references (6 / 10 / 14 blocks) | | | 39.2 / 63.9 / 89.2 min |

Each result's `val_history` holds the curve. The training-only time is `train_wall_s` less the sum of the curve's
`eval_s`; `ms_per_step` is `train_wall_s` over the steps run. The [per-seed results](results.md) list every number
the [results page](../../docs/multibody_contact.md) uses.

[CPU tests](../../tests/test_multibody_rf.py) cover the models, the scenes and the planner;
[these](../../tests/test_multibody_contact_options.py) cover the training options and check the default path bit for bit
against the script before them.
