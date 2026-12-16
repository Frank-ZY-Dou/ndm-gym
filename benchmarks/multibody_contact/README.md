# Multi-body contact benchmark

Code for the [multi-body contact results](../../docs/multibody_contact.md): a token-level RigidFormer
(`MultiBodyRigidFormer`, `ndm_gym/worldmodels/multibody_rf.py`) beside a flat MLP (`MultiBodyMLP`) on three procedural
MuJoCo scenes, with zero-shot evaluation at larger object counts and closed-loop CEM MPC.

| file | contents |
|---|---|
| `mj_scenes.py` | `domino_cascade`, `rigid_pile` and `clutter_push_mpc` (force-limited pusher), episode collection, slot permutation |
| `train_and_eval.py` | equal-budget training of both models, open-loop 8/16/32-frame RMSE, zero-shot transfer to more objects, CEM MPC with the scripted `heuristic` and the `true_sim` CEM reference controllers |

Both models get the same episodes, floor and arena-wall proximity channels, multi-step rollout loss, minibatch stream,
optimizer, step budget and seed. RigidFormer omits absolute `x, y` from its token features (`translation_mode="xy"`);
the MLP receives them (`translation_mode="none"`).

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
- `--rf-contact-radius none`: RigidFormer without the contact cutoff.

## Settings for the reported runs

Each model used the same 96 training and 16 validation episodes. Both searched learning rates of
`1e-3`, `2e-3` and `4e-3`. RigidFormer varied width (96 or 128) and contact radius (0.40 or 0.55 m)
with three layers and four heads. The MLP varied width (512 or 768) and depth (three or four hidden layers).
The minimum 16-frame validation RMSE on seed 0 selected one of the 12 settings for each model and row.
All selected contact radii were 0.55 m and all selected MLP learning rates were `1e-3`.

| Scene | Slot order | RigidFormer width | RigidFormer learning rate | MLP hidden widths |
|---|---|---:|---:|---|
| `domino_cascade` | ordered | 96 | `2e-3` | `768 768 768` |
| `domino_cascade` | permuted | 128 | `2e-3` | `768 768 768` |
| `rigid_pile` | ordered | 128 | `1e-3` | `512 512 512` |
| `rigid_pile` | permuted | 128 | `1e-3` | `768 768 768` |
| `clutter_push_mpc` | ordered | 96 | `4e-3` | `512 512 512` |
| `clutter_push_mpc` | permuted | 96 | `2e-3` | `512 512 512 512` |

For example, the ordered pushing task uses the following command for seed 0 with one visible GPU.
It trains on six blocks, tests on six and ten, and runs closed-loop planning in MuJoCo.

```bash
python -m benchmarks.multibody_contact.train_and_eval \
  --scenes clutter_push_mpc --ordered-slots --seed 0 --reportable \
  --test-seed-offset 13000 --zs-seed-offset 14000 --mpc-seed-offset 15000 \
  --steps 2000 --batch 64 --window 12 --eval-every 100 \
  --rf-dim 96 --rf-lr 4e-3 --rf-contact-radius 0.55 \
  --mlp-hidden 512 512 512 --mlp-lr 1e-3 \
  --device cuda --out-json logs/clutter_ordered_n6_s0/result.json
```

Repeat with seeds 1 and 2. Give each run its own output directory because the checkpoints share filenames.
Omit `--ordered-slots` for the permuted rows and use the settings in the table. For the larger fits, add
`--train-n 10` for pushing or `--train-n 14` for dominoes and piles. Replace
`--test-seed-offset 13000 --zs-seed-offset 14000` with `--test-seed-offset 14000 --skip-zero-shot`
to evaluate the larger fits on the same 24 episodes used for transfer.

[CPU tests](../../tests/test_multibody_rf.py) cover the models, the scenes and the planner.
