# Muscle-actuated character

MuscleVAE's character with 284 Hill-type muscles and fatigue tracks three clips on the Newton simulator. MuscleVAE's
files and weights of policies trained on them are not redistributed.

**SuperTrack has the lower position error, SuperMimic the lower joint error.** The world model is an MLP or a
Transformer-based network structure (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196); `-rf` in
configuration names).

| goal | configuration | result |
|---|---|---|
| most accurate | `muscles-supertrack-rf` | 34.9 ± 0.7 mm |
| most accurate, MLP world model | `muscles-supertrack` | 38.1 ± 1.0 mm |
| fastest | not compared yet | |

`--config` of `train_muscles` takes the name. MPJPE in the root frame, seeds 1-3, at most 3 h on an A100 40GB PCIe.

## Results

| | SuperTrack | SuperMimic |
|---|---:|---:|
| **Transformer world model** | | |
| MPJPE, root frame, mm&nbsp;↓ | **34.9 ± 0.7** | 60.2 ± 2.0 |
| MPJPE, heading frame, mm&nbsp;↓ | 35.1 ± 0.7 | 38.5 ± 3.4 |
| joint error, deg&nbsp;↓ | 10.1 ± 0.3 | **8.7 ± 0.4** |
| episodes ended, share&nbsp;↓ | 0.0004 ± 0.0008 | 0.009 ± 0.014 |
| **MLP world model** | | |
| MPJPE, root frame, mm&nbsp;↓ | **38.1 ± 1.0** | 65.6 ± 8.1 |
| MPJPE, heading frame, mm&nbsp;↓ | **38.5 ± 1.1** | 45.7 ± 2.5 |
| joint error, deg&nbsp;↓ | 10.6 ± 1.1 | 9.7 ± 0.4 |
| episodes ended, share&nbsp;↓ | **0.011 ± 0.005** | 0.053 ± 0.014 |

Seeds 1, 2 and 3. **Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

- **Root frame:** each side's bodies in its own root's frame, so a tilt of the root moves every body.
- **Heading frame:** only the root's position and yaw removed ([all measures](../leaderboard.md#what-the-errors-mean)).

<a name="the-rigidformer-beside-the-mlp"></a>

### The Transformer beside the MLP

Transformer: a token per body, width 128, 2 blocks, 4 heads, from nine rounds of 1 h runs ranked by the same rule; seeds 1-3, up to 3 h
([details and tuning history](../../benchmarks/musclevae/results.md#rigidformer-world-model)).

With the Transformer, root-frame MPJPE is 3.2 mm lower for SuperTrack (Transformer minus MLP, Welch 95% interval [-5.2,
-1.2]) and 5.4 mm lower for SuperMimic ([-24.1, 13.3], which includes 0).

The Transformer runs trained to the 3 h cap, the MLP runs stopped by their progress rule after 0.9-2.0 h, and the
Transformer had nine tuning rounds to the MLP's four
([details](../../benchmarks/musclevae/results.md#the-rigidformer-against-the-mlp)).

### How the configurations were reached

How the table's configurations were reached ([tuning history](../../benchmarks/musclevae/results.md#tuning)):

- The second round's selections reached 74.2 ± 33.7 mm (SuperTrack) and 68.0 ± 3.5 mm (SuperMimic) in 3 h runs, with
  the default updates.
- The third round, defined after those SuperTrack runs had ended and while SuperMimic's were ending, added the systems
  options for both and selected `--wm_lr 1.6e-3` for SuperTrack.
- The fourth round selects `--wm_lr 2.5e-3` for both (at 1 h, 37.2 and 57.0 mm, against 37.6 and 60.5 mm); the table
  reports its 3 h runs.
- SuperMimic's best checkpoints come early (iterations 6,000-8,000): later ones reach 56-68 mm with 13-46% of episodes
  ended, which the rule excludes.

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/musclevae/policies/grid.webp" alt="SuperTrack on MuscleVAE's walk and run" width="804"/></p>
<p align="center"><i>SuperTrack (MLP world model) on MuscleVAE's walk and run: seed 1, iteration 26,000, its best seed; muscles red by activation.<br>The reference in blue. Root-frame MPJPE over the clips' episodes: 24.9 mm (walk), 46.6 mm (run).</i></p>
<p align="center"><sub>Renders of MuscleVAE's walk and run clips (LAFAN1 motions, © 2018 Ubisoft Entertainment; CC BY-NC-ND 4.0), for non-commercial illustration only; not covered by this repository's MIT license (see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>).</sub></p>

## The runs

**In short:** `muscles-supertrack-rf` for position tracking (`muscles-supertrack` with the MLP); `muscles-supermimic`
and `muscles-supermimic-rf` have the lower joint error (9.7 and 8.7 deg against 10.6 and 10.1).

- **Selection:** four rounds of 1 h runs with the MLP, ranked by one rule; the selected configurations train with seeds
  1-3 for up to 3 h, stopping when the error stops falling.
- **What differs:** SuperTrack's muscle targets are offsets about the reference action, SuperMimic's are about the
  T-pose. SuperMimic's option for offsets about the reference pose (`--sm_residual`, part of its LAFAN1 MLP and two-G1
  configurations) is not implemented by `train_muscles` and was not tried here.

    The rounds varied the simulator's action noise for SuperMimic only (0.1 beside its 0.3).

- **Evaluation:** the best checkpoint with at most 10% of episodes ended, with a seed it did not train with
  ([details](../../benchmarks/musclevae/results.md)).

## Commands

```bash
bash tools/download_musclevae.sh && python tools/convert_musclevae.py   # character, muscles, motions (not redistributed)
bash tools/download_mass_meshes.sh                                      # MASS's bone meshes, for rendering

python -m ndm_gym.train_muscles --config muscles-supertrack --log_dir logs/mus_st   # the Transformer: muscles-supertrack-rf
python -m ndm_gym.train_muscles --config muscles-supermimic --log_dir logs/mus_sm   # the Transformer: muscles-supermimic-rf
python tools/evaluate_muscles.py --ckpt logs/<run>/last.pt

# their released tracking policy in our simulator (Newton, 120 Hz, muscle forces every substep), then a render in their look
bash tools/download_musclevae_pretrained.sh
python tools/replay_musclevae.py --out_dir replay
MUJOCO_GL=egl python tools/render_musclevae.py walk.mp4 --states replay/states_lafan_walk_0.npz --ref

# transitions for a muscle NDM, and the simulator's throughput
python -m ndm_gym.wmbench.collect_muscles --out mvae/data
python -m ndm_gym.wmbench.speed_muscles --mode physics --ball_joints euler --joint_damping ode --out speed_muscles.csv
```

The four measured configurations with every option written out, the MLP's first, then the Transformer's:

```bash
MUSCLE_RECIPE="--pi_ema 0.995 --lr 4e-4 --pi_opt muon --wm_opt muon --wm_only_iters 0 --pi_batch 2048 --lr_decay_len 300 \
               --lr_decay_by 1400 --wm_hidden 1024 1024 1024"   # BlinkMimic's recipe, the parts muscle training implements
MUSCLE_SYS="--no_sync --fused_adam --update_graphs --graph_early --collect_graph --reset_masked --ckpt_light"   # --fused_adam changes results
python -m ndm_gym.train_muscles --algo supertrack --st_fail_w 5 --st_balance_w 4 $MUSCLE_RECIPE $MUSCLE_SYS --wm_batches 8 --pi_lr_mult 4 \
       --wm_lr 2.5e-3 --iterations 1000000 --last_every_min 10 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_st_s1    # seeds 1-3
python -m ndm_gym.train_muscles --algo supermimic --reward_std_scale 0.5 --action_noise 0.3 --imag_start_perturb 0.3 $MUSCLE_RECIPE \
       $MUSCLE_SYS --wm_batches 5 --pi_lr_mult 2 --wm_lr 2.5e-3 --iterations 1000000 --last_every_min 10 --max_hours 3 --ckpt_every 2000 \
       --seed 1 --log_dir logs/mus_sm_s1
```

```bash
MUSCLE_RF="--pi_ema 0.995 --lr 4e-4 --pi_opt muon --wm_only_iters 0 --pi_batch 2048 --lr_decay_len 300 --lr_decay_by 1400 --wm_backbone rigidformer \
           --rf_muscle_tokens body --rf_dim 128 --rf_layers 2 --rf_heads 4 --rf_registers 9 --rf_fused_train --rf_fused_features"   # the recipe, the Transformer in place of its --wm_hidden
# $MUSCLE_SYS as above; Muon on the world model (--wm_opt muon) is SuperTrack-RF's selection, SuperMimic-RF's keeps Adam
python -m ndm_gym.train_muscles --algo supertrack --st_fail_w 5 --st_balance_w 4 $MUSCLE_RF --wm_opt muon $MUSCLE_SYS --wm_batches 5 --pi_lr_mult 4 \
       --wm_lr 5e-3 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_st_rf_s1    # seeds 1-3
python -m ndm_gym.train_muscles --algo supermimic --reward_std_scale 0.5 --action_noise 0.3 --imag_start_perturb 0.3 $MUSCLE_RF \
       $MUSCLE_SYS --wm_batches 8 --pi_lr_mult 2 --wm_lr 5e-3 --max_hours 3 --ckpt_every 2000 --seed 1 --log_dir logs/mus_sm_rf_s1
```

## Setup

MuscleVAE's character: 23 bodies, 284 Hill-type muscles with fatigue, on Newton with MuJoCo-Warp directly (no Isaac Lab;
`ndm_gym/sim/rigid/muscle_sim.py`), tracking MuscleVAE's three LAFAN1 clips.

The world models predict the character's state and the muscles' fatigue; the Transformer has a token per body and per
muscle (`--rf_muscle_tokens all`) or per body, with the muscles' wrench and pooled encodings (`--rf_muscle_tokens
body`). SuperTrack and SuperMimic train the policy through the world model's imagined rollouts.

SuperTrack's muscle targets are offsets about the reference action, SuperMimic's are about the T-pose; `--sm_residual`
(SuperMimic with offsets about the reference pose) is not implemented by `train_muscles`.

Records: [`results.md`](../../benchmarks/musclevae/results.md). The character and the
models: [design](../musclevae_design.md).
