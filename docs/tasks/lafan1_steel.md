# LAFAN1: the world models beside Steel

A world model steps the G1 in place of a rigid-body solver: [Steel](https://www.skild.ai/blogs/steel) (Skild AI's GPU
solver in Newton) and MuJoCo Warp, on replay windows of LAFAN1 tracking (32 control steps of 20 ms from recorded
states).

Steel's fastest passing setting is the cheapest that passes accuracy criteria set by Steel's own most exact setting and
the recording ([criteria](../../benchmarks/steel/results.md#setup)). Steel also serves as LAFAN1's training simulator, in
MuJoCo Warp's place; the policies are scored on MuJoCo Warp.

**A world model's step is one network pass; it is 16-17x faster than Steel's fastest passing setting.**

| goal | configuration | result |
|---|---|---|
| fastest step | `lafan1-supertrack-accurate`, `lafan1-supermimic-accurate` | 17.0x and 16.1x Steel |
| time to the target, not engineered | `lafan1-supertrack-fast`, `lafan1-supermimic-fast` | 3.9 and 3.7 min, trained on Steel |

- **Step:** SuperTrack's acceleration model and SuperMimic's semi-implicit model, MLPs as [bf16 copies with the fused
  step](../world_models.md#inference-copies). A100 40GB SXM4, medians of three processes, against Steel's fastest passing setting
  ([times](../speed.md#rwms-step)).
- **Target:** return 0.82 on MuJoCo Warp when trained on Steel's fastest passing setting, with merged inertia corrected and omitting options
  Steel's training simulator lacks. A100 40GB PCIe, seeds 0-2.

## Speed and error of a step

One A100 40GB SXM4, 4,096 worlds, control steps per second (median of three runs), and the body position error after 32
steps against the task's simulator, which the world models learned from ([details](../../benchmarks/steel/results.md)):

| what steps the G1 | control steps/s, M&nbsp;↑ | body error, mm&nbsp;↓ |
|---|---:|---:|
| `lafan1-supertrack-accurate`'s world model | 14.80 | 19.6 |
| `lafan1-supermimic-accurate`'s world model | 14.06 | 22.8 |
| Steel, fastest passing setting | 0.875 | 30.2 |
| Steel at the task's physics | 0.191 | 24.9 |
| MuJoCo Warp 3.17 in Newton, on Steel's model | 0.357 | 0.20 |
| MuJoCo Warp 3.15 in Isaac Lab 3, the task's simulator | 0.349 | the reference |

- **Two measurements:** the table is the first. In [the second](../speed.md#rwms-step), on another machine, its first three rows are 14.87,
  14.06 and 0.874 M control steps/s: 17.0x and 16.1x Steel.
- **World models:** bf16 copies with the fused step.
- **Steel, fastest passing setting:** 4 substeps, 1 iteration, its speed options. **Steel at the task's physics:** 4 substeps, 12
  iterations.
- **Against MuJoCo Warp in Isaac Lab:** 42.4x (SuperTrack's model) and 40.2x (SuperMimic's).
- **More worlds:** SuperTrack's and SuperMimic's models peak at 28.16 M and 27.95 M control steps/s at 524,288 worlds. On four GPUs they run
  89.2 M and 87.1 M.

## Training on Steel

Training on Steel, minutes to return 0.82 on MuJoCo Warp from iteration 50, and root-relative MPJPE at that checkpoint (seeds 0-2,
mean and range; one A100 40GB PCIe; time to the target, not engineered). Both configurations run without the options
Steel's training simulator lacks ([details](../../benchmarks/steel/results.md#training-on-steel)):

| training simulator | SuperTrack | SuperMimic |
|---|---:|---:|
| **minutes to return 0.82&nbsp;↓** | | |
| MuJoCo Warp in Isaac Lab | 4.8 (4.6-4.9) | 4.1 (3.7-4.6) |
| Steel at the task's physics | 5.0 (4.9-5.2) | 4.5 (4.3-4.6) |
| Steel, fastest passing setting, merged inertia corrected | 3.9 (3.7-4.0) | 3.7 (3.4-4.0) |
| **root-relative MPJPE there, mm&nbsp;↓** | | |
| MuJoCo Warp in Isaac Lab | 20.5 | 25.9 |
| Steel at the task's physics | 19.7 | 25.4 |
| Steel, fastest passing setting, merged inertia corrected | 20.6 | 25.7 |

- **Steel's fastest passing setting:** 20 and 22 % more iterations per second than on MuJoCo Warp. Its step sweeps the
  constraint rows once and collides once per control step. The mean time is lower for both: SuperTrack's in every seed,
  SuperMimic's in one, the other two equal.
- **Steel at the task's physics:** 12 % fewer iterations per second for both. Its step runs 12 solver iterations and a
  collision pass on each of 4 substeps.
- **Time and error:** SuperMimic's configuration is sooner at the target in 8 of the 9 pairs of runs, SuperTrack's has the
  lower error there in all 9 (19.3-21.2 against 24.6-26.8 mm).

## In short

**In short:** at 4,096 worlds on one A100, the MLP world models step the G1 16-17x faster than Steel's fastest passing
setting and 40-42x faster than MuJoCo Warp. Their step is one network pass; Steel's is mostly articulation dynamics and
collision.

Trained on Steel's fastest passing setting, the policies reach the target sooner on average than on MuJoCo Warp.
