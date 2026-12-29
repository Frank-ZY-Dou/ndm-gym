# Motion tracking on G1 / LAFAN1

A benchmark and ablation study covering SuperTrack and SuperMimic in NDM Gym, with shared simulator, data, observations,
networks, schedule and evaluation. The world models are an MLP and a Transformer-based network structure (i.e.,
RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196)).

| | |
|---|---|
| [`results.md`](results.md) | how the numbers were obtained, the 3 h configurations at one budget, the training speed, the multi-GPU layouts and XMimic's own code timed, NablaMimic's own code timed, the H100 supplement, SuperMimic's late drop and its noise check, the Transformer checks, its online tuning and final configurations, the policy-gradient diagnostic |
| [`ablations.md`](ablations.md) | which factor contributes what, and training efficiency (tables from `tools/ablations.py`) |
| [`splits/`](splits/) | clip lists for `ndm_gym.train --clips`: LAFAN1's own split, subject 5 held out (Transformer check 3) |
| [`grad_diag.sh`](grad_diag.sh) | the policy-gradient diagnostic of finished runs (`tools/grad_stats.py`) |
| [`nablamimic/`](nablamimic/) | NablaMimic's own code on the 40 clips: the launcher of its unmodified checkout and the script of its tables |

## Reproducing

Commands: [selected configurations](../../docs/tasks/lafan1.md),
[fastest configurations](../../docs/tasks/lafan1_speed.md), [ablation changes](ablations.md).
The 3 h A100 40GB runs used `scripts/run_train.sh` (memory cap, CPU pinning to the GPU's NUMA node, GPU lock, evaluation watcher) and the offline
world-model fits `scripts/run_wmbench.sh`. The training-speed runs ran `ndm-train` with `ndm-eval --watch` on a second GPU; other runs on other GPU types ran
`ndm-train`, then `ndm-eval` on every checkpoint. NablaMimic's runs: [`nablamimic/`](nablamimic/README.md).
