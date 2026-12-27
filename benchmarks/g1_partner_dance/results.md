# Partner dancing with a hand hold: results

## The tuning round

| goal | configuration | result |
|---|---|---|
| SuperTrack's configuration for the task, by [the rules' pick](README.md#rules) | `two-g1-hold-supertrack` and its four single changes (`--st_fail_w 10`, `--st_balance_w 2`, `--lr 2e-4`, `--imag_start_perturb 0.3`), each on the joined clips 1995 and 2255 with seed 5 | the configuration itself: 97.6 % hold share, 89.0 mm global MPJPE, 6 of 6 evaluations succeeded |
| SuperMimic's, the same way | `two-g1-hold-supermimic` before its pick (with `--lr 4e-4`) and its four (`--reward_std_scale 0.5`, `--action_noise 0.2`, `--lr 2e-4`, `--imag_start_perturb 0`), the same way | `--lr 2e-4`: 98.3 % hold share, 81.9 mm global MPJPE, 6 of 6 evaluations succeeded |

Every candidate's six evaluations succeed; SuperTrack keeps its configuration, 14.7 points of hold share above its best
change, and SuperMimic takes `--lr 2e-4`, 2.2 points above `--action_noise 0.2`, outside the one-point band in which the
lower global MPJPE would decide.

| algorithm | change | hold share, 1995 | hold share, 2255 | hold share, mean | global MPJPE (mm) | evaluations succeeded | stops (1995, 2255) |
|---|---|---:|---:|---:|---:|---:|---|
| SuperTrack | none | 96.7 % | 98.5 % | 97.6 % | 89.0 | 6 of 6 | 11,000 (rule), 9,000 (rule) |
| SuperTrack | `--st_fail_w 10` | 98.0 % | 51.2 % | 74.6 % | 147.6 | 6 of 6 | 11,000 (rule), 8,000 (rule) |
| SuperTrack | `--st_balance_w 2` | 92.2 % | 73.6 % | 82.9 % | 122.7 | 6 of 6 | 11,000 (rule), 7,000 (rule) |
| SuperTrack | `--lr 2e-4` | 100.0 % | 64.7 % | 82.3 % | 107.1 | 6 of 6 | 15,000 (cap), 11,000 (rule) |
| SuperTrack | `--imag_start_perturb 0.3` | 82.1 % | 54.0 % | 68.0 % | 116.6 | 6 of 6 | 11,000 (rule), 15,000 (cap) |
| SuperMimic | none | 81.1 % | 99.0 % | 90.0 % | 75.8 | 6 of 6 | 12,000 (rule), 15,000 (cap) |
| SuperMimic | `--reward_std_scale 0.5` | 90.7 % | 82.0 % | 86.3 % | 83.7 | 6 of 6 | 10,000 (rule), 15,000 (rule) |
| SuperMimic | `--action_noise 0.2` | 93.1 % | 99.0 % | 96.1 % | 58.4 | 6 of 6 | 9,000 (rule), 15,000 (rule) |
| SuperMimic | `--lr 2e-4` | 98.0 % | 98.6 % | 98.3 % | 81.9 | 6 of 6 | 7,000 (rule), 11,000 (rule) |
| SuperMimic | `--imag_start_perturb 0` | 88.7 % | 85.6 % | 87.1 % | 92.5 | 6 of 6 | 12,000 (rule), 9,000 (rule) |

A stop with "(cap)": the rule had not stopped the run by the cap of 15,000 iterations, so its numbers are not final.

Seed 5, each run alone on one NVIDIA A100-SXM4-80GB. Each run trains to the cap of 15,000 iterations, and the README's
[stop rule](README.md#rules) is then applied to its kept checkpoints, one every 1,000 iterations, each evaluated three
times; the checkpoint at the stop is the run's result. That checkpoint is evaluated three more times from the clip's
first frame, with the grip and without exploration noise, and the table gives these three final evaluations: each clip's
mean of three, then the two clips' mean ([the measures](README.md#measures)). The candidates are the configurations as
the round ran them, before the pick: from this commit on, `two-g1-hold-supermimic` has the pick, `--lr 2e-4`, so its
row "none" is `--config two-g1-hold-supermimic --lr 4e-4`, and each of its changes is that and the change. A
checkpoint's three final evaluations differ by at most 1.3 points of hold share for SuperTrack's candidates and 3.6 for
SuperMimic's on 1995; on 2255, by 0.3 points for SuperTrack's configuration and 38 to 73 for its four changes (97.4,
98.4 and 25.0 % with `--st_balance_w 2`), and by at most 11.8 for SuperMimic's five. Every candidate keeps the
recipe's `--wm_mirror 0.5`, which mirrors gripped pairs too; none trains without it, so its effect on the hold is not
measured here. The records, each final evaluation included: [`a100_runs/round/`](a100_runs/round/)
([what they hold](a100_runs/README.md));
`python3 benchmarks/g1_partner_dance/summarize.py round` prints this table and the picks from them.
