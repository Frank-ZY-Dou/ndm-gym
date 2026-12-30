# Key findings

Each task's results are on its page; these are the factors behind them.

1. **SuperTrack's additions** to the paper's objective (failure penalty, balance weights, task penalties, world-space
   root terms) raise LAFAN1's return from 0.53 to 0.83 and lower MPJPE from 96 to 20 mm.
2. **SuperMimic's tuned changes and critic:** without its three tuned changes (reward kernels narrowed ×0.7, action
   noise 0.3 instead of 0.1, imagination kicks), it fails 4.3 / 11.0 more clips under the pushes; without the critic,
   all 40 clips fail at 3 h.
3. **Where the differences come from** (LAFAN1, the tuning rounds' configurations, SuperTrack / SuperMimic: MPJPE 20.0 /
   28.4 mm; failed clips under 1 m/s pushes 7.7 / 1.7, under 2 m/s 24.7 / 9.3):
    - with SuperTrack's offsets about the reference pose, SuperMimic's MPJPE is 25.0 mm;
    - without imagination kicks (random root-velocity changes at the starts of imagined rollouts), SuperMimic fails
      6.0 / 18.7 clips under the pushes;
    - SuperMimic's action noise and kicks change SuperTrack's push failures by -3.3 / -6.7 clips (not significant) and
      raise its MPJPE by 2.7 mm.
4. **Action noise and the late drop** (H100): with action noise 0.3, SuperMimic's evaluations drop after about 20k
  iterations (return 0.074 at 3 h), and its late checkpoints track only with that noise on
  ([diagnostic](../benchmarks/g1_lafan1_tracking/results.md#supermimics-late-drop-diagnostic)). With the paper's 0.1 they
  do not drop (0.854 at 3 h;
  [details](../benchmarks/g1_lafan1_tracking/results.md#noise-check-supermimic-with-action-noise-01)).

    In 3 h runs of SuperMimic's fast configuration on the A100, all four with 0.3 dropped late and none of four with 0.1
    (a development screen of the noise), so its 3 h configuration takes 0.1: return 0.913 in about 66,930 iterations
    (seeds 12-14), no late drop
    ([details](../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).

    Return 0.82 after 1.25 h (SuperTrack) and 1.48 h (SuperMimic); the paper reports 1.2 h with its own configuration.

5. **Semi-implicit world models:** SuperTrack's acceleration model (Fussell et al. 2021, §3.4;
  [`accel.py`](../ndm_gym/worldmodels/accel.py)) and [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)'s predict
  velocity changes and integrate the positions; SuperMimic's predicts the position changes directly
  ([`increment.py`](../ndm_gym/worldmodels/increment.py)).

    With its learned position corrections at zero, a step of BlinkMimic's model equals one of SuperTrack's with 4
    substeps ([details](blinkmimic.md#2-how-the-methods-relate)).

6. **Transformer-based network structure** (i.e., RigidFormer, [Dou et al., 2026](https://arxiv.org/abs/2605.09196); the
   suffix -RF; at the default sizes a tenth of the MLP's parameters, in the 3 h configurations 0.54 of 2.28 M and
   0.67 of 2.31 M): lower open-loop error offline, level online at equal iterations; in 3 h the
   small Transformer's configurations run 70 % (SuperTrack-RF) and 39 % (SuperMimic-RF) of the MLP's iterations
   ([results](../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).
    - Offline, at a learning rate of 4e-4 picked on the benchmark's test sets: 7-16% lower open-loop error in
      distribution, 11-21% out of it; at the shared default 2e-4, -4% / -11% (SuperTrack's model) and +8% / +0%
      (SuperMimic's).
    - Online, tuned as the MLP was (the Transformer after 12 tuning runs, the MLP after 12): no significant difference at
      equal iterations. Its final configurations of that time (the Transformer after 21 and 19 tuning runs, SuperTrack-RF's
      and SuperMimic-RF's, the MLP after 12): return 0.832 / 0.804, MPJPE 21.0 / 33.1 mm.
    - The small Transformer's configurations, from the rounds for the time to return 0.82, then 3 h with the cosine and their own
      options: return 0.890 / 0.904, MPJPE 11.4 / 17.4 mm in about 44,260 / 26,230 iterations, the MLP's 0.899 / 0.913 and 10.8 / 16.4
      mm in about 63,320 / 66,930 (seeds 12-14, 3 h on an A100 40GB SXM4;
      [details](../benchmarks/g1_lafan1_tracking/results.md#the-four-accurate-configurations-seeds-12-14)).
    - In 3 h with the same speed options the MLP runs about 3x more iterations than the earlier Transformer configurations;
      the MLP's 3 h configurations of that time:
      return 0.857 (SuperTrack) and 0.872 (SuperMimic, action noise 0.1 with `--sm_residual`; with 0.3 its MLP drops late,
      0.137 at about 33k iterations).
    - Before its tuning: no significant difference in 9 of 10 dynamics shifts, and not more sample-efficient by the rule
      (SuperTrack-RF fewer failed clips at iteration 6,000 only); held-out clips: none for SuperTrack-RF, a return 0.005
      lower [-0.009, -0.000] for SuperMimic-RF's final configuration.
    - After 3 h on 33 clips, the other 7 held out: no significant difference between the MLP and the Transformer on the
      held-out clips for either algorithm (seeds 7-9, the Transformer's runs at their earlier collection noise;
      [every seed](../benchmarks/g1_lafan1_tracking/results.md#unseen-motions-the-four-accurate-configurations-at-3-h)).
7. **BlinkMimic's recipe as options:** `--algo blinkmimic` first reaches return 0.82 at iterations 1,400-1,600 (seeds
   0-2, two sets of runs); BlinkMimic's own code reaches 0.834 at iteration 1,500 (seed 0, its evaluator), on the same A100
   40GB ([details](blinkmimic.md)).
8. **The systems options on the muscles:** on SuperMimic's selection at `--wm_lr 4e-4` they cut the time per iteration
   by about 45%. At 4,000 iterations its errors were higher with them in all three seeds, not significantly (p >= 0.19);
   at 3 h its MPJPE is 63.6 ± 4.1 mm with them, 68.0 ± 3.5 mm without
   ([details](../benchmarks/musclevae/results.md#the-systems-options)).
9. **The imagined window on the quadrotor:** a body rate moves the position only through the attitude and the
  acceleration, so SuperTrack, without a critic, needs a window of 0.64 s (64 steps at 100 Hz): with the hand task's
  0.16 s no rollout succeeds, while SuperMimic's critic carries it (12.6 to 16.9 mm on an H200) and 64 steps make it 2.4
  to 3.3 times more accurate.

    A window of 1 s (100 steps) lowers both algorithms' error further; the most accurate configurations take it. The
    updates' time is in the number of small operations of an imagined step: the goal's frames in one batch of
    operations, computed once per step, take SuperMimic's policy update from 45 to 32 ms
    ([details](../benchmarks/quadrotor_racing_tracking/results.md)).

## What the experiments on LAFAN1 showed

What the experiments showed (details under [Ablations](ablations.md) and [Training speed](tasks/lafan1_speed.md)):

| | more accurate or robust (LAFAN1) | shorter time to return 0.82 |
|---|---|---|
| **SuperTrack** | the failure penalty with the balance weights, the task penalties and the world-space root terms: return 0.53 → 0.83, MPJPE 96 → 20 mm | a failure-penalty weight of 1 instead of 5, a world-model learning rate of 2e-3, a policy batch of 2048, the goal table |
| **SuperMimic** | narrower reward kernels (×0.7): lower MPJPE; simulator action noise 0.3 and imagination kicks: fewer clips failed under pushes; without the critic, all 40 clips fail | imagination kicks of 0.15, a policy average of 0.99, a world-model learning rate of 1.5e-3, a foot-contact reward of 0.15, the goal table, one policy update of half the batch, the goals encoded once per rollout with the lean options |
| **Both** | offline, world models without LayerNorm: 16-17 % lower open-loop error | BlinkMimic's recipe (Muon, the policy average, the learning-rate ramp) and the systems options (CUDA-graphed collection and updates; on a CPU, the default updates bit for bit) |
