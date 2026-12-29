# Multi-body contact: per-seed results

Every seed and every compared cell behind the [multi-body contact results](../../docs/multibody_contact.md).

- Models: RF = `MultiBodyRigidFormer`, a Transformer-based network structure (i.e., RigidFormer,
  [Dou et al., 2026](https://arxiv.org/abs/2605.09196)), with a contact cutoff of 0.55 m unless marked without cutoff;
  MLP = `MultiBodyMLP`; fixed slots.
- N is the object count (blocks in `clutter_push_mpc`). Training counts: 8 dominoes, 8 pile objects, 6 blocks.
- Seeds 0–4. Seed 0 also chose each model's settings, so means over seeds 1–4 are given apart.
- sd is the sample standard deviation (n − 1). No interval is pooled across seeds.
- Matched rows give both sides' mean ± sample sd over the seeds both have (✓); here every row has all five.
- RMSE 8 / 16 / 32: open-loop position RMSE (mm) after 8, 16 or 32 frames.
- One NVIDIA A100-SXM4-40GB per run; the reference controllers ran on CPU.
- Wall times and ms per step: time to the target, not engineered. Training-only time is wall time less the evaluations' own time.

Stopping, the same for both models: a constant learning rate until, from step 2,000 on, the best of the last 5 validation errors
(every 100 steps) is not 1% below the best before them, at most 20,000 steps; then a 1,000-step cosine anneal to 0.05 × the rate.
The checkpoint with the best validation error is kept. Every run stopped by this rule; none reached the cap.

## Training and test error at the selected checkpoint

Anneal gain: the best validation error before the anneal against the final best, in % of the former.

| scene, N, model | field | s0 | s1 | s2 | s3 | s4 | mean ± sample sd (s0–s4) | mean ± sample sd (s1–s4) |
|---|---|---|---|---|---|---|---|---|
| `domino_cascade`, N=8, RF | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=8, RF | plateau step | 3,500 | 3,900 | 2,800 | 3,500 | 3,400 | 3,420 ± 396 | 3,400 ± 455 |
| `domino_cascade`, N=8, RF | steps run | 4,500 | 4,900 | 3,800 | 4,500 | 4,400 | 4,420 ± 396 | 4,400 ± 455 |
| `domino_cascade`, N=8, RF | best step | 4,500 | 4,900 | 3,800 | 4,500 | 3,300 | 4,200 ± 640 | 4,125 ± 714 |
| `domino_cascade`, N=8, RF | best validation RMSE 16 (mm) | 16.417 | 16.682 | 15.794 | 15.089 | 17.906 | 16.378 ± 1.053 | 16.368 ± 1.215 |
| `domino_cascade`, N=8, RF | best validation RMSE before the anneal (mm) | 19.315 | 20.499 | 20.919 | 17.470 | 17.906 | 19.222 ± 1.526 | 19.198 ± 1.762 |
| `domino_cascade`, N=8, RF | anneal gain % | 15.004 | 18.620 | 24.499 | 13.629 | 0.000 | 14.350 ± 9.057 | 14.187 ± 10.449 |
| `domino_cascade`, N=8, RF | wall time (s) | 726.44 | 793.88 | 636.93 | 749.03 | 712.05 | 723.67 ± 57.53 | 722.97 ± 66.41 |
| `domino_cascade`, N=8, RF | training-only time (s) | 698.50 | 763.19 | 612.40 | 720.15 | 684.82 | 695.81 ± 55.27 | 695.14 ± 63.79 |
| `domino_cascade`, N=8, RF | ms per step | 161.430 | 162.017 | 167.613 | 166.450 | 161.829 | 163.868 ± 2.925 | 164.477 ± 2.988 |
| `domino_cascade`, N=8, RF | test RMSE 32 (mm) | 28.090 | 30.021 | 28.616 | 25.159 | 30.698 | 28.517 ± 2.150 | 28.623 ± 2.467 |
| `domino_cascade`, N=8, RF | test RMSE 16 (mm) | 16.968 | 17.853 | 17.175 | 15.629 | 19.395 | 17.404 ± 1.375 | 17.513 ± 1.562 |
| `domino_cascade`, N=8, RF | test RMSE 8 (mm) | 10.076 | 10.281 | 10.321 | 9.250 | 11.664 | 10.318 ± 0.868 | 10.379 ± 0.990 |
| `domino_cascade`, N=8, MLP | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=8, MLP | plateau step | 2,100 | 2,300 | 2,400 | 2,000 | 4,100 | 2,580 ± 864 | 2,700 ± 949 |
| `domino_cascade`, N=8, MLP | steps run | 3,100 | 3,300 | 3,400 | 3,000 | 5,100 | 3,580 ± 864 | 3,700 ± 949 |
| `domino_cascade`, N=8, MLP | best step | 3,100 | 3,300 | 3,400 | 3,000 | 5,100 | 3,580 ± 864 | 3,700 ± 949 |
| `domino_cascade`, N=8, MLP | best validation RMSE 16 (mm) | 35.030 | 35.701 | 35.369 | 35.553 | 33.423 | 35.015 ± 0.925 | 35.011 ± 1.068 |
| `domino_cascade`, N=8, MLP | best validation RMSE before the anneal (mm) | 43.147 | 43.634 | 42.458 | 43.901 | 38.387 | 42.305 ± 2.258 | 42.095 ± 2.550 |
| `domino_cascade`, N=8, MLP | anneal gain % | 18.812 | 18.181 | 16.697 | 19.016 | 12.931 | 17.127 ± 2.515 | 16.706 ± 2.693 |
| `domino_cascade`, N=8, MLP | wall time (s) | 95.54 | 123.53 | 127.06 | 114.64 | 195.52 | 131.26 ± 37.94 | 140.19 ± 37.26 |
| `domino_cascade`, N=8, MLP | training-only time (s) | 93.01 | 120.63 | 124.10 | 112.02 | 191.15 | 128.18 ± 37.21 | 136.97 ± 36.47 |
| `domino_cascade`, N=8, MLP | ms per step | 30.821 | 37.434 | 37.370 | 38.213 | 38.337 | 36.435 ± 3.169 | 37.838 ± 0.507 |
| `domino_cascade`, N=8, MLP | test RMSE 32 (mm) | 80.303 | 78.838 | 76.640 | 78.608 | 70.557 | 76.989 ± 3.825 | 76.161 ± 3.864 |
| `domino_cascade`, N=8, MLP | test RMSE 16 (mm) | 36.265 | 35.352 | 35.055 | 36.613 | 32.971 | 35.251 ± 1.426 | 34.998 ± 1.511 |
| `domino_cascade`, N=8, MLP | test RMSE 8 (mm) | 17.646 | 17.171 | 17.071 | 17.812 | 16.317 | 17.203 ± 0.585 | 17.093 ± 0.613 |
| `domino_cascade`, N=8, RF and MLP | plateau step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 3,420 ± 396; MLP 2,580 ± 864 (n=5) | RF 3,400 ± 455; MLP 2,700 ± 949 (n=4) |
| `domino_cascade`, N=8, RF and MLP | steps run (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 4,420 ± 396; MLP 3,580 ± 864 (n=5) | RF 4,400 ± 455; MLP 3,700 ± 949 (n=4) |
| `domino_cascade`, N=8, RF and MLP | best step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 4,200 ± 640; MLP 3,580 ± 864 (n=5) | RF 4,125 ± 714; MLP 3,700 ± 949 (n=4) |
| `domino_cascade`, N=8, RF and MLP | best validation RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 16.378 ± 1.053; MLP 35.015 ± 0.925 (n=5) | RF 16.368 ± 1.215; MLP 35.011 ± 1.068 (n=4) |
| `domino_cascade`, N=8, RF and MLP | best validation RMSE before the anneal (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 19.222 ± 1.526; MLP 42.305 ± 2.258 (n=5) | RF 19.198 ± 1.762; MLP 42.095 ± 2.550 (n=4) |
| `domino_cascade`, N=8, RF and MLP | anneal gain % (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 14.350 ± 9.057; MLP 17.127 ± 2.515 (n=5) | RF 14.187 ± 10.449; MLP 16.706 ± 2.693 (n=4) |
| `domino_cascade`, N=8, RF and MLP | wall time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 723.67 ± 57.53; MLP 131.26 ± 37.94 (n=5) | RF 722.97 ± 66.41; MLP 140.19 ± 37.26 (n=4) |
| `domino_cascade`, N=8, RF and MLP | training-only time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 695.81 ± 55.27; MLP 128.18 ± 37.21 (n=5) | RF 695.14 ± 63.79; MLP 136.97 ± 36.47 (n=4) |
| `domino_cascade`, N=8, RF and MLP | ms per step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 163.868 ± 2.925; MLP 36.435 ± 3.169 (n=5) | RF 164.477 ± 2.988; MLP 37.838 ± 0.507 (n=4) |
| `domino_cascade`, N=8, RF and MLP | test RMSE 32 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 28.517 ± 2.150; MLP 76.989 ± 3.825 (n=5) | RF 28.623 ± 2.467; MLP 76.161 ± 3.864 (n=4) |
| `domino_cascade`, N=8, RF and MLP | test RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 17.404 ± 1.375; MLP 35.251 ± 1.426 (n=5) | RF 17.513 ± 1.562; MLP 34.998 ± 1.511 (n=4) |
| `domino_cascade`, N=8, RF and MLP | test RMSE 8 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 10.318 ± 0.868; MLP 17.203 ± 0.585 (n=5) | RF 10.379 ± 0.990; MLP 17.093 ± 0.613 (n=4) |
| `rigid_pile`, N=8, RF | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=8, RF | plateau step | 2,600 | 2,900 | 2,000 | 2,000 | 2,000 | 2,300 ± 424 | 2,225 ± 450 |
| `rigid_pile`, N=8, RF | steps run | 3,600 | 3,900 | 3,000 | 3,000 | 3,000 | 3,300 ± 424 | 3,225 ± 450 |
| `rigid_pile`, N=8, RF | best step | 2,900 | 2,400 | 300 | 2,100 | 1,100 | 1,760 ± 1,048 | 1,475 ± 960 |
| `rigid_pile`, N=8, RF | best validation RMSE 16 (mm) | 21.992 | 21.676 | 37.406 | 20.131 | 38.074 | 27.856 ± 9.054 | 29.322 ± 9.745 |
| `rigid_pile`, N=8, RF | best validation RMSE before the anneal (mm) | 22.090 | 21.676 | 37.406 | 20.334 | 38.074 | 27.916 ± 8.995 | 29.372 ± 9.681 |
| `rigid_pile`, N=8, RF | anneal gain % | 0.444 | 0.000 | 0.000 | 0.998 | 0.000 | 0.288 ± 0.441 | 0.249 ± 0.499 |
| `rigid_pile`, N=8, RF | wall time (s) | 637.77 | 656.16 | 524.76 | 533.60 | 511.71 | 572.80 ± 68.46 | 556.56 ± 67.01 |
| `rigid_pile`, N=8, RF | training-only time (s) | 613.38 | 630.79 | 504.46 | 513.01 | 492.10 | 550.75 ± 65.83 | 535.09 ± 64.37 |
| `rigid_pile`, N=8, RF | ms per step | 177.157 | 168.247 | 174.921 | 177.867 | 170.570 | 173.752 ± 4.193 | 172.901 ± 4.314 |
| `rigid_pile`, N=8, RF | test RMSE 32 (mm) | 40.761 | 40.510 | 94.193 | 36.488 | 87.707 | 59.932 ± 28.459 | 64.725 ± 30.442 |
| `rigid_pile`, N=8, RF | test RMSE 16 (mm) | 22.947 | 22.647 | 39.620 | 20.952 | 38.642 | 28.962 ± 9.321 | 30.465 ± 10.038 |
| `rigid_pile`, N=8, RF | test RMSE 8 (mm) | 12.554 | 12.506 | 18.383 | 11.753 | 19.557 | 14.951 ± 3.706 | 15.550 ± 3.990 |
| `rigid_pile`, N=8, MLP | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=8, MLP | plateau step | 2,300 | 2,000 | 2,000 | 2,400 | 2,000 | 2,140 ± 195 | 2,100 ± 200 |
| `rigid_pile`, N=8, MLP | steps run | 3,300 | 3,000 | 3,000 | 3,400 | 3,000 | 3,140 ± 195 | 3,100 ± 200 |
| `rigid_pile`, N=8, MLP | best step | 1,800 | 800 | 1,300 | 2,200 | 1,000 | 1,420 ± 576 | 1,325 ± 618 |
| `rigid_pile`, N=8, MLP | best validation RMSE 16 (mm) | 34.494 | 34.238 | 33.310 | 34.890 | 34.180 | 34.222 ± 0.582 | 34.154 ± 0.649 |
| `rigid_pile`, N=8, MLP | best validation RMSE before the anneal (mm) | 34.494 | 34.238 | 33.310 | 34.890 | 34.180 | 34.222 ± 0.582 | 34.154 ± 0.649 |
| `rigid_pile`, N=8, MLP | anneal gain % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `rigid_pile`, N=8, MLP | wall time (s) | 133.95 | 116.43 | 119.75 | 137.70 | 117.25 | 125.02 ± 10.03 | 122.78 ± 10.04 |
| `rigid_pile`, N=8, MLP | training-only time (s) | 130.17 | 113.19 | 116.34 | 133.86 | 113.86 | 121.48 ± 9.77 | 119.31 ± 9.79 |
| `rigid_pile`, N=8, MLP | ms per step | 40.590 | 38.811 | 39.917 | 40.499 | 39.085 | 39.780 ± 0.808 | 39.578 ± 0.773 |
| `rigid_pile`, N=8, MLP | test RMSE 32 (mm) | 76.091 | 74.070 | 73.861 | 78.842 | 76.399 | 75.853 ± 2.027 | 75.793 ± 2.336 |
| `rigid_pile`, N=8, MLP | test RMSE 16 (mm) | 37.535 | 36.135 | 35.807 | 38.092 | 36.395 | 36.793 ± 0.975 | 36.607 ± 1.019 |
| `rigid_pile`, N=8, MLP | test RMSE 8 (mm) | 18.609 | 17.642 | 17.660 | 18.722 | 17.683 | 18.063 ± 0.551 | 17.927 ± 0.530 |
| `rigid_pile`, N=8, RF and MLP | plateau step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 2,300 ± 424; MLP 2,140 ± 195 (n=5) | RF 2,225 ± 450; MLP 2,100 ± 200 (n=4) |
| `rigid_pile`, N=8, RF and MLP | steps run (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 3,300 ± 424; MLP 3,140 ± 195 (n=5) | RF 3,225 ± 450; MLP 3,100 ± 200 (n=4) |
| `rigid_pile`, N=8, RF and MLP | best step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 1,760 ± 1,048; MLP 1,420 ± 576 (n=5) | RF 1,475 ± 960; MLP 1,325 ± 618 (n=4) |
| `rigid_pile`, N=8, RF and MLP | best validation RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 27.856 ± 9.054; MLP 34.222 ± 0.582 (n=5) | RF 29.322 ± 9.745; MLP 34.154 ± 0.649 (n=4) |
| `rigid_pile`, N=8, RF and MLP | best validation RMSE before the anneal (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 27.916 ± 8.995; MLP 34.222 ± 0.582 (n=5) | RF 29.372 ± 9.681; MLP 34.154 ± 0.649 (n=4) |
| `rigid_pile`, N=8, RF and MLP | anneal gain % (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 0.288 ± 0.441; MLP 0.000 ± 0.000 (n=5) | RF 0.249 ± 0.499; MLP 0.000 ± 0.000 (n=4) |
| `rigid_pile`, N=8, RF and MLP | wall time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 572.80 ± 68.46; MLP 125.02 ± 10.03 (n=5) | RF 556.56 ± 67.01; MLP 122.78 ± 10.04 (n=4) |
| `rigid_pile`, N=8, RF and MLP | training-only time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 550.75 ± 65.83; MLP 121.48 ± 9.77 (n=5) | RF 535.09 ± 64.37; MLP 119.31 ± 9.79 (n=4) |
| `rigid_pile`, N=8, RF and MLP | ms per step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 173.752 ± 4.193; MLP 39.780 ± 0.808 (n=5) | RF 172.901 ± 4.314; MLP 39.578 ± 0.773 (n=4) |
| `rigid_pile`, N=8, RF and MLP | test RMSE 32 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 59.932 ± 28.459; MLP 75.853 ± 2.027 (n=5) | RF 64.725 ± 30.442; MLP 75.793 ± 2.336 (n=4) |
| `rigid_pile`, N=8, RF and MLP | test RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 28.962 ± 9.321; MLP 36.793 ± 0.975 (n=5) | RF 30.465 ± 10.038; MLP 36.607 ± 1.019 (n=4) |
| `rigid_pile`, N=8, RF and MLP | test RMSE 8 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 14.951 ± 3.706; MLP 18.063 ± 0.551 (n=5) | RF 15.550 ± 3.990; MLP 17.927 ± 0.530 (n=4) |
| `clutter_push_mpc`, N=6, RF | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=6, RF | plateau step | 2,900 | 3,900 | 2,900 | 3,100 | 4,400 | 3,440 ± 677 | 3,575 ± 699 |
| `clutter_push_mpc`, N=6, RF | steps run | 3,900 | 4,900 | 3,900 | 4,100 | 5,400 | 4,440 ± 677 | 4,575 ± 699 |
| `clutter_push_mpc`, N=6, RF | best step | 3,700 | 3,600 | 3,300 | 4,100 | 4,200 | 3,780 ± 370 | 3,800 ± 424 |
| `clutter_push_mpc`, N=6, RF | best validation RMSE 16 (mm) | 22.815 | 21.610 | 21.009 | 23.888 | 20.621 | 21.989 ± 1.348 | 21.782 ± 1.462 |
| `clutter_push_mpc`, N=6, RF | best validation RMSE before the anneal (mm) | 24.340 | 21.610 | 22.229 | 29.575 | 20.621 | 23.675 ± 3.568 | 23.509 ± 4.098 |
| `clutter_push_mpc`, N=6, RF | anneal gain % | 6.265 | 0.000 | 5.488 | 19.229 | 0.000 | 6.196 ± 7.860 | 6.179 ± 9.076 |
| `clutter_push_mpc`, N=6, RF | wall time (s) | 670.90 | 818.69 | 665.32 | 707.81 | 911.91 | 754.93 ± 107.26 | 775.93 ± 111.35 |
| `clutter_push_mpc`, N=6, RF | training-only time (s) | 650.11 | 793.20 | 644.61 | 685.88 | 883.67 | 731.49 ± 103.94 | 751.84 ± 107.92 |
| `clutter_push_mpc`, N=6, RF | ms per step | 172.026 | 167.079 | 170.596 | 172.636 | 168.872 | 170.242 ± 2.287 | 169.796 ± 2.376 |
| `clutter_push_mpc`, N=6, RF | test RMSE 32 (mm) | 43.827 | 50.306 | 51.001 | 62.810 | 44.987 | 50.586 ± 7.528 | 52.276 ± 7.519 |
| `clutter_push_mpc`, N=6, RF | test RMSE 16 (mm) | 19.689 | 22.105 | 21.587 | 26.761 | 18.765 | 21.781 ± 3.099 | 22.305 ± 3.314 |
| `clutter_push_mpc`, N=6, RF | test RMSE 8 (mm) | 9.205 | 10.108 | 9.279 | 11.116 | 8.790 | 9.700 ± 0.925 | 9.823 ± 1.019 |
| `clutter_push_mpc`, N=6, MLP | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=6, MLP | plateau step | 2,000 | 2,000 | 2,100 | 2,000 | 2,000 | 2,020 ± 45 | 2,025 ± 50 |
| `clutter_push_mpc`, N=6, MLP | steps run | 3,000 | 3,000 | 3,100 | 3,000 | 3,000 | 3,020 ± 45 | 3,025 ± 50 |
| `clutter_push_mpc`, N=6, MLP | best step | 1,200 | 900 | 2,700 | 1,200 | 900 | 1,380 ± 753 | 1,425 ± 862 |
| `clutter_push_mpc`, N=6, MLP | best validation RMSE 16 (mm) | 51.142 | 49.916 | 50.269 | 49.649 | 49.604 | 50.116 ± 0.632 | 49.859 ± 0.306 |
| `clutter_push_mpc`, N=6, MLP | best validation RMSE before the anneal (mm) | 51.142 | 49.916 | 50.770 | 49.649 | 49.604 | 50.216 ± 0.698 | 49.985 ± 0.541 |
| `clutter_push_mpc`, N=6, MLP | anneal gain % | 0.000 | 0.000 | 0.987 | 0.000 | 0.000 | 0.197 ± 0.441 | 0.247 ± 0.493 |
| `clutter_push_mpc`, N=6, MLP | wall time (s) | 116.90 | 116.09 | 115.08 | 118.07 | 116.49 | 116.53 ± 1.10 | 116.43 ± 1.24 |
| `clutter_push_mpc`, N=6, MLP | training-only time (s) | 114.17 | 113.45 | 112.37 | 115.35 | 113.83 | 113.84 ± 1.08 | 113.75 ± 1.23 |
| `clutter_push_mpc`, N=6, MLP | ms per step | 38.967 | 38.697 | 37.123 | 39.357 | 38.832 | 38.595 ± 0.859 | 38.502 ± 0.963 |
| `clutter_push_mpc`, N=6, MLP | test RMSE 32 (mm) | 115.503 | 117.237 | 128.239 | 117.877 | 114.394 | 118.650 ± 5.535 | 119.437 ± 6.060 |
| `clutter_push_mpc`, N=6, MLP | test RMSE 16 (mm) | 53.149 | 54.835 | 54.896 | 52.712 | 53.803 | 53.879 ± 0.981 | 54.061 ± 1.030 |
| `clutter_push_mpc`, N=6, MLP | test RMSE 8 (mm) | 22.192 | 23.698 | 22.214 | 21.723 | 22.917 | 22.549 ± 0.771 | 22.638 ± 0.860 |
| `clutter_push_mpc`, N=6, RF and MLP | plateau step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 3,440 ± 677; MLP 2,020 ± 45 (n=5) | RF 3,575 ± 699; MLP 2,025 ± 50 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | steps run (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 4,440 ± 677; MLP 3,020 ± 45 (n=5) | RF 4,575 ± 699; MLP 3,025 ± 50 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | best step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 3,780 ± 370; MLP 1,380 ± 753 (n=5) | RF 3,800 ± 424; MLP 1,425 ± 862 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | best validation RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 21.989 ± 1.348; MLP 50.116 ± 0.632 (n=5) | RF 21.782 ± 1.462; MLP 49.859 ± 0.306 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | best validation RMSE before the anneal (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 23.675 ± 3.568; MLP 50.216 ± 0.698 (n=5) | RF 23.509 ± 4.098; MLP 49.985 ± 0.541 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | anneal gain % (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 6.196 ± 7.860; MLP 0.197 ± 0.441 (n=5) | RF 6.179 ± 9.076; MLP 0.247 ± 0.493 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | wall time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 754.93 ± 107.26; MLP 116.53 ± 1.10 (n=5) | RF 775.93 ± 111.35; MLP 116.43 ± 1.24 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | training-only time (s) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 731.49 ± 103.94; MLP 113.84 ± 1.08 (n=5) | RF 751.84 ± 107.92; MLP 113.75 ± 1.23 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | ms per step (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 170.242 ± 2.287; MLP 38.595 ± 0.859 (n=5) | RF 169.796 ± 2.376; MLP 38.502 ± 0.963 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | test RMSE 32 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 50.586 ± 7.528; MLP 118.650 ± 5.535 (n=5) | RF 52.276 ± 7.519; MLP 119.437 ± 6.060 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | test RMSE 16 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 21.781 ± 3.099; MLP 53.879 ± 0.981 (n=5) | RF 22.305 ± 3.314; MLP 54.061 ± 1.030 (n=4) |
| `clutter_push_mpc`, N=6, RF and MLP | test RMSE 8 (mm) (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF 9.700 ± 0.925; MLP 22.549 ± 0.771 (n=5) | RF 9.823 ± 1.019; MLP 22.638 ± 0.860 (n=4) |
| `domino_cascade`, N=8, RF without cutoff | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=8, RF without cutoff | plateau step | 4,500 | 2,600 | 3,500 | 2,000 | 4,200 | 3,360 ± 1,055 | 3,075 ± 971 |
| `domino_cascade`, N=8, RF without cutoff | steps run | 5,500 | 3,600 | 4,500 | 3,000 | 5,200 | 4,360 ± 1,055 | 4,075 ± 971 |
| `domino_cascade`, N=8, RF without cutoff | best step | 5,500 | 3,600 | 4,500 | 3,000 | 4,400 | 4,200 ± 951 | 3,875 ± 709 |
| `domino_cascade`, N=8, RF without cutoff | best validation RMSE 16 (mm) | 14.599 | 16.814 | 15.349 | 17.161 | 15.988 | 15.982 ± 1.048 | 16.328 ± 0.817 |
| `domino_cascade`, N=8, RF without cutoff | best validation RMSE before the anneal (mm) | 15.926 | 22.483 | 19.288 | 24.617 | 17.010 | 19.865 ± 3.655 | 20.850 ± 3.369 |
| `domino_cascade`, N=8, RF without cutoff | anneal gain % | 8.332 | 25.215 | 20.422 | 30.288 | 6.008 | 18.053 ± 10.562 | 20.483 ± 10.457 |
| `domino_cascade`, N=8, RF without cutoff | wall time (s) | 768.05 | 493.24 | 609.02 | 407.15 | 702.65 | 596.02 ± 147.79 | 553.01 ± 129.59 |
| `domino_cascade`, N=8, RF without cutoff | training-only time (s) | 739.34 | 474.95 | 586.26 | 392.07 | 676.29 | 573.78 ± 142.18 | 532.39 ± 124.63 |
| `domino_cascade`, N=8, RF without cutoff | ms per step | 139.646 | 137.011 | 135.339 | 135.716 | 135.124 | 136.567 ± 1.870 | 135.798 ± 0.845 |
| `domino_cascade`, N=8, RF without cutoff | test RMSE 32 (mm) | 25.525 | 30.905 | 26.679 | 29.654 | 26.540 | 27.861 ± 2.296 | 28.444 ± 2.180 |
| `domino_cascade`, N=8, RF without cutoff | test RMSE 16 (mm) | 15.318 | 17.848 | 15.978 | 18.103 | 16.404 | 16.730 ± 1.204 | 17.083 ± 1.050 |
| `domino_cascade`, N=8, RF without cutoff | test RMSE 8 (mm) | 8.945 | 10.340 | 9.139 | 10.507 | 9.554 | 9.697 ± 0.701 | 9.885 ± 0.648 |
| `rigid_pile`, N=8, RF without cutoff | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=8, RF without cutoff | plateau step | 2,200 | 4,600 | 2,000 | 2,300 | 3,600 | 2,940 ± 1,122 | 3,125 ± 1,204 |
| `rigid_pile`, N=8, RF without cutoff | steps run | 3,200 | 5,600 | 3,000 | 3,300 | 4,600 | 3,940 ± 1,122 | 4,125 ± 1,204 |
| `rigid_pile`, N=8, RF without cutoff | best step | 2,300 | 4,700 | 100 | 2,300 | 3,900 | 2,660 ± 1,769 | 2,750 ± 2,029 |
| `rigid_pile`, N=8, RF without cutoff | best validation RMSE 16 (mm) | 21.841 | 21.872 | 43.400 | 21.697 | 22.364 | 26.235 ± 9.599 | 27.333 ± 10.715 |
| `rigid_pile`, N=8, RF without cutoff | best validation RMSE before the anneal (mm) | 21.858 | 21.973 | 43.400 | 21.697 | 22.581 | 26.302 ± 9.564 | 27.413 ± 10.665 |
| `rigid_pile`, N=8, RF without cutoff | anneal gain % | 0.078 | 0.460 | 0.000 | 0.000 | 0.961 | 0.300 ± 0.416 | 0.355 ± 0.458 |
| `rigid_pile`, N=8, RF without cutoff | wall time (s) | 473.14 | 820.39 | 422.30 | 474.02 | 672.08 | 572.39 ± 168.45 | 597.20 ± 183.65 |
| `rigid_pile`, N=8, RF without cutoff | training-only time (s) | 455.71 | 789.53 | 406.39 | 456.31 | 647.01 | 550.99 ± 162.08 | 574.81 ± 176.75 |
| `rigid_pile`, N=8, RF without cutoff | ms per step | 147.856 | 146.499 | 140.767 | 143.644 | 146.105 | 144.974 ± 2.801 | 144.254 ± 2.646 |
| `rigid_pile`, N=8, RF without cutoff | test RMSE 32 (mm) | 41.534 | 44.270 | 112.904 | 41.108 | 41.519 | 56.267 ± 31.686 | 59.950 ± 35.330 |
| `rigid_pile`, N=8, RF without cutoff | test RMSE 16 (mm) | 23.126 | 24.262 | 44.734 | 22.712 | 23.174 | 27.602 ± 9.594 | 28.721 ± 10.695 |
| `rigid_pile`, N=8, RF without cutoff | test RMSE 8 (mm) | 12.715 | 13.046 | 20.836 | 12.612 | 12.542 | 14.350 ± 3.631 | 14.759 ± 4.057 |
| `clutter_push_mpc`, N=6, RF without cutoff | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=6, RF without cutoff | plateau step | 4,400 | 3,700 | 2,900 | 2,600 | 2,900 | 3,300 ± 738 | 3,025 ± 472 |
| `clutter_push_mpc`, N=6, RF without cutoff | steps run | 5,400 | 4,700 | 3,900 | 3,600 | 3,900 | 4,300 ± 738 | 4,025 ± 472 |
| `clutter_push_mpc`, N=6, RF without cutoff | best step | 4,700 | 4,100 | 3,800 | 3,400 | 3,900 | 3,980 ± 476 | 3,800 ± 294 |
| `clutter_push_mpc`, N=6, RF without cutoff | best validation RMSE 16 (mm) | 18.507 | 20.134 | 17.925 | 22.255 | 24.374 | 20.639 ± 2.680 | 21.172 ± 2.772 |
| `clutter_push_mpc`, N=6, RF without cutoff | best validation RMSE before the anneal (mm) | 19.436 | 20.639 | 20.288 | 24.377 | 27.329 | 22.414 ± 3.337 | 23.158 ± 3.340 |
| `clutter_push_mpc`, N=6, RF without cutoff | anneal gain % | 4.780 | 2.447 | 11.647 | 8.705 | 10.813 | 7.678 ± 3.950 | 8.403 ± 4.159 |
| `clutter_push_mpc`, N=6, RF without cutoff | wall time (s) | 766.06 | 676.31 | 549.87 | 519.61 | 556.44 | 613.66 ± 104.09 | 575.56 ± 69.06 |
| `clutter_push_mpc`, N=6, RF without cutoff | training-only time (s) | 742.84 | 655.71 | 533.02 | 503.79 | 539.35 | 594.94 ± 101.00 | 557.97 ± 66.98 |
| `clutter_push_mpc`, N=6, RF without cutoff | ms per step | 141.863 | 143.897 | 140.993 | 144.336 | 142.677 | 142.753 ± 1.388 | 142.976 ± 1.497 |
| `clutter_push_mpc`, N=6, RF without cutoff | test RMSE 32 (mm) | 46.549 | 43.447 | 44.301 | 43.591 | 48.447 | 45.267 ± 2.169 | 44.947 ± 2.363 |
| `clutter_push_mpc`, N=6, RF without cutoff | test RMSE 16 (mm) | 21.072 | 20.249 | 20.983 | 20.529 | 22.738 | 21.114 ± 0.968 | 21.125 ± 1.117 |
| `clutter_push_mpc`, N=6, RF without cutoff | test RMSE 8 (mm) | 9.708 | 9.707 | 9.827 | 9.924 | 10.078 | 9.849 ± 0.157 | 9.884 ± 0.157 |
| `domino_cascade`, N=14, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=14, MLP trained at N | plateau step | 4,200 | 2,700 | 2,500 | 2,200 | 2,200 | 2,760 ± 832 | 2,400 ± 245 |
| `domino_cascade`, N=14, MLP trained at N | steps run | 5,200 | 3,700 | 3,500 | 3,200 | 3,200 | 3,760 ± 832 | 3,400 ± 245 |
| `domino_cascade`, N=14, MLP trained at N | best step | 5,200 | 3,700 | 3,500 | 3,200 | 3,200 | 3,760 ± 832 | 3,400 ± 245 |
| `domino_cascade`, N=14, MLP trained at N | best validation RMSE 16 (mm) | 37.551 | 38.738 | 39.828 | 41.561 | 40.803 | 39.696 ± 1.600 | 40.233 ± 1.223 |
| `domino_cascade`, N=14, MLP trained at N | best validation RMSE before the anneal (mm) | 41.968 | 43.839 | 44.509 | 45.250 | 45.863 | 44.286 ± 1.503 | 44.865 ± 0.880 |
| `domino_cascade`, N=14, MLP trained at N | anneal gain % | 10.525 | 11.636 | 10.517 | 8.152 | 11.033 | 10.373 ± 1.324 | 10.335 ± 1.525 |
| `domino_cascade`, N=14, MLP trained at N | wall time (s) | 199.15 | 142.47 | 135.38 | 118.74 | 118.92 | 142.93 ± 33.09 | 128.88 ± 11.96 |
| `domino_cascade`, N=14, MLP trained at N | training-only time (s) | 194.67 | 139.23 | 132.34 | 115.90 | 116.09 | 139.65 ± 32.40 | 125.89 ± 11.77 |
| `domino_cascade`, N=14, MLP trained at N | ms per step | 38.298 | 38.506 | 38.680 | 37.108 | 37.162 | 37.951 ± 0.757 | 37.864 ± 0.845 |
| `domino_cascade`, N=14, MLP trained at N | test RMSE 32 (mm) | 91.654 | 93.409 | 97.468 | 98.531 | 102.567 | 96.726 ± 4.320 | 97.994 ± 3.764 |
| `domino_cascade`, N=14, MLP trained at N | test RMSE 16 (mm) | 37.938 | 39.804 | 40.333 | 40.792 | 42.450 | 40.263 ± 1.634 | 40.845 ± 1.144 |
| `domino_cascade`, N=14, MLP trained at N | test RMSE 8 (mm) | 17.379 | 18.021 | 18.293 | 18.312 | 18.822 | 18.165 ± 0.526 | 18.362 ± 0.334 |
| `domino_cascade`, N=20, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=20, MLP trained at N | plateau step | 2,900 | 2,000 | 2,800 | 2,500 | 2,200 | 2,480 ± 383 | 2,375 ± 350 |
| `domino_cascade`, N=20, MLP trained at N | steps run | 3,900 | 3,000 | 3,800 | 3,500 | 3,200 | 3,480 ± 383 | 3,375 ± 350 |
| `domino_cascade`, N=20, MLP trained at N | best step | 3,900 | 3,000 | 3,800 | 3,500 | 3,200 | 3,480 ± 383 | 3,375 ± 350 |
| `domino_cascade`, N=20, MLP trained at N | best validation RMSE 16 (mm) | 39.296 | 38.669 | 36.917 | 38.131 | 38.629 | 38.328 ± 0.891 | 38.087 ± 0.817 |
| `domino_cascade`, N=20, MLP trained at N | best validation RMSE before the anneal (mm) | 41.964 | 41.862 | 39.888 | 40.514 | 41.413 | 41.128 ± 0.899 | 40.919 ± 0.887 |
| `domino_cascade`, N=20, MLP trained at N | anneal gain % | 6.358 | 7.627 | 7.448 | 5.882 | 6.723 | 6.808 ± 0.733 | 6.920 ± 0.795 |
| `domino_cascade`, N=20, MLP trained at N | wall time (s) | 150.77 | 114.89 | 146.26 | 135.05 | 123.11 | 134.02 ± 15.14 | 129.83 ± 13.73 |
| `domino_cascade`, N=20, MLP trained at N | training-only time (s) | 147.31 | 112.24 | 142.94 | 131.94 | 120.34 | 130.95 ± 14.79 | 126.86 ± 13.43 |
| `domino_cascade`, N=20, MLP trained at N | ms per step | 38.659 | 38.298 | 38.489 | 38.586 | 38.472 | 38.501 ± 0.136 | 38.461 ± 0.120 |
| `domino_cascade`, N=20, MLP trained at N | test RMSE 32 (mm) | 97.557 | 96.659 | 95.454 | 93.873 | 96.344 | 95.977 ± 1.396 | 95.582 ± 1.249 |
| `domino_cascade`, N=20, MLP trained at N | test RMSE 16 (mm) | 40.392 | 39.608 | 38.780 | 38.868 | 40.363 | 39.602 ± 0.777 | 39.405 ± 0.739 |
| `domino_cascade`, N=20, MLP trained at N | test RMSE 8 (mm) | 17.831 | 17.244 | 17.104 | 17.131 | 17.547 | 17.371 ± 0.311 | 17.256 ± 0.203 |
| `domino_cascade`, N=32, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=32, MLP trained at N | plateau step | 2,300 | 2,000 | 2,200 | 2,400 | 2,200 | 2,220 ± 148 | 2,200 ± 163 |
| `domino_cascade`, N=32, MLP trained at N | steps run | 3,300 | 3,000 | 3,200 | 3,400 | 3,200 | 3,220 ± 148 | 3,200 ± 163 |
| `domino_cascade`, N=32, MLP trained at N | best step | 3,100 | 2,800 | 3,200 | 3,400 | 3,100 | 3,120 ± 217 | 3,125 ± 250 |
| `domino_cascade`, N=32, MLP trained at N | best validation RMSE 16 (mm) | 34.226 | 35.076 | 34.248 | 34.634 | 35.148 | 34.666 ± 0.439 | 34.776 ± 0.419 |
| `domino_cascade`, N=32, MLP trained at N | best validation RMSE before the anneal (mm) | 35.456 | 36.078 | 35.533 | 35.590 | 35.972 | 35.726 ± 0.280 | 35.793 ± 0.272 |
| `domino_cascade`, N=32, MLP trained at N | anneal gain % | 3.469 | 2.777 | 3.616 | 2.686 | 2.291 | 2.968 ± 0.558 | 2.843 ± 0.557 |
| `domino_cascade`, N=32, MLP trained at N | wall time (s) | 126.47 | 110.14 | 122.50 | 131.13 | 121.84 | 122.42 ± 7.80 | 121.40 ± 8.62 |
| `domino_cascade`, N=32, MLP trained at N | training-only time (s) | 123.58 | 107.51 | 119.74 | 128.15 | 119.02 | 119.60 ± 7.67 | 118.61 ± 8.48 |
| `domino_cascade`, N=32, MLP trained at N | ms per step | 38.326 | 36.714 | 38.282 | 38.569 | 38.075 | 37.993 ± 0.736 | 37.910 ± 0.823 |
| `domino_cascade`, N=32, MLP trained at N | test RMSE 32 (mm) | 80.357 | 82.256 | 81.341 | 81.936 | 81.198 | 81.418 ± 0.733 | 81.683 ± 0.498 |
| `domino_cascade`, N=32, MLP trained at N | test RMSE 16 (mm) | 35.183 | 36.037 | 35.587 | 35.940 | 36.079 | 35.765 ± 0.379 | 35.911 ± 0.224 |
| `domino_cascade`, N=32, MLP trained at N | test RMSE 8 (mm) | 15.082 | 15.306 | 15.154 | 15.344 | 15.398 | 15.257 ± 0.133 | 15.300 ± 0.105 |
| `rigid_pile`, N=14, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=14, MLP trained at N | plateau step | 2,100 | 2,000 | 2,000 | 2,000 | 2,700 | 2,160 ± 305 | 2,175 ± 350 |
| `rigid_pile`, N=14, MLP trained at N | steps run | 3,100 | 3,000 | 3,000 | 3,000 | 3,700 | 3,160 ± 305 | 3,175 ± 350 |
| `rigid_pile`, N=14, MLP trained at N | best step | 2,300 | 1,600 | 2,200 | 1,200 | 2,700 | 2,000 ± 596 | 1,925 ± 660 |
| `rigid_pile`, N=14, MLP trained at N | best validation RMSE 16 (mm) | 56.101 | 54.531 | 54.870 | 54.552 | 55.567 | 55.124 ± 0.688 | 54.880 ± 0.484 |
| `rigid_pile`, N=14, MLP trained at N | best validation RMSE before the anneal (mm) | 56.170 | 54.531 | 54.982 | 54.552 | 55.567 | 55.160 ± 0.704 | 54.908 ± 0.486 |
| `rigid_pile`, N=14, MLP trained at N | anneal gain % | 0.123 | 0.000 | 0.204 | 0.000 | 0.000 | 0.065 ± 0.094 | 0.051 ± 0.102 |
| `rigid_pile`, N=14, MLP trained at N | wall time (s) | 122.15 | 117.70 | 116.32 | 118.56 | 133.59 | 121.66 ± 7.01 | 121.54 ± 8.08 |
| `rigid_pile`, N=14, MLP trained at N | training-only time (s) | 118.66 | 114.32 | 113.09 | 115.26 | 129.43 | 118.15 ± 6.64 | 118.02 ± 7.65 |
| `rigid_pile`, N=14, MLP trained at N | ms per step | 39.404 | 39.233 | 38.773 | 39.520 | 36.107 | 38.607 ± 1.426 | 38.408 ± 1.565 |
| `rigid_pile`, N=14, MLP trained at N | test RMSE 32 (mm) | 109.722 | 109.042 | 107.628 | 109.404 | 110.002 | 109.160 ± 0.928 | 109.019 ± 1.008 |
| `rigid_pile`, N=14, MLP trained at N | test RMSE 16 (mm) | 57.052 | 56.572 | 56.695 | 56.458 | 57.371 | 56.830 ± 0.376 | 56.774 ± 0.410 |
| `rigid_pile`, N=14, MLP trained at N | test RMSE 8 (mm) | 31.053 | 30.873 | 31.473 | 30.709 | 31.244 | 31.070 ± 0.301 | 31.075 ± 0.347 |
| `rigid_pile`, N=20, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=20, MLP trained at N | plateau step | 2,000 | 2,000 | 2,100 | 2,000 | 2,400 | 2,100 ± 173 | 2,125 ± 189 |
| `rigid_pile`, N=20, MLP trained at N | steps run | 3,000 | 3,000 | 3,100 | 3,000 | 3,400 | 3,100 ± 173 | 3,125 ± 189 |
| `rigid_pile`, N=20, MLP trained at N | best step | 2,300 | 2,400 | 2,200 | 1,900 | 2,000 | 2,160 ± 207 | 2,125 ± 222 |
| `rigid_pile`, N=20, MLP trained at N | best validation RMSE 16 (mm) | 68.651 | 67.839 | 67.475 | 68.481 | 67.608 | 68.011 ± 0.527 | 67.851 ± 0.446 |
| `rigid_pile`, N=20, MLP trained at N | best validation RMSE before the anneal (mm) | 68.836 | 68.094 | 67.648 | 68.481 | 67.608 | 68.133 ± 0.531 | 67.958 ± 0.413 |
| `rigid_pile`, N=20, MLP trained at N | anneal gain % | 0.269 | 0.374 | 0.256 | 0.000 | 0.000 | 0.180 ± 0.170 | 0.158 ± 0.188 |
| `rigid_pile`, N=20, MLP trained at N | wall time (s) | 117.72 | 117.66 | 122.11 | 117.56 | 134.34 | 121.88 ± 7.23 | 122.92 ± 7.91 |
| `rigid_pile`, N=20, MLP trained at N | training-only time (s) | 114.30 | 114.30 | 118.61 | 114.26 | 130.51 | 118.40 ± 7.03 | 119.42 ± 7.67 |
| `rigid_pile`, N=20, MLP trained at N | ms per step | 39.242 | 39.221 | 39.391 | 39.188 | 39.511 | 39.311 ± 0.136 | 39.328 ± 0.151 |
| `rigid_pile`, N=20, MLP trained at N | test RMSE 32 (mm) | 132.001 | 134.101 | 133.457 | 132.864 | 133.563 | 133.197 ± 0.800 | 133.496 ± 0.507 |
| `rigid_pile`, N=20, MLP trained at N | test RMSE 16 (mm) | 69.290 | 69.713 | 68.998 | 68.985 | 69.356 | 69.268 ± 0.300 | 69.263 ± 0.346 |
| `rigid_pile`, N=20, MLP trained at N | test RMSE 8 (mm) | 39.015 | 38.795 | 38.354 | 38.344 | 38.677 | 38.637 ± 0.290 | 38.542 ± 0.229 |
| `rigid_pile`, N=32, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=32, MLP trained at N | plateau step | 3,000 | 2,800 | 2,100 | 2,100 | 2,900 | 2,580 ± 444 | 2,475 ± 435 |
| `rigid_pile`, N=32, MLP trained at N | steps run | 4,000 | 3,800 | 3,100 | 3,100 | 3,900 | 3,580 ± 444 | 3,475 ± 435 |
| `rigid_pile`, N=32, MLP trained at N | best step | 3,900 | 3,400 | 2,500 | 2,900 | 3,900 | 3,320 ± 618 | 3,175 ± 608 |
| `rigid_pile`, N=32, MLP trained at N | best validation RMSE 16 (mm) | 99.543 | 99.137 | 100.349 | 98.466 | 99.429 | 99.385 ± 0.682 | 99.345 ± 0.781 |
| `rigid_pile`, N=32, MLP trained at N | best validation RMSE before the anneal (mm) | 100.311 | 100.515 | 102.260 | 100.047 | 100.541 | 100.735 ± 0.875 | 100.841 ± 0.973 |
| `rigid_pile`, N=32, MLP trained at N | anneal gain % | 0.766 | 1.371 | 1.869 | 1.580 | 1.106 | 1.338 ± 0.425 | 1.482 ± 0.323 |
| `rigid_pile`, N=32, MLP trained at N | wall time (s) | 156.58 | 152.08 | 112.34 | 125.58 | 153.43 | 140.00 ± 19.84 | 135.86 ± 20.25 |
| `rigid_pile`, N=32, MLP trained at N | training-only time (s) | 152.13 | 147.77 | 108.97 | 122.08 | 149.04 | 136.00 ± 19.32 | 131.96 ± 19.73 |
| `rigid_pile`, N=32, MLP trained at N | ms per step | 39.144 | 40.020 | 36.239 | 40.510 | 39.340 | 39.051 ± 1.663 | 39.027 ± 1.920 |
| `rigid_pile`, N=32, MLP trained at N | test RMSE 32 (mm) | 186.939 | 187.836 | 192.394 | 184.413 | 189.596 | 188.236 ± 2.983 | 188.560 ± 3.341 |
| `rigid_pile`, N=32, MLP trained at N | test RMSE 16 (mm) | 100.027 | 100.056 | 101.839 | 99.834 | 100.915 | 100.534 ± 0.840 | 100.661 ± 0.913 |
| `rigid_pile`, N=32, MLP trained at N | test RMSE 8 (mm) | 56.059 | 56.359 | 56.976 | 56.550 | 56.280 | 56.445 ± 0.345 | 56.541 ± 0.311 |
| `clutter_push_mpc`, N=10, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=10, MLP trained at N | plateau step | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 ± 0 | 2,000 ± 0 |
| `clutter_push_mpc`, N=10, MLP trained at N | steps run | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 ± 0 | 3,000 ± 0 |
| `clutter_push_mpc`, N=10, MLP trained at N | best step | 700 | 900 | 800 | 900 | 700 | 800 ± 100 | 825 ± 96 |
| `clutter_push_mpc`, N=10, MLP trained at N | best validation RMSE 16 (mm) | 46.147 | 46.240 | 46.630 | 46.794 | 46.342 | 46.431 ± 0.272 | 46.501 ± 0.256 |
| `clutter_push_mpc`, N=10, MLP trained at N | best validation RMSE before the anneal (mm) | 46.147 | 46.240 | 46.630 | 46.794 | 46.342 | 46.431 ± 0.272 | 46.501 ± 0.256 |
| `clutter_push_mpc`, N=10, MLP trained at N | anneal gain % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `clutter_push_mpc`, N=10, MLP trained at N | wall time (s) | 116.34 | 116.60 | 118.72 | 118.30 | 118.89 | 117.77 ± 1.21 | 118.13 ± 1.05 |
| `clutter_push_mpc`, N=10, MLP trained at N | training-only time (s) | 113.70 | 113.92 | 115.99 | 115.58 | 116.15 | 115.07 ± 1.17 | 115.41 ± 1.02 |
| `clutter_push_mpc`, N=10, MLP trained at N | ms per step | 38.779 | 38.866 | 39.574 | 39.433 | 39.631 | 39.257 ± 0.404 | 39.376 ± 0.350 |
| `clutter_push_mpc`, N=10, MLP trained at N | test RMSE 32 (mm) | 98.059 | 97.779 | 101.985 | 102.037 | 97.701 | 99.512 ± 2.285 | 99.876 ± 2.466 |
| `clutter_push_mpc`, N=10, MLP trained at N | test RMSE 16 (mm) | 47.434 | 46.417 | 47.457 | 47.941 | 47.796 | 47.409 ± 0.596 | 47.403 ± 0.688 |
| `clutter_push_mpc`, N=10, MLP trained at N | test RMSE 8 (mm) | 21.594 | 20.607 | 21.056 | 21.111 | 21.693 | 21.212 ± 0.441 | 21.117 ± 0.446 |
| `clutter_push_mpc`, N=14, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=14, MLP trained at N | plateau step | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 ± 0 | 2,000 ± 0 |
| `clutter_push_mpc`, N=14, MLP trained at N | steps run | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 ± 0 | 3,000 ± 0 |
| `clutter_push_mpc`, N=14, MLP trained at N | best step | 900 | 900 | 900 | 900 | 1,100 | 940 ± 89 | 950 ± 100 |
| `clutter_push_mpc`, N=14, MLP trained at N | best validation RMSE 16 (mm) | 43.089 | 43.141 | 42.816 | 43.958 | 43.276 | 43.256 ± 0.427 | 43.298 ± 0.481 |
| `clutter_push_mpc`, N=14, MLP trained at N | best validation RMSE before the anneal (mm) | 43.089 | 43.141 | 42.816 | 43.958 | 43.276 | 43.256 ± 0.427 | 43.298 ± 0.481 |
| `clutter_push_mpc`, N=14, MLP trained at N | anneal gain % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `clutter_push_mpc`, N=14, MLP trained at N | wall time (s) | 116.45 | 120.50 | 116.54 | 123.23 | 117.17 | 118.78 ± 2.99 | 119.36 ± 3.11 |
| `clutter_push_mpc`, N=14, MLP trained at N | training-only time (s) | 113.84 | 117.74 | 113.85 | 120.46 | 114.43 | 116.06 ± 2.95 | 116.62 ± 3.08 |
| `clutter_push_mpc`, N=14, MLP trained at N | ms per step | 38.818 | 40.168 | 38.847 | 41.076 | 39.056 | 39.593 ± 0.997 | 39.787 ± 1.037 |
| `clutter_push_mpc`, N=14, MLP trained at N | test RMSE 32 (mm) | 92.206 | 91.053 | 90.934 | 92.031 | 96.734 | 92.592 ± 2.384 | 92.688 ± 2.742 |
| `clutter_push_mpc`, N=14, MLP trained at N | test RMSE 16 (mm) | 42.880 | 42.690 | 42.221 | 42.461 | 43.785 | 42.807 ± 0.600 | 42.789 ± 0.691 |
| `clutter_push_mpc`, N=14, MLP trained at N | test RMSE 8 (mm) | 18.634 | 18.481 | 18.280 | 18.214 | 18.576 | 18.437 ± 0.183 | 18.388 ± 0.169 |
| `clutter_push_mpc`, N=20, MLP trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=20, MLP trained at N | plateau step | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 ± 0 | 2,000 ± 0 |
| `clutter_push_mpc`, N=20, MLP trained at N | steps run | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 ± 0 | 3,000 ± 0 |
| `clutter_push_mpc`, N=20, MLP trained at N | best step | 1,300 | 1,300 | 1,400 | 1,500 | 1,100 | 1,320 ± 148 | 1,325 ± 171 |
| `clutter_push_mpc`, N=20, MLP trained at N | best validation RMSE 16 (mm) | 42.993 | 42.974 | 43.056 | 43.072 | 42.832 | 42.985 ± 0.095 | 42.983 ± 0.110 |
| `clutter_push_mpc`, N=20, MLP trained at N | best validation RMSE before the anneal (mm) | 42.993 | 42.974 | 43.056 | 43.072 | 42.832 | 42.985 ± 0.095 | 42.983 ± 0.110 |
| `clutter_push_mpc`, N=20, MLP trained at N | anneal gain % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `clutter_push_mpc`, N=20, MLP trained at N | wall time (s) | 117.72 | 116.36 | 120.17 | 118.45 | 118.19 | 118.18 ± 1.37 | 118.29 ± 1.56 |
| `clutter_push_mpc`, N=20, MLP trained at N | training-only time (s) | 115.01 | 113.69 | 117.38 | 115.73 | 115.46 | 115.46 ± 1.33 | 115.57 ± 1.51 |
| `clutter_push_mpc`, N=20, MLP trained at N | ms per step | 39.239 | 38.788 | 40.055 | 39.484 | 39.395 | 39.392 ± 0.457 | 39.431 ± 0.519 |
| `clutter_push_mpc`, N=20, MLP trained at N | test RMSE 32 (mm) | 89.053 | 90.462 | 90.572 | 92.607 | 87.536 | 90.046 ± 1.890 | 90.294 ± 2.087 |
| `clutter_push_mpc`, N=20, MLP trained at N | test RMSE 16 (mm) | 42.026 | 42.259 | 42.361 | 42.703 | 42.598 | 42.389 ± 0.270 | 42.480 ± 0.205 |
| `clutter_push_mpc`, N=20, MLP trained at N | test RMSE 8 (mm) | 18.443 | 18.504 | 18.555 | 18.559 | 19.065 | 18.625 ± 0.250 | 18.671 ± 0.264 |
| `domino_cascade`, N=14, RF trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `domino_cascade`, N=14, RF trained at N | plateau step | 3,600 | 3,000 | 3,000 | 5,600 | 3,100 | 3,660 ± 1,113 | 3,675 ± 1,284 |
| `domino_cascade`, N=14, RF trained at N | steps run | 4,600 | 4,000 | 4,000 | 6,600 | 4,100 | 4,660 ± 1,113 | 4,675 ± 1,284 |
| `domino_cascade`, N=14, RF trained at N | best step | 4,500 | 4,000 | 4,000 | 6,500 | 3,900 | 4,580 ± 1,099 | 4,600 ± 1,268 |
| `domino_cascade`, N=14, RF trained at N | best validation RMSE 16 (mm) | 12.003 | 12.161 | 13.538 | 13.978 | 12.032 | 12.742 ± 0.942 | 12.927 ± 0.977 |
| `domino_cascade`, N=14, RF trained at N | best validation RMSE before the anneal (mm) | 13.413 | 14.696 | 14.491 | 17.001 | 15.129 | 14.946 ± 1.311 | 15.329 ± 1.146 |
| `domino_cascade`, N=14, RF trained at N | anneal gain % | 10.512 | 17.250 | 6.576 | 17.781 | 20.471 | 14.518 ± 5.759 | 15.520 ± 6.127 |
| `domino_cascade`, N=14, RF trained at N | wall time (s) | 764.64 | 675.26 | 661.94 | 1,091.10 | 682.36 | 775.06 ± 181.20 | 777.67 ± 209.13 |
| `domino_cascade`, N=14, RF trained at N | training-only time (s) | 735.96 | 649.90 | 636.85 | 1,049.81 | 656.74 | 745.85 ± 174.29 | 748.33 ± 201.16 |
| `domino_cascade`, N=14, RF trained at N | ms per step | 166.227 | 168.814 | 165.485 | 165.318 | 166.429 | 166.455 ± 1.401 | 166.511 ± 1.611 |
| `domino_cascade`, N=14, RF trained at N | test RMSE 32 (mm) | 22.171 | 24.690 | 27.547 | 29.131 | 22.696 | 25.247 ± 3.027 | 26.016 ± 2.877 |
| `domino_cascade`, N=14, RF trained at N | test RMSE 16 (mm) | 12.599 | 13.258 | 14.688 | 15.224 | 12.704 | 13.695 ± 1.194 | 13.969 ± 1.183 |
| `domino_cascade`, N=14, RF trained at N | test RMSE 8 (mm) | 7.070 | 7.073 | 7.822 | 8.011 | 6.904 | 7.376 ± 0.503 | 7.452 ± 0.546 |
| `rigid_pile`, N=14, RF trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `rigid_pile`, N=14, RF trained at N | plateau step | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 | 2,000 ± 0 | 2,000 ± 0 |
| `rigid_pile`, N=14, RF trained at N | steps run | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 | 3,000 ± 0 | 3,000 ± 0 |
| `rigid_pile`, N=14, RF trained at N | best step | 1,200 | 1,100 | 1,500 | 1,800 | 1,500 | 1,420 ± 277 | 1,475 ± 287 |
| `rigid_pile`, N=14, RF trained at N | best validation RMSE 16 (mm) | 40.450 | 42.146 | 39.469 | 40.756 | 39.031 | 40.370 ± 1.216 | 40.351 ± 1.403 |
| `rigid_pile`, N=14, RF trained at N | best validation RMSE before the anneal (mm) | 40.450 | 42.146 | 39.469 | 40.756 | 39.031 | 40.370 ± 1.216 | 40.351 ± 1.403 |
| `rigid_pile`, N=14, RF trained at N | anneal gain % | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `rigid_pile`, N=14, RF trained at N | wall time (s) | 535.42 | 542.22 | 524.94 | 532.68 | 520.01 | 531.05 ± 8.74 | 529.96 ± 9.69 |
| `rigid_pile`, N=14, RF trained at N | training-only time (s) | 515.27 | 521.58 | 505.05 | 512.04 | 500.02 | 510.79 ± 8.47 | 509.67 ± 9.34 |
| `rigid_pile`, N=14, RF trained at N | ms per step | 178.474 | 180.741 | 174.978 | 177.559 | 173.338 | 177.018 ± 2.915 | 176.654 ± 3.231 |
| `rigid_pile`, N=14, RF trained at N | test RMSE 32 (mm) | 64.712 | 67.958 | 64.658 | 66.544 | 67.796 | 66.334 ± 1.601 | 66.739 ± 1.524 |
| `rigid_pile`, N=14, RF trained at N | test RMSE 16 (mm) | 38.782 | 40.268 | 38.765 | 39.850 | 39.963 | 39.526 ± 0.703 | 39.712 ± 0.655 |
| `rigid_pile`, N=14, RF trained at N | test RMSE 8 (mm) | 20.804 | 21.600 | 21.170 | 21.336 | 21.404 | 21.263 ± 0.299 | 21.377 ± 0.178 |
| `clutter_push_mpc`, N=10, RF trained at N | stop reason | plateau | plateau | plateau | plateau | plateau | 5/5 plateau | — |
| `clutter_push_mpc`, N=10, RF trained at N | plateau step | 2,600 | 4,100 | 2,800 | 3,300 | 3,400 | 3,240 ± 586 | 3,400 ± 535 |
| `clutter_push_mpc`, N=10, RF trained at N | steps run | 3,600 | 5,100 | 3,800 | 4,300 | 4,400 | 4,240 ± 586 | 4,400 ± 535 |
| `clutter_push_mpc`, N=10, RF trained at N | best step | 3,500 | 3,600 | 3,800 | 4,100 | 4,300 | 3,860 ± 336 | 3,950 ± 311 |
| `clutter_push_mpc`, N=10, RF trained at N | best validation RMSE 16 (mm) | 23.247 | 22.440 | 23.906 | 23.038 | 24.616 | 23.449 ± 0.836 | 23.500 ± 0.957 |
| `clutter_push_mpc`, N=10, RF trained at N | best validation RMSE before the anneal (mm) | 24.265 | 22.440 | 24.194 | 24.032 | 24.907 | 23.968 ± 0.916 | 23.893 ± 1.041 |
| `clutter_push_mpc`, N=10, RF trained at N | anneal gain % | 4.195 | 0.000 | 1.190 | 4.136 | 1.168 | 2.138 ± 1.913 | 1.624 ± 1.765 |
| `clutter_push_mpc`, N=10, RF trained at N | wall time (s) | 614.66 | 863.45 | 636.40 | 735.27 | 752.57 | 720.47 ± 99.95 | 746.92 ± 93.03 |
| `clutter_push_mpc`, N=10, RF trained at N | training-only time (s) | 595.41 | 836.51 | 616.57 | 712.39 | 729.19 | 698.01 ± 96.85 | 723.66 ± 90.11 |
| `clutter_push_mpc`, N=10, RF trained at N | ms per step | 170.738 | 169.303 | 167.474 | 170.993 | 171.038 | 169.909 ± 1.536 | 169.702 ± 1.691 |
| `clutter_push_mpc`, N=10, RF trained at N | test RMSE 32 (mm) | 42.277 | 40.143 | 42.065 | 38.356 | 39.775 | 40.523 ± 1.647 | 40.085 ± 1.529 |
| `clutter_push_mpc`, N=10, RF trained at N | test RMSE 16 (mm) | 20.235 | 18.267 | 20.176 | 17.678 | 18.241 | 18.919 ± 1.198 | 18.590 ± 1.091 |
| `clutter_push_mpc`, N=10, RF trained at N | test RMSE 8 (mm) | 9.891 | 9.297 | 10.378 | 9.291 | 9.247 | 9.621 ± 0.500 | 9.553 ± 0.550 |

## Equal steps and equal wall time

Each cell: the test RMSE 32 (mm) of the checkpoint the validation rule would hold had the run stopped at that budget, its step and
its phase (stable = constant rate; anneal = during the anneal); ended = the run had already stopped, so the cell is its final pick.
At equal steps both models select from the same evaluation points, which bounds the selection advantage of a longer run.

| scene | seed | step 2,000: RF | step 2,000: MLP | MLP's steps run: RF | MLP's steps run: MLP | MLP's wall time: RF | MLP's wall time: MLP | RF's wall time: RF | RF's wall time: MLP | MLP's training-only time: RF | MLP's training-only time: MLP | RF's training-only time: RF | RF's training-only time: MLP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| domino_cascade | s0 | 50.322 @2000 stable | 100.357 @1900 stable | 35.516 @3000 stable | 80.303 @3100 anneal ended | 64.774 @500 stable | 80.837 @3000 anneal ended | 28.090 @4500 anneal ended | 80.303 @3100 anneal ended | 64.774 @500 stable | 80.837 @3000 anneal ended | 28.090 @4500 anneal ended | 80.303 @3100 anneal ended |
| domino_cascade | s1 | 53.132 @2000 stable | 100.040 @1900 stable | 39.534 @3000 stable | 78.838 @3300 anneal ended | 86.534 @700 stable | 78.838 @3300 anneal ended | 30.021 @4900 anneal ended | 78.838 @3300 anneal ended | 86.534 @700 stable | 78.838 @3300 anneal ended | 30.021 @4900 anneal ended | 78.838 @3300 anneal ended |
| domino_cascade | s2 | 39.544 @1800 stable | 95.446 @1900 stable | 29.330 @3400 anneal | 76.640 @3400 anneal ended | 71.302 @600 stable | 76.640 @3400 anneal ended | 28.616 @3800 anneal ended | 76.640 @3400 anneal ended | 71.302 @600 stable | 76.640 @3400 anneal ended | 28.616 @3800 anneal ended | 76.640 @3400 anneal ended |
| domino_cascade | s3 | 41.447 @1800 stable | 97.031 @1900 stable | 29.146 @3000 stable | 78.608 @3000 anneal ended | 68.867 @600 stable | 78.608 @3000 anneal ended | 25.159 @4500 anneal ended | 78.608 @3000 anneal ended | 50.682 @700 stable | 78.608 @3000 anneal ended | 25.159 @4500 anneal ended | 78.608 @3000 anneal ended |
| domino_cascade | s4 | 43.190 @1900 stable | 96.355 @2000 stable | 30.698 @3300 stable ended | 70.557 @5100 anneal ended | 44.057 @1200 stable | 70.557 @5100 anneal ended | 30.698 @3300 stable ended | 70.557 @5100 anneal ended | 44.057 @1200 stable | 70.557 @5100 anneal ended | 30.698 @3300 stable ended | 70.557 @5100 anneal ended |
| rigid_pile | s0 | 42.196 @2000 stable | 76.091 @1800 stable | 40.761 @2900 anneal | 76.091 @1800 stable ended | 57.884 @700 stable | 76.091 @1800 stable ended | 40.761 @2900 anneal ended | 76.091 @1800 stable ended | 57.884 @700 stable | 76.091 @1800 stable ended | 40.761 @2900 anneal ended | 76.091 @1800 stable ended |
| rigid_pile | s1 | 41.324 @2000 stable | 74.070 @800 stable | 40.510 @2400 stable | 74.070 @800 stable ended | 63.276 @600 stable | 74.070 @800 stable ended | 40.510 @2400 stable ended | 74.070 @800 stable ended | 63.276 @600 stable | 74.070 @800 stable ended | 40.510 @2400 stable ended | 74.070 @800 stable ended |
| rigid_pile | s2 | 94.193 @300 stable | 73.861 @1300 stable | 94.193 @300 stable ended | 73.861 @1300 stable ended | 94.193 @300 stable | 73.861 @1300 stable ended | 94.193 @300 stable ended | 73.861 @1300 stable ended | 94.193 @300 stable | 73.861 @1300 stable ended | 94.193 @300 stable ended | 73.861 @1300 stable ended |
| rigid_pile | s3 | 36.906 @1900 stable | 78.884 @2000 stable | 36.488 @2100 anneal ended | 78.842 @2200 stable ended | 41.732 @700 stable | 78.842 @2200 stable ended | 36.488 @2100 anneal ended | 78.842 @2200 stable ended | 41.732 @700 stable | 78.842 @2200 stable ended | 36.488 @2100 anneal ended | 78.842 @2200 stable ended |
| rigid_pile | s4 | 87.707 @1100 stable | 76.399 @1000 stable | 87.707 @1100 stable ended | 76.399 @1000 stable ended | 86.763 @200 stable | 76.399 @1000 stable ended | 87.707 @1100 stable ended | 76.399 @1000 stable ended | 86.763 @200 stable | 76.399 @1000 stable ended | 87.707 @1100 stable ended | 76.399 @1000 stable ended |
| clutter_push_mpc | s0 | 55.031 @2000 stable | 115.503 @1200 stable | 49.340 @2400 stable | 115.503 @1200 stable ended | 95.460 @400 stable | 115.503 @1200 stable ended | 43.827 @3700 anneal ended | 115.503 @1200 stable ended | 95.460 @400 stable | 115.503 @1200 stable ended | 43.827 @3700 anneal ended | 115.503 @1200 stable ended |
| clutter_push_mpc | s1 | 68.843 @1900 stable | 117.237 @900 stable | 55.671 @3000 stable | 117.237 @900 stable ended | 100.179 @300 stable | 117.237 @900 stable ended | 50.306 @3600 stable ended | 117.237 @900 stable ended | 100.179 @300 stable | 117.237 @900 stable ended | 50.306 @3600 stable ended | 117.237 @900 stable ended |
| clutter_push_mpc | s2 | 58.172 @1700 stable | 121.054 @1600 stable | 54.255 @2900 stable | 128.239 @2700 anneal ended | 85.024 @600 stable | 128.239 @2700 anneal ended | 51.001 @3300 anneal ended | 128.239 @2700 anneal ended | 85.024 @600 stable | 128.239 @2700 anneal ended | 51.001 @3300 anneal ended | 128.239 @2700 anneal ended |
| clutter_push_mpc | s3 | 84.745 @2000 stable | 117.877 @1200 stable | 69.379 @2600 stable | 117.877 @1200 stable ended | 103.947 @600 stable | 117.877 @1200 stable ended | 62.810 @4100 anneal ended | 117.877 @1200 stable ended | 103.947 @600 stable | 117.877 @1200 stable ended | 62.810 @4100 anneal ended | 117.877 @1200 stable ended |
| clutter_push_mpc | s4 | 54.787 @2000 stable | 114.394 @900 stable | 48.952 @2800 stable | 114.394 @900 stable ended | 75.518 @500 stable | 114.394 @900 stable ended | 44.987 @4200 stable ended | 114.394 @900 stable ended | 75.518 @500 stable | 114.394 @900 stable ended | 44.987 @4200 stable ended | 114.394 @900 stable ended |

On `domino_cascade` seed 0, the MLP's own cell at its wall time picks step 3,000 (80.837), not its final step 3,100 (80.303):
that last evaluation is stamped 95.5415 s, just past the recorded run time of 95.54 s.

## Time to the target, not engineered

Target: the other model's final best validation RMSE 16 of the same seed, and each model's own final best (when it first got there).
Each time is wall / training-only seconds; never = not reached.

| scene | seed | MLP's final validation RMSE 16 (mm) | RF reaches it (s) | RF's final validation RMSE 16 (mm) | MLP reaches it (s) | RF to its own final (s) | MLP to its own final (s) | RF's run (s) | MLP's run (s) | RF steps | MLP steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| domino_cascade | s0 | 35.030 | 145.6 / 140.0 | 16.417 | never | 726.4 / 698.5 | 95.5 / 93.0 | 726.4 / 698.5 | 95.5 / 93.0 | 4,500 | 3,100 |
| domino_cascade | s1 | 35.701 | 212.9 / 204.8 | 16.682 | never | 793.9 / 763.2 | 123.5 / 120.6 | 793.9 / 763.2 | 123.5 / 120.6 | 4,900 | 3,300 |
| domino_cascade | s2 | 35.369 | 150.6 / 144.7 | 15.794 | never | 636.9 / 612.4 | 127.1 / 124.1 | 636.9 / 612.4 | 127.1 / 124.1 | 3,800 | 3,400 |
| domino_cascade | s3 | 35.553 | 115.8 / 111.3 | 15.089 | never | 749.0 / 720.1 | 114.6 / 112.0 | 749.0 / 720.1 | 114.6 / 112.0 | 4,500 | 3,000 |
| domino_cascade | s4 | 33.423 | 114.1 / 109.8 | 17.906 | never | 535.3 / 514.9 | 195.5 / 191.1 | 712.0 / 684.8 | 195.5 / 191.2 | 4,400 | 5,100 |
| rigid_pile | s0 | 34.494 | 105.1 / 101.0 | 21.992 | never | 511.9 / 492.3 | 73.0 / 70.9 | 637.8 / 613.4 | 133.9 / 130.2 | 3,600 | 3,300 |
| rigid_pile | s1 | 34.238 | 67.8 / 65.2 | 21.676 | never | 405.6 / 390.0 | 31.1 / 30.2 | 656.2 / 630.8 | 116.4 / 113.2 | 3,900 | 3,000 |
| rigid_pile | s2 | 33.310 | never | 37.406 | 20.0 / 19.4 | 52.4 / 50.4 | 52.1 / 50.7 | 524.8 / 504.5 | 119.8 / 116.3 | 3,000 | 3,000 |
| rigid_pile | s3 | 34.890 | 18.0 / 17.3 | 20.131 | never | 373.8 / 359.4 | 89.1 / 86.6 | 533.6 / 513.0 | 137.7 / 133.9 | 3,000 | 3,400 |
| rigid_pile | s4 | 34.180 | never | 38.074 | 7.8 / 7.6 | 187.6 / 180.4 | 39.0 / 37.9 | 511.7 / 492.1 | 117.2 / 113.9 | 3,000 | 3,000 |
| clutter_push_mpc | s0 | 51.142 | 120.5 / 116.8 | 22.815 | never | 637.0 / 617.3 | 47.1 / 46.0 | 670.9 / 650.1 | 116.9 / 114.2 | 3,900 | 3,000 |
| clutter_push_mpc | s1 | 49.916 | 50.2 / 48.6 | 21.610 | never | 599.6 / 580.9 | 35.1 / 34.3 | 818.7 / 793.2 | 116.1 / 113.5 | 4,900 | 3,000 |
| clutter_push_mpc | s2 | 50.269 | 51.1 / 49.5 | 21.009 | never | 563.8 / 546.2 | 99.5 / 97.2 | 665.3 / 644.6 | 115.1 / 112.4 | 3,900 | 3,100 |
| clutter_push_mpc | s3 | 49.649 | 154.6 / 149.8 | 23.888 | never | 707.8 / 685.9 | 47.0 / 45.9 | 707.8 / 685.9 | 118.1 / 115.4 | 4,100 | 3,000 |
| clutter_push_mpc | s4 | 49.604 | 85.2 / 82.5 | 20.621 | never | 713.0 / 691.0 | 34.9 / 34.1 | 911.9 / 883.7 | 116.5 / 113.8 | 5,400 | 3,000 |

## More objects than in training

The RF trained at the training count runs zero-shot at each larger N, beside the MLP trained at that N and, at N=14 (dominoes, pile)
and N=10 (blocks), the RF trained at that N. Every compared set holds the same 24 episodes (14000–14023).

| scene, N | model, horizon | s0 | s1 | s2 | s3 | s4 | mean ± sample sd (s0–s4) | mean ± sample sd (s1–s4) |
|---|---|---|---|---|---|---|---|---|
| `domino_cascade` N=14 | RF zero-shot, 32 frames | 25.480 | 28.999 | 28.212 | 25.964 | 32.574 | 28.246 ± 2.835 | 28.937 ± 2.744 |
| `domino_cascade` N=14 | MLP trained at N, 32 frames | 91.654 | 93.409 | 97.468 | 98.531 | 102.567 | 96.726 ± 4.320 | 97.994 ± 3.764 |
| `domino_cascade` N=14 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 28.246 ± 2.835; MLP at N 96.726 ± 4.320 (n=5) | RF zero-shot 28.937 ± 2.744; MLP at N 97.994 ± 3.764 (n=4) |
| `domino_cascade` N=14 | RF trained at N, 32 frames | 22.171 | 24.690 | 27.547 | 29.131 | 22.696 | 25.247 ± 3.027 | 26.016 ± 2.877 |
| `domino_cascade` N=14 | RF zero-shot and RF trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 28.246 ± 2.835; RF at N 25.247 ± 3.027 (n=5) | RF zero-shot 28.937 ± 2.744; RF at N 26.016 ± 2.877 (n=4) |
| `domino_cascade` N=14 | RF trained at N and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 25.247 ± 3.027; MLP at N 96.726 ± 4.320 (n=5) | RF at N 26.016 ± 2.877; MLP at N 97.994 ± 3.764 (n=4) |
| `domino_cascade` N=14 | RF zero-shot, 16 frames | 13.878 | 15.200 | 15.521 | 14.049 | 17.136 | 15.157 ± 1.315 | 15.476 ± 1.274 |
| `domino_cascade` N=14 | MLP trained at N, 16 frames | 37.938 | 39.804 | 40.333 | 40.792 | 42.450 | 40.263 ± 1.634 | 40.845 ± 1.144 |
| `domino_cascade` N=14 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 15.157 ± 1.315; MLP at N 40.263 ± 1.634 (n=5) | RF zero-shot 15.476 ± 1.274; MLP at N 40.845 ± 1.144 (n=4) |
| `domino_cascade` N=14 | RF trained at N, 16 frames | 12.599 | 13.258 | 14.688 | 15.224 | 12.704 | 13.695 ± 1.194 | 13.969 ± 1.183 |
| `domino_cascade` N=14 | RF zero-shot and RF trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 15.157 ± 1.315; RF at N 13.695 ± 1.194 (n=5) | RF zero-shot 15.476 ± 1.274; RF at N 13.969 ± 1.183 (n=4) |
| `domino_cascade` N=14 | RF trained at N and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 13.695 ± 1.194; MLP at N 40.263 ± 1.634 (n=5) | RF at N 13.969 ± 1.183; MLP at N 40.845 ± 1.144 (n=4) |
| `domino_cascade` N=14 | RF zero-shot, 8 frames | 7.429 | 7.700 | 8.129 | 7.137 | 8.779 | 7.835 ± 0.642 | 7.936 ± 0.693 |
| `domino_cascade` N=14 | MLP trained at N, 8 frames | 17.379 | 18.021 | 18.293 | 18.312 | 18.822 | 18.165 ± 0.526 | 18.362 ± 0.334 |
| `domino_cascade` N=14 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 7.835 ± 0.642; MLP at N 18.165 ± 0.526 (n=5) | RF zero-shot 7.936 ± 0.693; MLP at N 18.362 ± 0.334 (n=4) |
| `domino_cascade` N=14 | RF trained at N, 8 frames | 7.070 | 7.073 | 7.822 | 8.011 | 6.904 | 7.376 ± 0.503 | 7.452 ± 0.546 |
| `domino_cascade` N=14 | RF zero-shot and RF trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 7.835 ± 0.642; RF at N 7.376 ± 0.503 (n=5) | RF zero-shot 7.936 ± 0.693; RF at N 7.452 ± 0.546 (n=4) |
| `domino_cascade` N=14 | RF trained at N and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 7.376 ± 0.503; MLP at N 18.165 ± 0.526 (n=5) | RF at N 7.452 ± 0.546; MLP at N 18.362 ± 0.334 (n=4) |
| `domino_cascade` N=20 | RF zero-shot, 32 frames | 24.559 | 31.505 | 28.489 | 28.205 | 33.008 | 29.153 ± 3.273 | 30.302 ± 2.342 |
| `domino_cascade` N=20 | MLP trained at N, 32 frames | 97.557 | 96.659 | 95.454 | 93.873 | 96.344 | 95.977 ± 1.396 | 95.582 ± 1.249 |
| `domino_cascade` N=20 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 29.153 ± 3.273; MLP at N 95.977 ± 1.396 (n=5) | RF zero-shot 30.302 ± 2.342; MLP at N 95.582 ± 1.249 (n=4) |
| `domino_cascade` N=20 | RF zero-shot, 16 frames | 12.231 | 14.173 | 13.862 | 13.129 | 15.354 | 13.750 ± 1.168 | 14.130 ± 0.926 |
| `domino_cascade` N=20 | MLP trained at N, 16 frames | 40.392 | 39.608 | 38.780 | 38.868 | 40.363 | 39.602 ± 0.777 | 39.405 ± 0.739 |
| `domino_cascade` N=20 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 13.750 ± 1.168; MLP at N 39.602 ± 0.777 (n=5) | RF zero-shot 14.130 ± 0.926; MLP at N 39.405 ± 0.739 (n=4) |
| `domino_cascade` N=20 | RF zero-shot, 8 frames | 6.344 | 6.749 | 6.983 | 6.255 | 7.524 | 6.771 ± 0.515 | 6.878 ± 0.527 |
| `domino_cascade` N=20 | MLP trained at N, 8 frames | 17.831 | 17.244 | 17.104 | 17.131 | 17.547 | 17.371 ± 0.311 | 17.256 ± 0.203 |
| `domino_cascade` N=20 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 6.771 ± 0.515; MLP at N 17.371 ± 0.311 (n=5) | RF zero-shot 6.878 ± 0.527; MLP at N 17.256 ± 0.203 (n=4) |
| `domino_cascade` N=32 | RF zero-shot, 32 frames | 23.140 | 31.279 | 27.665 | 29.268 | 32.289 | 28.728 ± 3.600 | 30.125 ± 2.066 |
| `domino_cascade` N=32 | MLP trained at N, 32 frames | 80.357 | 82.256 | 81.341 | 81.936 | 81.198 | 81.418 ± 0.733 | 81.683 ± 0.498 |
| `domino_cascade` N=32 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 28.728 ± 3.600; MLP at N 81.418 ± 0.733 (n=5) | RF zero-shot 30.125 ± 2.066; MLP at N 81.683 ± 0.498 (n=4) |
| `domino_cascade` N=32 | RF zero-shot, 16 frames | 10.418 | 12.804 | 12.064 | 12.032 | 13.428 | 12.149 ± 1.127 | 12.582 ± 0.667 |
| `domino_cascade` N=32 | MLP trained at N, 16 frames | 35.183 | 36.037 | 35.587 | 35.940 | 36.079 | 35.765 ± 0.379 | 35.911 ± 0.224 |
| `domino_cascade` N=32 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 12.149 ± 1.127; MLP at N 35.765 ± 0.379 (n=5) | RF zero-shot 12.582 ± 0.667; MLP at N 35.911 ± 0.224 (n=4) |
| `domino_cascade` N=32 | RF zero-shot, 8 frames | 5.158 | 5.679 | 5.729 | 5.281 | 6.188 | 5.607 ± 0.408 | 5.719 ± 0.371 |
| `domino_cascade` N=32 | MLP trained at N, 8 frames | 15.082 | 15.306 | 15.154 | 15.344 | 15.398 | 15.257 ± 0.133 | 15.300 ± 0.105 |
| `domino_cascade` N=32 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 5.607 ± 0.408; MLP at N 15.257 ± 0.133 (n=5) | RF zero-shot 5.719 ± 0.371; MLP at N 15.300 ± 0.105 (n=4) |
| `rigid_pile` N=14 | RF zero-shot, 32 frames | 71.757 | 68.562 | 116.381 | 66.554 | 125.382 | 89.727 ± 28.677 | 94.220 ± 31.016 |
| `rigid_pile` N=14 | MLP trained at N, 32 frames | 109.722 | 109.042 | 107.628 | 109.404 | 110.002 | 109.160 ± 0.928 | 109.019 ± 1.008 |
| `rigid_pile` N=14 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 89.727 ± 28.677; MLP at N 109.160 ± 0.928 (n=5) | RF zero-shot 94.220 ± 31.016; MLP at N 109.019 ± 1.008 (n=4) |
| `rigid_pile` N=14 | RF trained at N, 32 frames | 64.712 | 67.958 | 64.658 | 66.544 | 67.796 | 66.334 ± 1.601 | 66.739 ± 1.524 |
| `rigid_pile` N=14 | RF zero-shot and RF trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 89.727 ± 28.677; RF at N 66.334 ± 1.601 (n=5) | RF zero-shot 94.220 ± 31.016; RF at N 66.739 ± 1.524 (n=4) |
| `rigid_pile` N=14 | RF trained at N and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 66.334 ± 1.601; MLP at N 109.160 ± 0.928 (n=5) | RF at N 66.739 ± 1.524; MLP at N 109.019 ± 1.008 (n=4) |
| `rigid_pile` N=14 | RF zero-shot, 16 frames | 44.989 | 43.055 | 56.756 | 42.824 | 62.255 | 49.976 ± 8.954 | 51.222 ± 9.825 |
| `rigid_pile` N=14 | MLP trained at N, 16 frames | 57.052 | 56.572 | 56.695 | 56.458 | 57.371 | 56.830 ± 0.376 | 56.774 ± 0.410 |
| `rigid_pile` N=14 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 49.976 ± 8.954; MLP at N 56.830 ± 0.376 (n=5) | RF zero-shot 51.222 ± 9.825; MLP at N 56.774 ± 0.410 (n=4) |
| `rigid_pile` N=14 | RF trained at N, 16 frames | 38.782 | 40.268 | 38.765 | 39.850 | 39.963 | 39.526 ± 0.703 | 39.712 ± 0.655 |
| `rigid_pile` N=14 | RF zero-shot and RF trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 49.976 ± 8.954; RF at N 39.526 ± 0.703 (n=5) | RF zero-shot 51.222 ± 9.825; RF at N 39.712 ± 0.655 (n=4) |
| `rigid_pile` N=14 | RF trained at N and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 39.526 ± 0.703; MLP at N 56.830 ± 0.376 (n=5) | RF at N 39.712 ± 0.655; MLP at N 56.774 ± 0.410 (n=4) |
| `rigid_pile` N=14 | RF zero-shot, 8 frames | 30.476 | 27.774 | 31.064 | 25.770 | 34.873 | 29.991 ± 3.462 | 29.870 ± 3.986 |
| `rigid_pile` N=14 | MLP trained at N, 8 frames | 31.053 | 30.873 | 31.473 | 30.709 | 31.244 | 31.070 ± 0.301 | 31.075 ± 0.347 |
| `rigid_pile` N=14 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 29.991 ± 3.462; MLP at N 31.070 ± 0.301 (n=5) | RF zero-shot 29.870 ± 3.986; MLP at N 31.075 ± 0.347 (n=4) |
| `rigid_pile` N=14 | RF trained at N, 8 frames | 20.804 | 21.600 | 21.170 | 21.336 | 21.404 | 21.263 ± 0.299 | 21.377 ± 0.178 |
| `rigid_pile` N=14 | RF zero-shot and RF trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 29.991 ± 3.462; RF at N 21.263 ± 0.299 (n=5) | RF zero-shot 29.870 ± 3.986; RF at N 21.377 ± 0.178 (n=4) |
| `rigid_pile` N=14 | RF trained at N and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 21.263 ± 0.299; MLP at N 31.070 ± 0.301 (n=5) | RF at N 21.377 ± 0.178; MLP at N 31.075 ± 0.347 (n=4) |
| `rigid_pile` N=20 | RF zero-shot, 32 frames | 83.233 | 80.025 | 131.077 | 80.193 | 145.038 | 103.913 ± 31.584 | 109.083 ± 33.939 |
| `rigid_pile` N=20 | MLP trained at N, 32 frames | 132.001 | 134.101 | 133.457 | 132.864 | 133.563 | 133.197 ± 0.800 | 133.496 ± 0.507 |
| `rigid_pile` N=20 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 103.913 ± 31.584; MLP at N 133.197 ± 0.800 (n=5) | RF zero-shot 109.083 ± 33.939; MLP at N 133.496 ± 0.507 (n=4) |
| `rigid_pile` N=20 | RF zero-shot, 16 frames | 55.226 | 52.188 | 70.491 | 52.559 | 74.394 | 60.972 ± 10.627 | 62.408 ± 11.697 |
| `rigid_pile` N=20 | MLP trained at N, 16 frames | 69.290 | 69.713 | 68.998 | 68.985 | 69.356 | 69.268 ± 0.300 | 69.263 ± 0.346 |
| `rigid_pile` N=20 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 60.972 ± 10.627; MLP at N 69.268 ± 0.300 (n=5) | RF zero-shot 62.408 ± 11.697; MLP at N 69.263 ± 0.346 (n=4) |
| `rigid_pile` N=20 | RF zero-shot, 8 frames | 39.583 | 35.118 | 39.811 | 32.265 | 42.716 | 37.899 ± 4.158 | 37.477 ± 4.677 |
| `rigid_pile` N=20 | MLP trained at N, 8 frames | 39.015 | 38.795 | 38.354 | 38.344 | 38.677 | 38.637 ± 0.290 | 38.542 ± 0.229 |
| `rigid_pile` N=20 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 37.899 ± 4.158; MLP at N 38.637 ± 0.290 (n=5) | RF zero-shot 37.477 ± 4.677; MLP at N 38.542 ± 0.229 (n=4) |
| `rigid_pile` N=32 | RF zero-shot, 32 frames | 107.189 | 100.312 | 166.584 | 101.032 | 190.019 | 133.027 ± 42.237 | 139.487 ± 45.830 |
| `rigid_pile` N=32 | MLP trained at N, 32 frames | 186.939 | 187.836 | 192.394 | 184.413 | 189.596 | 188.236 ± 2.983 | 188.560 ± 3.341 |
| `rigid_pile` N=32 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 133.027 ± 42.237; MLP at N 188.236 ± 2.983 (n=5) | RF zero-shot 139.487 ± 45.830; MLP at N 188.560 ± 3.341 (n=4) |
| `rigid_pile` N=32 | RF zero-shot, 16 frames | 81.151 | 71.713 | 112.304 | 70.511 | 104.289 | 87.994 ± 19.197 | 89.704 ± 21.722 |
| `rigid_pile` N=32 | MLP trained at N, 16 frames | 100.027 | 100.056 | 101.839 | 99.834 | 100.915 | 100.534 ± 0.840 | 100.661 ± 0.913 |
| `rigid_pile` N=32 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 87.994 ± 19.197; MLP at N 100.534 ± 0.840 (n=5) | RF zero-shot 89.704 ± 21.722; MLP at N 100.661 ± 0.913 (n=4) |
| `rigid_pile` N=32 | RF zero-shot, 8 frames | 54.649 | 46.839 | 66.300 | 42.825 | 63.078 | 54.738 ± 10.094 | 54.761 ± 11.655 |
| `rigid_pile` N=32 | MLP trained at N, 8 frames | 56.059 | 56.359 | 56.976 | 56.550 | 56.280 | 56.445 ± 0.345 | 56.541 ± 0.311 |
| `rigid_pile` N=32 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 54.738 ± 10.094; MLP at N 56.445 ± 0.345 (n=5) | RF zero-shot 54.761 ± 11.655; MLP at N 56.541 ± 0.311 (n=4) |
| `clutter_push_mpc` N=10 | RF zero-shot, 32 frames | 50.986 | 48.695 | 47.826 | 54.798 | 46.017 | 49.664 ± 3.381 | 49.334 ± 3.810 |
| `clutter_push_mpc` N=10 | MLP trained at N, 32 frames | 98.059 | 97.779 | 101.985 | 102.037 | 97.701 | 99.512 ± 2.285 | 99.876 ± 2.466 |
| `clutter_push_mpc` N=10 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 49.664 ± 3.381; MLP at N 99.512 ± 2.285 (n=5) | RF zero-shot 49.334 ± 3.810; MLP at N 99.876 ± 2.466 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N, 32 frames | 42.277 | 40.143 | 42.065 | 38.356 | 39.775 | 40.523 ± 1.647 | 40.085 ± 1.529 |
| `clutter_push_mpc` N=10 | RF zero-shot and RF trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 49.664 ± 3.381; RF at N 40.523 ± 1.647 (n=5) | RF zero-shot 49.334 ± 3.810; RF at N 40.085 ± 1.529 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 40.523 ± 1.647; MLP at N 99.512 ± 2.285 (n=5) | RF at N 40.085 ± 1.529; MLP at N 99.876 ± 2.466 (n=4) |
| `clutter_push_mpc` N=10 | RF zero-shot, 16 frames | 23.634 | 22.900 | 21.540 | 25.301 | 21.221 | 22.919 ± 1.656 | 22.741 ± 1.856 |
| `clutter_push_mpc` N=10 | MLP trained at N, 16 frames | 47.434 | 46.417 | 47.457 | 47.941 | 47.796 | 47.409 ± 0.596 | 47.403 ± 0.688 |
| `clutter_push_mpc` N=10 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 22.919 ± 1.656; MLP at N 47.409 ± 0.596 (n=5) | RF zero-shot 22.741 ± 1.856; MLP at N 47.403 ± 0.688 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N, 16 frames | 20.235 | 18.267 | 20.176 | 17.678 | 18.241 | 18.919 ± 1.198 | 18.590 ± 1.091 |
| `clutter_push_mpc` N=10 | RF zero-shot and RF trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 22.919 ± 1.656; RF at N 18.919 ± 1.198 (n=5) | RF zero-shot 22.741 ± 1.856; RF at N 18.590 ± 1.091 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 18.919 ± 1.198; MLP at N 47.409 ± 0.596 (n=5) | RF at N 18.590 ± 1.091; MLP at N 47.403 ± 0.688 (n=4) |
| `clutter_push_mpc` N=10 | RF zero-shot, 8 frames | 11.474 | 11.514 | 10.760 | 12.359 | 10.662 | 11.354 ± 0.686 | 11.324 ± 0.788 |
| `clutter_push_mpc` N=10 | MLP trained at N, 8 frames | 21.594 | 20.607 | 21.056 | 21.111 | 21.693 | 21.212 ± 0.441 | 21.117 ± 0.446 |
| `clutter_push_mpc` N=10 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 11.354 ± 0.686; MLP at N 21.212 ± 0.441 (n=5) | RF zero-shot 11.324 ± 0.788; MLP at N 21.117 ± 0.446 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N, 8 frames | 9.891 | 9.297 | 10.378 | 9.291 | 9.247 | 9.621 ± 0.500 | 9.553 ± 0.550 |
| `clutter_push_mpc` N=10 | RF zero-shot and RF trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 11.354 ± 0.686; RF at N 9.621 ± 0.500 (n=5) | RF zero-shot 11.324 ± 0.788; RF at N 9.553 ± 0.550 (n=4) |
| `clutter_push_mpc` N=10 | RF trained at N and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF at N 9.621 ± 0.500; MLP at N 21.212 ± 0.441 (n=5) | RF at N 9.553 ± 0.550; MLP at N 21.117 ± 0.446 (n=4) |
| `clutter_push_mpc` N=14 | RF zero-shot, 32 frames | 44.297 | 42.812 | 47.288 | 49.669 | 42.942 | 45.402 ± 2.989 | 45.678 ± 3.377 |
| `clutter_push_mpc` N=14 | MLP trained at N, 32 frames | 92.206 | 91.053 | 90.934 | 92.031 | 96.734 | 92.592 ± 2.384 | 92.688 ± 2.742 |
| `clutter_push_mpc` N=14 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 45.402 ± 2.989; MLP at N 92.592 ± 2.384 (n=5) | RF zero-shot 45.678 ± 3.377; MLP at N 92.688 ± 2.742 (n=4) |
| `clutter_push_mpc` N=14 | RF zero-shot, 16 frames | 22.096 | 22.030 | 23.432 | 24.575 | 20.989 | 22.624 ± 1.393 | 22.757 ± 1.572 |
| `clutter_push_mpc` N=14 | MLP trained at N, 16 frames | 42.880 | 42.690 | 42.221 | 42.461 | 43.785 | 42.807 ± 0.600 | 42.789 ± 0.691 |
| `clutter_push_mpc` N=14 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 22.624 ± 1.393; MLP at N 42.807 ± 0.600 (n=5) | RF zero-shot 22.757 ± 1.572; MLP at N 42.789 ± 0.691 (n=4) |
| `clutter_push_mpc` N=14 | RF zero-shot, 8 frames | 10.906 | 10.987 | 11.553 | 11.456 | 10.535 | 11.087 ± 0.419 | 11.133 ± 0.469 |
| `clutter_push_mpc` N=14 | MLP trained at N, 8 frames | 18.634 | 18.481 | 18.280 | 18.214 | 18.576 | 18.437 ± 0.183 | 18.388 ± 0.169 |
| `clutter_push_mpc` N=14 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 11.087 ± 0.419; MLP at N 18.437 ± 0.183 (n=5) | RF zero-shot 11.133 ± 0.469; MLP at N 18.388 ± 0.169 (n=4) |
| `clutter_push_mpc` N=20 | RF zero-shot, 32 frames | 44.810 | 46.227 | 50.284 | 49.186 | 40.606 | 46.223 ± 3.835 | 46.576 ± 4.333 |
| `clutter_push_mpc` N=20 | MLP trained at N, 32 frames | 89.053 | 90.462 | 90.572 | 92.607 | 87.536 | 90.046 ± 1.890 | 90.294 ± 2.087 |
| `clutter_push_mpc` N=20 | RF zero-shot and MLP trained at N, 32 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 46.223 ± 3.835; MLP at N 90.046 ± 1.890 (n=5) | RF zero-shot 46.576 ± 4.333; MLP at N 90.294 ± 2.087 (n=4) |
| `clutter_push_mpc` N=20 | RF zero-shot, 16 frames | 23.704 | 24.914 | 26.313 | 25.363 | 22.044 | 24.468 ± 1.648 | 24.659 ± 1.838 |
| `clutter_push_mpc` N=20 | MLP trained at N, 16 frames | 42.026 | 42.259 | 42.361 | 42.703 | 42.598 | 42.389 ± 0.270 | 42.480 ± 0.205 |
| `clutter_push_mpc` N=20 | RF zero-shot and MLP trained at N, 16 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 24.468 ± 1.648; MLP at N 42.389 ± 0.270 (n=5) | RF zero-shot 24.659 ± 1.838; MLP at N 42.480 ± 0.205 (n=4) |
| `clutter_push_mpc` N=20 | RF zero-shot, 8 frames | 12.074 | 12.176 | 12.690 | 12.194 | 11.240 | 12.075 ± 0.524 | 12.075 ± 0.605 |
| `clutter_push_mpc` N=20 | MLP trained at N, 8 frames | 18.443 | 18.504 | 18.555 | 18.559 | 19.065 | 18.625 ± 0.250 | 18.671 ± 0.264 |
| `clutter_push_mpc` N=20 | RF zero-shot and MLP trained at N, 8 frames (matched) | ✓ | ✓ | ✓ | ✓ | ✓ | RF zero-shot 12.075 ± 0.524; MLP at N 18.625 ± 0.250 (n=5) | RF zero-shot 12.075 ± 0.605; MLP at N 18.671 ± 0.264 (n=4) |

## Closed-loop planning

`clutter_push_mpc`, fixed slots, the same 60 episodes (15000–15059) for every row at one N. Episodes 15000–15019 are the 20 episodes
of the earlier fixed-budget results; 15020–15059 are new. Both subsets are listed beside the 60.

| N | planner's model | seed | success | success rate | Wilson 95% | outcomes, episodes 15000→15059 | mean final distance (mm) | mean best distance (mm) | 15000–15019 success | 15000–15019 mean final (mm) | 15020–15059 success | 15020–15059 mean final (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N=6 | RF trained on 6 | s0 | 36/60 | 0.6000 | [0.4737, 0.7143] | `110010111101111101101101110010011110100101100011100110011100` | 141.20 | 126.64 | 14/20 | 120.95 | 22/40 | 151.33 |
| N=6 | RF trained on 6 | s1 | 27/60 | 0.4500 | [0.3309, 0.5751] | `010100011010101111000101100110010110000010000011000110011101` | 163.49 | 147.17 | 10/20 | 139.07 | 17/40 | 175.71 |
| N=6 | RF trained on 6 | s2 | 37/60 | 0.6167 | [0.4902, 0.7291] | `100100010111111101000111111010000100111101110111110111011100` | 140.36 | 135.08 | 11/20 | 150.81 | 26/40 | 135.14 |
| N=6 | RF trained on 6 | s3 | 23/60 | 0.3833 | [0.2709, 0.5098] | `000101111100010011101101000010000100100000000011010010011100` | 195.77 | 174.61 | 10/20 | 187.11 | 13/40 | 200.10 |
| N=6 | RF trained on 6 | s4 | 43/60 | 0.7167 | [0.5923, 0.8149] | `110100111111111111101111111010111110111100010110010111011100` | 130.25 | 122.56 | 16/20 | 127.52 | 27/40 | 131.61 |
| N=6 | RF trained on 6 | summary |  | 0.5533 ± 0.1346 | 1–4: 0.5417 ± 0.1525 |  |  |  |  |  |  |  |
| N=6 | MLP trained on 6 | s0 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 403.68 | 305.07 | 0/20 | 423.37 | 0/40 | 393.83 |
| N=6 | MLP trained on 6 | s1 | 1/60 | 0.0167 | [0.0029, 0.0886] | `000000000000000000000000000000000000000000000000000000000001` | 408.79 | 295.21 | 0/20 | 436.89 | 1/40 | 394.74 |
| N=6 | MLP trained on 6 | s2 | 1/60 | 0.0167 | [0.0029, 0.0886] | `000000000000000000000000000000000000000000000000000000001000` | 377.95 | 302.79 | 0/20 | 398.25 | 1/40 | 367.81 |
| N=6 | MLP trained on 6 | s3 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 403.96 | 301.46 | 0/20 | 423.44 | 0/40 | 394.22 |
| N=6 | MLP trained on 6 | s4 | 1/60 | 0.0167 | [0.0029, 0.0886] | `000000000000000000000000000000000010000000000000000000000000` | 377.92 | 296.24 | 0/20 | 380.71 | 1/40 | 376.53 |
| N=6 | MLP trained on 6 | summary |  | 0.0100 ± 0.0091 | 1–4: 0.0125 ± 0.0083 |  |  |  |  |  |  |  |
| N=6 | RF without cutoff, trained on 6 | s0 | 33/60 | 0.5500 | [0.4249, 0.6691] | `010000001101111111001111110111001110100100100111101010010100` | 164.00 | 151.12 | 10/20 | 181.28 | 23/40 | 155.36 |
| N=6 | RF without cutoff, trained on 6 | s1 | 35/60 | 0.5833 | [0.4573, 0.6994] | `110100011101010111001101111010000100111110001111110011011100` | 132.08 | 125.42 | 11/20 | 135.84 | 24/40 | 130.20 |
| N=6 | RF without cutoff, trained on 6 | s2 | 34/60 | 0.5667 | [0.4410, 0.6843] | `110101101000110110100101110011000100100111110111110110011100` | 155.60 | 143.74 | 11/20 | 168.67 | 23/40 | 149.07 |
| N=6 | RF without cutoff, trained on 6 | s3 | 28/60 | 0.4667 | [0.3463, 0.5911] | `100101100101100111100011101010001100011101000001110000011100` | 148.36 | 133.51 | 11/20 | 150.27 | 17/40 | 147.41 |
| N=6 | RF without cutoff, trained on 6 | s4 | 27/60 | 0.4500 | [0.3309, 0.5751] | `100101010011110011000100001011000100110110010001100110011100` | 168.38 | 155.14 | 10/20 | 155.18 | 17/40 | 174.97 |
| N=6 | RF without cutoff, trained on 6 | summary |  | 0.5233 ± 0.0608 | 1–4: 0.5167 ± 0.0680 |  |  |  |  |  |  |  |
| N=6 | heuristic (CPU) | — | 12/60 | 0.2000 | [0.1183, 0.3178] | `000101000000000001000001000010000100111000000001100000000100` | 332.99 | 245.67 | 3/20 | 372.26 | 9/40 | 313.35 |
| N=6 | CEM on MuJoCo (CPU) | — | 57/60 | 0.9500 | [0.8630, 0.9829] | `110101111111111111111111111111111111111111111111111111011111` | 86.76 | 86.75 | 18/20 | 104.93 | 39/40 | 77.67 |
| N=6 | RF trained on 6 and MLP trained on 6, success rate | matched |  | RF trained on 6 0.5533 ± 0.1346; MLP trained on 6 0.0100 ± 0.0091 (n=5) | 1–4: RF trained on 6 0.5417 ± 0.1525; MLP trained on 6 0.0125 ± 0.0083 (n=4) |  |  |  |  |  |  |  |
| N=10 | RF trained on 6, zero-shot | s0 | 32/60 | 0.5333 | [0.4089, 0.6537] | `010000110010101101110111000011000110101100110001111111101001` | 140.43 | 130.90 | 10/20 | 138.44 | 22/40 | 141.42 |
| N=10 | RF trained on 6, zero-shot | s1 | 33/60 | 0.5500 | [0.4249, 0.6691] | `011000010010101101011011001011100110111000010101111011001111` | 152.94 | 138.38 | 9/20 | 185.51 | 24/40 | 136.66 |
| N=10 | RF trained on 6, zero-shot | s2 | 28/60 | 0.4667 | [0.3463, 0.5911] | `010111010010101011010111000011010110000001000100001111010011` | 142.20 | 130.52 | 11/20 | 140.02 | 17/40 | 143.29 |
| N=10 | RF trained on 6, zero-shot | s3 | 17/60 | 0.2833 | [0.1851, 0.4077] | `000001010000000001010011001110000010100100000000101011000001` | 183.90 | 164.53 | 4/20 | 203.83 | 13/40 | 173.93 |
| N=10 | RF trained on 6, zero-shot | s4 | 29/60 | 0.4833 | [0.3618, 0.6069] | `011100000000100101011011001011100110101101111000001011001011` | 156.99 | 141.83 | 7/20 | 166.08 | 22/40 | 152.44 |
| N=10 | RF trained on 6, zero-shot | summary |  | 0.4633 ± 0.1063 | 1–4: 0.4458 ± 0.1142 |  |  |  |  |  |  |  |
| N=10 | MLP trained on 10 | s0 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 408.12 | 306.17 | 0/20 | 398.55 | 0/40 | 412.91 |
| N=10 | MLP trained on 10 | s1 | 1/60 | 0.0167 | [0.0029, 0.0886] | `000000000000000000000000000000000000000000000000000001000000` | 381.08 | 299.27 | 0/20 | 362.54 | 1/40 | 390.36 |
| N=10 | MLP trained on 10 | s2 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 392.14 | 296.05 | 0/20 | 385.85 | 0/40 | 395.29 |
| N=10 | MLP trained on 10 | s3 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 397.04 | 292.63 | 0/20 | 357.91 | 0/40 | 416.60 |
| N=10 | MLP trained on 10 | s4 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 389.60 | 301.71 | 0/20 | 357.25 | 0/40 | 405.78 |
| N=10 | MLP trained on 10 | summary |  | 0.0033 ± 0.0075 | 1–4: 0.0042 ± 0.0083 |  |  |  |  |  |  |  |
| N=10 | RF without cutoff, trained on 6, zero-shot | s0 | 25/60 | 0.4167 | [0.3006, 0.5427] | `011110000010100100110011010011010110100000100000101011010001` | 179.43 | 159.02 | 9/20 | 175.38 | 16/40 | 181.46 |
| N=10 | RF without cutoff, trained on 6, zero-shot | s1 | 27/60 | 0.4500 | [0.3309, 0.5751] | `010111000110100100010001011011000100101000111101101011000001` | 177.17 | 165.05 | 9/20 | 147.73 | 18/40 | 191.89 |
| N=10 | RF without cutoff, trained on 6, zero-shot | s2 | 28/60 | 0.4667 | [0.3463, 0.5911] | `001101000000110001010101001111010110111000100000101011100111` | 150.29 | 140.24 | 7/20 | 145.61 | 21/40 | 152.62 |
| N=10 | RF without cutoff, trained on 6, zero-shot | s3 | 26/60 | 0.4333 | [0.3157, 0.5590] | `111100011000100000010011001011100110101000101000001111001001` | 174.29 | 154.59 | 8/20 | 173.79 | 18/40 | 174.54 |
| N=10 | RF without cutoff, trained on 6, zero-shot | s4 | 27/60 | 0.4500 | [0.3309, 0.5751] | `011110110001101000010001101010100110001001000100101011011001` | 160.78 | 151.96 | 10/20 | 144.51 | 17/40 | 168.91 |
| N=10 | RF without cutoff, trained on 6, zero-shot | summary |  | 0.4433 ± 0.0190 | 1–4: 0.4500 ± 0.0136 |  |  |  |  |  |  |  |
| N=10 | RF trained on 10 | s0 | 42/60 | 0.7000 | [0.5749, 0.8010] | `011101011100101001010111011111110111101001111000111111111111` | 119.55 | 111.79 | 11/20 | 131.57 | 31/40 | 113.54 |
| N=10 | RF trained on 10 | s1 | 34/60 | 0.5667 | [0.4410, 0.6843] | `110110101010101001011011001011110110111000101100011101000111` | 123.35 | 118.38 | 11/20 | 120.07 | 23/40 | 124.99 |
| N=10 | RF trained on 10 | s2 | 43/60 | 0.7167 | [0.5923, 0.8149] | `111100111111101100010111011111100111111101110001011111011011` | 114.54 | 110.81 | 14/20 | 106.05 | 29/40 | 118.78 |
| N=10 | RF trained on 10 | s3 | 42/60 | 0.7000 | [0.5749, 0.8010] | `011110101101100101011111001111111110111001011100111111110011` | 122.88 | 119.23 | 12/20 | 118.17 | 30/40 | 125.24 |
| N=10 | RF trained on 10 | s4 | 39/60 | 0.6500 | [0.5236, 0.7583] | `011101100000101101011111101111110111111100101001001101110111` | 118.97 | 113.19 | 10/20 | 128.26 | 29/40 | 114.33 |
| N=10 | RF trained on 10 | summary |  | 0.6667 ± 0.0612 | 1–4: 0.6583 ± 0.0674 |  |  |  |  |  |  |  |
| N=10 | heuristic (CPU) | — | 12/60 | 0.2000 | [0.1183, 0.3178] | `000110000000100001010010000000000101000000000000001001000011` | 317.85 | 242.30 | 5/20 | 281.52 | 7/40 | 336.01 |
| N=10 | CEM on MuJoCo (CPU) | — | 59/60 | 0.9833 | [0.9114, 0.9971] | `111111111111111111011111111111111111111111111111111111111111` | 77.07 | 77.07 | 19/20 | 87.72 | 40/40 | 71.75 |
| N=10 | RF trained on 6, zero-shot and MLP trained on 10, success rate | matched |  | RF trained on 6, zero-shot 0.4633 ± 0.1063; MLP trained on 10 0.0033 ± 0.0075 (n=5) | 1–4: RF trained on 6, zero-shot 0.4458 ± 0.1142; MLP trained on 10 0.0042 ± 0.0083 (n=4) |  |  |  |  |  |  |  |
| N=10 | RF trained on 10 and MLP trained on 10, success rate | matched |  | RF trained on 10 0.6667 ± 0.0612; MLP trained on 10 0.0033 ± 0.0075 (n=5) | 1–4: RF trained on 10 0.6583 ± 0.0674; MLP trained on 10 0.0042 ± 0.0083 (n=4) |  |  |  |  |  |  |  |
| N=14 | RF trained on 6, zero-shot | s0 | 22/60 | 0.3667 | [0.2562, 0.4932] | `011100000111001100100010111100011000101010000110100000000000` | 163.51 | 149.29 | 9/20 | 143.67 | 13/40 | 173.43 |
| N=14 | RF trained on 6, zero-shot | s1 | 21/60 | 0.3500 | [0.2417, 0.4764] | `110000000101001000100011110000010000001010000110011111000010` | 175.75 | 154.43 | 6/20 | 194.56 | 15/40 | 166.35 |
| N=14 | RF trained on 6, zero-shot | s2 | 24/60 | 0.4000 | [0.2857, 0.5263] | `011100100110001110100000110101000000001000100100101100100111` | 180.52 | 157.81 | 10/20 | 157.73 | 14/40 | 191.92 |
| N=14 | RF trained on 6, zero-shot | s3 | 15/60 | 0.2500 | [0.1578, 0.3723] | `001000000010001011000001000100011000110010000000101000000010` | 212.05 | 189.49 | 5/20 | 241.32 | 10/40 | 197.41 |
| N=14 | RF trained on 6, zero-shot | s4 | 26/60 | 0.4333 | [0.3157, 0.5590] | `011101100010010011100101100100101000111010000100101010100010` | 144.77 | 130.90 | 10/20 | 127.96 | 16/40 | 153.18 |
| N=14 | RF trained on 6, zero-shot | summary |  | 0.3600 ± 0.0693 | 1–4: 0.3583 ± 0.0799 |  |  |  |  |  |  |  |
| N=14 | MLP trained on 14 | s0 | 1/60 | 0.0167 | [0.0029, 0.0886] | `000000000000000000000000000000000000000000000000000000000100` | 375.75 | 303.01 | 0/20 | 367.09 | 1/40 | 380.07 |
| N=14 | MLP trained on 14 | s1 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 376.44 | 300.67 | 0/20 | 368.44 | 0/40 | 380.44 |
| N=14 | MLP trained on 14 | s2 | 0/60 | 0.0000 | [0.0000, 0.0602] | `000000000000000000000000000000000000000000000000000000000000` | 372.94 | 304.32 | 0/20 | 371.62 | 0/40 | 373.60 |
| N=14 | MLP trained on 14 | s3 | 4/60 | 0.0667 | [0.0262, 0.1593] | `000000000000001010100000010000000000000000000000000000000000` | 365.94 | 288.30 | 3/20 | 327.51 | 1/40 | 385.16 |
| N=14 | MLP trained on 14 | s4 | 4/60 | 0.0667 | [0.0262, 0.1593] | `000100000000001010100000000000000000000000000000000000000000` | 360.89 | 284.82 | 4/20 | 318.67 | 0/40 | 382.00 |
| N=14 | MLP trained on 14 | summary |  | 0.0300 ± 0.0342 | 1–4: 0.0333 ± 0.0385 |  |  |  |  |  |  |  |
| N=14 | RF without cutoff, trained on 6, zero-shot | s0 | 20/60 | 0.3333 | [0.2273, 0.4594] | `110000110100011010100001010100001000100010000110101000100000` | 174.01 | 156.20 | 9/20 | 133.75 | 11/40 | 194.13 |
| N=14 | RF without cutoff, trained on 6, zero-shot | s1 | 17/60 | 0.2833 | [0.1851, 0.4077] | `100000000101001010100000010010001000100000100100101100000110` | 200.18 | 171.20 | 6/20 | 191.03 | 11/40 | 204.76 |
| N=14 | RF without cutoff, trained on 6, zero-shot | s2 | 15/60 | 0.2500 | [0.1578, 0.3723] | `100100000010100000000000110000011000101000000110101000000010` | 183.18 | 165.63 | 4/20 | 176.86 | 11/40 | 186.35 |
| N=14 | RF without cutoff, trained on 6, zero-shot | s3 | 13/60 | 0.2167 | [0.1312, 0.3362] | `000000000111000000110000110000011000001000000110000000000010` | 197.38 | 181.77 | 5/20 | 200.79 | 8/40 | 195.67 |
| N=14 | RF without cutoff, trained on 6, zero-shot | s4 | 18/60 | 0.3000 | [0.1990, 0.4251] | `010100000110010001110010110000001001100000000110000010000010` | 166.93 | 160.03 | 8/20 | 133.92 | 10/40 | 183.44 |
| N=14 | RF without cutoff, trained on 6, zero-shot | summary |  | 0.2767 ± 0.0450 | 1–4: 0.2625 ± 0.0369 |  |  |  |  |  |  |  |
| N=14 | heuristic (CPU) | — | 3/60 | 0.0500 | [0.0171, 0.1370] | `100000000100000000000000000000000001000000000000000000000000` | 296.44 | 248.16 | 2/20 | 295.84 | 1/40 | 296.74 |
| N=14 | CEM on MuJoCo (CPU) | — | 59/60 | 0.9833 | [0.9114, 0.9971] | `111111111111111111111111111101111111111111111111111111111111` | 73.78 | 73.78 | 20/20 | 74.07 | 39/40 | 73.63 |
| N=14 | RF trained on 6, zero-shot and MLP trained on 14, success rate | matched |  | RF trained on 6, zero-shot 0.3600 ± 0.0693; MLP trained on 14 0.0300 ± 0.0342 (n=5) | 1–4: RF trained on 6, zero-shot 0.3583 ± 0.0799; MLP trained on 14 0.0333 ± 0.0385 (n=4) |  |  |  |  |  |  |  |

Pairs per seed on the same 60 episodes: n10 = the former succeeds and the latter fails, n01 the reverse; p to six decimals.
Difference = former − latter final distance (mm); negative = the former ends closer. The RF trained on 10 has no reference pairs.

| N | pair (former / latter) | seed | n10 / n01 | McNemar p (exact, two-sided) | mean final-distance difference (mm) | bootstrap 95% |
|---|---|---|---|---|---|---|
| N=6 | RF trained on 6 / MLP trained on 6 | s0 | 36 / 0 | 0.000000 | -262.472 | [-302.176, -222.250] |
| N=6 | RF trained on 6 / MLP trained on 6 | s1 | 26 / 0 | 0.000000 | -245.296 | [-291.929, -198.894] |
| N=6 | RF trained on 6 / MLP trained on 6 | s2 | 36 / 0 | 0.000000 | -237.590 | [-274.810, -201.156] |
| N=6 | RF trained on 6 / MLP trained on 6 | s3 | 23 / 0 | 0.000000 | -208.195 | [-243.989, -172.674] |
| N=6 | RF trained on 6 / MLP trained on 6 | s4 | 42 / 0 | 0.000000 | -247.676 | [-283.962, -210.963] |
| N=6 | RF trained on 6 / heuristic (CPU) | s0 | 28 / 4 | 0.000019 | -191.787 | [-246.189, -139.310] |
| N=6 | RF trained on 6 / heuristic (CPU) | s1 | 20 / 5 | 0.004077 | -169.499 | [-224.593, -115.162] |
| N=6 | RF trained on 6 / heuristic (CPU) | s2 | 26 / 1 | 0.000000 | -192.628 | [-243.493, -143.260] |
| N=6 | RF trained on 6 / heuristic (CPU) | s3 | 14 / 3 | 0.012726 | -137.224 | [-187.212, -88.773] |
| N=6 | RF trained on 6 / heuristic (CPU) | s4 | 34 / 3 | 0.000000 | -202.744 | [-251.512, -154.741] |
| N=6 | RF trained on 6 / CEM on MuJoCo (CPU) | s0 | 1 / 22 | 0.000006 | 54.447 | [25.603, 85.225] |
| N=6 | RF trained on 6 / CEM on MuJoCo (CPU) | s1 | 0 / 30 | 0.000000 | 76.735 | [43.548, 112.202] |
| N=6 | RF trained on 6 / CEM on MuJoCo (CPU) | s2 | 0 / 20 | 0.000002 | 53.606 | [28.899, 80.762] |
| N=6 | RF trained on 6 / CEM on MuJoCo (CPU) | s3 | 0 / 34 | 0.000000 | 109.010 | [79.306, 140.177] |
| N=6 | RF trained on 6 / CEM on MuJoCo (CPU) | s4 | 0 / 14 | 0.000122 | 43.491 | [22.208, 68.368] |
| N=6 | MLP trained on 6 / heuristic (CPU) | s0 | 0 / 12 | 0.000488 | 70.684 | [33.952, 106.612] |
| N=6 | MLP trained on 6 / heuristic (CPU) | s1 | 1 / 12 | 0.003418 | 75.797 | [33.282, 117.743] |
| N=6 | MLP trained on 6 / heuristic (CPU) | s2 | 1 / 12 | 0.003418 | 44.961 | [1.603, 88.466] |
| N=6 | MLP trained on 6 / heuristic (CPU) | s3 | 0 / 12 | 0.000488 | 70.971 | [35.117, 107.172] |
| N=6 | MLP trained on 6 / heuristic (CPU) | s4 | 1 / 12 | 0.003418 | 44.932 | [5.008, 85.643] |
| N=6 | MLP trained on 6 / CEM on MuJoCo (CPU) | s0 | 0 / 57 | 0.000000 | 316.919 | [288.075, 347.031] |
| N=6 | MLP trained on 6 / CEM on MuJoCo (CPU) | s1 | 0 / 56 | 0.000000 | 322.031 | [284.700, 359.887] |
| N=6 | MLP trained on 6 / CEM on MuJoCo (CPU) | s2 | 0 / 56 | 0.000000 | 291.196 | [258.995, 324.764] |
| N=6 | MLP trained on 6 / CEM on MuJoCo (CPU) | s3 | 0 / 57 | 0.000000 | 317.205 | [290.497, 344.490] |
| N=6 | MLP trained on 6 / CEM on MuJoCo (CPU) | s4 | 0 / 56 | 0.000000 | 291.167 | [260.165, 323.484] |
| N=10 | RF trained on 6, zero-shot / MLP trained on 10 | s0 | 32 / 0 | 0.000000 | -267.695 | [-313.719, -224.493] |
| N=10 | RF trained on 6, zero-shot / MLP trained on 10 | s1 | 32 / 0 | 0.000000 | -228.139 | [-273.127, -183.102] |
| N=10 | RF trained on 6, zero-shot / MLP trained on 10 | s2 | 28 / 0 | 0.000000 | -249.947 | [-290.472, -209.504] |
| N=10 | RF trained on 6, zero-shot / MLP trained on 10 | s3 | 17 / 0 | 0.000015 | -213.138 | [-260.014, -167.823] |
| N=10 | RF trained on 6, zero-shot / MLP trained on 10 | s4 | 29 / 0 | 0.000000 | -232.615 | [-275.708, -190.801] |
| N=10 | RF trained on 6, zero-shot / heuristic (CPU) | s0 | 24 / 4 | 0.000180 | -177.423 | [-232.765, -123.214] |
| N=10 | RF trained on 6, zero-shot / heuristic (CPU) | s1 | 24 / 3 | 0.000049 | -164.906 | [-218.353, -114.181] |
| N=10 | RF trained on 6, zero-shot / heuristic (CPU) | s2 | 17 / 1 | 0.000145 | -175.654 | [-227.505, -125.903] |
| N=10 | RF trained on 6, zero-shot / heuristic (CPU) | s3 | 11 / 6 | 0.332306 | -133.952 | [-191.382, -79.479] |
| N=10 | RF trained on 6, zero-shot / heuristic (CPU) | s4 | 19 / 2 | 0.000221 | -160.865 | [-213.275, -112.355] |
| N=10 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s0 | 1 / 28 | 0.000000 | 63.354 | [36.717, 90.858] |
| N=10 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s1 | 0 / 26 | 0.000000 | 75.871 | [47.083, 108.810] |
| N=10 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s2 | 0 / 31 | 0.000000 | 65.123 | [37.310, 95.119] |
| N=10 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s3 | 0 / 42 | 0.000000 | 106.825 | [75.865, 137.570] |
| N=10 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s4 | 0 / 30 | 0.000000 | 79.912 | [51.014, 111.627] |
| N=10 | MLP trained on 10 / heuristic (CPU) | s0 | 0 / 12 | 0.000488 | 90.272 | [55.755, 125.554] |
| N=10 | MLP trained on 10 / heuristic (CPU) | s1 | 0 / 11 | 0.000977 | 63.233 | [22.008, 105.465] |
| N=10 | MLP trained on 10 / heuristic (CPU) | s2 | 0 / 12 | 0.000488 | 74.293 | [37.066, 112.123] |
| N=10 | MLP trained on 10 / heuristic (CPU) | s3 | 0 / 12 | 0.000488 | 79.186 | [45.726, 113.586] |
| N=10 | MLP trained on 10 / heuristic (CPU) | s4 | 0 / 12 | 0.000488 | 71.750 | [35.189, 108.975] |
| N=10 | MLP trained on 10 / CEM on MuJoCo (CPU) | s0 | 0 / 59 | 0.000000 | 331.049 | [292.415, 373.525] |
| N=10 | MLP trained on 10 / CEM on MuJoCo (CPU) | s1 | 0 / 58 | 0.000000 | 304.010 | [268.972, 340.868] |
| N=10 | MLP trained on 10 / CEM on MuJoCo (CPU) | s2 | 0 / 59 | 0.000000 | 315.070 | [281.186, 349.992] |
| N=10 | MLP trained on 10 / CEM on MuJoCo (CPU) | s3 | 0 / 59 | 0.000000 | 319.963 | [282.698, 359.902] |
| N=10 | MLP trained on 10 / CEM on MuJoCo (CPU) | s4 | 0 / 59 | 0.000000 | 312.526 | [278.076, 349.544] |
| N=10 | RF trained on 10 / MLP trained on 10 | s0 | 42 / 0 | 0.000000 | -288.572 | [-335.614, -243.643] |
| N=10 | RF trained on 10 / MLP trained on 10 | s1 | 33 / 0 | 0.000000 | -257.733 | [-295.920, -219.757] |
| N=10 | RF trained on 10 / MLP trained on 10 | s2 | 43 / 0 | 0.000000 | -277.606 | [-314.189, -239.897] |
| N=10 | RF trained on 10 / MLP trained on 10 | s3 | 42 / 0 | 0.000000 | -274.152 | [-317.747, -232.384] |
| N=10 | RF trained on 10 / MLP trained on 10 | s4 | 39 / 0 | 0.000000 | -270.628 | [-309.513, -234.581] |
| N=14 | RF trained on 6, zero-shot / MLP trained on 14 | s0 | 22 / 1 | 0.000006 | -212.238 | [-251.583, -174.022] |
| N=14 | RF trained on 6, zero-shot / MLP trained on 14 | s1 | 21 / 0 | 0.000001 | -200.684 | [-237.895, -163.867] |
| N=14 | RF trained on 6, zero-shot / MLP trained on 14 | s2 | 24 / 0 | 0.000000 | -192.423 | [-229.500, -156.118] |
| N=14 | RF trained on 6, zero-shot / MLP trained on 14 | s3 | 13 / 2 | 0.007385 | -153.898 | [-196.234, -113.688] |
| N=14 | RF trained on 6, zero-shot / MLP trained on 14 | s4 | 23 / 1 | 0.000003 | -216.117 | [-263.189, -171.087] |
| N=14 | RF trained on 6, zero-shot / heuristic (CPU) | s0 | 21 / 2 | 0.000066 | -132.931 | [-175.067, -92.312] |
| N=14 | RF trained on 6, zero-shot / heuristic (CPU) | s1 | 19 / 1 | 0.000040 | -120.687 | [-161.549, -80.640] |
| N=14 | RF trained on 6, zero-shot / heuristic (CPU) | s2 | 23 / 2 | 0.000019 | -115.922 | [-157.187, -75.164] |
| N=14 | RF trained on 6, zero-shot / heuristic (CPU) | s3 | 15 / 3 | 0.007538 | -84.395 | [-120.645, -49.461] |
| N=14 | RF trained on 6, zero-shot / heuristic (CPU) | s4 | 26 / 3 | 0.000015 | -151.669 | [-197.615, -106.930] |
| N=14 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s0 | 0 / 37 | 0.000000 | 89.734 | [61.448, 120.196] |
| N=14 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s1 | 0 / 38 | 0.000000 | 101.978 | [73.109, 132.490] |
| N=14 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s2 | 0 / 35 | 0.000000 | 106.743 | [76.581, 139.034] |
| N=14 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s3 | 0 / 44 | 0.000000 | 138.269 | [106.712, 170.550] |
| N=14 | RF trained on 6, zero-shot / CEM on MuJoCo (CPU) | s4 | 0 / 33 | 0.000000 | 70.997 | [47.684, 96.115] |
| N=14 | MLP trained on 14 / heuristic (CPU) | s0 | 1 / 3 | 0.625000 | 79.307 | [50.785, 108.234] |
| N=14 | MLP trained on 14 / heuristic (CPU) | s1 | 0 / 3 | 0.250000 | 79.997 | [50.030, 110.180] |
| N=14 | MLP trained on 14 / heuristic (CPU) | s2 | 0 / 3 | 0.250000 | 76.501 | [49.506, 102.757] |
| N=14 | MLP trained on 14 / heuristic (CPU) | s3 | 4 / 3 | 1.000000 | 69.502 | [35.014, 103.511] |
| N=14 | MLP trained on 14 / heuristic (CPU) | s4 | 4 / 3 | 1.000000 | 64.449 | [27.521, 100.339] |
| N=14 | MLP trained on 14 / CEM on MuJoCo (CPU) | s0 | 0 / 58 | 0.000000 | 301.972 | [267.392, 336.368] |
| N=14 | MLP trained on 14 / CEM on MuJoCo (CPU) | s1 | 0 / 59 | 0.000000 | 302.662 | [270.998, 334.097] |
| N=14 | MLP trained on 14 / CEM on MuJoCo (CPU) | s2 | 0 / 59 | 0.000000 | 299.166 | [266.058, 331.962] |
| N=14 | MLP trained on 14 / CEM on MuJoCo (CPU) | s3 | 0 / 55 | 0.000000 | 292.167 | [252.987, 332.279] |
| N=14 | MLP trained on 14 / CEM on MuJoCo (CPU) | s4 | 0 / 55 | 0.000000 | 287.114 | [247.700, 326.560] |

## Cutoff ablation

The RF with its 0.55 m contact cutoff and the same RF without it, with the same settings and the same stopping rule.

| scene | reading | RF | s0 | s1 | s2 | s3 | s4 | mean ± sample sd (s0–s4) | mean ± sample sd (s1–s4) |
|---|---|---|---|---|---|---|---|---|---|
| domino_cascade | test 32 | with cutoff | 28.090 | 30.021 | 28.616 | 25.159 | 30.698 | 28.517 ± 2.150 | 28.623 ± 2.467 |
| domino_cascade | test 32 | without cutoff | 25.525 | 30.905 | 26.679 | 29.654 | 26.540 | 27.861 ± 2.296 | 28.444 ± 2.180 |
| domino_cascade | test 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 28.517 ± 2.150; no cutoff 27.861 ± 2.296 (n=5) | cutoff 28.623 ± 2.467; no cutoff 28.444 ± 2.180 (n=4) |
| domino_cascade | test 16 | with cutoff | 16.968 | 17.853 | 17.175 | 15.629 | 19.395 | 17.404 ± 1.375 | 17.513 ± 1.562 |
| domino_cascade | test 16 | without cutoff | 15.318 | 17.848 | 15.978 | 18.103 | 16.404 | 16.730 ± 1.204 | 17.083 ± 1.050 |
| domino_cascade | test 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 17.404 ± 1.375; no cutoff 16.730 ± 1.204 (n=5) | cutoff 17.513 ± 1.562; no cutoff 17.083 ± 1.050 (n=4) |
| domino_cascade | test 8 | with cutoff | 10.076 | 10.281 | 10.321 | 9.250 | 11.664 | 10.318 ± 0.868 | 10.379 ± 0.990 |
| domino_cascade | test 8 | without cutoff | 8.945 | 10.340 | 9.139 | 10.507 | 9.554 | 9.697 ± 0.701 | 9.885 ± 0.648 |
| domino_cascade | test 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 10.318 ± 0.868; no cutoff 9.697 ± 0.701 (n=5) | cutoff 10.379 ± 0.990; no cutoff 9.885 ± 0.648 (n=4) |
| domino_cascade | zero-shot N=14 32 | with cutoff | 25.480 | 28.999 | 28.212 | 25.964 | 32.574 | 28.246 ± 2.835 | 28.937 ± 2.744 |
| domino_cascade | zero-shot N=14 32 | without cutoff | 30.327 | 37.499 | 36.019 | 36.310 | 33.801 | 34.791 ± 2.831 | 35.907 ± 1.543 |
| domino_cascade | zero-shot N=14 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 28.246 ± 2.835; no cutoff 34.791 ± 2.831 (n=5) | cutoff 28.937 ± 2.744; no cutoff 35.907 ± 1.543 (n=4) |
| domino_cascade | zero-shot N=14 16 | with cutoff | 13.878 | 15.200 | 15.521 | 14.049 | 17.136 | 15.157 ± 1.315 | 15.476 ± 1.274 |
| domino_cascade | zero-shot N=14 16 | without cutoff | 16.189 | 19.082 | 18.186 | 18.524 | 17.856 | 17.967 ± 1.093 | 18.412 ± 0.523 |
| domino_cascade | zero-shot N=14 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 15.157 ± 1.315; no cutoff 17.967 ± 1.093 (n=5) | cutoff 15.476 ± 1.274; no cutoff 18.412 ± 0.523 (n=4) |
| domino_cascade | zero-shot N=14 8 | with cutoff | 7.429 | 7.700 | 8.129 | 7.137 | 8.779 | 7.835 ± 0.642 | 7.936 ± 0.693 |
| domino_cascade | zero-shot N=14 8 | without cutoff | 8.144 | 9.378 | 8.582 | 9.052 | 8.739 | 8.779 ± 0.468 | 8.938 ± 0.353 |
| domino_cascade | zero-shot N=14 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 7.835 ± 0.642; no cutoff 8.779 ± 0.468 (n=5) | cutoff 7.936 ± 0.693; no cutoff 8.938 ± 0.353 (n=4) |
| domino_cascade | zero-shot N=20 32 | with cutoff | 24.559 | 31.505 | 28.489 | 28.205 | 33.008 | 29.153 ± 3.273 | 30.302 ± 2.342 |
| domino_cascade | zero-shot N=20 32 | without cutoff | 34.708 | 51.254 | 46.680 | 48.361 | 42.333 | 44.667 ± 6.437 | 47.157 ± 3.730 |
| domino_cascade | zero-shot N=20 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 29.153 ± 3.273; no cutoff 44.667 ± 6.437 (n=5) | cutoff 30.302 ± 2.342; no cutoff 47.157 ± 3.730 (n=4) |
| domino_cascade | zero-shot N=20 16 | with cutoff | 12.231 | 14.173 | 13.862 | 13.129 | 15.354 | 13.750 ± 1.168 | 14.130 ± 0.926 |
| domino_cascade | zero-shot N=20 16 | without cutoff | 16.898 | 21.708 | 21.023 | 21.723 | 19.241 | 20.119 ± 2.065 | 20.924 ± 1.168 |
| domino_cascade | zero-shot N=20 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 13.750 ± 1.168; no cutoff 20.119 ± 2.065 (n=5) | cutoff 14.130 ± 0.926; no cutoff 20.924 ± 1.168 (n=4) |
| domino_cascade | zero-shot N=20 8 | with cutoff | 6.344 | 6.749 | 6.983 | 6.255 | 7.524 | 6.771 ± 0.515 | 6.878 ± 0.527 |
| domino_cascade | zero-shot N=20 8 | without cutoff | 8.116 | 9.830 | 9.397 | 9.845 | 8.850 | 9.208 ± 0.733 | 9.481 ± 0.469 |
| domino_cascade | zero-shot N=20 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 6.771 ± 0.515; no cutoff 9.208 ± 0.733 (n=5) | cutoff 6.878 ± 0.527; no cutoff 9.481 ± 0.469 (n=4) |
| domino_cascade | zero-shot N=32 32 | with cutoff | 23.140 | 31.279 | 27.665 | 29.268 | 32.289 | 28.728 ± 3.600 | 30.125 ± 2.066 |
| domino_cascade | zero-shot N=32 32 | without cutoff | 43.822 | 76.046 | 78.005 | 66.072 | 53.002 | 63.389 ± 14.763 | 68.281 ± 11.448 |
| domino_cascade | zero-shot N=32 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 28.728 ± 3.600; no cutoff 63.389 ± 14.763 (n=5) | cutoff 30.125 ± 2.066; no cutoff 68.281 ± 11.448 (n=4) |
| domino_cascade | zero-shot N=32 16 | with cutoff | 10.418 | 12.804 | 12.064 | 12.032 | 13.428 | 12.149 ± 1.127 | 12.582 ± 0.667 |
| domino_cascade | zero-shot N=32 16 | without cutoff | 18.803 | 30.056 | 29.289 | 26.075 | 21.644 | 25.173 ± 4.864 | 26.766 ± 3.825 |
| domino_cascade | zero-shot N=32 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 12.149 ± 1.127; no cutoff 25.173 ± 4.864 (n=5) | cutoff 12.582 ± 0.667; no cutoff 26.766 ± 3.825 (n=4) |
| domino_cascade | zero-shot N=32 8 | with cutoff | 5.158 | 5.679 | 5.729 | 5.281 | 6.188 | 5.607 ± 0.408 | 5.719 ± 0.371 |
| domino_cascade | zero-shot N=32 8 | without cutoff | 8.442 | 11.205 | 11.123 | 10.616 | 9.365 | 10.150 ± 1.205 | 10.577 ± 0.849 |
| domino_cascade | zero-shot N=32 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 5.607 ± 0.408; no cutoff 10.150 ± 1.205 (n=5) | cutoff 5.719 ± 0.371; no cutoff 10.577 ± 0.849 (n=4) |
| domino_cascade | steps run | with cutoff | 4,500 | 4,900 | 3,800 | 4,500 | 4,400 | 4,420.000 ± 396.232 | 4,400.000 ± 454.606 |
| domino_cascade | steps run | without cutoff | 5,500 | 3,600 | 4,500 | 3,000 | 5,200 | 4,360.000 ± 1,054.988 | 4,075.000 ± 970.824 |
| domino_cascade | steps run | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 4,420.000 ± 396.232; no cutoff 4,360.000 ± 1,054.988 (n=5) | cutoff 4,400.000 ± 454.606; no cutoff 4,075.000 ± 970.824 (n=4) |
| domino_cascade | best step | with cutoff | 4,500 | 4,900 | 3,800 | 4,500 | 3,300 | 4,200.000 ± 640.312 | 4,125.000 ± 713.559 |
| domino_cascade | best step | without cutoff | 5,500 | 3,600 | 4,500 | 3,000 | 4,400 | 4,200.000 ± 951.315 | 3,875.000 ± 708.872 |
| domino_cascade | best step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 4,200.000 ± 640.312; no cutoff 4,200.000 ± 951.315 (n=5) | cutoff 4,125.000 ± 713.559; no cutoff 3,875.000 ± 708.872 (n=4) |
| domino_cascade | wall time (s) | with cutoff | 726.440 | 793.880 | 636.930 | 749.030 | 712.050 | 723.666 ± 57.531 | 722.973 ± 66.407 |
| domino_cascade | wall time (s) | without cutoff | 768.050 | 493.240 | 609.020 | 407.150 | 702.650 | 596.022 ± 147.791 | 553.015 ± 129.585 |
| domino_cascade | wall time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 723.666 ± 57.531; no cutoff 596.022 ± 147.791 (n=5) | cutoff 722.973 ± 66.407; no cutoff 553.015 ± 129.585 (n=4) |
| domino_cascade | training-only time (s) | with cutoff | 698.504 | 763.189 | 612.396 | 720.145 | 684.823 | 695.812 ± 55.268 | 695.138 ± 63.794 |
| domino_cascade | training-only time (s) | without cutoff | 739.344 | 474.948 | 586.263 | 392.070 | 676.288 | 573.782 ± 142.181 | 532.392 ± 124.630 |
| domino_cascade | training-only time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 695.812 ± 55.268; no cutoff 573.782 ± 142.181 (n=5) | cutoff 695.138 ± 63.794; no cutoff 532.392 ± 124.630 (n=4) |
| domino_cascade | ms per step | with cutoff | 161.430 | 162.017 | 167.613 | 166.450 | 161.829 | 163.868 ± 2.925 | 164.477 ± 2.988 |
| domino_cascade | ms per step | without cutoff | 139.646 | 137.011 | 135.339 | 135.716 | 135.124 | 136.567 ± 1.870 | 135.798 ± 0.845 |
| domino_cascade | ms per step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 163.868 ± 2.925; no cutoff 136.567 ± 1.870 (n=5) | cutoff 164.477 ± 2.988; no cutoff 135.798 ± 0.845 (n=4) |
| rigid_pile | test 32 | with cutoff | 40.761 | 40.510 | 94.193 | 36.488 | 87.707 | 59.932 ± 28.459 | 64.725 ± 30.442 |
| rigid_pile | test 32 | without cutoff | 41.534 | 44.270 | 112.904 | 41.108 | 41.519 | 56.267 ± 31.686 | 59.950 ± 35.330 |
| rigid_pile | test 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 59.932 ± 28.459; no cutoff 56.267 ± 31.686 (n=5) | cutoff 64.725 ± 30.442; no cutoff 59.950 ± 35.330 (n=4) |
| rigid_pile | test 16 | with cutoff | 22.947 | 22.647 | 39.620 | 20.952 | 38.642 | 28.962 ± 9.321 | 30.465 ± 10.038 |
| rigid_pile | test 16 | without cutoff | 23.126 | 24.262 | 44.734 | 22.712 | 23.174 | 27.602 ± 9.594 | 28.721 ± 10.695 |
| rigid_pile | test 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 28.962 ± 9.321; no cutoff 27.602 ± 9.594 (n=5) | cutoff 30.465 ± 10.038; no cutoff 28.721 ± 10.695 (n=4) |
| rigid_pile | test 8 | with cutoff | 12.554 | 12.506 | 18.383 | 11.753 | 19.557 | 14.951 ± 3.706 | 15.550 ± 3.990 |
| rigid_pile | test 8 | without cutoff | 12.715 | 13.046 | 20.836 | 12.612 | 12.542 | 14.350 ± 3.631 | 14.759 ± 4.057 |
| rigid_pile | test 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 14.951 ± 3.706; no cutoff 14.350 ± 3.631 (n=5) | cutoff 15.550 ± 3.990; no cutoff 14.759 ± 4.057 (n=4) |
| rigid_pile | zero-shot N=14 32 | with cutoff | 71.757 | 68.562 | 116.381 | 66.554 | 125.382 | 89.727 ± 28.677 | 94.220 ± 31.016 |
| rigid_pile | zero-shot N=14 32 | without cutoff | 71.726 | 70.624 | 130.752 | 71.071 | 71.151 | 83.065 ± 26.661 | 85.900 ± 29.903 |
| rigid_pile | zero-shot N=14 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 89.727 ± 28.677; no cutoff 83.065 ± 26.661 (n=5) | cutoff 94.220 ± 31.016; no cutoff 85.900 ± 29.903 (n=4) |
| rigid_pile | zero-shot N=14 16 | with cutoff | 44.989 | 43.055 | 56.756 | 42.824 | 62.255 | 49.976 ± 8.954 | 51.222 ± 9.825 |
| rigid_pile | zero-shot N=14 16 | without cutoff | 44.405 | 43.936 | 60.067 | 44.300 | 43.882 | 47.318 ± 7.130 | 48.046 ± 8.016 |
| rigid_pile | zero-shot N=14 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 49.976 ± 8.954; no cutoff 47.318 ± 7.130 (n=5) | cutoff 51.222 ± 9.825; no cutoff 48.046 ± 8.016 (n=4) |
| rigid_pile | zero-shot N=14 8 | with cutoff | 30.476 | 27.774 | 31.064 | 25.770 | 34.873 | 29.991 ± 3.462 | 29.870 ± 3.986 |
| rigid_pile | zero-shot N=14 8 | without cutoff | 29.823 | 27.084 | 31.056 | 27.284 | 26.128 | 28.275 ± 2.070 | 27.888 ± 2.171 |
| rigid_pile | zero-shot N=14 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 29.991 ± 3.462; no cutoff 28.275 ± 2.070 (n=5) | cutoff 29.870 ± 3.986; no cutoff 27.888 ± 2.171 (n=4) |
| rigid_pile | zero-shot N=20 32 | with cutoff | 83.233 | 80.025 | 131.077 | 80.193 | 145.038 | 103.913 ± 31.584 | 109.083 ± 33.939 |
| rigid_pile | zero-shot N=20 32 | without cutoff | 83.784 | 82.533 | 140.026 | 84.037 | 83.159 | 94.708 ± 25.340 | 97.439 ± 28.398 |
| rigid_pile | zero-shot N=20 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 103.913 ± 31.584; no cutoff 94.708 ± 25.340 (n=5) | cutoff 109.083 ± 33.939; no cutoff 97.439 ± 28.398 (n=4) |
| rigid_pile | zero-shot N=20 16 | with cutoff | 55.226 | 52.188 | 70.491 | 52.559 | 74.394 | 60.972 ± 10.627 | 62.408 ± 11.697 |
| rigid_pile | zero-shot N=20 16 | without cutoff | 54.608 | 53.047 | 69.691 | 54.526 | 53.513 | 57.077 ± 7.083 | 57.694 ± 8.022 |
| rigid_pile | zero-shot N=20 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 60.972 ± 10.627; no cutoff 57.077 ± 7.083 (n=5) | cutoff 62.408 ± 11.697; no cutoff 57.694 ± 8.022 (n=4) |
| rigid_pile | zero-shot N=20 8 | with cutoff | 39.583 | 35.118 | 39.811 | 32.265 | 42.716 | 37.899 ± 4.158 | 37.477 ± 4.677 |
| rigid_pile | zero-shot N=20 8 | without cutoff | 38.137 | 34.177 | 37.606 | 35.230 | 33.260 | 35.682 ± 2.125 | 35.068 ± 1.874 |
| rigid_pile | zero-shot N=20 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 37.899 ± 4.158; no cutoff 35.682 ± 2.125 (n=5) | cutoff 37.477 ± 4.677; no cutoff 35.068 ± 1.874 (n=4) |
| rigid_pile | zero-shot N=32 32 | with cutoff | 107.189 | 100.312 | 166.584 | 101.032 | 190.019 | 133.027 ± 42.237 | 139.487 ± 45.830 |
| rigid_pile | zero-shot N=32 32 | without cutoff | 108.559 | 102.783 | 170.437 | 108.858 | 107.376 | 119.603 ± 28.522 | 122.364 ± 32.153 |
| rigid_pile | zero-shot N=32 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 133.027 ± 42.237; no cutoff 119.603 ± 28.522 (n=5) | cutoff 139.487 ± 45.830; no cutoff 122.364 ± 32.153 (n=4) |
| rigid_pile | zero-shot N=32 16 | with cutoff | 81.151 | 71.713 | 112.304 | 70.511 | 104.289 | 87.994 ± 19.197 | 89.704 ± 21.722 |
| rigid_pile | zero-shot N=32 16 | without cutoff | 77.667 | 73.906 | 103.158 | 78.072 | 76.902 | 81.941 ± 11.972 | 83.010 ± 13.546 |
| rigid_pile | zero-shot N=32 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 87.994 ± 19.197; no cutoff 81.941 ± 11.972 (n=5) | cutoff 89.704 ± 21.722; no cutoff 83.010 ± 13.546 (n=4) |
| rigid_pile | zero-shot N=32 8 | with cutoff | 54.649 | 46.839 | 66.300 | 42.825 | 63.078 | 54.738 ± 10.094 | 54.761 ± 11.655 |
| rigid_pile | zero-shot N=32 8 | without cutoff | 50.756 | 47.069 | 59.488 | 48.535 | 47.003 | 50.570 ± 5.213 | 50.524 ± 6.018 |
| rigid_pile | zero-shot N=32 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 54.738 ± 10.094; no cutoff 50.570 ± 5.213 (n=5) | cutoff 54.761 ± 11.655; no cutoff 50.524 ± 6.018 (n=4) |
| rigid_pile | steps run | with cutoff | 3,600 | 3,900 | 3,000 | 3,000 | 3,000 | 3,300.000 ± 424.264 | 3,225.000 ± 450.000 |
| rigid_pile | steps run | without cutoff | 3,200 | 5,600 | 3,000 | 3,300 | 4,600 | 3,940.000 ± 1,121.606 | 4,125.000 ± 1,203.813 |
| rigid_pile | steps run | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 3,300.000 ± 424.264; no cutoff 3,940.000 ± 1,121.606 (n=5) | cutoff 3,225.000 ± 450.000; no cutoff 4,125.000 ± 1,203.813 (n=4) |
| rigid_pile | best step | with cutoff | 2,900 | 2,400 | 300 | 2,100 | 1,100 | 1,760.000 ± 1,047.855 | 1,475.000 ± 960.469 |
| rigid_pile | best step | without cutoff | 2,300 | 4,700 | 100 | 2,300 | 3,900 | 2,660.000 ± 1,768.615 | 2,750.000 ± 2,028.957 |
| rigid_pile | best step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 1,760.000 ± 1,047.855; no cutoff 2,660.000 ± 1,768.615 (n=5) | cutoff 1,475.000 ± 960.469; no cutoff 2,750.000 ± 2,028.957 (n=4) |
| rigid_pile | wall time (s) | with cutoff | 637.770 | 656.160 | 524.760 | 533.600 | 511.710 | 572.800 ± 68.459 | 556.558 ± 67.008 |
| rigid_pile | wall time (s) | without cutoff | 473.140 | 820.390 | 422.300 | 474.020 | 672.080 | 572.386 ± 168.446 | 597.197 ± 183.652 |
| rigid_pile | wall time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 572.800 ± 68.459; no cutoff 572.386 ± 168.446 (n=5) | cutoff 556.558 ± 67.008; no cutoff 597.197 ± 183.652 (n=4) |
| rigid_pile | training-only time (s) | with cutoff | 613.376 | 630.793 | 504.459 | 513.014 | 492.104 | 550.749 ± 65.831 | 535.092 ± 64.375 |
| rigid_pile | training-only time (s) | without cutoff | 455.706 | 789.534 | 406.393 | 456.311 | 647.008 | 550.990 ± 162.076 | 574.811 ± 176.753 |
| rigid_pile | training-only time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 550.749 ± 65.831; no cutoff 550.990 ± 162.076 (n=5) | cutoff 535.092 ± 64.375; no cutoff 574.811 ± 176.753 (n=4) |
| rigid_pile | ms per step | with cutoff | 177.157 | 168.247 | 174.921 | 177.867 | 170.570 | 173.752 ± 4.193 | 172.901 ± 4.314 |
| rigid_pile | ms per step | without cutoff | 147.856 | 146.499 | 140.767 | 143.644 | 146.105 | 144.974 ± 2.801 | 144.254 ± 2.646 |
| rigid_pile | ms per step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 173.752 ± 4.193; no cutoff 144.974 ± 2.801 (n=5) | cutoff 172.901 ± 4.314; no cutoff 144.254 ± 2.646 (n=4) |
| clutter_push_mpc | test 32 | with cutoff | 43.827 | 50.306 | 51.001 | 62.810 | 44.987 | 50.586 ± 7.528 | 52.276 ± 7.519 |
| clutter_push_mpc | test 32 | without cutoff | 46.549 | 43.447 | 44.301 | 43.591 | 48.447 | 45.267 ± 2.169 | 44.947 ± 2.363 |
| clutter_push_mpc | test 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 50.586 ± 7.528; no cutoff 45.267 ± 2.169 (n=5) | cutoff 52.276 ± 7.519; no cutoff 44.947 ± 2.363 (n=4) |
| clutter_push_mpc | test 16 | with cutoff | 19.689 | 22.105 | 21.587 | 26.761 | 18.765 | 21.781 ± 3.099 | 22.305 ± 3.314 |
| clutter_push_mpc | test 16 | without cutoff | 21.072 | 20.249 | 20.983 | 20.529 | 22.738 | 21.114 ± 0.968 | 21.125 ± 1.117 |
| clutter_push_mpc | test 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 21.781 ± 3.099; no cutoff 21.114 ± 0.968 (n=5) | cutoff 22.305 ± 3.314; no cutoff 21.125 ± 1.117 (n=4) |
| clutter_push_mpc | test 8 | with cutoff | 9.205 | 10.108 | 9.279 | 11.116 | 8.790 | 9.700 ± 0.925 | 9.823 ± 1.019 |
| clutter_push_mpc | test 8 | without cutoff | 9.708 | 9.707 | 9.827 | 9.924 | 10.078 | 9.849 ± 0.157 | 9.884 ± 0.157 |
| clutter_push_mpc | test 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 9.700 ± 0.925; no cutoff 9.849 ± 0.157 (n=5) | cutoff 9.823 ± 1.019; no cutoff 9.884 ± 0.157 (n=4) |
| clutter_push_mpc | zero-shot N=10 32 | with cutoff | 50.986 | 48.695 | 47.826 | 54.798 | 46.017 | 49.664 ± 3.381 | 49.334 ± 3.810 |
| clutter_push_mpc | zero-shot N=10 32 | without cutoff | 50.285 | 46.287 | 44.414 | 47.166 | 47.785 | 47.187 ± 2.148 | 46.413 ± 1.468 |
| clutter_push_mpc | zero-shot N=10 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 49.664 ± 3.381; no cutoff 47.187 ± 2.148 (n=5) | cutoff 49.334 ± 3.810; no cutoff 46.413 ± 1.468 (n=4) |
| clutter_push_mpc | zero-shot N=10 16 | with cutoff | 23.634 | 22.900 | 21.540 | 25.301 | 21.221 | 22.919 ± 1.656 | 22.741 ± 1.856 |
| clutter_push_mpc | zero-shot N=10 16 | without cutoff | 23.514 | 21.858 | 21.209 | 22.918 | 21.858 | 22.271 ± 0.926 | 21.961 ± 0.708 |
| clutter_push_mpc | zero-shot N=10 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 22.919 ± 1.656; no cutoff 22.271 ± 0.926 (n=5) | cutoff 22.741 ± 1.856; no cutoff 21.961 ± 0.708 (n=4) |
| clutter_push_mpc | zero-shot N=10 8 | with cutoff | 11.474 | 11.514 | 10.760 | 12.359 | 10.662 | 11.354 ± 0.686 | 11.324 ± 0.788 |
| clutter_push_mpc | zero-shot N=10 8 | without cutoff | 11.749 | 11.381 | 10.960 | 11.984 | 11.207 | 11.456 ± 0.412 | 11.383 ± 0.436 |
| clutter_push_mpc | zero-shot N=10 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 11.354 ± 0.686; no cutoff 11.456 ± 0.412 (n=5) | cutoff 11.324 ± 0.788; no cutoff 11.383 ± 0.436 (n=4) |
| clutter_push_mpc | zero-shot N=14 32 | with cutoff | 44.297 | 42.812 | 47.288 | 49.669 | 42.942 | 45.402 ± 2.989 | 45.678 ± 3.377 |
| clutter_push_mpc | zero-shot N=14 32 | without cutoff | 40.142 | 42.933 | 40.693 | 44.047 | 43.322 | 42.227 ± 1.711 | 42.749 ± 1.446 |
| clutter_push_mpc | zero-shot N=14 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 45.402 ± 2.989; no cutoff 42.227 ± 1.711 (n=5) | cutoff 45.678 ± 3.377; no cutoff 42.749 ± 1.446 (n=4) |
| clutter_push_mpc | zero-shot N=14 16 | with cutoff | 22.096 | 22.030 | 23.432 | 24.575 | 20.989 | 22.624 ± 1.393 | 22.757 ± 1.572 |
| clutter_push_mpc | zero-shot N=14 16 | without cutoff | 20.770 | 22.304 | 20.967 | 23.089 | 21.544 | 21.735 ± 0.964 | 21.976 ± 0.922 |
| clutter_push_mpc | zero-shot N=14 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 22.624 ± 1.393; no cutoff 21.735 ± 0.964 (n=5) | cutoff 22.757 ± 1.572; no cutoff 21.976 ± 0.922 (n=4) |
| clutter_push_mpc | zero-shot N=14 8 | with cutoff | 10.906 | 10.987 | 11.553 | 11.456 | 10.535 | 11.087 ± 0.419 | 11.133 ± 0.469 |
| clutter_push_mpc | zero-shot N=14 8 | without cutoff | 10.746 | 11.477 | 10.978 | 11.553 | 11.208 | 11.192 ± 0.338 | 11.304 ± 0.263 |
| clutter_push_mpc | zero-shot N=14 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 11.087 ± 0.419; no cutoff 11.192 ± 0.338 (n=5) | cutoff 11.133 ± 0.469; no cutoff 11.304 ± 0.263 (n=4) |
| clutter_push_mpc | zero-shot N=20 32 | with cutoff | 44.810 | 46.227 | 50.284 | 49.186 | 40.606 | 46.223 ± 3.835 | 46.576 ± 4.333 |
| clutter_push_mpc | zero-shot N=20 32 | without cutoff | 40.758 | 40.954 | 41.558 | 39.721 | 43.481 | 41.294 ± 1.390 | 41.428 ± 1.567 |
| clutter_push_mpc | zero-shot N=20 32 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 46.223 ± 3.835; no cutoff 41.294 ± 1.390 (n=5) | cutoff 46.576 ± 4.333; no cutoff 41.428 ± 1.567 (n=4) |
| clutter_push_mpc | zero-shot N=20 16 | with cutoff | 23.704 | 24.914 | 26.313 | 25.363 | 22.044 | 24.468 ± 1.648 | 24.659 ± 1.838 |
| clutter_push_mpc | zero-shot N=20 16 | without cutoff | 22.383 | 22.981 | 22.712 | 21.588 | 23.632 | 22.659 ± 0.754 | 22.728 ± 0.853 |
| clutter_push_mpc | zero-shot N=20 16 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 24.468 ± 1.648; no cutoff 22.659 ± 0.754 (n=5) | cutoff 24.659 ± 1.838; no cutoff 22.728 ± 0.853 (n=4) |
| clutter_push_mpc | zero-shot N=20 8 | with cutoff | 12.074 | 12.176 | 12.690 | 12.194 | 11.240 | 12.075 ± 0.524 | 12.075 ± 0.605 |
| clutter_push_mpc | zero-shot N=20 8 | without cutoff | 11.520 | 11.915 | 11.618 | 11.443 | 11.995 | 11.698 ± 0.244 | 11.743 ± 0.257 |
| clutter_push_mpc | zero-shot N=20 8 | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 12.075 ± 0.524; no cutoff 11.698 ± 0.244 (n=5) | cutoff 12.075 ± 0.605; no cutoff 11.743 ± 0.257 (n=4) |
| clutter_push_mpc | steps run | with cutoff | 3,900 | 4,900 | 3,900 | 4,100 | 5,400 | 4,440.000 ± 676.757 | 4,575.000 ± 699.405 |
| clutter_push_mpc | steps run | without cutoff | 5,400 | 4,700 | 3,900 | 3,600 | 3,900 | 4,300.000 ± 738.241 | 4,025.000 ± 471.699 |
| clutter_push_mpc | steps run | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 4,440.000 ± 676.757; no cutoff 4,300.000 ± 738.241 (n=5) | cutoff 4,575.000 ± 699.405; no cutoff 4,025.000 ± 471.699 (n=4) |
| clutter_push_mpc | best step | with cutoff | 3,700 | 3,600 | 3,300 | 4,100 | 4,200 | 3,780.000 ± 370.135 | 3,800.000 ± 424.264 |
| clutter_push_mpc | best step | without cutoff | 4,700 | 4,100 | 3,800 | 3,400 | 3,900 | 3,980.000 ± 476.445 | 3,800.000 ± 294.392 |
| clutter_push_mpc | best step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 3,780.000 ± 370.135; no cutoff 3,980.000 ± 476.445 (n=5) | cutoff 3,800.000 ± 424.264; no cutoff 3,800.000 ± 294.392 (n=4) |
| clutter_push_mpc | wall time (s) | with cutoff | 670.900 | 818.690 | 665.320 | 707.810 | 911.910 | 754.926 ± 107.261 | 775.933 ± 111.346 |
| clutter_push_mpc | wall time (s) | without cutoff | 766.060 | 676.310 | 549.870 | 519.610 | 556.440 | 613.658 ± 104.091 | 575.558 ± 69.057 |
| clutter_push_mpc | wall time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 754.926 ± 107.261; no cutoff 613.658 ± 104.091 (n=5) | cutoff 775.933 ± 111.346; no cutoff 575.558 ± 69.057 (n=4) |
| clutter_push_mpc | training-only time (s) | with cutoff | 650.108 | 793.196 | 644.607 | 685.880 | 883.666 | 731.491 ± 103.944 | 751.837 ± 107.917 |
| clutter_push_mpc | training-only time (s) | without cutoff | 742.843 | 655.712 | 533.016 | 503.794 | 539.355 | 594.944 ± 100.996 | 557.969 ± 66.977 |
| clutter_push_mpc | training-only time (s) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 731.491 ± 103.944; no cutoff 594.944 ± 100.996 (n=5) | cutoff 751.837 ± 107.917; no cutoff 557.969 ± 66.977 (n=4) |
| clutter_push_mpc | ms per step | with cutoff | 172.026 | 167.079 | 170.596 | 172.636 | 168.872 | 170.242 ± 2.287 | 169.796 ± 2.376 |
| clutter_push_mpc | ms per step | without cutoff | 141.863 | 143.897 | 140.993 | 144.336 | 142.677 | 142.753 ± 1.388 | 142.976 ± 1.497 |
| clutter_push_mpc | ms per step | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 170.242 ± 2.287; no cutoff 142.753 ± 1.388 (n=5) | cutoff 169.796 ± 2.376; no cutoff 142.976 ± 1.497 (n=4) |
| clutter_push_mpc | planning N=6 success rate | with cutoff | 0.600 | 0.450 | 0.617 | 0.383 | 0.717 | 0.553 ± 0.135 | 0.542 ± 0.152 |
| clutter_push_mpc | planning N=6 success rate | without cutoff | 0.550 | 0.583 | 0.567 | 0.467 | 0.450 | 0.523 ± 0.061 | 0.517 ± 0.068 |
| clutter_push_mpc | planning N=6 success rate | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 0.553 ± 0.135; no cutoff 0.523 ± 0.061 (n=5) | cutoff 0.542 ± 0.152; no cutoff 0.517 ± 0.068 (n=4) |
| clutter_push_mpc | planning N=10 success rate | with cutoff | 0.533 | 0.550 | 0.467 | 0.283 | 0.483 | 0.463 ± 0.106 | 0.446 ± 0.114 |
| clutter_push_mpc | planning N=10 success rate | without cutoff | 0.417 | 0.450 | 0.467 | 0.433 | 0.450 | 0.443 ± 0.019 | 0.450 ± 0.014 |
| clutter_push_mpc | planning N=10 success rate | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 0.463 ± 0.106; no cutoff 0.443 ± 0.019 (n=5) | cutoff 0.446 ± 0.114; no cutoff 0.450 ± 0.014 (n=4) |
| clutter_push_mpc | planning N=14 success rate | with cutoff | 0.367 | 0.350 | 0.400 | 0.250 | 0.433 | 0.360 ± 0.069 | 0.358 ± 0.080 |
| clutter_push_mpc | planning N=14 success rate | without cutoff | 0.333 | 0.283 | 0.250 | 0.217 | 0.300 | 0.277 ± 0.045 | 0.263 ± 0.037 |
| clutter_push_mpc | planning N=14 success rate | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 0.360 ± 0.069; no cutoff 0.277 ± 0.045 (n=5) | cutoff 0.358 ± 0.080; no cutoff 0.263 ± 0.037 (n=4) |
| clutter_push_mpc | planning N=6 mean final distance (mm) | with cutoff | 141.200 | 163.490 | 140.360 | 195.770 | 130.250 | 154.214 ± 26.213 | 157.468 ± 29.079 |
| clutter_push_mpc | planning N=6 mean final distance (mm) | without cutoff | 164.000 | 132.080 | 155.600 | 148.360 | 168.380 | 153.684 ± 14.328 | 151.105 ± 15.145 |
| clutter_push_mpc | planning N=6 mean final distance (mm) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 154.214 ± 26.213; no cutoff 153.684 ± 14.328 (n=5) | cutoff 157.468 ± 29.079; no cutoff 151.105 ± 15.145 (n=4) |
| clutter_push_mpc | planning N=10 mean final distance (mm) | with cutoff | 140.430 | 152.940 | 142.200 | 183.900 | 156.990 | 155.292 ± 17.458 | 159.007 ± 17.730 |
| clutter_push_mpc | planning N=10 mean final distance (mm) | without cutoff | 179.430 | 177.170 | 150.290 | 174.290 | 160.780 | 168.392 ± 12.443 | 165.632 ± 12.477 |
| clutter_push_mpc | planning N=10 mean final distance (mm) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 155.292 ± 17.458; no cutoff 168.392 ± 12.443 (n=5) | cutoff 159.007 ± 17.730; no cutoff 165.632 ± 12.477 (n=4) |
| clutter_push_mpc | planning N=14 mean final distance (mm) | with cutoff | 163.510 | 175.750 | 180.520 | 212.050 | 144.770 | 175.320 ± 24.744 | 178.272 ± 27.536 |
| clutter_push_mpc | planning N=14 mean final distance (mm) | without cutoff | 174.010 | 200.180 | 183.180 | 197.380 | 166.930 | 184.336 ± 14.423 | 186.918 ± 15.262 |
| clutter_push_mpc | planning N=14 mean final distance (mm) | matched | ✓ | ✓ | ✓ | ✓ | ✓ | cutoff 175.320 ± 24.744; no cutoff 184.336 ± 14.423 (n=5) | cutoff 178.272 ± 27.536; no cutoff 186.918 ± 15.262 (n=4) |

Planning pairs, per seed on the same 60 episodes: the RF with the cutoff (former) and without it (latter).

| N | seed | n10 / n01 | McNemar p (exact, two-sided) | mean final-distance difference (mm) | bootstrap 95% |
|---|---|---|---|---|---|
| N=6 | s0 | 9 / 6 | 0.607239 | -22.796 | [-54.095, 8.835] |
| N=6 | s1 | 8 / 16 | 0.151590 | 31.411 | [-0.758, 65.994] |
| N=6 | s2 | 11 / 8 | 0.647606 | -15.242 | [-42.474, 12.707] |
| N=6 | s3 | 8 / 13 | 0.383310 | 47.405 | [16.751, 78.522] |
| N=6 | s4 | 21 / 5 | 0.002494 | -38.129 | [-71.391, -5.191] |
| N=10 | s0 | 13 / 6 | 0.167068 | -39.004 | [-70.283, -9.016] |
| N=10 | s1 | 13 / 7 | 0.263176 | -24.227 | [-60.756, 14.580] |
| N=10 | s2 | 11 / 11 | 1.000000 | -8.089 | [-40.122, 24.536] |
| N=10 | s3 | 5 / 14 | 0.063568 | 9.611 | [-23.806, 42.212] |
| N=10 | s4 | 11 / 9 | 0.823803 | -3.792 | [-31.093, 23.193] |
| N=14 | s0 | 10 / 8 | 0.814529 | -10.496 | [-44.439, 21.648] |
| N=14 | s1 | 11 / 7 | 0.480682 | -24.429 | [-56.766, 6.635] |
| N=14 | s2 | 15 / 6 | 0.078354 | -2.665 | [-29.911, 24.578] |
| N=14 | s3 | 11 / 9 | 0.823803 | 14.668 | [-19.948, 49.414] |
| N=14 | s4 | 14 / 6 | 0.115318 | -22.157 | [-48.609, 3.977] |

## Checks

- Every run stopped by the plateau rule; none reached the 20,000-step cap. No test error is non-finite.
- Each compared pair uses the same episodes; every planning row at one N starts from the same 60 episodes.
- The final test error equals the test error recorded at the best step (largest difference 0.000000 mm).
- More than 1% validation gain over the last 500 steps, all inside the final anneal: `domino_cascade` N=8, RF seeds 0–3 and
  MLP seeds 0–4; MLP trained at N=14 and N=20, seeds 0–4; MLP trained at N=32, seed 2; RF without cutoff, seeds 0–3; RF trained at
  N=14, seeds 0–3. `clutter_push_mpc` N=6: RF seed 3; RF without cutoff, seeds 2 and 4; RF trained at N=10, seed 0.
  `rigid_pile`: none.
