# Nail position and success in Adroit Hammer

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11)).

Hammer succeeds when the final nail is strictly less than 10 mm from the goal. The demonstration ends at
9.912779 mm. This leaves only 0.087221 mm of clearance.

| goal | configuration | result |
|---|---|---|
| most accurate on Hammer | `--method supertrack` and `--method supermimic --nail-tracking-std .001` | 100.0 ± 0.0% / 73.0 ± 45.0% (seeds 0–2, one L40S per run) |

Mean nail error is 0.332 mm for SuperTrack and 0.206 mm for SuperMimic. The lower mean error for
SuperMimic comes with greater variation in final success across seeds.

## Why the threshold matters

In the [single-seed measurements](../results_v1.md), SuperMimic at 10 mm succeeds on 0 of 256 starts.
All 256 final nail distances are at least 10.000279 mm and the median is 10.166045 mm.

The original nail reward has a width of 10 mm. On the nominal final policy state, the 0.274496 mm nail-coordinate error still receives 0.999247 of that term's maximum. Reducing the width to 1 mm would increase its local reward gradient from 0.05486 to 5.09156 per metre, with the same reference target. The original learned model's 16-step open-loop nail RMSE is 0.189034 mm over 128 fixed starts from the nominal physical rollout, larger than the reference's success margin. These measurements identify a weak precision signal and a fragile reference margin; they do not alone prove that reward precision is the only cause. [Diagnostic data](diagnostic_v1_model.json).

## Reward width

Only SuperMimic used a sweep of three widths on Hammer. Each fit used seed 3065, 6,000 iterations,
2,048 worlds, the original 20,000-iteration learning-rate schedule and the same 256 evaluation starts.
Reported tracking errors use the original widths throughout.

| Nail reward width | Final success | Normalized tracking RMSE |
|---|---:|---:|
| 10 mm | 17/256 (6.64%) | 0.069817 |
| 1 mm | 256/256 (100%) | 0.097843 |
| 0.5 mm | 110/256 (42.97%) | 0.147558 |

At 1 mm every start succeeds on this seed, but normalized tracking error increases by about 40% relative
to 10 mm. Final nail distances at 1 mm range from 9.494850 to 9.860450 mm, with a median of 9.671138 mm.
The 10 mm setting has a median of 10.185109 mm.

## Training seeds 0, 1 and 2

The [18 full runs](results.md) use 20,000 iterations on each task. SuperTrack retains its 10 mm width
for the Hammer L1 objective. SuperMimic uses 1 mm on Hammer. Pen and Relocate use the defaults.
The physical success threshold and the reporting widths stay fixed.

SuperTrack succeeds on 256/256 starts in each Hammer run. SuperMimic succeeds on 54/256, 256/256 and
251/256 (21.09%, 100%, 98.05%). Its normalized tracking RMSE is 0.073089, 0.062580 and 0.093070.
The 1 mm setting falls below 95% success on seed 0.

The 202 failed episodes on seed 0 end 10.000–10.326 mm from the nail goal. The median over all 256 starts is
10.036 mm. Seed 2 has five failures and a maximum distance of 10.030 mm.
[Final nail distances](formal-threshold-diagnostic.json).
