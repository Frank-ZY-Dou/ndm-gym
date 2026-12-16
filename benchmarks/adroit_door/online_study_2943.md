# Adroit Door tracking with a shorter training budget

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

The CPU runs use 6,000 world-model updates and 2,500 policy updates per seed, batch size 256 and a horizon of four.
Each final policy tracks the same 226-control clip at five initial wrist offsets (0, ±0.0075, ±0.015 rad).
Each method opens 15 of 15 starts. The reference controls alone open 5 of 5 with a higher mean return of 9.035571.

## Acceleration and increment models

SuperTrack uses `accel-squared-v2`. SuperMimic uses `increment-squared-v1`. The training seeds are independent
across methods. Both methods use the same six-episode bootstrap dataset and collect 9,040 online transitions per seed.

|Method|Seed|Opened|Return|Hand RMSE rad|Door RMSE rad|Latch RMSE rad|Translation RMSE m|CPU wall s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|supertrack|29701|5/5|8.970134|0.009486|0.006822|0.020717|0.003149|211.491723|
|supertrack|29702|5/5|8.834152|0.020492|0.005385|0.031962|0.005791|141.139209|
|supertrack|29703|5/5|8.510147|0.044529|0.021200|0.031802|0.011636|208.844188|
|supermimic|29601|5/5|8.191209|0.046498|0.048528|0.019488|0.024590|212.934160|
|supermimic|29602|5/5|8.441311|0.043897|0.046729|0.012498|0.012486|212.918067|
|supermimic|29603|5/5|8.118409|0.049593|0.039363|0.035652|0.024731|155.530907|

Mean tracking return is 8.771478 ± 0.236312 for SuperTrack and 8.250310 ± 0.169370 for SuperMimic
(sample standard deviation over training seeds). CPU times include fitting, online collection and evaluation.
They exclude collection of the shared bootstrap data.

## Earlier model definition

The earlier SuperTrack objective differs from the acceleration model above. The SuperMimic measurements are the
same runs in both tables and count only once. These CPU runs are separate from the [A100 measurements](results_a100.md).

|Method|Training seed|Opened|Return|Hand RMSE rad|Door RMSE rad|Latch RMSE rad|Translation RMSE m|Wall s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|supertrack|29601|5/5|8.969786|0.006992|0.002496|0.015447|0.003415|167.347|
|supertrack|29602|5/5|8.990882|0.007559|0.003003|0.013423|0.002789|164.506|
|supertrack|29603|5/5|8.970539|0.010358|0.004322|0.018025|0.003263|163.872|
|supermimic|29601|5/5|8.191209|0.046498|0.048528|0.019488|0.024590|212.934|
|supermimic|29602|5/5|8.441311|0.043897|0.046729|0.012498|0.012486|212.918|
|supermimic|29603|5/5|8.118409|0.049593|0.039363|0.035652|0.024731|155.531|
