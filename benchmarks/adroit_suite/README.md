# Native Adroit Pen, Hammer and Relocate tracking

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11)).

The hand tracks one DAPG demonstration per task in native MuJoCo. Both policies use feedback learned from new
simulator transitions. The baseline replays the demonstration controls on the same 256 starts.

| goal | configuration | result |
|---|---|---|
| most accurate on Pen | `--method supertrack` and `--method supermimic` | SuperTrack / SuperMimic final success 96.7 ± 1.2% / 79.4 ± 28.5% (seeds 0–2, one L40S per run) |
| most accurate on Hammer | `--method supertrack` and `--method supermimic --nail-tracking-std .001` | 100.0 ± 0.0% / 73.0 ± 45.0% (seeds 0–2, one L40S per run) |
| most accurate on Relocate | `--method supertrack` and `--method supermimic` | 100% for both methods and replay (seeds 0–2, one L40S per run) |

Both methods and replay succeed on every Relocate start. Hammer results depend on the
nail reward width and the final nail position relative to a strict 10 mm threshold.

## Reference motions

All 25 DAPG demonstrations per task are physically replayed in the pinned legacy environment and again in MuJoCo 3.15.0. Each task uses the lowest clip index that finishes successfully and succeeds on at least five of its last ten frames: Pen 1, Hammer 3, Relocate 0. Models, demonstrations, meshes and textures are not redistributed.

Pen has 24 native actuators, Hammer 26 and Relocate 30. Manipulated objects and the nail remain passive. Dense terms separate hand translations/rotations, object translations/rotations and nail motion; angular error is wrapped scalar joint-coordinate error. Native success is evaluated separately with the original Gymnasium-Robotics predicates. The explicit float32 demonstration-control prior is evaluated on the same starts; its behavior is not credited to learned feedback.

See the [task guide](../../docs/tasks/adroit_suite.md) for data preparation, hashes and commands,
and the [collector measurements](preflight_v1.md) for timings and numerical checks.

## Results and limitations

The two methods run 20,000 iterations in 2,048 worlds on three seeds per task. The
[three-seed results](v2/results.md) report every final checkpoint.

Normalized tracking RMSE and native final success, means over training seeds 0-2 ([every seed](v2/results.md)), from
the contributed runs, each on one L40S, not re-verified on an A100. SuperMimic's Hammer runs train with
`--nail-tracking-std .001`:

| task | the prior | SuperTrack | SuperMimic |
|---|---|---|---|
| Pen | 0.4024, 58.6% | 0.0519, 96.7% | 0.2380, 79.4% |
| Hammer | 0.0389, 51.2% | 0.0485, 100.0% | 0.0762, 73.0% |
| Relocate | 0.0316, 100.0% | 0.0508, 100.0% | 0.2059, 100.0% |

SuperTrack at 10 mm succeeds on every Hammer start. SuperMimic at 1 mm reaches 21.09%, 100% and 98.05% success.
Only SuperMimic was evaluated at three nail reward widths.
See the [nail error and reward width measurements](v2/README.md) for the effect of this difference.
The [single-seed measurements](results_v1.md) use separate runs. These results describe one reference per task.
