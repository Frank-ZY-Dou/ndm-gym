# Adroit Pen, Hammer and Relocate tracking

Contributed by [Yifan Kang](https://github.com/YIFANK) ([#11](https://github.com/Frank-ZY-Dou/ndm-gym/pull/11)).

The Adroit hand turns a pen, hammers a nail and relocates a ball (24, 26 and 30 actuators), each by tracking one of
[DAPG](https://github.com/aravindr93/hand_dapg)'s demonstrations (pen clip 1, hammer clip 3, relocate clip 0) replayed
in MuJoCo, with the scenes and hand of [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics).

The objects and the nail are passive, and the policy adds a bounded correction to the demonstration's own control at
each step, as on the [door](adroit_door.md). Physics runs in MuJoCo on eight CPU cores, learning on the GPU.

**SuperTrack has the lower mean tracking error on all three tasks and the higher success on Pen and Hammer.**

| goal | configuration | Pen | Hammer | Relocate |
|---|---|---:|---:|---:|
| most accurate: success, % | `--method supertrack` | 96.7 ± 1.2 | 100.0 ± 0.0 | 100.0 ± 0.0 |

`python -m ndm_gym.train_adroit`, seeds 0-2, one L40S per run.

## Results

|  | demonstration's controls alone | SuperTrack | SuperMimic |
|---|---:|---:|---:|
| **native final success, %&nbsp;↑** | | | |
| Pen | 58.6 | 96.7 ± 1.2 | 79.4 ± 28.5 |
| Hammer | 51.2 | 100.0 ± 0.0 | 73.0 ± 45.0 |
| Relocate | 100.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| **normalized tracking RMSE&nbsp;↓** | | | |
| Pen | 0.4024 | **0.0519 ± 0.0043** | 0.2380 ± 0.1386 |
| Hammer | 0.0389 | 0.0485 ± 0.0231 | 0.0762 ± 0.0155 |
| Relocate | 0.0316 | **0.0508 ± 0.0027** | 0.2059 ± 0.0255 |
| **native final success by training seed (0, 1, 2), %** | | | |
| Pen |  | 98.0, 95.7, 96.5 | 99.6, 46.9, 91.8 |
| Hammer |  | 100, 100, 100 | 21.1, 100, 98.0 |
| Relocate |  | 100, 100, 100 | 100, 100, 100 |

**Bold**: the better value, where the two ranges (mean ± standard deviation) do not overlap.

Contributed runs on one L40S each, not re-verified on an A100: 20,000 iterations in 2,048 worlds, the last checkpoint on
256 starts (one nominal, 255 with the hand perturbed), mean ± standard deviation of the three seeds' means. Success:
Gymnasium-Robotics' own success test at the clip's last frame.

RMSE: the tracking error in units of the reward kernels' default widths. Most accurate: the higher success, then the
lower RMSE. SuperMimic's Hammer runs train with `--nail-tracking-std .001`, a 1 mm reward kernel on the nail in place of
the default 10 mm; every other run uses the trainer's defaults.

No time row: only the last checkpoint is evaluated, so the runs give no time to a target.

**In short:** `--method supertrack` on all three tasks: the lower mean tracking error on each and the higher success on
Pen and Hammer. On Relocate every start succeeds with either, and with the demonstration's controls alone, which track
closest there (0.0316).

## Clips

<p align="center"><img src="https://raw.githubusercontent.com/Frank-ZY-Dou/ndm-gym/main/docs/media/adroit_suite/v2/grid.webp" alt="Trained Adroit Pen, Hammer and Relocate policies" width="1000"/></p>
<p align="center"><i>SuperTrack on the pen (seed 0), the hammer (seed 1) and the relocation (seed 0) at 20,000 iterations, from the nominal start, at the clips' speed.<br>Per task the run with the lowest tracking error of its six; a shorter clip holds its last frame.</i></p>
<p align="center"><sub>DAPG references and native Gymnasium-Robotics 1.3.1 scenes/assets; see <a href="https://github.com/Frank-ZY-Dou/ndm-gym/blob/main/NOTICE">NOTICE</a>.</sub></p>

## The runs

- **One demonstration per task:** these are online tracking results on a single reference, learned from new simulator
  transitions, not D4RL offline-RL scores.
- **Hammer's nail:** SuperTrack at 10 mm and SuperMimic at 1 mm give nail errors of
  0.332 ± 0.037 and 0.206 ± 0.044 mm. SuperMimic has the lower nail error.
  SuperTrack has lower errors on the other physical measures across all three tasks
  ([physical errors](../../benchmarks/adroit_suite/v2/results.md#physical-tracking-errors)).
- **The kernel's width** was screened for SuperMimic only: 10, 1 and 0.5 mm at 6,000 iterations on seed 3065 gave 6.6 %,
  100 % and 43.0 % success at a normalized tracking RMSE of 0.0698, 0.0978 and 0.1476 ([the
  screen](../../benchmarks/adroit_suite/v2/README.md)).

    SuperTrack's runs keep 10 mm. The trainer takes the width as an option for both methods. For SuperTrack it would also change the
    objective, because its term weights are reciprocals of the widths.

- **Training time:** 93.7–154.9 minutes per seed for the 20,000 iterations, on one L40S and eight physical CPU cores.

See [all seeds, physical errors and limitations](../../benchmarks/adroit_suite/v2/results.md), [the precision experiment](../../benchmarks/adroit_suite/v2/README.md), [collector timings](../../benchmarks/adroit_suite/preflight_v1.md),
[the references' selection](../../benchmarks/adroit_suite/README.md), and the reproduction guide below.

## Native tasks

| Task | Actuators | Scalar positions/velocities | Independently evaluated native frame success |
| --- | ---: | ---: | --- |
| Pen | 24 | 30 / 30 | Object-to-target distance below 0.075 m and pen-axis cosine above 0.95 |
| Hammer | 26 | 33 / 33 | Nail-to-goal distance below 0.01 m |
| Relocate | 30 | 36 / 36 | Object-to-target distance below 0.1 m |

The predicates match Gymnasium-Robotics 1.3.1's `info['success']` on every exported demonstration frame. Final success, success at any point and successful-frame fraction are separate measures.

Tracking errors use native scalar coordinates, separating metres from radians and hand from object. Unlimited angular
coordinates use wrapped differences. Object angular errors are **joint-coordinate errors**, not Cartesian orientation
errors.

Tracking reward contains one exponential term per nonempty group, with fixed reporting widths, and the action-rate
penalty. SuperTrack optimizes the grouped L1 errors through its acceleration model; SuperMimic optimizes imagined reward
and a bootstrapped critic through its increment model.

Both use the explicit demonstration-control residual policy. Evaluate its untrained float32-deployed control on identical starts: opening, lifting or hammering that the prior already achieves is not evidence of learned feedback.

## Prepare external references

Obtain the trusted DAPG demonstration archives from `aravindr93/hand_dapg` at commit `9a1de23df6574e1b94e1da742e3326eb1f61c013`. Keep demonstrations and Gymnasium-Robotics assets outside the checkout. The exporter requires MuJoCo 3.1.6 and Gymnasium-Robotics 1.3.1; training and supported-reference preparation use MuJoCo 3.15.0.

| Archive | SHA256 |
| --- | --- |
| `pen-v0_demos.pickle` | `84a6dae9fdac887b76460fb834eafd2bbeb4ef8bd4d6b05afb02f23698dde1d5` |
| `hammer-v0_demos.pickle` | `d3e517e717b1939696af5a599bec6554888ef9438a7214388fbd7c250895fd3f` |
| `relocate-v0_demos.pickle` | `1ad6bbe10e9550865279a44540745eccd22ef623aa0c2e95d2baf5678b3a3284` |

Pickle can execute code; only use an already trusted local archive. A matching hash establishes identity, not trust. The exporter retains all state fields the native environment setter consumes; historical diagnostic-only fields are recorded as extra metadata rather than passed to Gymnasium's stricter state schema.

```bash
# Set LEGACY_PYTHON, DEMOS and OUT to your installed interpreter and external directories.
$LEGACY_PYTHON tools/replay_adroit.py --task pen \
  --trusted-demo "$DEMOS/pen-v0_demos.pickle" \
  --sha256 84a6dae9fdac887b76460fb834eafd2bbeb4ef8bd4d6b05afb02f23698dde1d5 \
  --output "$OUT/pen-legacy"

# In the MuJoCo 3.15.0 training environment; ASSETS is the original installed Adroit asset directory.
python tools/prepare_adroit.py --legacy-dir "$OUT/pen-legacy" \
  --mesh-dir "$ASSETS/resources/meshes" --texture-dir "$ASSETS/resources/textures" \
  --output "$OUT/pen"
python tools/build_door_native.py --output "$OUT/adroit-native.so"
```

Repeat with Hammer and Relocate and their verified digests. Preparation removes retired XML capacity attributes and
noncolliding tracker visual geometry, retains native inertia/controller/solver settings, and replays all controls on the
supported engine. It never edits a trajectory to improve its score.

The first finite clip with native final success and at least five successes in its last ten frames is selected, before
training: Pen 1, Hammer 3, Relocate 0. All 25 outcomes per task remain in `preparation.json`. Engine versions can
produce different contact trajectories; this study does not assert bit-exact legacy-to-supported dynamics.

## Validate and train

The native loop is optional; it releases Python's GIL across each physical chunk while preserving complete integration state and original solver settings. Match the Python oracle and measure the replacement path on the actual task before a long run. No object forces or per-step state resets are permitted.

```bash
COMMON="--model $OUT/pen/model.xml --reference $OUT/pen/reference.npz --native-library $OUT/adroit-native.so"
python tools/validate_adroit_native.py $COMMON --output "$OUT/pen-native-check.json"
python tools/benchmark_adroit_full.py $COMMON --method supertrack --steps 10 --output "$OUT/pen-timing"
python tools/validate_adroit_recovery.py $COMMON --output "$OUT/pen-recovery"

# Each invocation is a fresh complete run: 20,000 iterations, 2,048 worlds.
CUDA_VISIBLE_DEVICES=0 python -m ndm_gym.train_adroit $COMMON \
  --method supertrack --seed 0 --workers 8 --output "$OUT/pen-supertrack-seed0"
CUDA_VISIBLE_DEVICES=0 python -m ndm_gym.train_adroit $COMMON \
  --method supermimic --seed 0 --workers 8 --output "$OUT/pen-supermimic-seed0"
```

Use separate output directories for seeds 0, 1 and 2. SuperTrack uses the default 10 mm nail width. SuperMimic uses `--nail-tracking-std .001` for Hammer. The reporting widths and native success threshold stay fixed.

[Compatibility measurements](../../benchmarks/adroit_suite/v2/upstream_compatibility.json) cover both methods.

The shared schedule performs 40,960,000 training transitions plus 65,536 warmup transitions, 80,000 model optimizer
steps and 19,700 policy updates. SuperMimic additionally performs 394,000 critic optimizer steps.

The Hand accurate adaptation uses four model batches of 2,048 eight-step windows, 4,096 imagined policy starts, horizon
16, five goal frames, the existing network sizes and method-specific learning rates. Native joint
coordinates/controller, finite-clip termination and CPU physics differ from XHand; this is not a literal equivalence
claim.

The native implementation uses CPU physics and GPU learning. To resume, supply a new output directory with matching code, settings and inputs.

## Evaluate and render

```bash
python -m ndm_gym.eval_adroit $COMMON --prior --output "$OUT/pen-prior"
python -m ndm_gym.eval_adroit $COMMON \
  --checkpoint "$OUT/pen-supertrack-seed0/latest.pt" --output "$OUT/pen-supertrack-eval"
python tools/render_adroit.py "$OUT/pen/reference.npz" "$OUT/pen/model.xml" "$OUT/pen-policy.webp" \
  --rollouts "$OUT/pen-supertrack-eval/physical-rollouts.npz" --episode 0 \
  --start-frame 0 --end-frame 200 --stride 2 --label "SuperTrack accurate / seed 0 / 20k"
```

Both methods and the control use the same 256 fixed starts: one nominal and 255 hand-only perturbed starts. The object
and nail initial states remain unchanged. Evaluate the entire clip, retain final physical states and never silently drop
failed episodes.

Select the shown method by the lower normalized tracking RMSE over all episodes. For the three-seed follow-up, select the lowest-error final
run across all six method/seed combinations, use fixed nominal episode 0, exclude termination, and keep native appearance and the NDM Gym
mark.

Adjust the exclusive endpoint to the selected task's action count. Three training seeds estimate variability only for
this one reference; they do not establish held-out-motion generalization.

## Observed limitations

[Complete three-seed results](../../benchmarks/adroit_suite/v2/results.md), SuperTrack and SuperMimic, from the
contributed runs, each on one L40S, not re-verified on an A100:

- native final success by training seed (0, 1, 2): Pen 98.05, 95.70, 96.48% and 99.61, 46.88, 91.80%; Hammer 100, 100,
  100% and 21.09, 100, 98.05%; Relocate 100% for the prior and all six runs;
- normalized tracking RMSE against the prior's: Pen 0.0519 and 0.2380 against 0.4024, Hammer 0.0485 and 0.0762 against
  0.0389, Relocate 0.0508 and 0.2059 against 0.0316.

The original strict native predicates and fixed reporting widths remain unchanged. Every failure is retained. The [historical single-seed results](../../benchmarks/adroit_suite/results_v1.md) are separate evidence and are not pooled into the three-seed averages. These results do not establish robustness to larger passive-object perturbations or unseen demonstrations.
