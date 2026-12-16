# Adroit Door demonstration tracking

The hand tracks a DAPG demonstration with 28 actuators. Both policies add a bounded correction to the recorded
controls. The door and latch move through contact alone. Opening and tracking error are measured separately.
Contributed by [Yifan Kang](https://github.com/YIFANK) ([#3](https://github.com/Frank-ZY-Dou/ndm-gym/pull/3)).

| goal | configuration | result |
|---|---|---|
| most accurate, door and latch offset by up to 0.3 rad | `train_door_full --door-latch-offset 0.3` with `--method supertrack --residual-scale 0.2` and `--method supermimic` | 99.3 ± 0.8 % and 99.5 ± 0.9 % open, return 8.165 ± 0.054 and 7.927 ± 0.066 (seeds 0–2, A100 40GB) |
| time to the target, not engineered | same offset with `--method supertrack --lr 8e-4` and `--method supermimic` | 99 % open after 35.5 ± 13.6 and 13.1 ± 7.9 min, ending at 91.1 ± 6.4 % and 99.5 ± 0.9 % open (seeds 0–2, A100 40GB) |
| most accurate, demonstration start | `train_door_full --method supertrack` and `--method supermimic` | 256/256 open per seed for both, return 9.018 ± 0.013 and 8.934 ± 0.044 (seeds 0–2, A100 40GB) |

Replay alone opens every demonstration start and 65.2 % of the offset starts. A learned correction brings the latter to about 99 %.

[All A100 seeds and settings](results_a100.md) · [Contributed L40S results](full_results_v1.md) ·
[Replay and supervised control](results.md) · [Shorter CPU runs](online_study_2943.md)

## Prepare inputs

Follow the [task guide](../../docs/tasks/adroit_door.md) to obtain the pinned
DAPG demonstration and export its reference and native scene. Assets and outputs
stay outside the repository. Use the supported package environment for training;
the legacy demonstration exporter has its own isolated environment.

For the full study, use the guide's `--model-output` export followed by
`tools/prepare_adroit_door.py` in MuJoCo 3.15.0. The
[preparation equivalence record](preparation_equivalence_v1.json) verifies that
these commands regenerate every position, velocity and action array exactly,
and regenerates the study's model XML byte for byte on the same asset paths.
Fresh runtime metadata changes archive hashes; it does not change the targets.

## Training and evaluation

Each method trains for 20,000 iterations in 2,048 worlds. The 40,960,000 transitions per seed give 80,000 model
updates and 19,700 policy updates. SuperMimic also makes 394,000 critic updates. The initial 32 collection steps
are separate. Both methods use native MuJoCo with 20 no-slip iterations.

Build the optional native batch loop against the same installed MuJoCo used for
training, writing the library outside the checkout:

```sh
python tools/build_door_native.py --output /path/to/door_batch.so
python -m ndm_gym.train_door_full --method supertrack --seed 0 \
  --model /path/to/door.xml --reference /path/to/reference.npz \
  --native-library /path/to/door_batch.so --output /path/to/full-track-seed0
python -m ndm_gym.eval_door_full --checkpoint /path/to/full-track-seed0/latest.pt \
  --model /path/to/door.xml --reference /path/to/reference.npz \
  --native-library /path/to/door_batch.so --output /path/to/full-track-seed0-evaluation
```

Repeat with seeds 1 and 2 and with `--method supermimic`. Use a separate output directory for each run.
Evaluate the final checkpoint on one nominal start and 255 perturbed starts. For the offset setting, use
`--door-latch-offset 0.3` in both commands and for the control. The [task guide](../../docs/tasks/adroit_door.md)
lists the training and evaluation options.

The untrained control replays the demonstration at the same float32 precision as the policy.

```sh
python tools/eval_door_control.py --model /path/to/door.xml \
  --reference /path/to/reference.npz --native-library /path/to/door_batch.so \
  --output /path/to/study/prior-float32
```

### Measured native collection path

The optional compiled batch loop was compared with Python stepping on the same
Xeon Platinum 8468V host, eight physical cores, 2,048 worlds, MuJoCo 3.15.0 and
20 no-slip iterations. Both paths matched the serial oracle bit for bit over a
perturbed contact trajectory, terminal transitions, resets and previous actions.
The [measurement record](collector_speed_v1.json) includes all 1/2/4/8-worker
results and source/evidence hashes. Eight-worker medians over ten consecutive
steps, starting from three physical phases, were:

| Initial frame | Python stepping | Compiled batch loop |
| --- | ---: | ---: |
| 1 | 0.3168 s | 0.0640 s |
| 114 (contact) | 0.3338 s | 0.1985 s |
| 225 (includes reset) | 0.3414 s | 0.0627 s |

The measurements cover CPU collection alone on a shared host. [Training and evaluation times](full_results_v1.md)
include each of the six runs.

## Other runners

`ndm_gym.train_door_online` fits a model from a bootstrap dataset and subsequent policy rollouts.
The [CPU measurements](online_study_2943.md) used a different bootstrap dataset from the one below.

```sh
python -m ndm_gym.collect_door --model /path/to/door.xml \
  --reference /path/to/reference.npz --output /path/to/new-bootstrap --seed 0
```

Run either method with explicit inputs and a new output directory:

```sh
python -m ndm_gym.train_door_online --method supertrack \
  --model /path/to/door.xml --reference /path/to/reference.npz \
  --bootstrap /path/to/new-bootstrap/episodes.npz --output /path/to/new-run \
  --seed 0 --rounds 10 --bootstrap-updates 1000 --wm-updates 500 \
  --policy-updates 250 --batch-size 256 --horizon 4
```

Use `--method supermimic` for the other method and distinct output directories for independent seeds.
The online trainer evaluates its own final checkpoint. `eval_door` reads checkpoints from `train_door`.
