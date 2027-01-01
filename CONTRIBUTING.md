# Contributing

We welcome new tasks, from a single manipulation skill to a new robot or simulator.
You can open a draft pull request before you have code, training results or access to a GPU.

<a name="claiming-a-task"></a>

## Add a new task

1. Check the [task list](docs/tasks.md) and [open pull requests](https://github.com/Frank-ZY-Dou/ndm-gym/pulls).
   If someone is working on the same task, ask on their PR about sharing the work.
2. Fork the repository and create a branch from the latest `main`. Add a one-page plan in
   `benchmarks/<task_name>/README.md`. You can copy the outline below.
3. Commit the plan and [open a pull request](https://github.com/Frank-ZY-Dou/ndm-gym/compare) as a draft.
   Tell us what you want feedback on. We can review the setup and success test before you spend time training.
4. Add the implementation, tests and results to the same PR. Follow the [benchmark steps](#a-new-benchmark-step-by-step)
   and run the [checks](#checks) before requesting review.

### A plan you can copy

```markdown
# Task name

- Goal and novelty —
- Robot and simulator —
- Inputs and actions —
- Starting states —
- Data and licence —
- Success test —
- Failure case —
- Checks before training —
- Shared settings and seeds —
- Budget and stopping rule —
- Hardware and help needed —
```

Link the data and assets, pin each revision and explain how to obtain it. Say which reference motion and
evaluation starts both algorithms will use.

For example, a cup transfer might require the cup to stand upright in the target area for one second after release.
Include a test where the hand reaches the target but drops the cup outside it.

**No A100 or H100?** Include the commands and settings when they are ready. We can help run the comparison.
For policy training, start with SuperTrack and SuperMimic under the same conditions. You do not need to run RWM.
For a simulator or evaluation task, describe what you can verify without a policy.

### Examples in the repository

- [Opening a drawer and a folding door](benchmarks/folding_doors/README.md) shows how to check a mechanism before training.
- [Passing a cube between two arms](benchmarks/aloha_bimanual_tracking/README.md) shows how to add a bimanual task.
- [Turning a cube in hand](benchmarks/wuji_reorientation/README.md) shows how to add a dexterous hand.

## Setup

Install as in the [README](README.md), then `pip install -e ".[dev]"` and `pre-commit install`.

## A new benchmark, step by step

1. **Start with the [draft plan](#add-a-new-task).** For a task without training, include the checks and commands
   that reproduce the behavior. The training steps below apply to policy comparisons.
2. **Check the setup without a policy.** For manipulation, replay the demonstration's recorded targets in the simulator: where the
   demonstration itself fails, the setup has to change before any training. For a robot that has to balance, check the reference
   motion: joint limits and speeds, foot height, foot slip.
3. **Run one seed of each algorithm** and share the curves, the errors and a short clip. This is the cheapest moment to change
   something.
4. **Tune both algorithms alike,** then write down the final settings and the stopping rule before the final runs.
5. **Final runs:** at least three seeds each. If a run succeeds in all its rollouts or in none, take ten seeds and report how many
   runs succeed.
6. **Make it reproducible.** Include the commands, per-seed results and a short clip. State what your timing includes.
7. **Write the pages,** rebase on `main`, run the checks below and mark the pull request ready for review.

## Common problems

What most often holds back a pull request here, and what to do instead.

**Comparisons**

- Treat both algorithms the same: the same tuning rounds and budget, options, seeds and evaluation starts. Settings tuned
  for one algorithm and reused by the other are not yet a comparison; give the other a round of the same size.
- A configuration said to follow another task's settings follows them exactly, or the text names each change.
- Stop runs by one rule fixed before the runs and the same for both algorithms (a target, or a plateau of the main error),
  with a cap. A fixed budget is the measure only when the comparison says so; a run still improving at its end gives no
  final number.
- Report every seed. Evaluate the last checkpoint, or one chosen by a rule fixed beforehand, never one picked on the test
  starts.
- Define success as the original benchmark does, or call it a proxy.
- If only one algorithm has run, say so and leave the other's cells as "not measured". One number alone is not a comparison.

**Motion**

- A low tracking error can hide jitter. Report the jerk and the share of velocity power above 5 Hz beside the reference's, and
  foot slip where there are feet. `tools/hand_motion_check.py` and `benchmarks/h1_lafan1_tracking/motion.py` show how.
- Look at the clips, too, at normal speed and slowed down.

**Timing**

- Time each run alone on its GPU. Times are reported from A100- or H100-class GPUs; we can re-time a contribution on ours.
- Save checkpoints often enough to read the time to the target, and say what the clock includes.
- Call a configuration "fastest" only with a per-phase time table of that exact path; otherwise write "time to the target,
  not engineered".

**Results text**

- Results only: no plans or changes of plan, machine names, driver versions, local paths or links to private forks.
- Give every number its seeds and GPU type. List SuperTrack first, both numbers side by side, in neutral words: no
  verdicts, no remark about one algorithm alone.
- Open a task's section with its settings table (goal | configuration | result) and one conclusion line; details go to the
  results page.
- Describe the world model as it is, and say when it is specific to the task rather than the library's.

**Code**

- Rebase on the current `main` and run `make test-fast` there: a script written against an older interface can break.
- Declare new dependencies in `pyproject.toml`'s extras; tests that need them use `pytest.importorskip`.
- Implement or refuse every option a script accepts; none is silently ignored. Missing data or an unsupported setting
  raises an error instead of falling back to a default.
- Pin downloads to a revision and check their SHA-256 sums.
- Name the licence and the exact commit of every source, model and dataset in `THIRD_PARTY_NOTICES.md`, also of code that you
  ported. Files without a licence stay out of the repository.
- Add tests that run on the CPU (a stub world model is fine).
- Keep scripts that do not use the library out of a benchmark, or in a folder of their own.

## Checks

### Install and import

Every PR must keep the library installable with one command. Before requesting review, use a fresh Python 3.12 or 3.13
environment on Linux and run these commands from your checkout.

```bash
python -m pip install .
python -m pip check
python -I tests/test_packaging.py
```

The last command changes to an empty directory, checks the installed package for missing modules and runs a G1 step
and backward pass on CPU with SuperTrack and SuperMimic. CI runs this check on both Python versions before installing test extras.

For a new task or public API, include a copyable import and a minimal call in the PR. Give the expected output,
Python version and exact install command. Test that example from outside the checkout without setting `PYTHONPATH`.
Keep reusable code under `ndm_gym/`. Declare optional packages in `pyproject.toml` and import them only where needed.
If a task needs a simulator, hardware or data, list those separately and include a CPU check of the part that can run without them.

### Other checks

- `make lint`: ruff, also run by CI on every push.
- `make test-fast` before every commit; `make test` before merging changes to `ndm_gym/core`,
  `ndm_gym/worldmodels` or `ndm_gym/algos`.
- `make docs`: the documentation site (`mkdocs.yml`; the guides in `docs/`, the API reference from the docstrings), also
  built by CI.

## Efficiency

We aim for the most efficient implementation of everything here and ask the same of contributions: please build on the
fastest paths this repository has measured, or on a faster one you have found and measured yourself.

- Training: the speed options (`ndm-train --help` notes for each whether it changes results), combined as the named
  configurations combine them (`ndm_gym/configs.py`, [Recommended settings](docs/settings.md)).
- World models as simulators: their fastest inference path (bf16, one CUDA graph per step, the fused kernels of
  `benchmarks/ndm_speed`).
- A review goes faster when a new component or option comes with its speed beside the path it replaces: the time per step
  or per iteration, the GPU type and the settings.
- A speed-up that changes results, even by rounding, is best kept behind a flag whose help says so.

## Visualizations

Figures and videos share the repository's look, so that results read alike across tasks:

- Renders come from the repository's tools (`tools/render.py` and the task renderers `render_hoi.py`, `render_hand.py`,
  `render_musclevae.py`, `render_robokit.py`, `render_mbrl.py`), which add the NDM Gym mark. A task taken from another
  project keeps that project's look (for
  example MuscleVAE's bones, red muscles and checkered floor), so that its results can be set beside the original's.
- The tasks' pages show policies trained here, in one grid per task: per case the run with the lowest tracking error, in a
  window where the episode does not end, captioned with its configuration. Reference motions and other projects' policies belong in the
  documentation.
- Charts follow `tools/make_speedup_chart.py`: drawn at twice their display size and saved as lossless WebP. The pages' videos are
  WebP previews (`tools/compare_videos.py`); MP4s and other large media stay out of the repository.
- LAFAN1 renders carry its attribution and non-commercial note (CC BY-NC-ND 4.0).
- A sample frame or clip in the pull request, before a whole set is rendered, saves rework.

## Where results go

- **A task's page** (`docs/tasks/`): definition, settings table, one line of conclusion, results, clips, commands.
- List the task in [Tasks](docs/tasks.md) and link its page. Add results to the [leaderboard](docs/leaderboard.md)
  and measured timings to [Speed](docs/speed.md). Include a clip we can use in the gallery and teaser, with its source and licence.
- The README has one table per question and one or two rows per task. Keep per-seed results on the linked pages.
- Describe the model by its structure. At first mention write “a Transformer-based network structure (i.e., RigidFormer
  [reference])”. Use “the Transformer” after that.

## Conventions

- Components sit behind the interfaces in `ndm_gym/algos/common.py` (`Algo`: `world_model_cls`, `setpoint`, `wm_loss`,
  `policy_update`) and `ndm_gym/worldmodels/`; a new algorithm is registered in `ndm_gym/algos/__init__.py`.
- An optional change to an algorithm goes behind a flag whose default keeps the current behavior. The equivalence
  tests against `third_party/supermimic` (its `data/` is not in git: `ln -s ../../data third_party/supermimic/data`) and the SuperTrack golden
  tests keep passing unchanged.
- Every new component comes with a test in `tests/`.
- The library imports without the simulator, as a `pip install` of the repository gives it: a command takes Isaac Lab's launcher from
  `ndm_gym.sim.launcher`, and a module that is not a simulator imports the simulator inside the functions that use it
  (`tests/test_packaging.py`).
- A study lives in `benchmarks/<study>/` with its results; its rules and selection criteria are fixed before the runs.
- Logs, checkpoints, recordings and videos stay out of the repository; the LAFAN1 motions (CC BY-NC-ND 4.0) are not
  redistributed.
