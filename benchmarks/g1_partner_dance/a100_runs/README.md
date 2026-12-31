# Partner dancing with a hand hold: the A100 runs

## The tuning round

`round/` holds the tuning round's 20 runs ([results](../results.md#the-tuning-round)): each algorithm's five candidates
on the joined clips 1995 and 2255 with seed 5, one folder per run, named
`{st|sm}_{base|<option>-<value>}_{1995|2255}_s5`. Each run is `benchmarks/g1_partner_dance/run.sh`, then `stop_rule.py`
on the run alone, as a group of one.

Per run, JSON records:

- `stop.json`: the run (its configuration, as the tools' commit defines it, its options, clip and seed), its group, the
  stop and its reason, and the rule's means at each kept checkpoint (hold share, global MPJPE and pair success);
- `eval.json`: the stop checkpoint's three final evaluations, each with its measures and its pair's, without the
  per-clip data;
- `train.json`: the training log's last row (the iteration, the minutes, the simulation steps and the iterations per
  second) and the GPU.

No logs, no checkpoints.

- **GPU:** NVIDIA A100-SXM4-80GB, all 20 runs; each run alone on its GPU.
- **Software:** Python 3.12.14, PyTorch 2.11.0 (CUDA 12.6 build), warp-lang 1.17.0 (CUDA 12 build), MuJoCo and
  MuJoCo-Warp 3.15.0.
- **Code:** 396faf3, the commit of the round's tools (tree 0683e7dc), on main at d601780: one archive of its tree ran
  all 20 runs. It is the parent of the commit that adds these records.
- **Configurations:** a record's `config` is the configuration as 396faf3 defines it. From the commit that adds these
  records on, `two-g1-hold-supermimic` has the round's pick, `--lr 2e-4`; the round ran it, and each SuperMimic change
  but `--lr 2e-4` itself, with `--lr 4e-4`.
- **Clock:** `train.json`'s `minutes`, the training log's `wall_h` at the last iteration: from the end of the warm-up
  collection (64 steps, in which the collection step's CUDA graph is captured) to the last iteration. The update steps'
  compilation, warm-up calls and CUDA-graph capture, in the first iterations, are in it; the evaluations are not.
- **Restarts:** seven runs were stopped by the cluster (a preemption) during their training and started over in a new
  folder, as the rules say. One was stopped after its training and its checkpoints' evaluations, before its records, and
  its group step ran again.

## The results

`results/` holds the results' 108 runs ([results](../results.md)): each algorithm's task configuration and the path of
Two G1s on the seven clips, and the shared state and the grip each alone on 1995 and 2255, with seeds 6, 7 and 8. One folder
per run, named `{st|sm}_{hold|neither|state|grip}_{clip}_s{seed}`: `hold` is the task's configuration (the grip and the
shared state), `neither` the path of Two G1s. Each run is `benchmarks/g1_partner_dance/run.sh`, then `stop_rule.py` on the three
seeds of its setup as one group, then `motion.py`. The records are the round's three and `motion.json`. `train.json` has
two more values: `ms_per_iteration`, the median over the training log's 50-iteration intervals after the first 1,000
iterations, and `diverged`, the training's episodes that ended because the physics of their env diverged
([README](../README.md#rules), "A departure from that rule"): 0 in all 108.

`motion.json`: the [motion check](../results.md#motion-check) of one recorded evaluation of the stop's checkpoint.
`policy` and `reference` have the two robots' numbers together: `jerk` (rad/s³) and `acc`, the same of the second
difference (rad/s²); `high_share`, the share of velocity power above `f_high`, 5 Hz; `limit`, the share of (step, joint)
pairs at a joint's limit, and `new_limit`, that of the pairs among them where the reference is not; `slip` (m per step)
and `contact`, the share of (step, foot) pairs on the floor. `ratio` is the robots' over the reference's, `passes` the
check, `steps` the two robots' steps, and `short` the robots left out because they were down within 2 s: none, and the
tables refuse a record with one. `robots` has each robot's own numbers, with its velocity power above 5 Hz and in total
(`high`, `total`).

- **GPU:** NVIDIA A100-SXM4-80GB, all 108 runs; each run alone on its GPU.
- **Software:** Python 3.12.14, PyTorch 2.11.0 (CUDA 12.6 build), warp-lang 1.17.0 (CUDA 12 build), MuJoCo and
  MuJoCo-Warp 3.15.0, Isaac Lab 41.0.0 (its `isaaclab` package), Newton 1.8.0.dev0.
- **Code:** f421a69 (tree 60b0f5e1), the commit of the two repairs that the same rule of the README describes, on main at
  d601780: one copy of its tree ran all 108 and their evaluations. Not used: the runs made before the repairs, and the repairs' tests on
  1922 with seeds 17 to 24, made on the same tree before its commit to see whether a training ends: 14 ran to 15,000
  iterations, 12 were cut short, none by an error.
- **Motion check:** the recordings were made after the runs with the same copy of f421a69, each with its run's own
  options (`--grip` for the versions with the grip), on the same GPU type; their numbers with the `motion.py` of the
  commit that adds them. The recordings are not here: they hold the clips' motion.
- **Clock:** as the round's.
- **Restarts:** the cluster stopped 16 runs during their training (a preemption), 21 times in all, and each started over
  in a new folder, as the rules say. It stopped 5 after it, 7 times in all, and only their missing evaluations were made.
  No run broke.
