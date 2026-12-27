# Partner dancing with a hand hold: the A100 runs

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
