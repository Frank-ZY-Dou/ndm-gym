# NablaPO's own code on LAFAN1

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO; W. Lu, G. Zhu, W. Lai, Z. Xia, Y. Chen; [arXiv:2611.39503](https://arxiv.org/abs/2611.39503);
Apache-2.0) trains on the study's 40 clips through its own repository, entry points, simulator
([NablaEngine](https://github.com/sailab-ai/NablaEngine), Apache-2.0) and evaluation, at the pinned commit `e5ff5c1` (version 0.1.1), not copied here
and not modified. [`docs/algorithms/nablapo.md`](../../../docs/algorithms/nablapo.md) says how it trains, what its evaluation measures beside this
library's and what its speed options give; the results are in [`results.md`](../results.md#nablapos-own-code-timed).
[NablaMimic](../nablamimic/README.md) is the same authors' earlier repository for this task; NablaPO is the library that replaces it.

| | |
|---|---|
| `run.sh` | one run: the checks, the GPU lock of `scripts/run_train.sh`, its `python -m nablapo.cli.train`, then its `python -m nablapo.cli.eval` per protocol |
| `npo_table.py` | its `config.json`, `run.jsonl`, `log.jsonl` and `eval_<protocol>.json` as this study's columns: time, updates, its return, clips with a fall |
| `record.py` | one checkpoint's evaluation rollout in the layout of `ndm_gym.evaluate --record`, for `tools/render.py` |

```bash
# once, in a new directory: its checkout and environment, as its README says (Python 3.12, the nvcc of a CUDA 12 toolkit for
# NablaEngine's one-time build), and the data; <checkout> below is this NablaPO directory
git clone https://github.com/sailab-ai/NablaPO && cd NablaPO && git checkout e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f
bash scripts/setup_env.sh && source .venv/bin/activate && pip install huggingface_hub && bash scripts/download_lafan1.sh

# from this folder (benchmarks/g1_lafan1_tracking/nablapo of this repository): run.sh uses <checkout>'s environment
NABLAPO=<checkout> GPU=0 CPUS=0-7 ./run.sh npo_s0 lafan1_tracking.toml 0 run.hours=1      # its default LAFAN1 recipe, stopped after an hour
python npo_table.py <checkout>/runs/npo_s0
python npo_table.py --target 0.866 --protocol lafan1_nominal_v1 <checkout>/runs/npo_s0   # another return level, its other protocol

# from <checkout>, in its environment, on a GPU: one checkpoint's evaluation rollout for tools/render.py (the joints by name)
python <this repository>/benchmarks/g1_lafan1_tracking/nablapo/record.py runs/npo_s0 --out npo_s0.npz
```

`run.sh` checks that its interpreter imports `nablapo` from the checkout and has the NablaEngine version the checkout pins. Its header lists its environment variables, among them `LOCKS`, the directory of the GPU lock files it shares with `scripts/run_train.sh`,
and `EVAL`, the protocols it evaluates after the training. The configuration is a file under NablaPO's `configs/`; arguments after the seed are
its overrides (`section.key=value`), which it applies over the file and records in the run's `config.json`. `run.sh` records the training's PID; a
run is stopped by that PID. A run that was stopped continues by hand with its `--resume latest`, and `npo_table.py` marks such a run, since it is
not one timed run. `tests/test_nablapo_table.py` tests `npo_table.py` on run directories in the format of its files.

Neither its trainer nor its evaluator runs without a GPU: NablaEngine is CUDA only. `GPU=cpu` tests `run.sh` up to that point.
