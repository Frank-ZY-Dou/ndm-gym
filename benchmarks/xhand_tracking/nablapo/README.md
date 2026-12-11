# NablaPO on the hand tasks

[NablaPO](https://github.com/sailab-ai/NablaPO) (∇PO; W. Lu, G. Zhu, W. Lai, Z. Xia, Y. Chen; [arXiv:2611.39503](https://arxiv.org/abs/2611.39503);
Apache-2.0) trains on this study's hand-object clips through its own trainer and simulator
([NablaEngine](https://github.com/sailab-ai/NablaEngine), Apache-2.0) at the pinned commit `e5ff5c1` (version 0.1.1), not copied here and not
modified. NablaPO has no hand task: this folder adds one, `dexhand`, as a task family that its trainer loads through the entry-point group
`nablapo.tasks`. The task is this library's hand-object tracking task written again for NablaEngine: the observation, goal, action space (tanh
offsets of the position targets about the next reference pose), reward, termination, start perturbation and evaluation of
`ndm_gym.tasks.hand_tracking` and `ndm_gym.evaluate_hand`. [`docs/algorithms/nablapo.md`](../../../docs/algorithms/nablapo.md#6-the-hand-tasks) says
what its evaluation measures beside this library's; the results are in [`results.md`](../results.md#nablapo-on-nablaengine).

| | |
|---|---|
| `nablapo_dexhand/` | the task family: `scene.py` (the clip's `scene.xml` for NablaEngine's forest engine), `reference.py` (the clip at 50 Hz), `env.py`, `task.py`, `evaluate.py` (the rows of `ndm_gym.evaluate_hand`) |
| `configs/` | one file per hand and task (`xhand_apple.toml` holds the learner, the others take it with their clip), and `eval/`: the evaluation protocols of the reported runs (evaluation seed 0) and of the tuning runs (seed 100) |
| `run.sh` | one run: the checks, then its `python -m nablapo.cli.train` with the protocol, the seed and the stop on the training clock |
| `table.py` | a run's `log.jsonl` and `eval_<protocol>.json` as this study's columns: seconds per update, time to the target, the last evaluation |
| `curves.py` | return, success, object error and training reward against the training clock, as a CSV or a chart |
| `rollout.py` | one checkpoint's evaluation rollout in the layout of `ndm_gym.evaluate_hand --save_targets`, for `tools/hand_motion_check.py` and `tools/render_hand.py` |
| `warp_eval.py` | a run's actor in `ndm_gym.evaluate_hand` itself, on MuJoCo Warp: the transfer of a policy trained in NablaEngine to this library's simulator (in this library's environment) |
| `check_scenes.py`, `smoke.py`, `prebuild.py` | a clip's scene and reference on the CPU; the engine's rollout against MuJoCo's and the gradients through a window; the engine library of a scene built before a run |

```bash
# once: NablaPO's checkout and environment, as its README says (Python 3.12, the nvcc of a CUDA 12 toolkit for NablaEngine's build)
git clone https://github.com/sailab-ai/NablaPO && cd NablaPO && git checkout e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f
bash scripts/setup_env.sh && source .venv/bin/activate
pip install -e <this repository>/benchmarks/xhand_tracking/nablapo --no-deps        # the dexhand task family

# from this folder; SPIDER_DIR is the directory with SPIDER's processed/ clips (tools/download_hand_clips.py)
NABLAPO=<checkout> SPIDER_DIR=<data> GPU=0 ./run.sh xhand_apple_s0 xhand_apple.toml 0      # 0.4 h or 3,000 updates, whichever is first
python table.py runs/xhand_apple_s0 runs/xhand_apple_s1 runs/xhand_apple_s2
python curves.py runs/xhand_apple_s* --plot curves.webp

# in its environment, on a GPU: the last checkpoint's rollout, then this library's motion check and render
python rollout.py runs/xhand_apple_s0 --out export
python <this repository>/tools/hand_motion_check.py policy=export/ndm_eval_<update>
python <this repository>/tools/render_hand.py --clip <clip directory> --rollout export/ndm_eval_<update>/rollout.npz --out apple.mp4

# in this library's environment: the same actor in ndm_gym.evaluate_hand on MuJoCo Warp
SPIDER_DIR=<data> python warp_eval.py runs/xhand_apple_s0 --out warp/xhand_apple_s0
```

`run.sh` checks that the checkout is at the pinned commit with no tracked file modified, that its interpreter imports `nablapo_dexhand` from this
folder and that the GPU is free; its header lists its environment variables. Arguments after the seed are NablaPO's overrides
(`section.key=value`). `tests/test_nablapo_dexhand_table.py` tests `table.py` on run directories in the format of the trainer's files,
`tests/test_nablapo_dexhand_warp_eval.py` the actor of `warp_eval.py` against the network written out in numpy;
`tests/test_nablapo_dexhand.py` tests the task on the CPU (the scene, the reference, the kinematics, the reward, the starts) and is skipped
without NablaPO's environment or the clip.

Neither the trainer nor `rollout.py` runs without a GPU: NablaEngine is CUDA only. It builds one library per scene and GPU architecture
(`prebuild.py`: about 3 minutes with 8 nvcc jobs); the runs then find it in the cache.
