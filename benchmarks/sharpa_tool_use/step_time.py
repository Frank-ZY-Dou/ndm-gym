"""MuJoCo-Warp's control-step time on the study's scene (stage 1), as HandSim steps a scene: a 60 Hz control step's
physics substeps as one CUDA graph, timed alone on the GPU.

    python benchmarks/sharpa_tool_use/step_time.py --scene data/sharpa_tool_use/claw_hammer.xml \
        --start data/simtoolreal/dextoolbench/trajectories/hammer/claw_hammer/swing_down.json --worlds 1024 4096 16384

Every world starts at the scene's home keyframe with the tool at the task's start pose. Before each timed step, the arm's
and the hand's targets move to the home pose plus a uniform offset of up to ``--target_noise`` rad, redrawn every
``--hold`` control steps, so that the robot moves; the tool rests on the table unless the hand reaches it. The clock
covers the graph's replays only, synchronized at the ends of the timed window: no target writes, no host reads.
Writes one JSON row per world count to ``--out`` (or prints it).
"""

from __future__ import annotations

import argparse
import json
import time

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

CONTROL_DT = 1 / 60


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--start", required=True, help="a DexToolBench trajectory JSON: its start_pose places the tool")
    p.add_argument("--worlds", type=int, nargs="+", required=True)
    p.add_argument("--steps", type=int, default=600, help="timed control steps (10 s of control)")
    p.add_argument("--warmup", type=int, default=60)
    p.add_argument("--target_noise", type=float, default=0.3)
    p.add_argument("--hold", type=int, default=30)
    p.add_argument("--nconmax", type=int, default=128)
    p.add_argument("--njmax", type=int, default=1024)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    model = mujoco.MjModel.from_xml_path(a.scene)
    substeps = round(CONTROL_DT / model.opt.timestep)
    if abs(substeps * model.opt.timestep - CONTROL_DT) > 1e-9:
        raise ValueError(f"the physics step {model.opt.timestep} does not divide the 60 Hz control step")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    with open(a.start) as f:
        x, y, z, qx, qy, qz, qw = json.load(f)["start_pose"]
    data.qpos[-7:] = [x, y, z, qw, qx, qy, qz]  # the tool's free joint is the scene's last
    mujoco.mj_forward(model, data)
    home = torch.tensor(data.ctrl, dtype=torch.float32, device="cuda")
    lo, hi = (torch.tensor(model.actuator_ctrlrange[:, i], dtype=torch.float32, device="cuda") for i in (0, 1))

    wp.config.quiet = True
    wp.init()
    rows = []
    for n in a.worlds:
        with wp.ScopedDevice("cuda:0"):
            m = mjw.put_model(model)
            d = mjw.put_data(model, data, nworld=n, nconmax=a.nconmax, njmax=a.njmax)
            with wp.ScopedCapture() as capture:
                for _ in range(substeps):
                    mjw.step(m, d)
        graph, ctrl = capture.graph, wp.to_torch(d.ctrl)
        stream = torch.cuda.ExternalStream(wp.get_stream("cuda:0").cuda_stream, device="cuda:0")
        gen = torch.Generator(device="cuda").manual_seed(0)

        def targets(n=n, gen=gen, ctrl=ctrl):
            noise = (torch.rand(n, home.numel(), device="cuda", generator=gen) * 2 - 1) * a.target_noise
            ctrl.copy_(torch.clamp(home + noise, lo, hi))

        with torch.cuda.stream(stream):
            for i in range(a.warmup):
                if i % a.hold == 0:
                    targets()
                wp.capture_launch(graph)
            torch.cuda.synchronize()
            elapsed, steps = 0.0, 0
            while steps < a.steps:
                targets()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(min(a.hold, a.steps - steps)):
                    wp.capture_launch(graph)
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - t0
                steps += min(a.hold, a.steps - steps)
        qpos = wp.to_torch(d.qpos)
        row = {"worlds": n, "timestep": model.opt.timestep, "substeps": substeps, "control_steps": steps,
               "ms_per_control_step": 1e3 * elapsed / steps, "world_steps_per_s": n * steps / elapsed,
               "finite": bool(torch.isfinite(qpos).all()), "gpu": torch.cuda.get_device_name(0)}  # fmt: skip
        rows.append(row)
        print(json.dumps(row), flush=True)
        del m, d, graph
    if a.out:
        with open(a.out, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
