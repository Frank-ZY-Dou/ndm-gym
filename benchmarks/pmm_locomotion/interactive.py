"""Steer PMM's Geno character from the keyboard in MuJoCo's viewer, in real time.

    python -m benchmarks.pmm_locomotion.interactive --mode physics      # or wm, kinematic (--model baseline)

Keys (in the viewer's window): arrows move (each held until another arrow), Home stops, Page Up / Page Down step the gait
through walk, run and sprint. The presses become the scripts' events (pmm.KeyInput) and drive the same loop as run.py;
``--record`` writes the session's events as a script that run.py replays (``--input``). The viewer shows the character's
pose every control step (60 Hz); with ``--plan`` also G's plan as a translucent ghost. MuJoCo's viewer keeps its own
keys (letters and digits toggle its rendering options), so the controls use the arrows and the page keys.

Needs a display. Not covered by the tests beyond KeyInput and the loop it feeds (tests/test_pmm_locomotion.py).
"""

import argparse
import json
import os
import time

import numpy as np

from benchmarks.pmm_locomotion import pmm


def display_model(plan: bool):
    """Geno's scene for display only (the simulation runs in PMM's session); with ``plan``, a translucent copy for G's plan."""
    import mujoco

    spec = mujoco.MjSpec.from_file(pmm.SCENE)
    if plan:
        ghost = mujoco.MjSpec.from_file(pmm.SCENE)
        for light in ghost.lights:
            ghost.delete(light)
        for g in ghost.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                ghost.delete(g)
            else:
                g.rgba, g.contype, g.conaffinity = (0.25, 0.58, 0.95, 0.3), 0, 0
        spec.attach(ghost, prefix="plan_", frame=spec.worldbody.add_frame())
    return spec.compile()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 2)[2])  # fmt: skip
    ap.add_argument("--mode", default="physics", choices=pmm.MODES)
    ap.add_argument("--model", default="ours", choices=("ours", "baseline"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads")
    ap.add_argument("--plan", action="store_true", help="show G's plan as a ghost")
    ap.add_argument("--record", default="", help="write the key events to this JSON (run.py --input replays it)")
    args = ap.parse_args(argv)
    import mujoco
    import mujoco.viewer

    char = pmm.session_char(args.mode, args.model)
    demo = pmm.Demo((char,), threads=args.threads)
    keys = pmm.KeyInput()
    run = pmm.Runner(demo, char, keys, seed=args.seed)
    model = display_model(args.plan)
    data = mujoco.MjData(model)
    nq = 76
    pending = []  # presses arrive on the viewer's thread; the loop stamps them with the next step's time
    print(pmm.KEY_HELP)
    with mujoco.viewer.launch_passive(model, data, key_callback=pending.append) as viewer:
        t_wall = time.perf_counter()
        while viewer.is_running():
            while pending:
                ev = keys.press(pending.pop(0), run.k / pmm.CTRL_HZ)
                if ev:
                    print({k: v for k, v in ev.items() if k != "t"}, f"at {ev['t']:.2f} s", flush=True)
            cmd = run.tick()
            data.qpos[:nq] = run.qpos()
            if args.plan:
                data.qpos[nq:] = run.plan_qpos()
            mujoco.mj_kinematics(model, data)
            with viewer.lock():
                viewer.cam.lookat[:] = data.qpos[:3] * (1, 1, 0) + (0, 0, 0.9)
            viewer.sync()
            if run.k % pmm.CTRL_HZ == 0:
                print(f"{run.k / pmm.CTRL_HZ:6.1f} s  {cmd['label']:<18} falls {len(run.ses.falls)}", flush=True)
            t_wall += 1 / pmm.CTRL_HZ
            time.sleep(max(0.0, t_wall - time.perf_counter()))
    if args.record:
        events = keys.events + [{"t": run.k / pmm.CTRL_HZ, "end": True}]
        os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
        with open(args.record, "w") as f:
            json.dump(events, f, indent=1)
        print(f"{len(events)} events -> {args.record}")
    print(f"{run.k / pmm.CTRL_HZ:.1f} s, falls at {np.array([t for t, _ in run.ses.falls])} s")


if __name__ == "__main__":
    main()
