"""PMM's parity check against its browser demo, on the MuJoCo model this benchmark compiles from PMM's MJCF.

    python -m benchmarks.pmm_locomotion.parity

PMM's golden run (``inference/test/golden_web.npz``) is its browser demo's own JavaScript (onnxruntime-web and MuJoCo WASM
3.17.0, the page's seeded noise) on a 10 s scripted input with four characters: the baseline and ours kinematic, ours with
the world model, ours in physics. This runs the same input and seed with PMM's own functions (``inference/parity.py``'s
``free_run``, ``report_run`` and ``check``, their tolerances unchanged) on the networks and the model of ``pmm.Demo``, and
compares every character's root at every 60 Hz step and the falls.
"""

import argparse
import json
import sys
import time

import numpy as np

from benchmarks.pmm_locomotion import pmm


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--golden", default=pmm.GOLDEN)
    ap.add_argument("--seconds", type=float, default=0.0, help="the golden run's first seconds (0: all of it)")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads")
    args = ap.parse_args(argv)
    parity = pmm.pmm_module("parity")
    z = np.load(args.golden, allow_pickle=False)
    modes, script = [str(m) for m in z["modes"]], json.loads(str(z["script"]))
    seconds = args.seconds or float(z["seconds"])
    if not 0 < seconds <= float(z["seconds"]):
        ap.error(f"--seconds: within the golden run's {float(z['seconds'])} s")
    demo = pmm.Demo(modes, threads=args.threads)
    t0 = time.time()
    q, ses = parity.free_run(demo.meta, demo.L, demo.start, demo.infer, demo.mj, modes, script, demo.noise(int(z["seed"])), seconds)
    print(f"offline run: {len(q)} steps, {len(modes)} characters, {time.time() - t0:.1f} s wall; MuJoCo model compiled from "
          f"{pmm.SCENE.split('third_party/')[1]}")  # fmt: skip
    e = parity.report_run("this benchmark (numpy + onnxruntime + MuJoCo from the MJCF) vs browser port", modes, q, z["qpos"][: len(q)])
    kin = [i for i, m in enumerate(modes) if m in ("kinematic", "base")]
    parity.check("kinematic characters, root, whole run (m)", float(e[kin].max()), 1e-4)
    parity.check("physics / wm characters, root, whole run (m)", float(np.delete(e, kin).max()), 2e-2)
    if seconds == float(z["seconds"]):
        parity.check("falls (offline vs browser)", float(len(ses.falls) != int(z["falls"])), 0)
    print(f"{parity.fails} FAILED" if parity.fails else "all checks passed")
    return 1 if parity.fails else 0


if __name__ == "__main__":
    sys.exit(main())
