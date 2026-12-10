"""Build NablaEngine's library for dexhand configs' scenes ahead of their jobs, for a GPU architecture, on a node
without that GPU (e.g. a login node), so that a job on that architecture finds it in $DK_CACHE_DIR instead of
building it:

    DK_ARCH=sm_86 DK_BUILD_JOBS=4 nice python prebuild.py CONFIG [CONFIG ...]

The library's key covers the scene, the engine options and nvcc's version: build with the nvcc the jobs use. Loading the
library needs that GPU, so without it the load fails after the build and caching, which is all this needs. The engine
takes one model per process, so each config is built in a process of its own.
"""

import argparse
import os
import subprocess
import sys
import time


def build(path):
    from nablaengine import jax_ffi
    from nablapo.config import resolve
    from nablapo.tasks import registry

    cfg = resolve(path).config
    env = registry.get(cfg.task.family)(cfg.task).make_env()
    t0 = time.time()
    try:
        env.attach_physics()
        status = "loaded"
    except Exception as e:  # no such GPU here: the library was built and cached before the load
        status = f"not loaded here ({type(e).__name__}: {str(e)[:80]})"
    built = "built" if jax_ffi.STATS["builds"] else "cached"
    print("PREBUILT", path, os.environ["DK_ARCH"], built, f"{time.time() - t0:.0f} s", status, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    args = ap.parse_args()
    if not os.environ.get("DK_ARCH"):
        raise SystemExit("set DK_ARCH to the jobs' GPU architecture (sm_80 A100, sm_86 A40, sm_90 H100 and H200)")
    if len(args.configs) == 1:
        build(args.configs[0])
        return
    for path in args.configs:
        subprocess.run([sys.executable, __file__, path], check=False)


if __name__ == "__main__":
    main()
