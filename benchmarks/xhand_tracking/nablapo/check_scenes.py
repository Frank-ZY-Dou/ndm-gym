"""Scene and reference checks of SPIDER clips, on the CPU: the hand layout, the tracked sites, the reference and the
forest engine's capability report of each clip directory.

    python check_scenes.py CLIP [CLIP ...]     # clip directories, relative to $SPIDER_DIR or absolute

One row per clip; a clip the dexhand task cannot take prints its error and the script exits with 1.
"""

import os
import sys

import numpy as np

from nablapo_dexhand import reference as ref_mod
from nablapo_dexhand import scene as scene_mod


def row(clip):
    path = clip if os.path.isabs(clip) else os.path.join(os.environ.get("SPIDER_DIR", ""), clip)
    sc = scene_mod.build_scene(path)
    _, _, oq, _ = sc.layout()
    sites = sc.keypoint_sites()
    ref = ref_mod.build(path, sc.source, sites)
    z = ref.qpos[:, oq + 2]
    rep = scene_mod.check(sc)
    m = sc.source
    found = rep.errors() + rep.warnings()
    return (f"nu {sc.nu} sites {len(sites)} pairs {int(m.npair)} equalities {int(m.neq)} tendons {int(m.ntendon)} "
            f"frames {ref.frames} lift {100 * float(z.max() - z[0]):.1f} cm errors {len(rep.errors())} "
            f"warnings {len(rep.warnings())}" + "".join(f"\n    {x.line()}" for x in found))


def main():
    failed = 0
    for clip in sys.argv[1:]:
        try:
            print(f"{clip}: {row(clip)}", flush=True)
        except Exception as e:  # each clip's reason is the report
            failed += 1
            print(f"{clip}: {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    main()
