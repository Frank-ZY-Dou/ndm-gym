"""Replay the saved trifold policy in full MuJoCo without the scripted controller."""

import argparse
import json
from pathlib import Path

import numpy as np

from .train_trifold import evaluate, restore
from .trifold import Trifold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--record", type=Path, help="Save nominal 50 Hz qpos after each control step as a new .npy file")
    args = parser.parse_args()
    env = Trifold()
    algo, widths = restore(env, args.checkpoint, args.device)
    record = [] if args.record else None
    results = [evaluate(env, algo, widths, d, record if d == 2.0 else None) for d in (2.0, 1.0, 4.0)]
    if args.record:
        with args.record.open("xb") as output:
            np.save(output, np.asarray(record))
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
