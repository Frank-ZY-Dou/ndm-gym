"""Export the single physical reference and model layout for offline fitting."""

import argparse
from pathlib import Path

import torch

from .drawer import Drawer
from .train_drawer import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = prepare(Drawer())
    with args.output.open("xb") as stream:
        torch.save(data, stream)
