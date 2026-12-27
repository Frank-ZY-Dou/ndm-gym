"""Integrity checks for the native Wuji Hand 2 simulator and recorded files."""

import hashlib
from pathlib import Path
import subprocess

REVISION = "26b99c6338641e8edc17caf87922e6e1767121fa"
HAND_SHA256 = "4f2a7564dd525fcd59990e8798dc974bea06bb69dac2e5b72e2c849be02fcc50"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_reference():
    import mujoco
    import wuji_mjlab

    src = Path(wuji_mjlab.__file__).resolve().parent
    git = ["git", "-C", str(src)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError(f"Expected the Wuji source checkout at {REVISION}")
    if subprocess.check_output([*git, "status", "--porcelain", "--", "."]):
        raise ValueError("Wuji source or assets have local changes")
    check_file(src / "assets/robots/wuji_hand2/mjcf/right_mjlab.xml", HAND_SHA256)
    if mujoco.__version__ != "3.11.0":
        raise ValueError("The reference scene requires MuJoCo 3.11.0")
