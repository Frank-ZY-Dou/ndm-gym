"""Fetch the pinned MuJoCo Menagerie Panda once, then verify all inputs offline."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/franka_emika_panda"
CACHE = Path(__file__).resolve().parents[2] / "data" / "folding_doors"


def panda_path(download=False):
    manifest = json.loads(Path(__file__).with_name("panda_sha256.json").read_text())
    for name, expected in manifest.items():
        path = CACHE / name
        missing = not path.exists()
        if missing and not download:
            raise FileNotFoundError(f"Missing {path}. Run python -m benchmarks.folding_doors.panda")
        if missing:
            with urlopen(f"{URL}/{name}", timeout=60) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        if missing:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return CACHE / "panda.xml"


if __name__ == "__main__":
    print(panda_path(download=True))
