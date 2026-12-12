#!/bin/bash
# Download the official NeDO example scenes (human-garment, Franka T-shirt folding, volumetric soft bodies).
# Assets are kept locally outside git and remain under their respective upstream licenses
# (HOOD, ContourCraft, D-LAYERS, Codim-IPC, Gaia, Newton, SMPL body meshes, and AMASS/CMU MoCap;
# see zhojyu/nedo README).
#
# Note: upstream distributes the examples as a Dropbox shared-folder archive with no fixed SHA-256 checksum
# (Dropbox dynamically builds the outer folder zip on download).
#
# Usage:
#   [NEDO_WS=$HOME/ndm_gym/nedo] [NEDO_EXAMPLES_DIR=$NEDO_WS/src/nedo-examples] tools/download_nedo_examples.sh
set -euo pipefail

NEDO_WS="${NEDO_WS:-$HOME/ndm_gym/nedo}"
OUT_DIR="${NEDO_EXAMPLES_DIR:-$NEDO_WS/src/nedo-examples}"
MARKER="$OUT_DIR/.extracted_complete"
URL="https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=1"

mkdir -p "$OUT_DIR"
if [ -f "$MARKER" ] && [ -d "$OUT_DIR/franka" ] && [ -d "$OUT_DIR/two-layers" ]; then
  echo "[ok] NeDO examples already unpacked in $OUT_DIR"
  exit 0
fi

BUNDLE="$OUT_DIR/_dropbox_bundle.zip"
echo "Downloading NeDO examples archive into $BUNDLE (no upstream SHA-256 checksum available for Dropbox folder zip) ..."
curl -fL --retry 5 --retry-delay 3 -o "$BUNDLE" "$URL"
python3 - "$BUNDLE" "$OUT_DIR" <<'PY'
import sys, zipfile
from pathlib import Path

bundle, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(bundle) as zf:
    names = zf.namelist()
    zf.extractall(out_dir)
bundle.unlink(missing_ok=True)
# Dropbox folder links (/scl/fo/...) wrap nedo-examples.zip inside an outer zip; unpack inner zip if present.
inner = out_dir / "nedo-examples.zip"
if inner.is_file():
    with zipfile.ZipFile(inner) as zf:
        zf.extractall(out_dir)
    inner.unlink(missing_ok=True)
nested = out_dir / "nedo-examples"
if nested.is_dir() and not (out_dir / "franka").exists():
    for item in nested.iterdir():
        item.rename(out_dir / item.name)
    nested.rmdir()
required = ("franka", "two-layers", "squishy-ball")
missing = [name for name in required if not (out_dir / name).is_dir()]
if missing:
    raise SystemExit(f"Incomplete extraction in {out_dir}: missing {missing}")
print(f"[ok] extracted into {out_dir} (outer entries: {len(names)})")
PY
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$MARKER"
