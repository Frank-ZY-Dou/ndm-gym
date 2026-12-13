#!/bin/bash
# Download the official NeDO example scenes (human-garment, Franka T-shirt folding, volumetric soft bodies).
# Assets are kept locally outside git and remain under their respective upstream licenses
# (HOOD, ContourCraft, D-LAYERS, Codim-IPC, Gaia, Newton, SMPL body meshes, and AMASS/CMU MoCap;
# see zhojyu/nedo README).
#
# Extracts into a sibling temporary directory, verifies every extracted file against
# tools/download_nedo_examples.sha256, and only then moves the verified tree into place and writes
# the completion marker.
#
# Usage:
#   [NEDO_WS=$HOME/ndm_gym/nedo] [NEDO_EXAMPLES_DIR=$NEDO_WS/src/nedo-examples] tools/download_nedo_examples.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MANIFEST="$SCRIPT_DIR/download_nedo_examples.sha256"
if [ ! -f "$MANIFEST" ]; then
  echo "ERROR: missing SHA-256 manifest: $MANIFEST" >&2
  exit 2
fi

NEDO_WS="${NEDO_WS:-$HOME/ndm_gym/nedo}"
mkdir -p "$NEDO_WS/src"
NEDO_WS="$(cd "$NEDO_WS" && pwd)"
OUT_DIR="${NEDO_EXAMPLES_DIR:-$NEDO_WS/src/nedo-examples}"
PARENT_DIR="$(dirname "$OUT_DIR")"
mkdir -p "$PARENT_DIR"
OUT_DIR="$(cd "$PARENT_DIR" && pwd)/$(basename "$OUT_DIR")"
MARKER="$OUT_DIR/.extracted_complete"
URL="https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&st=k2y2y1oq&dl=1"

if [ -f "$MARKER" ] && [ -d "$OUT_DIR/franka" ] && [ -d "$OUT_DIR/two-layers" ] && [ -d "$OUT_DIR/squishy-ball" ]; then
  if (cd "$OUT_DIR" && sha256sum --quiet --strict -c "$MANIFEST"); then
    echo "[ok] NeDO examples already unpacked and SHA-256 verified in $OUT_DIR"
    exit 0
  fi
  echo "WARNING: existing $OUT_DIR failed SHA-256 verification; re-downloading into temporary staging directory" >&2
fi

STAGE_DIR="$(mktemp -d "$PARENT_DIR/.nedo-examples-stage.XXXXXX")"
cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

BUNDLE="$STAGE_DIR/_dropbox_bundle.zip"
UNPACK_DIR="$STAGE_DIR/unpack"
mkdir -p "$UNPACK_DIR"

echo "Downloading NeDO examples archive into $STAGE_DIR ..."
curl -fL --retry 5 --retry-delay 3 -o "$BUNDLE" "$URL"

python3 - "$BUNDLE" "$UNPACK_DIR" <<'PY'
import shutil
import sys
import zipfile
from pathlib import Path

bundle, unpack_dir = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(bundle) as zf:
    names = zf.namelist()
    zf.extractall(unpack_dir)
bundle.unlink(missing_ok=True)

# Dropbox folder links (/scl/fo/...) wrap nedo-examples.zip inside an outer zip; unpack inner zip if present.
inner = unpack_dir / "nedo-examples.zip"
if inner.is_file():
    with zipfile.ZipFile(inner) as zf:
        zf.extractall(unpack_dir)
    inner.unlink(missing_ok=True)

# Flatten nested nedo-examples/ directory cleanly inside the temporary staging directory.
nested = unpack_dir / "nedo-examples"
if nested.is_dir():
    for item in nested.iterdir():
        dst = unpack_dir / item.name
        if dst.exists():
            shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
        item.rename(dst)
    nested.rmdir()

required = ("franka", "two-layers", "squishy-ball")
missing = [name for name in required if not (unpack_dir / name).is_dir()]
if missing:
    raise SystemExit(f"Incomplete extraction in {unpack_dir}: missing {missing}")
print(f"[ok] staged extraction in {unpack_dir} (outer entries: {len(names)})")
PY

# Verify every extracted scene file against the pinned SHA-256 manifest before touching OUT_DIR.
(cd "$UNPACK_DIR" && sha256sum --quiet --strict -c "$MANIFEST")
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$UNPACK_DIR/.extracted_complete"

if [ -e "$OUT_DIR" ]; then
  BACKUP_DIR="$PARENT_DIR/.nedo-examples-old.$$"
  mv "$OUT_DIR" "$BACKUP_DIR"
  if ! mv "$UNPACK_DIR" "$OUT_DIR"; then
    mv "$BACKUP_DIR" "$OUT_DIR" || true
    exit 1
  fi
  rm -rf "$BACKUP_DIR"
else
  mv "$UNPACK_DIR" "$OUT_DIR"
fi

echo "[ok] verified and installed NeDO examples into $OUT_DIR"
