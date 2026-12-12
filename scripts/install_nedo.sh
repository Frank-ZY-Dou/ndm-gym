#!/bin/bash
# Install unmodified upstream NeDO backends into an isolated workspace (never mutates an existing ndm_gym venv).
#
# Backends installed (both Apache-2.0, pinned commit SHAs, verified clean working trees):
#   1. zhojyu/nedo                @ 50b39c71 (human-garment JointBody+DAT, Franka cloth folding, volumetric tets)
#   2. newton-physics/newton-neural PR #8 @ 64911417 (SolverNeDO inside Newton: rigid/robot and soft/cloth coupling)
#
# Usage:
#   [NEDO_WS=$HOME/ndm_gym/nedo] [MODE=all|standalone|newton] scripts/install_nedo.sh
#
# After installation:
#   - Standalone NeDO:   PYTHONPATH="$NEDO_WS/src/nedo" "$MAIN_PY" ...
#                        (needs torch>=2.5, warp-lang>=1.10, numpy>=2.0, scipy>=1.14, PyYAML>=6.0, trimesh>=5.1)
#   - Newton SolverNeDO: "$NEDO_WS/venv_newton/bin/python" ...
set -euo pipefail
shopt -s inherit_errexit  # failures inside $(...) stop the script too

REPO="$(cd "$(dirname "$0")/.." && pwd)"
NEDO_WS=${NEDO_WS:-$HOME/ndm_gym/nedo}
MODE=${MODE:-all}

case "$MODE" in
  all|standalone|newton) ;;
  *)
    echo "ERROR: unknown MODE='$MODE' (expected all, standalone, or newton)" >&2
    exit 2
    ;;
esac

ZHOJYU_REPO="https://github.com/zhojyu/nedo.git"
ZHOJYU_SHA="50b39c715a5ccbe2599a58eaea6a425e58de780c"

NEWTON_NEURAL_REPO="https://github.com/newton-physics/newton-neural.git"
NEWTON_NEURAL_REF="refs/pull/8/head"
NEWTON_NEURAL_SHA="64911417bcb9b3fcd5105087c52ba47da4ac3733"

UV_VERSION="0.12.9"
export UV_HTTP_RETRIES=12
export UV_HTTP_TIMEOUT=300

mkdir -p "$NEDO_WS/src"

find_or_install_uv() {
  if [ -x "$HOME/ndm_gym/tools/uv/uv" ]; then
    echo "$HOME/ndm_gym/tools/uv/uv"
    return
  fi
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return
  fi
  mkdir -p "$NEDO_WS/tools/uv"
  if [ ! -x "$NEDO_WS/tools/uv/uv" ]; then
    local base="https://github.com/astral-sh/uv/releases/download/$UV_VERSION"
    local tgz="$NEDO_WS/tools/uv/uv-x86_64-unknown-linux-gnu.tar.gz"
    local sha="$tgz.sha256"
    curl -sSfL "$base/uv-x86_64-unknown-linux-gnu.tar.gz" -o "$tgz"
    curl -sSfL "$base/uv-x86_64-unknown-linux-gnu.tar.gz.sha256" -o "$sha"
    # Checker output goes to stderr: this function's stdout is the uv path only.
    if ! (cd "$NEDO_WS/tools/uv" && sha256sum -c --quiet "$(basename "$sha")") >&2; then
      echo "ERROR: uv $UV_VERSION tarball does not match its published sha256" >&2
      return 1
    fi
    tar xz -f "$tgz" -C "$NEDO_WS/tools/uv" --strip-components=1
    rm -f "$tgz" "$sha"
  fi
  echo "$NEDO_WS/tools/uv/uv"
}

clone_and_pin() {
  local url=$1 dst=$2 sha=$3 ref=${4:-}
  if [ ! -d "$dst/.git" ]; then
    git init "$dst" >/dev/null
    git -C "$dst" remote add origin "$url"
  fi
  # Fetch the pinned commit itself first; the named ref (for example an open PR head) may have moved on.
  if ! git -C "$dst" fetch --depth 1 origin "$sha"; then
    if [ -n "$ref" ]; then
      git -C "$dst" fetch origin "$ref"
    else
      git -C "$dst" fetch origin
    fi
  fi
  git -C "$dst" checkout --detach "$sha"
  local got
  got="$(git -C "$dst" rev-parse HEAD)"
  if [ "$got" != "$sha" ]; then
    echo "ERROR: $dst expected $sha, got $got" >&2
    exit 1
  fi
  if [ -n "$(git -C "$dst" status --porcelain)" ]; then
    echo "ERROR: $dst working tree is not clean; refusing modified upstream checkout" >&2
    exit 1
  fi
  echo "[ok] pinned clean upstream $dst @ $got"
}

if [ "$MODE" = "all" ] || [ "$MODE" = "standalone" ]; then
  clone_and_pin "$ZHOJYU_REPO" "$NEDO_WS/src/nedo" "$ZHOJYU_SHA"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "newton" ]; then
  clone_and_pin "$NEWTON_NEURAL_REPO" "$NEDO_WS/src/newton-neural" "$NEWTON_NEURAL_SHA" "$NEWTON_NEURAL_REF"
  UV="$(find_or_install_uv)"
  VENV="$NEDO_WS/venv_newton"
  (
    cd "$NEDO_WS/src/newton-neural"
    UV_PROJECT_ENVIRONMENT="$VENV" "$UV" sync --frozen --python 3.12
  )
  # Install ndm_gym editable without touching pinned newton/warp/torch versions in the isolated venv.
  "$UV" pip install --python "$VENV/bin/python" --no-deps -e "$REPO"
  echo "[ok] isolated SolverNeDO venv ready: $VENV/bin/python"
fi

echo "Done (NEDO_WS=$NEDO_WS, MODE=$MODE)."
