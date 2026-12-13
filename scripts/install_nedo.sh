#!/bin/bash
# Install unmodified upstream NeDO backends into an isolated workspace (never mutates an existing ndm_gym venv).
#
# Backends installed (both Apache-2.0, pinned commit SHAs, verified clean working trees):
#   1. zhojyu/nedo                @ 50b39c71 (human-garment JointBody+DAT, Franka cloth folding, volumetric tets;
#                                             standalone inference requires CUDA and `ndm_gym[nedo-standalone]`)
#   2. newton-physics/newton-neural PR #8 @ 64911417 (SolverNeDO inside Newton: rigid/robot and soft/cloth coupling;
#                                                     snapshot of an open upstream draft PR)
#
# Usage:
#   [NEDO_WS=$HOME/ndm_gym/nedo] [MODE=all|standalone|newton] [STANDALONE_PY=python3] scripts/install_nedo.sh
#
# After installation:
#   - Standalone NeDO:   PYTHONPATH="$NEDO_WS/src/nedo" python ...
#                        (requires CUDA + `pip install -e ".[nedo-standalone]"`:
#                         torch>=2.5, numpy>=2.0, scipy>=1.14, PyYAML>=6.0, trimesh>=5.1, warp-lang>=1.10)
#   - Newton SolverNeDO: "$NEDO_WS/venv_newton/bin/python" ...
set -euo pipefail
shopt -s inherit_errexit  # failures inside $(...) stop the script too

REPO="$(cd "$(dirname "$0")/.." && pwd)"
NEDO_WS="${NEDO_WS:-$HOME/ndm_gym/nedo}"
MODE="${MODE:-all}"
STANDALONE_PY="${STANDALONE_PY:-}"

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

# Resolve relative NEDO_WS to an absolute path before changing directories for `uv sync`.
mkdir -p "$NEDO_WS/src"
NEDO_WS="$(cd "$NEDO_WS" && pwd)"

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
  local got status_out
  got="$(git -C "$dst" rev-parse HEAD)"
  if [ "$got" != "$sha" ]; then
    echo "ERROR: $dst expected $sha, got $got" >&2
    exit 1
  fi
  if ! status_out="$(git -C "$dst" status --porcelain)"; then
    echo "ERROR: git status failed in $dst" >&2
    exit 1
  fi
  if [ -n "$status_out" ]; then
    echo "ERROR: $dst working tree is not clean; refusing modified upstream checkout" >&2
    exit 1
  fi
  echo "[ok] pinned clean upstream $dst @ $got"
}

check_standalone_deps() {
  local py="$1"
  local req="torch>=2.5, numpy>=2.0, scipy>=1.14, PyYAML>=6.0, trimesh>=5.1, warp-lang>=1.10"
  if [ -z "$py" ]; then
    if command -v python3 >/dev/null 2>&1; then
      py="$(command -v python3)"
    else
      if [ "$MODE" = "standalone" ]; then
        echo "ERROR: python3 not found on PATH and STANDALONE_PY is unset; cannot verify standalone NeDO dependencies ($req)." >&2
        exit 1
      fi
      echo "NOTE: standalone zhojyu/nedo requires CUDA and: pip install -e '.[nedo-standalone]' ($req)"
      return 0
    fi
  fi
  local ver_check
  ver_check='
import importlib, importlib.metadata as md, re, sys
try:
    from packaging.version import Version as _V
except Exception:
    _V = None
specs = [
    ("torch", "torch", "2.5"),
    ("numpy", "numpy", "2.0"),
    ("scipy", "scipy", "1.14"),
    ("yaml", "PyYAML", "6.0"),
    ("trimesh", "trimesh", "5.1"),
    ("warp", "warp-lang", "1.10"),
]
def below(raw: str, floor: str) -> bool:
    if _V is not None:
        return _V(raw) < _V(floor)
    m = re.match(r"^(\d+(?:\.\d+)*)", raw.strip())
    got = tuple(int(x) for x in m.group(1).split(".")) if m else (0,)
    req = tuple(int(x) for x in floor.split("."))
    return got < req
bad = []
for mod_name, dist_name, floor in specs:
    try:
        mod = importlib.import_module(mod_name)
    except Exception:
        bad.append(f"{dist_name}: missing")
        continue
    try:
        raw = md.version(dist_name)
    except md.PackageNotFoundError:
        raw = getattr(mod, "__version__", None)
    ver_str = str(raw) if raw else "unknown"
    if not raw or below(ver_str, floor):
        bad.append(f"{dist_name}: got {ver_str} < {floor}")
if bad:
    print("; ".join(bad), file=sys.stderr)
    sys.exit(1)
'
  local err_msg=""
  if ! err_msg="$("$py" -c "$ver_check" 2>&1)"; then
    echo "NOTE: $py does not meet standalone NeDO dependency floors ($req): ${err_msg:-import/version check failed}." >&2
    echo "      Install them in your CUDA environment via: pip install -e '.[nedo-standalone]'" >&2
    if [ "$MODE" = "standalone" ]; then
      exit 1
    fi
  else
    echo "[ok] standalone NeDO Python dependencies meet floors in $py ($req; CUDA required for inference)"
  fi
}

if [ "$MODE" = "all" ] || [ "$MODE" = "standalone" ]; then
  clone_and_pin "$ZHOJYU_REPO" "$NEDO_WS/src/nedo" "$ZHOJYU_SHA"
  check_standalone_deps "$STANDALONE_PY"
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
