#!/bin/bash
# One run of NablaPO's trainer on this folder's dexhand task (docs/algorithms/nablapo.md): its checkout at the pinned commit, in the
# environment of its scripts/setup_env.sh with this folder's package installed (pip install -e . --no-deps), started by its entry point:
#   python -m nablapo.cli.train configs/<config> --out <run directory> --set eval.protocol=<protocol file> run.seed=<seed> run.hours=<hours>
# The evaluation runs inside the training, at the configuration's interval; table.py and curves.py read the run's files.
#
# Usage: NABLAPO=<its checkout> SPIDER_DIR=<SPIDER's data> GPU=<index> run.sh <run> <config> <seed> [its overrides]
#   config          a file of this folder's configs/: xhand_apple.toml, allegro_can.toml, inspire_oakink_a01002.toml, ...
#   its overrides   section.key=value, passed after its --set and applied over the file
# Environment:
#   ENV_SH       a file sourced first (caches, NVCC, DK_CACHE_DIR, modules, ...)
#   PY, PIN      its interpreter (<checkout>/.venv/bin/python), the commit (e5ff5c1)
#   ENGINE       NablaEngine's version (1.0.5)
#   OUT          the runs' directory (./runs)
#   HOURS        the stop on the training clock (0.4: the reported runs' rule, with the configuration's 3,000 updates)
#   PROTOCOL     a file of configs/eval without .toml: dexhand_nominal (the reported runs; evaluation seed 0), dexhand_tuning (seed 100)
#   QUIET=0      start although other GPU processes run on the node (a timed run needs its GPU to itself: refused otherwise)
# Written beside the run directory OUT/<run>: <run>.launch.txt (the checks and the command) and <run>.train.log. A run is made once.
set -uo pipefail
USAGE="run.sh <run> <config of configs/> <seed> [section.key=value ...]"
RUN=${1:?$USAGE}
CONFIG=${2:?$USAGE}
SEED=${3:?$USAGE}
shift 3
: "${NABLAPO:?set NABLAPO=<its checkout>}" "${SPIDER_DIR:?set SPIDER_DIR=<the data directory of SPIDER>}" "${GPU:?set GPU=<index>}"
HERE=$(cd "$(dirname "$0")" && pwd)
PIN=${PIN:-e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f}
ENGINE=${ENGINE:-1.0.5}
NP=$(realpath "$NABLAPO")
OUT=$(realpath -m "${OUT:-$HERE/runs}")
PY=${PY:-$NP/.venv/bin/python}
HOURS=${HOURS:-0.4}
PROTOCOL=$HERE/configs/eval/${PROTOCOL:-dexhand_nominal}.toml
REC=$OUT/$RUN.launch.txt
fail() {
  echo "$(date -u +%FT%TZ) $RUN: $1" >&2
  exit "${2:-1}"
}
[ ! -e "$OUT/$RUN" ] && [ ! -e "$REC" ] || fail "$OUT/$RUN exists: a run is made once"
for o in "$@"; do
  case "$o" in
    run.seed=* | run.out=* | run.hours=* | eval.protocol=*) fail "$o: set by this script's arguments and environment" ;;
    *=*) ;;
    *) fail "$o is not an override of the form section.key=value" ;;
  esac
done
if [ -n "${ENV_SH:-}" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SH" || fail "cannot source $ENV_SH"
fi
CFG=$HERE/configs/$CONFIG
[ -f "$CFG" ] || fail "no configuration $CFG"
[ -f "$PROTOCOL" ] || fail "no evaluation protocol $PROTOCOL"
[ -x "$PY" ] || fail "no interpreter $PY (its scripts/setup_env.sh makes <checkout>/.venv)"
commit=$(git -C "$NP" rev-parse HEAD) || fail "$NP is not a git checkout"
[ "$commit" = "$PIN" ] || fail "the checkout is at $commit, not at the pinned $PIN"
[ -z "$(git -C "$NP" status --porcelain --untracked-files=no)" ] || fail "tracked files of the checkout are modified"
src=$("$PY" -c 'import os, nablapo_dexhand; print(os.path.realpath(os.path.dirname(nablapo_dexhand.__file__)))') ||
  fail "$PY does not import nablapo_dexhand (pip install -e $HERE --no-deps)"
[ "$src" = "$HERE/nablapo_dexhand" ] || fail "$PY imports nablapo_dexhand from $src, not from $HERE"
engine=$("$PY" -c 'import importlib.metadata as m; print(m.version("nablaengine"))') || fail "NablaEngine is not installed in $PY's environment"
[ "$engine" = "$ENGINE" ] || fail "NablaEngine is $engine, not the pinned $ENGINE"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
q=$(timeout 90 nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits -i "$GPU") || fail "nvidia-smi failed or hung"
if [ "${QUIET:-1}" = 1 ]; then
  [ "${q##*, }" -le 1000 ] || fail "GPU $GPU already has ${q##*, } MiB in use (QUIET=0 starts anyway; such a run is not a timed one)"
fi
export CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false

mkdir -p "$OUT"
cmd=("$PY" -m nablapo.cli.train "$CFG" --out "$OUT/$RUN" --set "eval.protocol=\"$PROTOCOL\"" "run.seed=$SEED" "run.hours=$HOURS" "$@")
{
  echo "date_utc $(date -u +%FT%TZ)"
  echo "run $RUN"
  echo "config $CONFIG sha256 $(sha256sum "$CFG" | cut -d' ' -f1)"
  echo "overrides $*"
  echo "seed $SEED, hours $HOURS, protocol $(basename "$PROTOCOL")"
  echo "nablapo $commit, tracked files unmodified; nablaengine $engine; nablapo_dexhand from $src"
  echo "gpu $GPU: $q (name, MiB in all, MiB in use)"
  echo "command $(printf '%q ' "${cmd[@]}")"
} > "$REC"
cd "$HERE" || fail "cannot enter $HERE"
"${cmd[@]}" > "$OUT/$RUN.train.log" 2>&1 < /dev/null
rc=$?
echo "train exit $rc, ended $(date -u +%FT%TZ)" >> "$REC"
[ $rc = 0 ] || fail "its training exited with $rc ($OUT/$RUN.train.log)" $rc
echo "$(date -u +%FT%TZ) $RUN: done ($OUT/$RUN)"
