#!/bin/bash
# One run of NablaPO's own code, unmodified, and its own evaluation (docs/algorithms/nablapo.md): its checkout at the pinned commit, in
# the environment of its scripts/setup_env.sh, started by its entry points (the modules of nablapo-train and nablapo-eval):
#   python -m nablapo.cli.train <config> --out <run directory> --set run.seed=<seed> [its overrides]
#   python -m nablapo.cli.eval <run directory> --protocol <protocol>      for each protocol of EVAL
# This script checks the checkout, takes the GPU, records what it starts and waits; npo_table.py reads the run's files.
#
# Usage: NABLAPO=<its checkout> GPU=<index> CPUS=<cpu list> run.sh <run> <config> <seed> [its overrides]
#   config          a file under its configs/, relative to that directory: lafan1_tracking.toml (its default LAFAN1 recipe)
#   its overrides   section.key=value, passed after its --set and applied over the file: run.hours=1, task.engine=forest, ...
# Environment:
#   ENV_SH             a file sourced first (caches, NVCC, DK_CACHE_DIR, modules, ...)
#   PY, PIN, OUT       its interpreter (<checkout>/.venv/bin/python), the commit (e5ff5c1), the runs' directory (<checkout>/runs)
#   QUIET=0            start although other GPU processes run on the node (a timed run needs the node to itself: refused otherwise)
#   EVAL               its evaluation protocols run after the training, in this order ("lafan1_nominal_origin lafan1_nominal_v1": the
#                      one its results are scored with, and the one of its earlier paper); empty: no evaluation
#   NICE               niceness of both (0); TIMEOUT_MIN, EVAL_TIMEOUT_MIN: each is ended after that many minutes (360), with an alarm
#   LOCKS              the directory of the GPU lock files, gpu<index>.lock (default ~/ndm_gym/locks, where scripts/run_train.sh takes its
#                      locks, so that the two never start on one GPU); the lock is held for the training and the evaluation
#   GPU=cpu            a test of this script without a GPU (CUDA hidden, no lock); its trainer stops at its physics' first call there
# Written beside the run directory OUT/<run>: <run>.launch.txt (the checks, the command, the PIDs and exit codes), <run>.freeze.txt,
# <run>.train.log, <run>.eval.log; OUT/ALARM gets a line per failure. A run is made once. Stop one only by the PID in its record: kill <train pid>.
set -uo pipefail
USAGE="run.sh <run> <config under its configs/> <seed> [section.key=value ...]"
RUN=${1:?$USAGE}
CONFIG=${2:?$USAGE}
SEED=${3:?$USAGE}
shift 3
: "${NABLAPO:?set NABLAPO=<its checkout>}" "${GPU:?set GPU=<index> (cpu: a test without a GPU)}" "${CPUS:?set CPUS=<cpu list>}"
LOCKS=${LOCKS:-$HOME/ndm_gym/locks} # read before ENV_SH, which may move HOME
PIN=${PIN:-e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f}
NP=$(realpath "$NABLAPO")
OUT=$(realpath -m "${OUT:-$NP/runs}")
PY=${PY:-$NP/.venv/bin/python}
NICE=${NICE:-0}
REC=$OUT/$RUN.launch.txt
fail() { # a line on stderr and in OUT/ALARM, then exit
  echo "$(date -u +%FT%TZ) $RUN: $1" >&2
  mkdir -p "$OUT" && echo "$(date -u +%FT%TZ) $RUN: $1" >> "$OUT/ALARM"
  exit "${2:-1}"
}
[ ! -e "$OUT/$RUN" ] && [ ! -e "$REC" ] || fail "$OUT/$RUN exists: a run is made once"
for o in "$@"; do
  case "$o" in
    run.seed=* | run.out=*) fail "$o: the seed and the run directory are this script's arguments" ;;
    *=*) ;;
    *) fail "$o is not an override of the form section.key=value" ;;
  esac
done
if [ -n "${ENV_SH:-}" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SH" || fail "cannot source $ENV_SH"
fi

# ---- the checkout: the pinned commit, nothing changed, the revisions and data its setup scripts fetch
[ -f "$NP/src/nablapo/cli/train.py" ] && [ -f "$NP/scripts/setup_env.sh" ] || fail "$NP is not a NablaPO checkout"
CFG=$NP/configs/$CONFIG
[ -f "$CFG" ] || fail "no configuration $CFG"
[ -x "$PY" ] || fail "no interpreter $PY (its scripts/setup_env.sh makes <checkout>/.venv)"
commit=$(git -C "$NP" rev-parse HEAD) || fail "$NP is not a git checkout"
[ "$commit" = "$PIN" ] || fail "the checkout is at $commit, not at the pinned $PIN"
[ -z "$(git -C "$NP" status --porcelain --untracked-files=no)" ] || fail "tracked files of the checkout are modified"
[ -z "$(git -C "$NP" status --porcelain -- src scripts patches configs)" ] ||
  fail "the checkout has files of its own under src, scripts, patches or configs"
want=$(grep -o 'nablaengine\[jax\]==[0-9.]*' "$NP/scripts/setup_env.sh" | head -n 1 | cut -d= -f3)
engine=$("$PY" -I -c 'import importlib.metadata as m; print(m.version("nablaengine"))') || fail "NablaEngine is not installed in $PY's environment"
[ -n "$want" ] && [ "$engine" = "$want" ] || fail "the installed NablaEngine is $engine, its scripts/setup_env.sh pins ${want:-nothing}"
tree=$(cd "$NP/third_party/mujoco_warp" && find mujoco_warp -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
[ "$tree" = "$(grep -v '^#' "$NP/patches/mujoco_warp/tree.sha256" | head -n 1)" ] ||
  fail "third_party/mujoco_warp is not its patched tree (scripts/setup_mujoco_warp.sh)"
export MENAGERIE_DIR=${MENAGERIE_DIR:-${NABLAPO_DATA:-${XDG_CACHE_HOME:-$HOME/.cache}/nablapo}/mujoco_menagerie} # its scripts/setup_menagerie.sh
(cd "$MENAGERIE_DIR" && grep -v '^#' "$NP/scripts/menagerie_unitree_g1.sha256" | sha256sum -c --quiet -) ||
  fail "$MENAGERIE_DIR does not match scripts/menagerie_unitree_g1.sha256"
export LAFAN1_G1_DIR=${LAFAN1_G1_DIR:-$NP/data/lafan1_g1}
[ "$(find "$LAFAN1_G1_DIR" -maxdepth 1 -name '*.csv' | wc -l)" = 40 ] || fail "$LAFAN1_G1_DIR does not hold exactly 40 CSVs (scripts/download_lafan1.sh)"
(cd "$LAFAN1_G1_DIR" && grep -v '^#' "$NP/scripts/lafan1_g1.sha256" | sha256sum -c --quiet -) ||
  fail "$LAFAN1_G1_DIR does not match scripts/lafan1_g1.sha256"

# ---- the GPU: the lock of scripts/run_train.sh, free, the node quiet
export CUDA_DEVICE_ORDER=PCI_BUS_ID # CUDA's device index is nvidia-smi's
if [ "$GPU" = cpu ]; then
  export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
  gpu="cpu (a test without a GPU: no lock)"
else
  unset PYTHONPATH PYTHONSTARTUP # nothing but its environment's own packages
  mkdir -p "$LOCKS"
  exec 9> "$LOCKS/gpu$GPU.lock"
  flock -n 9 || fail "GPU lock $LOCKS/gpu$GPU.lock is held" 75
  q=$(timeout 90 nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits -i "$GPU") || fail "nvidia-smi failed or hung"
  [ "${q##*, }" -le 1000 ] || fail "GPU $GPU already has ${q##*, } MiB in use"
  if [ "${QUIET:-1}" = 1 ]; then
    busy=$(timeout 90 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader) || fail "nvidia-smi failed or hung"
    [ -z "$busy" ] || fail "the node is not quiet: $(echo "$busy" | tr '\n' ';') (QUIET=0 starts anyway; such a run is not a timed one)"
  fi
  gpu="$GPU: $q (name, MiB in all, MiB in use); node quiet: $([ "${QUIET:-1}" = 1 ] && echo checked || echo not checked)"
  export CUDA_VISIBLE_DEVICES=$GPU
fi

# ---- the record
mkdir -p "$OUT"
cd "$NP" || fail "cannot enter $NP"
# where the run imports nablapo from: inside the checkout, in this environment and without -I, as its python -m does
src=$("$PY" -c 'import os, nablapo; print(os.path.realpath(nablapo.__file__))') || fail "$PY does not import nablapo"
[ "$src" = "$(realpath "$NP")/src/nablapo/__init__.py" ] || fail "$PY imports nablapo from $src, not from the checkout $NP"
cmd=("$PY" -m nablapo.cli.train "$CFG" --out "$OUT/$RUN" --set "run.seed=$SEED" "$@")
{
  echo "date_utc $(date -u +%FT%TZ)"
  echo "run $RUN"
  echo "config $CONFIG sha256 $(sha256sum "$CFG" | cut -d' ' -f1)"
  echo "overrides $*"
  echo "seed $SEED"
  echo "pin $PIN"
  echo "commit $commit"
  echo "checkout $NP: tracked files unmodified, nothing of its own under src, scripts, patches, configs"
  echo "engine $engine, the version its scripts/setup_env.sh pins"
  echo "nablapo imported from $src"
  echo "mujoco_warp $tree, its patches/mujoco_warp/tree.sha256"
  echo "menagerie $MENAGERIE_DIR matches its scripts/menagerie_unitree_g1.sha256"
  echo "lafan1 $LAFAN1_G1_DIR: 40 CSVs match its scripts/lafan1_g1.sha256"
  echo "gpu $gpu"
  echo "cpus $CPUS"
  echo "command $(printf '%q ' "${cmd[@]}")"
  echo "evaluation protocols ${EVAL-lafan1_nominal_origin lafan1_nominal_v1}"
} > "$REC"
"$PY" -I -m pip freeze > "$OUT/$RUN.freeze.txt" 2>&1 || fail "pip freeze failed ($OUT/$RUN.freeze.txt)"

# ---- its training, then its evaluation; each one's PID is in the record, and ending that process ends it
export XLA_PYTHON_CLIENT_PREALLOCATE=false # its README
t0=$(date +%s)
nice -n "$NICE" timeout -k 60 "${TIMEOUT_MIN:-360}m" taskset -c "$CPUS" "${cmd[@]}" > "$OUT/$RUN.train.log" 2>&1 < /dev/null &
echo "train pid $!" >> "$REC"
wait $!
rc=$?
echo "train exit $rc after $(($(date +%s) - t0)) s, ended $(date -u +%FT%TZ)" >> "$REC"
[ $rc = 0 ] || fail "its training exited with $rc ($OUT/$RUN.train.log)" $rc
for proto in ${EVAL-lafan1_nominal_origin lafan1_nominal_v1}; do
  t0=$(date +%s)
  nice -n "$NICE" timeout -k 60 "${EVAL_TIMEOUT_MIN:-360}m" taskset -c "$CPUS" "$PY" -m nablapo.cli.eval "$OUT/$RUN" --protocol "$proto" \
    >> "$OUT/$RUN.eval.log" 2>&1 < /dev/null &
  echo "evaluation $proto pid $!" >> "$REC"
  wait $!
  rc=$?
  echo "evaluation $proto exit $rc after $(($(date +%s) - t0)) s, ended $(date -u +%FT%TZ)" >> "$REC"
  [ $rc = 0 ] || fail "its evaluation $proto exited with $rc ($OUT/$RUN.eval.log)" $rc
done
echo "$(date -u +%FT%TZ) $RUN: done ($OUT/$RUN)"
