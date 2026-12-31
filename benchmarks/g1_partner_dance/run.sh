#!/bin/bash
# One run of the partner dance (README.md, "Rules"): a configuration's training on one joined clip with one seed, to its
# cap; how the training ended (train_end.json, written only when it ended on its own: a run stopped by the cluster starts
# over in a new folder); then the evaluations of its kept checkpoints (stop_rule.py --evaluate). The group's stop and
# records come once all its runs are here, from stop_rule.py over them.
# Usage: bash benchmarks/g1_partner_dance/run.sh <config> <clip> <seed> <run dir> [ndm-train options]
#   e.g. bash benchmarks/g1_partner_dance/run.sh two-g1-hold-supertrack data/interhuman_hold/interhuman_2255.npz 5 \
#          logs/round/st_base_2255_s5
# Paths are from the repository's root, or absolute; PY is the interpreter (default python).
set -uo pipefail
trap 'exit 143' TERM INT HUP
if [ $# -lt 4 ]; then sed -n '6,9p' "$0" >&2; exit 2; fi
cd "$(dirname "$0")/../.." || exit 2
PY=${PY:-python}
config=$1 clip=$2 seed=$3 run=$4
shift 4
if [ -e "$run" ]; then echo "$run exists: a run starts in a new folder" >&2; exit 2; fi
if [ ! -e "$clip" ]; then echo "$clip: no such clip" >&2; exit 2; fi
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) && [ -n "$gpu" ] || { echo "nvidia-smi gave no GPU's name" >&2; exit 2; }
mkdir -p "$run" || exit 2
printf '%s\n' "$config" "$clip" "$seed" "$@" > "$run/run.args"
echo "$gpu" > "$run/gpu.txt"
status=0
"$PY" -m ndm_gym.train --config "$config" --motion_dir "$clip" --seed "$seed" --log_dir "$run" "$@" > "$run/train.out" 2>&1 || status=$?
case $status in 129 | 130 | 143) exit 143 ;; esac  # the training was stopped by a signal (the cluster's): it did not end on its own
echo "{\"exit\": $status}" > "$run/train_end.json"
"$PY" benchmarks/g1_partner_dance/stop_rule.py --evaluate "$run"
