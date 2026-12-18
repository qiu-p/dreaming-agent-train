#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source paths.sh
mode="$1"; run="$2"
[[ $mode == sync || $mode == separate_async ]] && [[ $run =~ ^[a-zA-Z0-9_-]+$ ]] || exit 20
shift 2
exec 8>"$EXP/pair.lock"
flock -n 8 || exit 21
if [[ ${DSW_HARNESS:-react} != pi || ${PI_LOCAL_HELPER:-0} != 1 ]]; then
  test -s ark.key || { echo ARK_KEY_REQUIRED; exit 22; }
fi
test -s model_verified.json || { echo WEIGHTS_NOT_VERIFIED; exit 23; }
d="$EXP/runs/$run"
test ! -e "$d" || { echo RUN_ALREADY_EXISTS; exit 24; }
export PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=1 RAY_USAGE_STATS_ENABLED=0
export CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_MODE=disabled HF_DATASETS_OFFLINE=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
python paired.py "$mode" "$run" "$@"
helper=""; monitor=""
stop_own_jobs(){
  if test -n "$helper"; then kill "$helper" 2>/dev/null || true; fi
  if test -n "$monitor"; then kill "$monitor" 2>/dev/null || true; fi
}
trap stop_own_jobs EXIT
PYTHONPATH="$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi" /var/tmp/librarian/run55/env/bin/python helper.py "$d" 8>&- >"$d/helper.log" 2>&1 &
helper=$!
for t in $(seq 1 120); do
 test -S "$d/helper.sock" && break
 kill -0 "$helper"
 sleep 1
done
test -S "$d/helper.sock"
/usr/bin/nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 8>&- > "$d/gpu.csv" &
monitor=$!
python paired.py "$mode" "$run" "$@" --execute >"$d/train.log" 2>&1
test "$(cat "$d/checkpoint/latest_checkpointed_iteration.txt")" = "1"
test -s "$d/checkpoint/global_step_1/data.pt"
test -s "$d/selected.json"
python summarize.py "$run"

