#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source paths.sh
export DSW_HARNESS=pi PI_NODE="$EXP/node/bin/node"
export PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=1 RAY_USAGE_STATS_ENABLED=0
export CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_MODE=disabled HF_DATASETS_OFFLINE=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
unset PI_LOCAL_HELPER PI_EVAL_SMOKE PI30_EVAL BUILDER_FORMAL BUILDER_ATTEMPT
exec 7>"$EXP/pi30.lock"
flock -n 7
mode="$1"
[[ "$mode" == new || "$mode" == resume || "$mode" == eval ]]
smoke=pi-ark-smoke01
d="$EXP/runs/pi30"
e="$EXP/runs/pi30-heldout50"
oss=/mnt/data/dreaming-agent
test -s "$EXP/ark.key"
test -x "$PI_NODE"
mountpoint -q /mnt/data
test ! -e "$e/finished.json"
helper=""; monitor=""; archive=""; srv=""
cleanup(){
  status=$?
  trap - EXIT
  for p in "$helper" "$monitor" "$archive" "$srv"; do
    if [[ -n "$p" ]]; then kill "$p" 2>/dev/null || true; fi
  done
  if [[ -L "$e/ark.key" ]]; then unlink "$e/ark.key"; fi
  if [[ "$(readlink "$EXP/ark.key" || true)" == /dev/shm/pi1217-ark.key ]]; then
    unlink "$EXP/ark.key"
    unlink /dev/shm/pi1217-ark.key
  fi
  echo "$status" >"$EXP/pi30-pipeline.exit"
  exit "$status"
}
echo $$ >pi30-pipeline.pid
echo waiting_for_smoke >pi30-phase
if [[ "$mode" == new ]]; then
  test ! -e "$d" && test ! -e "$oss/pi30" || exit 11
  test ! -e "$e" && test ! -e "$oss/pi30-heldout50" || exit 12
  until test -s "$smoke.exit"; do sleep 5; done
  test "$(cat "$smoke.exit")" = 0
  python pi30_verify.py "$smoke"
fi
exec 8>"$EXP/pair.lock"
flock -w 60 8
trap cleanup EXIT
if [[ "$mode" == new ]]; then
  mkdir -m700 "$d"
  cp "runs/$smoke/smoke_passed.json" "runs/$smoke/order.json" "$d/"
fi
if [[ "$mode" != eval ]]; then
  echo training >pi30-phase
  export BUILDER_FORMAL=1
  BUILDER_ATTEMPT="$(date -u +%Y%m%dT%H%M%S)-$$"
  export BUILDER_ATTEMPT
  echo "$$" >"$d/launcher.pid"
  echo "$BUILDER_ATTEMPT" >"$d/attempt_id"
  if test -e "$d/training.exit"; then mv "$d/training.exit" "$d/prior-exit-$BUILDER_ATTEMPT"; fi
  PYTHONPATH="$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi" /var/tmp/librarian/run55/env/bin/python helper.py "$d" 8>&- 7>&- >>"$d/helper.log" 2>&1 &
  helper=$!
  for t in $(seq 1 120); do
    kill -0 "$helper"
    test -S "$d/helper.sock" && break
    sleep 1
  done
  test -S "$d/helper.sock"
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 8>&- 7>&- >>"$d/gpu.csv" &
  monitor=$!
  python -u pi30_archive.py 8>&- 7>&- >>"$d/archive.log" 2>&1 &
  archive=$!
  status=0
  python -u pi30_train.py "$mode" 8>&- 7>&- >"$d/train-$BUILDER_ATTEMPT.log" 2>&1 || status=$?
  echo "$status" >"$d/training.exit"
  kill "$helper" "$monitor" 2>/dev/null || true
  helper=""; monitor=""
  if [[ "$status" != 0 ]]; then exit "$status"; fi
  echo archiving >pi30-phase
  wait "$archive"
  archive=""
fi
test "$(cat "$d/archived")" = 30
test -f "$d/finished.json"
test -f "$oss/pi30/finished.json"
unset BUILDER_FORMAL BUILDER_ATTEMPT
export PI30_EVAL=1
echo evaluation >pi30-phase
mkdir -p "$e"
ln -s "$EXP/ark.key" "$e/ark.key"
bash heldout_servers.sh 8>&- 7>&- >>"$e/servers.log" 2>&1 &
srv=$!
bash heldout_launch.sh 8>&- 7>&- >>"$e/launch.log" 2>&1
wait "$srv" || true
srv=""
test -s "$e/finished.json"
python -u heldout_report.py >>"$e/report.log" 2>&1
test -s "$oss/pi30-heldout50/finished.json"
echo complete >pi30-phase
