#!/bin/bash
set -euo pipefail
umask 077
cd /var/tmp/dream-smoke-1211
source paths.sh
mode="$1"
[[ "$mode" == new || "$mode" == resume ]] || exit 23
exec 8>"$EXP/pair.lock"
flock -n 8 || exit 21
d="$EXP/runs/builder85"
if [[ "$mode" == new ]];then
  test ! -e "$d" || exit 24
  mkdir -m 700 "$d"
else
  test -f "$d/started" && test ! -e "$d/finished.json" || exit 25
fi
test -s ark.key && test -s model_verified.json || exit 26
export BUILDER_FORMAL=1 BUILDER_ATTEMPT="$(date +%Y%m%d-%H%M%S)-$$"
export PYTHONUNBUFFERED=1 RAY_DEDUP_LOGS=1 RAY_USAGE_STATS_ENABLED=0
export CUDA_VISIBLE_DEVICES=0,1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export WANDB_MODE=disabled HF_DATASETS_OFFLINE=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
echo "$$" > "$d/launcher.pid"
echo "$BUILDER_ATTEMPT" > "$d/attempt_id"
helper=""; monitor=""
finish(){
  status=$?
  trap - EXIT
  if test -n "$helper"; then kill "$helper" 2>/dev/null || true; fi
  if test -n "$monitor"; then kill "$monitor" 2>/dev/null || true; fi
  if test -f ark.key && test ! -L ark.key;then unlink ark.key;fi
  echo "$status" > "$d/exit-$BUILDER_ATTEMPT"
  exit "$status"
}
trap finish EXIT
# Build the immutable order before starting the trusted helper.
python - <<'PY'
import random,json
from pathlib import Path
idx=Path('/var/tmp/librarian/data/BrowseComp-Plus/browsecomp_plus/train/index.jsonl')
ids=[str(json.loads(s)['question_id']) for s in idx.read_text().splitlines()]
assert len(ids)==len(set(ids))==680
random.Random(42).shuffle(ids)
f=Path('runs/builder85/order.json')
if f.exists():assert json.loads(f.read_text())==ids
else:f.write_text(json.dumps(ids))
PY
PYTHONPATH="$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi" /var/tmp/librarian/run55/env/bin/python helper.py "$d" 8>&- >>"$d/helper-$BUILDER_ATTEMPT.log" 2>&1 &
helper=$!
for t in $(seq 1 120);do
  kill -0 "$helper"
  if test -S "$d/helper.sock" && python -c "import socket;s=socket.socket(socket.AF_UNIX);s.connect('$d/helper.sock')" 2>/dev/null;then break;fi
  sleep 1
done
test -S "$d/helper.sock"
/usr/bin/nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 8>&- >>"$d/gpu.csv" &
monitor=$!
python train85.py "$mode" >"$d/train-$BUILDER_ATTEMPT.log" 2>&1

