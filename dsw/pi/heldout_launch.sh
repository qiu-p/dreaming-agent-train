#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source paths.sh
d=$(python -c 'from eval_settings import OUT;print(OUT)')
exec 8>"$d/eval.lock"
flock -n 8
test ! -e "$d/finished.json"
if [[ ${PI_LOCAL_HELPER:-0} != 1 ]]; then test -s "$d/ark.key"; fi
echo $$ >"$d/launcher.pid"
pids=()
finish(){
  code=$?
  trap - EXIT
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  if [[ ${PI_LOCAL_HELPER:-0} != 1 ]] && test -f "$d/ark.key"; then unlink "$d/ark.key"; fi
  echo "$code" > "$d/exit"
  if test "$code" = 0; then
    srv=$(cat "$d/servers.pid")
    if test -r "/proc/$srv/cmdline" && tr '\0' ' ' <"/proc/$srv/cmdline" | grep -q 'bash heldout_servers.sh'; then kill -TERM "$srv" || true; fi
  fi
  exit "$code"
}
trap finish EXIT
for stage in builder grader; do
  PYTHONPATH="$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi:$EXP" /var/tmp/librarian/run55/env/bin/python -u heldout_helper.py "$stage" 8>&- >>"$d/helper-$stage.log" 2>&1 &
  pids+=("$!")
done
for n in $(seq 1 120); do
  for p in "${pids[@]}"; do kill -0 "$p"; done
  if test -S "$d/builder.sock" && test -S "$d/grader.sock"; then break; fi
  sleep 1
done
test -S "$d/builder.sock" && test -S "$d/grader.sock"
/usr/bin/nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits -l 5 8>&- >> "$d/gpu.csv" &
pids+=("$!")
python -u heldout_eval.py >>"$d/evaluation.log" 2>&1
