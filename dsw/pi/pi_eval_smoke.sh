#!/bin/bash
# Assumes OpenAI-compatible vLLM on loopback :18450 (base and rl85).
set -euo pipefail
cd "$(dirname "$0")"
source paths.sh
umask 077
export DSW_HARNESS=pi PI_EVAL_SMOKE=1
d=$(python -c 'from eval_settings import OUT;print(OUT)')
mkdir -p "$d"
exec 8>"$d/eval.lock"
flock -n 8
test ! -e "$d/finished.json"
pids=()
finish(){
  code=$?
  for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  echo "$code" >"$d/exit"
}
trap finish EXIT
for stage in builder grader; do
  PYTHONPATH="$EXP/dreaming-agent-train/vendor/librarian-agents:$EXP/dreaming-agent-train/packages/skill-rsi:$EXP" /var/tmp/librarian/run55/env/bin/python -u heldout_helper.py "$stage" 8>&- >>"$d/helper-$stage.log" 2>&1 &
  pids+=("$!")
done
for n in $(seq 1 120); do
  for pid in "${pids[@]}"; do kill -0 "$pid"; done
  if python - "$d" <<'PY'
from pathlib import Path
import socket,sys
for stage in ("builder", "grader"):
    with socket.socket(socket.AF_UNIX) as s:
        try:
            s.connect(str(Path(sys.argv[1])/(stage+".sock")))
        except OSError:
            sys.exit(1)
PY
  then break; fi
  if test "$n" = 120; then exit 1; fi
  sleep 1
done
test -S "$d/builder.sock" && test -S "$d/grader.sock"
python -u heldout_eval.py
python -u heldout_report.py
