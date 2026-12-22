#!/usr/bin/env bash
# Source only in the trusted host shell, never inside a builder.
set -euo pipefail
umask 077
export N="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$N"
mode=$(cat .pi-mode)
case "$mode" in
    native) recipe="" ;;
    ca) recipe=ca.json ;;
    sc) recipe=sc.yaml ;;
    *) echo 'Invalid deployment marker' >&2; exit 1 ;;
esac
unset PI_CA_DIR PI_CA_TURNS
export DSW_NATIVE_PI="$N" C="$N/configs/experiments/librarian"
export G="$N/.venv-librarian/bin/python"
export DREAM_TRAIN_PYTHON="$N/vendor/uni-agent/.venv/bin/python"
export PATH="$N/vendor/uni-agent/.venv/bin:$N/node/bin:$PATH"
export PYTHONPATH="$N/src:$N/packages/skill-rsi:$N/vendor/uni-agent:$N/vendor/uni-agent/verl"
if [[ -d small-shm/vllm ]]; then
    export PYTHONPATH="$N/small-shm:$PYTHONPATH" VLLM_MQ_MAX_CHUNK_BYTES_MB=1
fi
test -x "$DREAM_TRAIN_PYTHON" && test -x "$G" || exit 1
test -z "${PYTHONOPTIMIZE:-}" || { echo 'Assertions are required' >&2; exit 1; }
