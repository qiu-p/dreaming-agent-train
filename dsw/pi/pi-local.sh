#!/bin/bash
set -eu
N="$(cd -- "$(dirname -- "$0")" && pwd)"
export HOME="$PWD/../pi-home"
mkdir -p -m 700 "$HOME"
export PYTHONPATH=$N/packages/skill-rsi:$N/vendor/librarian-agents
export DSW_PI_TOOLS_PYTHON="$N/.venv-librarian/bin/python" DSW_PI_NODE=$N/node/bin/node DSW_PI_TS=$N/harnesses/pi/runner.ts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec "$N/vendor/uni-agent/.venv/bin/python" -P -m skill_rsi.rollout.runners.pi "$@"
