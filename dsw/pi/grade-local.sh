#!/bin/bash
set -eu
N="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONPATH=$N/packages/skill-rsi:$N/vendor/librarian-agents
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
exec "$N/.venv-librarian/bin/python" -P "$@"
