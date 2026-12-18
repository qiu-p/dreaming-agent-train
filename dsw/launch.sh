#!/usr/bin/env bash
# Run from a PAI-DSW terminal on the catalogue node. Keep the training job in the foreground.
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
config="${1:?provide the recipe path relative to the repository root}"
python_bin="${DREAM_TRAIN_PYTHON:-vendor/uni-agent/.venv/bin/python}"
"$python_bin" dsw/preflight.py --config "$config"
exec "$python_bin" -m dreaming_agent_train.cli train --config "$config"
