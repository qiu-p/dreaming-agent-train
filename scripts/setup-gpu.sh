#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
backend="${1:-fsdp}"
case "$backend" in fsdp|megatron) ;; *) printf '%s\n' 'usage: setup-gpu.sh [fsdp|megatron]' >&2; exit 2 ;; esac
if [[ "$(uname -s)" != Linux ]]; then
  printf '%s\n' 'GPU setup requires Linux. Use scripts/setup-cpu.sh for local development.' >&2
  exit 2
fi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . -e packages/skill-rsi
.venv/bin/python -m dreaming_agent_train.cli bootstrap
# The upstream workspace owns CUDA/PyTorch/vLLM/parallelism compatibility.
uv sync --project vendor/uni-agent --locked --all-packages --extra vllm --extra "$backend"
runtime_python="$project_dir/vendor/uni-agent/.venv/bin/python"
uv pip install --python "$runtime_python" -e "$project_dir" -e "$project_dir/packages/skill-rsi" \
  --no-deps
# Librarian's Tinker dependency pins an older transformers than the CUDA runtime.
# The reward worker crosses a JSON subprocess boundary, never a shared import.
uv venv --python 3.12 .venv-librarian
uv pip install --python .venv-librarian/bin/python torch==2.8.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-librarian/bin/python \
  -e "$project_dir/vendor/librarian-agents[builder]" -e "$project_dir/packages/skill-rsi[librarian]"
printf '%s\n' "Training interpreter: $runtime_python"
printf '%s\n' "Librarian grader: $project_dir/.venv-librarian/bin/python (benchmark.grader_python)"
printf '%s\n' 'Install this same environment and source tree on every Ray node.'
