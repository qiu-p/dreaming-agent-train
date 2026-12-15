#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]' -e 'packages/skill-rsi[librarian]'
.venv/bin/python -m dreaming_agent_train.cli bootstrap
# This is a CPU development environment, not the CUDA training dependency lock.
uv pip install --python .venv/bin/python -e 'vendor/librarian-agents[builder]' \
  hydra-core torch 'tensordict==0.10.0' transformers tokenizers aiohttp fastapi \
  ray uvicorn jsonschema cachetools xxhash pyzmq codetiming accelerate torchdata \
  einops peft qwen-vl-utils msgspec
uv pip install --python .venv/bin/python --no-deps -e vendor/uni-agent -e vendor/uni-agent/verl
printf '%s\n' 'CPU dependencies installed. Run: .venv/bin/pytest'
