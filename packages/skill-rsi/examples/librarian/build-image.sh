#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_dir"
"${PYTHON:-python3}" examples/librarian/build_context.py | \
  docker build --build-arg "PYTHON_BASE=${PYTHON_BASE:-python:3.11-slim}" \
    -f docker/librarian.Dockerfile -t skill-rsi-librarian:dev -
