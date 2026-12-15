#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$project_dir"
# PYTHON_BASE can be pinned to a digest. Both artifacts must target the same OS/arch.
for target in task mini-swe react; do
  if [[ "$target" == task ]]; then
    recipe=docker/librarian-task.Dockerfile
    tag="${TASK_IMAGE:-skill-rsi-librarian-task:dev}"
  elif [[ "$target" == mini-swe ]]; then
    recipe=docker/mini-swe-tool.Dockerfile
    tag="${TOOL_IMAGE:-skill-rsi-mini-swe-tool:dev}"
  else
    recipe=docker/react-tool.Dockerfile
    tag="${REACT_TOOL_IMAGE:-skill-rsi-react-tool:dev}"
  fi
  "${PYTHON:-python3}" examples/librarian/build_context.py --target "$target" | \
    docker build --build-arg "PYTHON_BASE=${PYTHON_BASE:-python:3.11-slim}" \
      -f "$recipe" -t "$tag" -
done
