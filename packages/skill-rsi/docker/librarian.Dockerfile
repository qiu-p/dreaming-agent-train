# Build via examples/librarian/build-image.sh with its public file allowlist context.
ARG PYTHON_BASE=python:3.11-slim
FROM ${PYTHON_BASE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120
RUN apt-get update && apt-get install -y --no-install-recommends bash \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:d6a3c4baad16d90ba45bbbe9974df837f0dbaef46c697506eb90a934a94ca59f \
    https://codeload.github.com/teresaz05/librarian-agents/tar.gz/27c9d86391b5da9c04e88b920076fa3867782bb9 \
    /tmp/librarian.tar.gz
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install 'pydantic>=2.9,<3' 'librarian-agents[builder] @ file:///tmp/librarian.tar.gz' \
    && python -m venv --system-site-packages /opt/librarian-harness \
    && /opt/librarian-harness/bin/pip install --retries 5 mini-swe-agent==2.2.8 litellm==1.81.7 \
    && rm /tmp/librarian.tar.gz
WORKDIR /opt/skill-rsi
COPY skill_rsi/__init__.py /opt/skill-rsi/skill_rsi/__init__.py
COPY skill_rsi/benchmarks/librarian/__init__.py \
     skill_rsi/benchmarks/librarian/schema.py \
     skill_rsi/benchmarks/librarian/runtime.py \
     skill_rsi/benchmarks/librarian/cli.py \
     /opt/skill-rsi/skill_rsi/benchmarks/librarian/
COPY skill_rsi/rollout/runners /opt/skill-rsi/skill_rsi/rollout/runners
RUN touch /opt/skill-rsi/skill_rsi/benchmarks/__init__.py /opt/skill-rsi/skill_rsi/rollout/__init__.py \
    && mkdir -p /workspace
ENV PYTHONPATH=/opt/skill-rsi
WORKDIR /workspace
CMD ["sleep", "infinity"]
