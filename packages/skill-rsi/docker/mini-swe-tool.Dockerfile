# Independently versioned tool artifact, copied/mounted into a compatible task image.
# Python, stdlib, libpython and packages relocate together; OS libraries come from
# the task image. Match architecture and Debian base with librarian-task.Dockerfile.
ARG PYTHON_BASE=python:3.11-slim
FROM ${PYTHON_BASE} AS build
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120
RUN mkdir -p /opt/mini-swe && cp -a /usr/local/. /opt/mini-swe/
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/mini-swe/bin/python -m pip install --retries 5 mini-swe-agent==2.2.8 litellm==1.81.7
COPY skill_rsi/rollout/runners/mini_swe.py /opt/mini-swe/runner.py
# The tool image is an artifact, not a separate running agent container.
FROM scratch
COPY --from=build /opt/mini-swe /opt/mini-swe
CMD ["/opt/mini-swe/bin/python", "/opt/mini-swe/runner.py"]
