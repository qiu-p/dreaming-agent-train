# Reusable ReAct tool artifact; no task inputs, grading code or training stack.
# Match the task image's OS/architecture and Python base. The task provides tmux.
ARG PYTHON_BASE=python:3.11-slim
FROM ${PYTHON_BASE} AS build
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=120
RUN mkdir -p /opt/react && cp -a /usr/local/. /opt/react/
RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/react/bin/python -m pip install --retries 5 pydantic==2.14.4 aiohttp==3.14.5 jsonschema==4.26.0
ADD --checksum=sha256:45e4858ef8f325bd96dcf3c05c56e1ae6c3ecf67929d11621c03c8cb796637e9 \
    https://codeload.github.com/verl-project/uni-agent/tar.gz/77591814f1412450ed65bfa9c757a2acd576fc08 \
    /tmp/uni-agent.tar.gz
RUN mkdir /tmp/uni-agent && tar -xzf /tmp/uni-agent.tar.gz --strip-components=1 -C /tmp/uni-agent \
    && /opt/react/bin/python -c 'import shutil,sysconfig; shutil.copytree("/tmp/uni-agent/uni_agent", sysconfig.get_path("purelib") + "/uni_agent")' \
    && mkdir -p /opt/react/licenses/uni-agent \
    && cp /tmp/uni-agent/LICENSE /opt/react/licenses/uni-agent/LICENSE \
    && /opt/react/bin/python -c 'from uni_agent.agents.react.agent import ReActAgent; from uni_agent.sandbox import LocalSandbox' \
    && rm -rf /tmp/uni-agent /tmp/uni-agent.tar.gz
COPY skill_rsi /opt/react/skill_rsi
COPY skill_rsi/rollout/runners/react.py /opt/react/runner.py
FROM scratch
COPY --from=build /opt/react /opt/react
CMD ["/opt/react/bin/python", "/opt/react/runner.py"]
