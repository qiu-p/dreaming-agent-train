"""Public task tools. The harness and the task Python run in the same sandbox.

A task image can have a different Python environment from the mounted harness.
The only transport between them is a pair of pipes, scoped to this episode.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict

    def schema(self):
        return {"type": "function", "function": asdict(self)}


@dataclass(frozen=True)
class ToolResult:
    text: str
    status: str = "ok"


class TaskTools(Protocol):
    """Implemented by task images. No grader or policy model is available here."""

    specs: tuple[ToolSpec, ...]

    def manifest(self) -> dict: ...

    def call(self, name: str, arguments: dict) -> ToolResult: ...


def manifest(provider: str, version: str, specs: tuple[ToolSpec, ...]) -> dict:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", provider) or not version:
        raise ValueError("Invalid task tool provider or version")
    if not specs or len({item.name for item in specs}) != len(specs):
        raise ValueError("Expected unique, nonempty task tools")
    for item in specs:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", item.name) or item.parameters.get("type") != "object":
            raise ValueError("Invalid task function schema")
    return {
        "schema": "skill-rsi.task-tools.v1",
        "provider": provider,
        "version": version,
        "tools": [item.schema() for item in specs],
    }


def fingerprint(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _provider(name, workspace):
    # Never load code or module paths supplied by the workspace or the model.
    if name == "librarian":
        from skill_rsi.benchmarks.librarian.tools import LibrarianTools

        return LibrarianTools(workspace)
    from importlib.metadata import entry_points

    plugins = list(entry_points(group="skill_rsi.task_tools", name=name))
    if len(plugins) != 1:
        raise ValueError("Unknown or ambiguous task tool provider")
    return plugins[0].load()(workspace)


def _serve():
    def send(record):
        print(json.dumps(record, allow_nan=False), flush=True)

    with contextlib.redirect_stdout(sys.stderr):
        provider = _provider(os.environ["SKILL_RSI_TASK_TOOLS"], Path.cwd())
        spec = provider.manifest()
    send(spec)
    for line in sys.stdin:
        request = json.loads(line)
        # A provider failure terminates the worker. Never return service errors
        # as valid observations or silently train on an artificial zero.
        with contextlib.redirect_stdout(sys.stderr):
            result = provider.call(request["name"], request["arguments"])
        send(asdict(result))


class ToolSession:
    """One sequential task worker per episode, with fail-closed protocol checks."""

    def __init__(self, workspace, *, python="/usr/local/bin/python"):
        self.workspace = workspace
        self.python = python
        self.process = None
        self.failed = False
        self.schemas = []

    async def __aenter__(self):
        env = {
            key: os.environ[key]
            for key in (
                "PATH",
                "SYSTEMROOT",
                "HOME",
                "TMPDIR",
                "LANG",
                "PYTHONPATH",
                "SKILL_RSI_TASK_TOOLS",
                "SKILL_RSI_TOOL_BASE_URL",
            )
            if key in os.environ
        }
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        self.process = await asyncio.create_subprocess_exec(
            self.python,
            "-P",
            "-m",
            "skill_rsi.rollout.tools",
            cwd=self.workspace,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1024 * 1024,
        )
        try:
            spec = await asyncio.wait_for(self._read(), timeout=60)
            if fingerprint(spec) != os.environ["SKILL_RSI_TASK_TOOLS_SHA256"]:
                raise RuntimeError("Task image tool schema differs from frozen suite")
            self.schemas = spec["tools"]
            return self
        except BaseException:
            await self.__aexit__(*sys.exc_info())
            raise

    async def _read(self):
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("Task tool worker exited without a response")
        return json.loads(line)

    async def call(self, name, arguments, timeout):
        if self.failed:
            raise RuntimeError("Task tool worker is unavailable")
        try:
            request = json.dumps({"name": name, "arguments": arguments}, allow_nan=False)
            self.process.stdin.write(request.encode() + b"\n")
            await self.process.stdin.drain()
            result = ToolResult(**await asyncio.wait_for(self._read(), timeout))
            if result.status not in {"ok", "error", "timeout"} or not isinstance(result.text, str):
                raise ValueError("Invalid task tool result")
            return result
        except BaseException:
            # A missing reply leaves the commit status of a mutation unknown.
            self.failed = True
            raise

    async def __aexit__(self, error_type, error, traceback):
        if self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 3)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()
        if self.process.returncode and error_type is None:
            raise RuntimeError("Task tool worker terminated abnormally")


if __name__ == "__main__":
    _serve()
