"""DSH SDK controller for one isolated episode.

Only an explicit intervention state enables the existing managed DSH patch and
memory callbacks. The ordinary path has no imports from adapters or runtime.
"""

import argparse
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .dsh_sdk import SDK, SDKError, stop_process


@contextmanager
def _environment(values):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _model_patch(model):
    # Same provider/catalog overlay used by the pinned Uni-Agent DSH adapter.
    return [
        {"id": "llm-deepseek", "config": {"models": [{"id": model, "name": model, "contextWindow": 131072}]}},
        {"id": "agent-default-model", "config": {"provider": "deepseek-official", "model": model}},
        {"id": "session-title", "disabled": True},
        {"id": "session-title-llm", "disabled": True},
    ]


def _plain_run(command, args, prompt, output, patch, env, timeout):
    session_id = "skill-rsi-" + uuid4().hex
    patches = _model_patch(env["SKILL_RSI_MODEL"]) + [
        {
            "id": "session-persistence-jsonl",
            "config": {"root": str(output / "sessions"), "compression": "none"},
        },
        {"id": "sdk-jsonrpc-server", "config": {"maxTokensAsSuccess": False}},
    ]
    patch.write_text(json.dumps(patches), encoding="utf-8")
    argv = [command, "--profile", "sdk", *args, "--patch", str(patch)]
    result = {"harness": "dsh", "status": "failed", "session_id": session_id}
    deadline = time.monotonic() + timeout
    with (output / "stdout.jsonl").open("wb") as stdout, (output / "stderr.log").open("wb") as stderr:
        # Stay in the controller group so cancelling the outer local executor
        # also terminates DSH; Docker additionally owns the whole task container.
        with (
            subprocess.Popen(
                argv, cwd=Path.cwd(), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr
            ) as process,
            selectors.DefaultSelector() as selector,
        ):
            selector.register(process.stdout, selectors.EVENT_READ)
            sdk = SDK(process, selector, stdout, session_id, stop=stop_process)
            try:
                sdk.request(
                    "initialize",
                    {
                        "cwd": str(Path.cwd()),
                        "provider": "deepseek-official",
                        "model": env["SKILL_RSI_MODEL"],
                    },
                    min(deadline, time.monotonic() + 60),
                )
                sdk.request(
                    "session/prompt",
                    {"sessionId": session_id, "contentBlocks": [{"type": "text", "text": prompt}]},
                    deadline,
                )
                sdk.request("session/wait", {"sessionId": session_id}, deadline)
                result["status"] = "completed" if sdk.last_turn == "completed" else "failed"
            except (OSError, SDKError, TimeoutError) as error:
                result["error_type"] = type(error).__name__
            finally:
                sdk.close()
            result.update(returncode=process.returncode, final_response=sdk.final_response)
    return result


def run(prompt, command, args, *, timeout=900):
    model = os.environ.get("SKILL_RSI_MODEL")
    endpoint = os.environ.get("OPENAI_BASE_URL")
    if not model or not endpoint or not endpoint.startswith(("http://", "https://")):
        raise ValueError("DSH requires the explicit rollout model and session endpoint")
    # The framework normally assigns an episode-specific HOME. Native profile
    # auto-initialization and logs never touch the user's actual DSH_HOME.
    parent = Path(os.environ.get("SKILL_RSI_HARNESS_OUTPUT_DIR") or tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="dsh-", dir=parent))
    home = output / "home"
    home.mkdir()
    env = {
        **os.environ,
        "DEEPSEEK_BASE_URL": endpoint,
        "DEEPSEEK_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
        "DSH_HOME": str(home),
        "IS_SANDBOX": "1",
        "DISABLE_AUTOUPDATER": "1",
    }
    patch = output / "model.patch.json"
    state = os.environ.get("SKILL_RSI_INTERVENTION_STATE_DIR")
    if state:
        # This branch is reached only after the opt-in episode bootstrap has
        # registered the original host integration in its private state folder.
        from ..adapters.dsh.sdk import run as managed_run

        patch.write_text(json.dumps(_model_patch(model)), encoding="utf-8")
        with _environment(
            {
                key: env[key]
                for key in (
                    "DEEPSEEK_BASE_URL",
                    "DEEPSEEK_API_KEY",
                    "DSH_HOME",
                    "IS_SANDBOX",
                    "DISABLE_AUTOUPDATER",
                )
            }
        ):
            result = managed_run(
                output,
                Path.cwd(),
                prompt,
                None,
                {
                    "command": command,
                    "args": [*args, "--patch", str(patch)],
                    "state_dir": state,
                    "session_root": str(output / "sessions"),
                    "dsh_home": str(home),
                    "model": model,
                    "provider": "deepseek-official",
                    "timeout": timeout,
                    "start_new_session": False,
                },
            )
    else:
        result = _plain_run(command, args, prompt, output, patch, env, timeout)
    (output / "launch.json").write_text(json.dumps(result), encoding="utf-8")
    # Preserve native events through the outer executor's existing stdout/stderr
    # archive even when no extension-specific control directory was requested.
    for filename, stream in (("stdout.jsonl", sys.stdout.buffer), ("stderr.log", sys.stderr.buffer)):
        source = output / filename
        if source.exists():
            with source.open("rb") as data:
                while block := data.read(65536):
                    stream.write(block)
            stream.flush()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="dsh")
    parser.add_argument("--args-json", default="[]")
    parser.add_argument("--native-arg", action="append", default=[])
    # The outer executor enforces the recipe deadline; avoid a hidden shorter SDK budget.
    parser.add_argument("--timeout", type=float, default=86400)
    parser.add_argument("prompt")
    options = parser.parse_args(argv)
    args = json.loads(options.args_json)
    if not isinstance(args, list) or not all(isinstance(value, str) for value in args):
        parser.error("--args-json must contain a string array")
    if not 0 < options.timeout <= 86400:
        parser.error("--timeout must be in (0, 86400]")
    result = run(options.prompt, options.command, [*args, *options.native_arg], timeout=options.timeout)
    print(json.dumps({"harness": "dsh", "status": result["status"], "returncode": result.get("returncode")}))
    return 0 if result["status"] == "completed" and result.get("returncode") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
