"""Per-process routing for native CLIs and custom loop-owning harnesses."""

import json
import os
import signal
import subprocess
import time
from copy import deepcopy


def normalize_harness(value, *, require_version=False, base=None):
    """Validate one loop-owning harness independently of its task environment."""
    from ..evidence.io import identifier
    from ..harnesses import get_driver
    from .runtime import normalize_runtime

    if not isinstance(value, dict):
        raise ValueError("harness must be an object")
    if set(value) - {"name", "id", "command", "version", "args", "runtime", "intervention", "driver_python",
                     "task_tools", "compaction"}:
        raise ValueError("Unknown harness settings")
    result = deepcopy(value)
    name = result.get("name")
    get_driver(name)
    if "task_tools" in result:
        if (result["task_tools"] is not True or name != "custom" or result.get("intervention")
                or not result.get("runtime")):
            raise ValueError("task_tools requires a custom Docker runtime without interventions")
    if "compaction" in result:
        from .compaction import normalize_compaction
        if not result.get("task_tools"):
            raise ValueError("compaction requires a task_tools harness")
        result["compaction"] = normalize_compaction(result["compaction"])
    result["id"] = identifier(result.get("id", name))
    args = result.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("harness.args must be a string array")
    if name == "custom":
        command = result.get("command")
        if not isinstance(command, list) or not command or not all(
            isinstance(arg, str) and arg for arg in command
        ):
            raise ValueError("custom harness.command must be a nonempty argv array")
        # Tool-image commands name paths inside the image, never host files.
        if base is not None and result.get("runtime") is None:
            result["command"] = command_argv(command, base)
    elif "command" in result and (
        not isinstance(result["command"], str) or not result["command"].strip()
    ):
        raise ValueError("native harness.command must name one executable")
    if "runtime" in result:
        if result["runtime"] is None:
            raise ValueError("harness.runtime must be an object when supplied")
        result["runtime"] = normalize_runtime(result["runtime"]).to_dict()
    if "driver_python" in result:
        if (name != "dsh" or not isinstance(result["driver_python"], str)
                or not result["driver_python"].strip()):
            raise ValueError("harness.driver_python is a nonempty DSH controller executable")
    if "intervention" in result:
        from .interventions import normalize_intervention
        result["intervention"] = normalize_intervention(result["intervention"], host=name, base=base)
    if require_version or name == "custom" or "runtime" in result or "version" in result:
        if not isinstance(result.get("version"), str) or not result["version"].strip():
            raise ValueError("Pin an explicit harness version for provenance")
    return result


def execution_images(environment):
    """Stable content identity for group checks; omit per-attempt resource names."""
    task = environment.get("task_image", {}).get("resolved_image_id")
    runtime = environment.get("harness_runtime", {}).get("resolved_image_id")
    if task or runtime:
        return {"task_image": task, "harness_runtime": runtime}
    return None


def record_environment(receipt, executor):
    """Retain resolved image provenance even when startup or cleanup fails."""
    environment = executor.metadata()
    receipt["environment"] = environment
    if "execution" in receipt:
        receipt["execution"]["environment"] = environment
    identity = execution_images(environment)
    if identity is not None:
        receipt["execution_images"] = identity


def command_argv(value, base):
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
        raise ValueError("Commands must be nonempty argv arrays")
    return [str((base / item).resolve()) if (base / item).is_file() else item for item in value]


def launch_spec(harness, config, session_id, workspace, root, prompt, *,
                model_base_url=None, model_api_key=None):
    from ..harnesses import ModelBinding, get_driver
    from .execution import builder_environment
    endpoint = (model_base_url or config["proxy_url"].rstrip("/") + "/v1").rstrip("/")
    proxy = endpoint[:-3] if endpoint.endswith("/v1") else endpoint
    key = model_api_key if model_api_key is not None else session_id
    env = builder_environment(pass_env=config.get("execution", {}).get("pass_env", ()))
    # Only the parent verifier/proxy can use these credentials.
    for secret_name in (config.get("api_key_env"), config.get("admin_key_env")):
        if secret_name:
            env.pop(secret_name, None)
    env.update(OPENAI_BASE_URL=endpoint, OPENAI_API_KEY=key,
               ANTHROPIC_BASE_URL=proxy, ANTHROPIC_API_KEY=key,
               ANTHROPIC_AUTH_TOKEN=key,
               SKILL_RSI_CAPTURE_URL=proxy, SKILL_RSI_CAPTURE_SESSION=session_id,
               SKILL_RSI_MODEL=config["model"], SKILL_RSI_WORKSPACE=str(workspace),
               SKILL_RSI_PROMPT_FILE=str(root / "prompt.txt"),
               SKILL_RSI_CALL_AUDIT=str(root / "call-audit.json"))
    for key in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
        env.pop(key, None)
    argv = get_driver(harness["name"]).command_line(
        prompt, options=harness, binding=ModelBinding(config["model"], endpoint),
    )
    return argv, env


def execute(argv, *, cwd, env, root, timeout, stdin=None):
    """Drain logs to files and stop the owned process group on timeout/cancellation."""
    started = time.monotonic()
    with (root / "stdout.log").open("wb") as stdout, (root / "stderr.log").open("wb") as stderr:
        with subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                              stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                              start_new_session=True) as process:
            try:
                process.communicate(input=stdin, timeout=timeout)
                status = "completed" if process.returncode == 0 else "failed"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                # Descendants must not continue generating after the parent exits
                # and we take the final capture snapshot.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    return {"status": status, "returncode": process.returncode,
            "wall_seconds": time.monotonic() - started}


def version(harness):
    if harness["name"] == "custom" or harness.get("runtime") is not None:
        # This is an operator-declared release label. The executor separately
        # records the actual image content ID; a host CLI is unrelated to it.
        return harness["version"]
    from ..harnesses import get_driver

    try:
        result = subprocess.run([harness.get("command") or get_driver(harness["name"]).command, "--version"],
                                capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def read_harness_result(root):
    """Read optional completion metadata, never model tokens, from a CLI footer."""
    path = root / "stdout.log"
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - 65536))
        lines = stream.read().splitlines()
    prefix = b"SKILL_RSI_HARNESS_RESULT "
    if not lines or not lines[-1].startswith(prefix):
        return None
    result = json.loads(lines[-1][len(prefix):])
    if (not isinstance(result, dict) or set(result) != {"schema", "finished", "info"}
            or result["schema"] != "skill-rsi.harness-result.v1"
            or type(result["finished"]) is not bool or not isinstance(result["info"], dict)):
        raise ValueError("Invalid harness completion result")
    json.dumps(result, allow_nan=False)
    return result
