"""Compose a common harness with an optional, episode-scoped intervention.

Ordinary harnesses take the original direct execution path. The bootstrap is
used only for explicit interventions or the packaged DSH SDK transport.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .execution import LaunchSpec
from .harness import launch_spec

_BOOTSTRAP = r"""import json
import os
from pathlib import Path
import subprocess
import sys

control = Path(__file__).resolve().parent
vendor = str(control / "vendor")
sys.path.insert(0, vendor)
prior_path = os.environ.get("PYTHONPATH")
os.environ["PYTHONPATH"] = vendor + (os.pathsep + prior_path if prior_path else "")
os.environ["SKILL_RSI_CONTROL_DIR"] = str(control)
if "--plain" in sys.argv:
    plan = json.load(sys.stdin)
    home = control / "home"
    home.mkdir(mode=0o700, exist_ok=True)
    os.environ["HOME"] = str(home)
    os.environ["SKILL_RSI_HARNESS_OUTPUT_DIR"] = str(control / "native")
    raise SystemExit(subprocess.run(plan["argv"], check=False).returncode)
from skill_rsi.rollout.episode import main
raise SystemExit(main())
"""


def _fixed_model(value):
    name = value.get("api_key_env")
    key = os.environ.get(name) if name else "unused-fixed-model-key"
    if name and not key:
        raise ValueError(f"Required fixed model credential environment variable is unset: {name}")
    return value["base_url"].rstrip("/"), value["model"], key


def _same_training_route(fixed_url, train_url, executor):
    def route(url):
        parsed = urlsplit(executor.map_arguments([url])[0])
        host = parsed.hostname
        if host in {"localhost", "127.0.0.1", "::1"}:
            host = "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return (parsed.scheme, host, port), parsed.path.rstrip("/")

    fixed_origin, fixed_path = route(fixed_url)
    train_origin, train_path = route(train_url)
    return fixed_origin == train_origin and (
        fixed_path == train_path or fixed_path.startswith(train_path + "/")
    )


def _framework_bundle(control):
    package = Path(__file__).resolve().parents[1]
    manifest = []
    for source in sorted(package.rglob("*")):
        if (
            any(part.startswith(".") or part == "__pycache__" for part in source.relative_to(package).parts)
            or source.suffix == ".pyc"
        ):
            continue
        if source.is_symlink():
            raise ValueError("Framework control bundle cannot contain symbolic links")
        if not source.is_file():
            continue
        relative = source.relative_to(package).as_posix()
        payload = source.read_bytes()
        target = control / "vendor" / "skill_rsi" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        manifest.append([relative, hashlib.sha256(payload).hexdigest()])
    raw = json.dumps(manifest, separators=(",", ":")).encode()
    (control / "framework-manifest.json").write_bytes(raw)
    (control / "entry.py").write_text(_BOOTSTRAP, encoding="utf-8")
    return hashlib.sha256(raw).hexdigest()


def prepare_episode_launch(
    harness,
    config,
    session_id,
    workspace,
    root,
    prompt,
    *,
    executor,
    timeout,
    model_base_url=None,
    model_api_key=None,
    task_tools=None,
    rollout_seed=None,
):
    """Return (LaunchSpec, optional intervention identity), without starting it."""
    root, workspace = Path(root).resolve(), Path(workspace).resolve()
    intervention = harness.get("intervention")
    target = intervention.get("train_target", "task_agent") if intervention else "task_agent"
    train_url = (model_base_url or config["proxy_url"].rstrip("/") + "/v1").rstrip("/")
    train_key = model_api_key if model_api_key is not None else session_id
    launch_config = config
    actor_url, actor_key = model_base_url, model_api_key
    policy_binding = None
    if target == "memory_policy":
        actor_url, actor_model, actor_key = _fixed_model(intervention["solver"])
        if _same_training_route(actor_url, train_url, executor):
            raise ValueError("Fixed solver must not use the training Gateway session")
        launch_config = {**config, "model": actor_model}
        policy_binding = (train_url, config["model"], train_key)
    elif intervention and intervention.get("policy_model"):
        policy_binding = _fixed_model(intervention["policy_model"])
        if _same_training_route(policy_binding[0], train_url, executor):
            raise ValueError("Fixed memory policy must not use the task-agent training Gateway session")
    argv, env = launch_spec(
        harness,
        launch_config,
        session_id,
        workspace,
        root,
        prompt,
        model_base_url=actor_url,
        model_api_key=actor_key,
    )
    if bool(harness.get("task_tools")) != (task_tools is not None):
        raise ValueError("Harness and frozen suite disagree about structured task tools")
    if task_tools is not None:
        from .tools import fingerprint

        if config["execution"]["kind"] != "docker" or config["execution"].get("pass_env"):
            raise ValueError("Task tools must run in an isolated Docker execution environment")
        spec = task_tools["manifest"]
        env["SKILL_RSI_TASK_TOOLS"] = spec["provider"]
        env["SKILL_RSI_TASK_TOOLS_SHA256"] = fingerprint(spec)
        if rollout_seed is not None:
            if type(rollout_seed) is not int or not 0 <= rollout_seed < 2**31 - 1:
                raise ValueError("Invalid evaluation seed")
            env["SKILL_RSI_ROLLOUT_SEED"] = str(rollout_seed)
        compaction = dict(harness.get("compaction", {}))
        for name, url in (("SKILL_RSI_TOOL_BASE_URL", task_tools.get("base_url")),
                          ("SKILL_RSI_COMPACTION_BASE_URL", compaction.pop("base_url", None))):
            if url:
                if _same_training_route(url, train_url, executor):
                    raise ValueError("Fixed task models cannot use the training Gateway session")
                env[name] = url
        if compaction:
            env["SKILL_RSI_COMPACTION"] = json.dumps(compaction, allow_nan=False)
    if not intervention and harness["name"] != "dsh":
        return LaunchSpec(argv, env, workspace, timeout=timeout, logroot=root), None
    if policy_binding:
        env.update(
            SKILL_RSI_POLICY_BASE_URL=policy_binding[0],
            SKILL_RSI_POLICY_MODEL=policy_binding[1],
            SKILL_RSI_POLICY_API_KEY=policy_binding[2],
        )
    control = root / "intervention-control"
    identity = None
    plan = {"argv": executor.map_arguments(argv)}
    if intervention:
        from .interventions import prepare_intervention

        prepared = prepare_intervention(intervention, root=root)
        control = Path(prepared["control_dir"])
        plan["intervention"] = prepared["config"]
        host = intervention.get("host", harness["name"])
        command = intervention.get("host_command")
        if command is None and isinstance(harness.get("command"), str):
            command = harness["command"]
        if command is None:
            command = "claude" if host == "claude_code" else host
        plan["host_command"] = executor.map_arguments([command])[0]
        identity = dict(prepared["identity"])
    control.mkdir(parents=True, exist_ok=True, mode=0o700)
    framework_sha256 = _framework_bundle(control)
    if identity is not None:
        identity["framework_sha256"] = framework_sha256
    env.update(
        SKILL_RSI_CONTROL_DIR=str(control),
        SKILL_RSI_INTERVENTION_OUTPUT=str(root / "intervention.json"),
        SKILL_RSI_TRAIN_TARGET=target,
    )
    python = (intervention or {}).get("python", harness.get("driver_python", "python3"))
    wrapper = [python, str(control / "entry.py")]
    if not intervention:
        wrapper.append("--plain")
    return LaunchSpec(
        wrapper,
        env,
        workspace,
        stdin=json.dumps(plan).encode(),
        timeout=timeout,
        logroot=root,
        control_dir=control,
    ), identity


def collect_intervention(root, identity):
    if identity is None:
        return None
    from .interventions import read_intervention_receipt

    expected = {key: value for key, value in identity.items() if key != "framework_sha256"}
    return read_intervention_receipt(Path(root) / "intervention.json", expected)
