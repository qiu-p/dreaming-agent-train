"""Native CLI construction, shared by managed desktop runs and training."""

import json
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ModelBinding:
    model: str
    base_url: str

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model binding requires a model name")
        if not isinstance(self.base_url, str) or not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Model binding requires an HTTP(S) endpoint")


class HarnessDriver(Protocol):
    name: str
    command: str | None

    def command_line(self, prompt, resume=None, options=None, *, binding=None) -> list[str]: ...


def _prompt(value, host):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{host} CLI capture requires a nonempty prompt")


class CodexDriver:
    name = "codex"
    command = "codex"

    def command_line(self, prompt, resume=None, options=None, *, binding=None):
        _prompt(prompt, "Codex")
        options = options or {}
        argv = [options.get("command") or self.command, "exec"]
        if options.get("profile"):
            argv += ["--profile", options["profile"]]
        if resume:
            argv.append("resume")
        argv += ["--json", "--skip-git-repo-check"]
        args = list(options.get("args", ()))
        if binding is None:
            if options.get("model"):
                argv += ["--model", options["model"]]
            argv += args
        else:
            # Keep the training binding after caller options. Account routing and
            # WebSocket fallback must not bypass the per-attempt capture session.
            argv += ["--sandbox", "workspace-write", *args, "--model", binding.model]
            overrides = {
                "model_provider": "skill_rsi_capture",
                "model_providers.skill_rsi_capture.name": "Skill RSI capture",
                "model_providers.skill_rsi_capture.base_url": binding.base_url.rstrip("/"),
                "model_providers.skill_rsi_capture.env_key": "OPENAI_API_KEY",
                "model_providers.skill_rsi_capture.wire_api": "responses",
                "model_providers.skill_rsi_capture.requires_openai_auth": False,
                "model_providers.skill_rsi_capture.supports_websockets": False,
                "approval_policy": "never",
            }
            for key, value in overrides.items():
                argv += ["-c", key + "=" + json.dumps(value)]
        return [*argv, "--", *([resume] if resume else []), prompt]


class ClaudeCodeDriver:
    name = "claude_code"
    command = "claude"

    def command_line(self, prompt, resume=None, options=None, *, binding=None):
        _prompt(prompt, "Claude Code")
        options = options or {}
        argv = [
            options.get("command") or self.command,
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if binding is None and options.get("model"):
            argv += ["--model", options["model"]]
        if resume:
            argv += ["--resume", resume]
        argv += list(options.get("args", ()))
        if binding is not None:
            argv += ["--model", binding.model]
        return [*argv, "--", prompt]


class CustomDriver:
    name = "custom"
    command = None

    def command_line(self, prompt, resume=None, options=None, *, binding=None):
        if resume is not None:
            raise ValueError("Custom drivers express resume in their own argv")
        options = options or {}
        argv = options.get("command")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
            raise ValueError("custom harness.command must be a nonempty argv array")
        return [*argv, *options.get("args", ())]


class DshDriver:
    name = "dsh"
    command = "dsh"

    def command_line(self, prompt, resume=None, options=None, *, binding=None):
        _prompt(prompt, "DSH")
        options = options or {}
        if binding is None:
            raise ValueError("The DSH rollout driver requires an explicit model binding")
        if resume is not None:
            raise ValueError("Training DSH episodes do not resume earlier episodes")
        intervention = options.get("intervention") or {}
        python = options.get("driver_python") or intervention.get("python") or "python3"
        # The SDK controller runs in the same task environment as the native CLI.
        # It is shared infrastructure, not another agent loop or memory policy.
        argv = [python, "-m", "skill_rsi.harnesses.dsh", "--command", options.get("command") or self.command]
        # Keep native arguments visible to the executor's path/URL mapper rather
        # than hiding public workspace paths inside a JSON string.
        argv.extend("--native-arg=" + arg for arg in options.get("args", ()))
        return [*argv, "--", prompt]


_DRIVERS = {
    driver.name: driver for driver in (CodexDriver(), ClaudeCodeDriver(), CustomDriver(), DshDriver())
}


def known_harnesses():
    return tuple(_DRIVERS)


def get_driver(name) -> HarnessDriver:
    try:
        return _DRIVERS[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unsupported rollout harness: {name}") from None
