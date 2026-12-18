"""Run a selected Skill_RSI intervention inside one isolated episode.

The outer executor owns the task process/container and timeout. This entry point
owns only optional host registration, episode-local state and its evidence.
It invokes the supplied common HarnessDriver argv without replacing its loop.
"""

import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

from .interventions import SCHEMA

_SETTINGS = {
    "codex": (".codex/hooks.json", ".codex/config.toml"),
    "claude_code": (".claude/settings.local.json", ".mcp.json"),
    "dsh": (),
}


def _write(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def _settings_snapshot(workspace, host):
    names = (*_SETTINGS[host], ".skill-rsi-install.lock")
    before, directories = {}, set()
    for name in names:
        path = workspace / name
        for parent in (path, *path.parents):
            if parent == workspace.parent:
                break
            if parent.is_symlink():
                raise ValueError("Episode host settings must not contain symlinks")
        if path.exists() and not path.is_file():
            raise ValueError("Episode host setting must be an ordinary file")
        before[name] = (path.read_bytes(), path.stat().st_mode & 0o777) if path.exists() else None
        if not path.parent.exists():
            directories.add(path.parent)
    return before, directories


def _restore(workspace, before, directories):
    for name, original in before.items():
        path = workspace / name
        # An agent can edit its public workspace. Never follow its replacement
        # links when restoring framework-owned configuration.
        if any(
            parent.is_symlink()
            for parent in (path, *path.parents)
            if parent != workspace.parent and parent.is_relative_to(workspace)
        ):
            raise ValueError("Host settings were replaced with a symbolic link")
        if original is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(original[0])
            path.chmod(original[1])
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()


def _extension_sources(config, control):
    from ..components.archive import read_component

    selected, manifests = [], []
    for extension in config["extensions"]:
        source = (control / extension["source"]).resolve(strict=True)
        if not source.is_relative_to(control) or source.is_symlink():
            raise ValueError("Frozen extension source is outside episode control directory")
        manifest, _ = read_component(source)
        if manifest["artifact_digest"] != extension["artifact_digest"]:
            raise ValueError("Frozen extension changed before activation")
        selected.append({key: extension[key] for key in ("mode", "options")} | {"source": str(source)})
        manifests.append(manifest)
    return selected, manifests


def _delivery(decision):
    """Distinguish a local return from evidence about the next solver request."""
    receipts = [
        item for item in decision.get("receipts", [])
        if item.get("stage") in {"delivered", "outcome"}
        and item.get("status") in {"applied", "delivered", "completed", "succeeded"}
    ]
    visible = any(
        item.get("model_input_visibility") in {
            "confirmed", "confirmed_in_solver_request"
        } and item.get("receipt_ref")
        for item in receipts
    )
    return bool(receipts), visible


def _evidence(adapter, runtime, workspace, state, config):
    report = adapter.probe(workspace, state)
    bindings = [binding.to_dict() for binding in runtime.bindings(adapter.name)]
    decisions = [decision.to_dict() for decision in runtime.decisions(adapter.name)]
    selected = {entry["component_id"]: entry for entry in config["identity"]["extensions"]}
    effective = {
        item["component_id"]: item
        for item in bindings
        if item.get("effective_boundary_ref") is not None and not item.get("activation_error")
    }
    problems = []
    if not report.get("loaded"):
        problems.append("no_native_callback")
    missing = set(config["required_capabilities"]) - set(report.get("capabilities", []))
    if missing:
        problems.append("missing_observed_capabilities:" + ",".join(sorted(missing)))
    for component, record in selected.items():
        actual = effective.get(component)
        if actual is None or actual.get("artifact_digest") != record["artifact_digest"]:
            problems.append("extension_not_activated:" + component)
    failures = (
        "policy_fallback:",
        "model_policy_error:",
        "model_policy_stale",
        "invalid_policy_reason",
        "decision_time_budget_exceeded",
        "input_budget_exceeded",
        "action_boundary_capability_missing",
        "host_capabilities_changed",
        "binding_digest_mismatch",
    )
    applied = visible_count = 0
    for decision in decisions:
        if str(decision.get("reason", "")).startswith(failures):
            problems.append("policy_decision_failed:" + str(decision.get("decision_id")))
        if decision.get("status") == "model_pending":
            problems.append("policy_decision_pending:" + str(decision.get("decision_id")))
        action = decision.get("proposed_action")
        confirmed, visible = _delivery(decision)
        if action is not None and decision.get("mode") == "apply":
            applied += 1
            visible_count += int(visible)
        if decision.get("mode") == "shadow" and confirmed:
            problems.append("shadow_action_delivered:" + str(decision.get("decision_id")))
        if (
            action is not None
            and decision.get("mode") == "apply"
            and decision.get("status")
            in {"failed", "skipped", "unknown", "pending", "queued", "model_pending"}
        ):
            problems.append("policy_delivery_failed:" + str(decision.get("decision_id")))
        if (
            action is not None
            and decision.get("mode") == "apply"
            and config["delivery_requirement"] == "confirmed"
        ):
            if not confirmed:
                problems.append("policy_delivery_unconfirmed:" + str(decision.get("decision_id")))
            elif config["train_target"] == "memory_policy" and not visible:
                problems.append("model_input_visibility_unverified:" + str(decision.get("decision_id")))
    calls = [
        decision.get("costs", {}).get("model_call")
        for decision in decisions
        if decision.get("costs", {}).get("model_call")
    ]
    if any(call.get("status") != "completed" for call in calls):
        problems.append("incomplete_memory_policy_model_call")
    if config["train_target"] == "memory_policy" and not calls:
        problems.append("no_memory_policy_model_calls")
    return {
        "loaded": bool(report.get("loaded")),
        "verified": not problems,
        "observed_capabilities": report.get("capabilities", []),
        "observed_nodes": report.get("nodes", {}),
        "bindings": bindings,
        "decisions": decisions,
        "model_calls": calls,
        "problems": problems,
        "delivery_requirement": config["delivery_requirement"],
        "model_input_visibility": "confirmed" if applied and applied == visible_count else "unknown",
        "model_input_confirmations": visible_count,
    }


def run_episode(plan, *, control, workspace, output):
    from ..adapters.registry import get_adapter
    from ..pipelines.setup import setup
    from ..runtime import Runtime

    control, workspace, output = (
        Path(control).resolve(strict=True),
        Path(workspace).resolve(strict=True),
        Path(output),
    )
    if (
        not control.is_dir()
        or not workspace.is_dir()
        or control == workspace
        or control.is_relative_to(workspace)
    ):
        raise ValueError("Intervention control and public workspace must be separate directories")
    config = plan["intervention"]
    host = config["host"]
    adapter = get_adapter(host)
    argv = plan["argv"]
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(item, str) and item and "\x00" not in item for item in argv)
    ):
        raise ValueError("Episode plan requires nonempty command argv")
    state, home = control / "state", control / "home"
    state.mkdir(mode=0o700, exist_ok=False)
    home.mkdir(mode=0o700, exist_ok=True)
    # All adapter probing, registration, callbacks and the CLI see this same
    # temporary HOME. The bootstrap process is never the user's interactive CLI.
    os.environ.update(
        HOME=str(home),
        SKILL_RSI_INTERVENTION_STATE_DIR=str(state),
        SKILL_RSI_HARNESS_OUTPUT_DIR=str(control / "native"),
    )
    receipt = {
        "schema": SCHEMA,
        "intervention_sha256": config["identity"]["sha256"],
        "host": host,
        "train_target": config["train_target"],
        "extensions": config["identity"]["extensions"],
        "status": "started",
        "loaded": False,
        "verified": False,
        "cleanup_status": "pending",
    }
    _write(output, receipt)
    original, directories = _settings_snapshot(workspace, host)
    runtime = Runtime(workspace, state_dir=state)
    registered = False
    process = None
    previous_handlers = {}
    try:
        selected, manifests = _extension_sources(config, control)
        declared = adapter.capabilities({"nodes": adapter.nodes})
        missing = set(config["required_capabilities"]) - set(declared.get("capabilities", []))
        if missing:
            raise ValueError("Host does not declare required capabilities: " + ",".join(sorted(missing)))
        model_budgets = [
            manifest.get("budget", {}).get("max_decision_ms", 250)
            for manifest in manifests
            if manifest.get("engine") == "model"
        ]
        options = {
            **config.get("setup", {}),
            "observe": True,
            "command": plan.get("host_command") or config.get("host_command") or argv[0],
        }
        if model_budgets:
            options["hook_timeout_seconds"] = math.ceil(sum(model_budgets) / 1000) + 5
            if options["hook_timeout_seconds"] > 3600:
                raise ValueError("Combined model decision budget exceeds the episode hook limit")
        registration = setup(
            adapter, workspace, state, options=options, extensions=selected, base=control, reconcile=True
        )
        registered = True
        receipt["registration_id"] = registration["registration_id"]
        receipt["adapter_version"] = registration["adapter_version"]
        _write(output, receipt)

        def interrupt(signum, _frame):
            if process is not None and process.poll() is None:
                process.terminate()
            raise InterruptedError(f"episode signal {signum}")

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, interrupt)
        # Keep the child in the bootstrap's process group: the outer executor
        # owns and kills that group (or the complete Docker container) on timeout.
        process = subprocess.Popen(argv, cwd=workspace, env=dict(os.environ), stdin=subprocess.DEVNULL)
        receipt["returncode"] = process.wait()
        receipt.update(_evidence(adapter, runtime, workspace, state, config))
        receipt["status"] = "completed" if receipt["returncode"] == 0 and receipt["verified"] else "failed"
    except BaseException as error:
        receipt.update(status="failed", error_type=type(error).__name__, error=str(error))
        try:
            receipt.update(_evidence(adapter, runtime, workspace, state, config))
        except Exception as evidence_error:
            receipt["evidence_error"] = type(evidence_error).__name__
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        try:
            if registered:
                adapter.detach(workspace, state)
        except Exception as error:
            receipt.update(status="failed", cleanup_error=type(error).__name__)
        try:
            _restore(workspace, original, directories)
            receipt["cleanup_status"] = "completed" if "cleanup_error" not in receipt else "failed"
        except Exception as error:
            receipt.update(status="failed", cleanup_status="failed", cleanup_error=type(error).__name__)
        _write(output, receipt)
    return 0 if receipt["status"] == "completed" else 1


def main(argv=None):
    if argv not in (None, []):
        raise ValueError("Episode bootstrap accepts its plan on stdin")
    raw = sys.stdin.buffer.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Episode plan exceeds the input budget")
    plan = json.loads(raw)
    return run_episode(
        plan,
        control=os.environ["SKILL_RSI_CONTROL_DIR"],
        workspace=os.environ["SKILL_RSI_WORKSPACE"],
        output=os.environ["SKILL_RSI_INTERVENTION_OUTPUT"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
