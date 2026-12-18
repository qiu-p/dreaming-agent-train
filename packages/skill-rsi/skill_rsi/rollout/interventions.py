"""Opt-in episode interventions, independently versioned from tasks and harnesses.

Ordinary rollout configuration does not import this module. Component artifacts
are frozen before execution; model credentials are bound through environment
variables by the caller and never written into the intervention plan.
"""

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

SCHEMA = "skill-rsi.intervention.v1"
_HOSTS = frozenset({"codex", "claude_code", "dsh"})
_SETUP_KEYS = frozenset({"mcp_paths", "checkpoint_paths", "constraints", "profile"})


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("intervention setup paths must be relative POSIX paths")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value:
        raise ValueError("intervention setup paths must stay in the public workspace")
    return value


def _check_credentials(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in {"api_key", "api_token", "access_token", "password", "secret", "token"}:
                if child not in (None, ""):
                    raise ValueError("Use environment-variable names, never inline intervention credentials")
            _check_credentials(child)
    elif isinstance(value, list):
        for child in value:
            _check_credentials(child)


def normalize_intervention(value, *, host=None, base=None):
    if not isinstance(value, dict) or value.get("kind") != "skill_rsi":
        raise ValueError("intervention must be an object with kind=skill_rsi")
    allowed = {
        "kind",
        "host",
        "extensions",
        "required_capabilities",
        "python",
        "setup",
        "train_target",
        "solver",
        "policy_model",
        "host_command",
        "delivery_requirement",
    }
    if set(value) - allowed:
        raise ValueError("Unknown intervention settings")
    result = deepcopy(value)
    selected = result.get("host", host)
    if selected not in _HOSTS:
        raise ValueError("Skill_RSI intervention requires a codex, claude_code or dsh host adapter")
    if host in _HOSTS and host != selected:
        raise ValueError("Intervention host must match the selected harness")
    result["host"] = selected
    if "host_command" in result and (
        not isinstance(result["host_command"], str)
        or not result["host_command"]
        or "\x00" in result["host_command"]
    ):
        raise ValueError("intervention.host_command must name one native executable")
    result.setdefault("python", "python")
    if not isinstance(result["python"], str) or not result["python"] or "\x00" in result["python"]:
        raise ValueError("intervention.python must name one executable")
    required = result.setdefault("required_capabilities", [])
    if not isinstance(required, list) or not all(isinstance(cap, str) and cap for cap in required):
        raise ValueError("required_capabilities must be a string array")
    result["required_capabilities"] = sorted(set(required))
    extensions = result.get("extensions")
    if not isinstance(extensions, list) or not extensions:
        raise ValueError("Skill_RSI intervention requires nonempty extensions")
    from ..components.archive import read_component

    normalized, model_extensions = [], []
    for item in extensions:
        item = {"source": item} if isinstance(item, str) else deepcopy(item)
        if not isinstance(item, dict) or set(item) - {"source", "mode", "options", "artifact_digest"}:
            raise ValueError("Each extension accepts source, mode, options and artifact_digest")
        source = item.get("source")
        if not isinstance(source, str) or not source or "\x00" in source:
            raise ValueError("extension.source must name an explicit builtin, directory or ZIP")
        if not source.startswith("builtin:"):
            path = Path(source).expanduser()
            if not path.is_absolute():
                if base is None:
                    raise ValueError(
                        "Extension paths must be absolute or resolved against a config directory"
                    )
                path = Path(base) / path
            item["source"] = str(path.resolve())
        item.setdefault("mode", "apply")
        item.setdefault("options", {})
        if item["mode"] not in {"shadow", "suggest", "apply"} or not isinstance(item["options"], dict):
            raise ValueError("Extension mode must be shadow, suggest or apply; options must be an object")
        if "artifact_digest" in item and not re.fullmatch(r"[a-f0-9]{64}", str(item["artifact_digest"])):
            raise ValueError("extension.artifact_digest must be a SHA256 digest")
        manifest, _ = read_component(item["source"])
        digest = manifest["artifact_digest"]
        if item.get("artifact_digest", digest) != digest:
            raise ValueError("Extension artifact differs from its pinned digest")
        item["artifact_digest"] = digest
        if manifest.get("engine") == "model":
            model_extensions.append(item)
        normalized.append(item)
    result["extensions"] = normalized
    setup = result.setdefault("setup", {})
    if not isinstance(setup, dict) or set(setup) - _SETUP_KEYS:
        raise ValueError("Unknown intervention setup settings")
    for key in ("mcp_paths", "checkpoint_paths"):
        if key in setup:
            if not isinstance(setup[key], list):
                raise ValueError(f"setup.{key} must be an array")
            for path in setup[key]:
                _relative(path)
    if "profile" in setup and (not isinstance(setup["profile"], str) or not setup["profile"]):
        raise ValueError("setup.profile must be a nonempty profile name")
    if "constraints" in setup:
        if not isinstance(setup["constraints"], list):
            raise ValueError("setup.constraints must be an array")
        for constraint in setup["constraints"]:
            if not isinstance(constraint, dict):
                raise ValueError("A constraint must be an object")
            _relative(constraint.get("source_path"))
            if not all(isinstance(constraint.get(key), str) and constraint[key].strip()
                       for key in ("object_id", "field")):
                raise ValueError("An intervention constraint requires object_id and field")
            pointer = constraint.get("pointer")
            if pointer is not None and (not isinstance(pointer, str) or (pointer and not pointer.startswith("/"))):
                raise ValueError("constraint.pointer must be a JSON Pointer")
            targets = constraint.get("target_paths", [])
            if not isinstance(targets, list):
                raise ValueError("constraint.target_paths must be an array")
            for path in targets:
                _relative(path)
    target = result.setdefault("train_target", "task_agent")
    if target not in {"task_agent", "memory_policy"}:
        raise ValueError("intervention.train_target must be task_agent or memory_policy")
    result.setdefault("delivery_requirement", "confirmed" if target == "memory_policy" else "submitted")
    if result["delivery_requirement"] not in {"submitted", "confirmed"}:
        raise ValueError("delivery_requirement must be submitted or confirmed")
    if target == "memory_policy":
        solver = result.get("solver")
        if not isinstance(solver, dict) or set(solver) - {"base_url", "model", "api_key_env"}:
            raise ValueError("memory_policy requires solver base_url, model and optional api_key_env")
        endpoint = solver.get("base_url")
        parsed = urlsplit(endpoint if isinstance(endpoint, str) else "")
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("solver.base_url must be an HTTP base URL without credentials/query/fragment")
        if not isinstance(solver.get("model"), str) or not solver["model"]:
            raise ValueError("solver.model must name the fixed solver model")
        if "api_key_env" in solver and not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", str(solver["api_key_env"])
        ):
            raise ValueError("solver.api_key_env must name an environment variable")
        if not model_extensions:
            raise ValueError("memory_policy requires at least one engine=model extension")
        if any(item["mode"] != "apply" for item in model_extensions):
            raise ValueError("memory_policy model extensions must use apply mode")
        if "policy_model" in result:
            raise ValueError("memory_policy binds its model through the training Gateway")
    elif "solver" in result:
        raise ValueError("solver is only valid for train_target=memory_policy")
    elif model_extensions:
        policy = result.get("policy_model")
        if not isinstance(policy, dict) or set(policy) - {"base_url", "model", "api_key_env"}:
            raise ValueError("task_agent with model extensions requires a fixed policy_model")
        parsed = urlsplit(policy.get("base_url") if isinstance(policy.get("base_url"), str) else "")
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "policy_model.base_url must be an HTTP base URL without credentials/query/fragment"
            )
        if not isinstance(policy.get("model"), str) or not policy["model"]:
            raise ValueError("policy_model.model must name the fixed policy model")
        if "api_key_env" in policy and not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", str(policy["api_key_env"])
        ):
            raise ValueError("policy_model.api_key_env must name an environment variable")
    elif "policy_model" in result:
        raise ValueError("policy_model requires an engine=model extension")
    _check_credentials(result)
    _canonical(result)
    return result


def prepare_intervention(config, *, root):
    """Freeze public extension bytes in a dedicated episode control directory."""
    from ..components.archive import read_component

    config = normalize_intervention(config)
    control = Path(root).resolve() / "intervention-control"
    control.mkdir(mode=0o700, parents=True, exist_ok=False)
    staged = deepcopy(config)
    entries, records, seen = [], [], set()
    for index, extension in enumerate(config["extensions"]):
        manifest, files = read_component(extension["source"])
        digest = manifest["artifact_digest"]
        if extension.get("artifact_digest", digest) != digest:
            raise ValueError("Extension artifact differs from its pinned digest")
        if manifest["component_id"] in seen:
            raise ValueError("Select one release per extension component")
        seen.add(manifest["component_id"])
        name = f"extensions/{index:04d}"
        directory = control / name
        directory.mkdir(mode=0o700, parents=True)
        for filename, raw in {**files, "manifest.json": _canonical(manifest)}.items():
            destination = directory / filename
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            destination.write_bytes(raw)
        entries.append({**extension, "source": name, "artifact_digest": digest})
        records.append(
            {key: manifest[key] for key in ("component_id", "version", "form", "artifact_digest")}
            | {
                "mode": extension["mode"],
                "options": deepcopy(extension["options"]),
            }
        )
    staged["extensions"] = entries
    identity = {
        key: deepcopy(config[key])
        for key in ("kind", "host", "required_capabilities", "setup", "train_target", "delivery_requirement")
    }
    identity["extensions"] = records
    for key in ("solver", "policy_model", "host_command"):
        if key in config:
            identity[key] = deepcopy(config[key])
    identity["sha256"] = hashlib.sha256(_canonical(identity)).hexdigest()
    staged["identity"] = identity
    return {"config": staged, "control_dir": str(control), "identity": identity}


def read_intervention_receipt(path, expected_identity):
    """Successful process exit is insufficient without host-confirmed activation."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Missing or oversized intervention receipt")
    receipt = json.loads(path.read_text())
    expected = expected_identity.get("sha256") if isinstance(expected_identity, dict) else expected_identity
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError("Invalid intervention receipt schema")
    if receipt.get("intervention_sha256") != expected:
        raise ValueError("Intervention receipt identity differs from the selected policy")
    if receipt.get("status") != "completed" or not receipt.get("loaded") or not receipt.get("verified"):
        raise ValueError("Skill_RSI intervention did not complete with verified host callbacks")
    if receipt.get("cleanup_status") != "completed":
        raise ValueError("Intervention project configuration was not restored")
    return receipt
