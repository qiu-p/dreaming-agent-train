"""Freeze existing benchmark plugins into reusable public rollout tasks.

The suite manifest is a host-side control file. Only its public task directories
are copied to actors; private evaluator references never enter their mounts.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os

from ..benchmarks.files import copy_public, files
from ..benchmarks.local import Task
from ..benchmarks.registry import create_benchmark
from ..evidence.io import digest, encode, identifier, inside, read_json, write_json
from .contract import finite
from .execution import normalize_environment
from .harness import command_argv, execute

SUITE_SCHEMA = "skill-rsi.rollout-suite.v1"


def normalize_outcome(value):
    """Accept continuous rollout rewards and preserve legacy binary evaluators."""
    if not isinstance(value, dict):
        raise ValueError("Suite evaluator must return an object")
    if "reward" in value and "score" in value:
        raise ValueError("Ambiguous evaluator result: use reward or legacy score")
    reward = value.get("reward", value.get("score"))
    if not finite(reward):
        raise ValueError("Suite evaluator has no finite reward; this is not a policy score of zero")
    if value.get("status", "completed") not in {"completed", "ok"}:
        raise ValueError("Suite evaluation did not complete")
    metrics = value.get("metrics", value.get("details", {}))
    if not isinstance(metrics, dict):
        raise ValueError("Evaluation metrics must be an object")
    encode(metrics)  # Reject NaN and non-JSON plugin output before publication.
    return {"reward": reward, "status": "completed", "metrics": metrics}


def _verifier_config(verifier, base, *, timeout_error="verifier timeout must be positive"):
    if verifier is None:
        return None
    if not isinstance(verifier, dict) or set(verifier) - {"argv", "timeout_seconds"}:
        raise ValueError("verifier requires argv and optional timeout_seconds")
    result = deepcopy(verifier)
    result["argv"] = command_argv(result["argv"], base)
    timeout = result.setdefault("timeout_seconds", 120)
    if not finite(timeout) or timeout <= 0:
        raise ValueError(timeout_error)
    return result


def _configuration(suite, definition, verifier):
    if not callable(getattr(suite, "configuration", None)):
        raise ValueError("Rollout suite plugins must provide configuration() with input/verifier revisions")
    result = {"definition": definition, "suite": suite.configuration(), "verifier": verifier}
    if verifier:
        result["verifier_files"] = {
            item: digest(Path(item).read_bytes()) for item in verifier["argv"] if Path(item).is_file()
        }
    return digest(encode(result))


def _task_tools(suite, task):
    # Optional benchmark capability. Existing plugins and CLI suites have no
    # extra fields, so their historical revision hashes remain valid.
    factory = getattr(suite, "task_tools", None)
    return factory(task) if factory is not None else None


def freeze_suite(definition, base, directory, *, verifier=None, execution=None):
    """Prepare each task once, then freeze its files and execution specification."""
    base, directory = Path(base).resolve(), Path(directory).resolve()
    if not isinstance(definition, dict):
        raise ValueError("benchmark must be a plugin configuration object")
    definition = deepcopy(definition)
    suite = create_benchmark(definition, base)
    verifier = _verifier_config(verifier, base)
    source_digest = _configuration(suite, definition, verifier)
    tasks = list(suite.tasks())
    if not tasks or len({task.id for task in tasks}) != len(tasks):
        raise ValueError("Suite must provide nonempty, unique tasks")
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    rows = []
    for task in tasks:
        identifier(task.id)
        if not isinstance(task.instruction, str) or not task.instruction.strip():
            raise ValueError("Task instruction must be nonempty")
        relative = f"public/{task.id}"
        workspace = directory / relative
        workspace.parent.mkdir(exist_ok=True)
        environment = suite.prepare(task, workspace)
        spec = normalize_environment(environment, execution)
        inventory = files(workspace)
        row = {"id": task.id, "instruction": task.instruction, "public_dir": relative,
               "input_sha256": digest(encode(inventory)), "execution": spec.to_dict()}
        tools = _task_tools(suite, task)
        if tools is not None:
            if spec.kind != "docker" or spec.pass_env:
                raise ValueError("Structured task tools require Docker without pass_env")
            row["task_tools"] = tools
        row["revision"] = digest(encode(row))
        rows.append(row)
    if source_digest != _configuration(suite, definition, verifier):
        raise ValueError("Suite source changed while preparing frozen inputs")
    manifest = {"schema": SUITE_SCHEMA, "definition": definition, "base": str(base),
                "verifier": verifier, "source_sha256": source_digest, "tasks": rows}
    manifest["sha256"] = digest(encode(manifest))
    path = directory / "suite.json"
    write_json(path, manifest)
    return path


class FrozenSuite:
    def __init__(self, manifest):
        self.manifest_path = Path(manifest).resolve(strict=True)
        self.document = read_json(self.manifest_path)
        if self.document.get("schema") != SUITE_SCHEMA:
            raise ValueError("Unsupported frozen suite schema")
        payload = {key: value for key, value in self.document.items() if key != "sha256"}
        self.digest = digest(encode(payload))
        if self.digest != self.document.get("sha256"):
            raise ValueError("Frozen suite manifest digest differs")
        self.base = Path(self.document["base"])
        self.suite = create_benchmark(self.document["definition"], self.base)
        self._original = {task.id: task for task in self.suite.tasks()}
        self._rows = {row["id"]: row for row in self.document["tasks"]}
        if not self._rows or len(self._rows) != len(self.document["tasks"]):
            raise ValueError("Frozen suite contains duplicate or missing tasks")
        if set(self._rows) != set(self._original):
            raise ValueError("Suite task identities changed since freezing")
        for key, row in self._rows.items():
            if row.get("task_tools") != _task_tools(self.suite, self._original[key]):
                raise ValueError("Task tools changed since freezing")
        self._check_source()

    def _check_source(self):
        actual = _configuration(self.suite, self.document["definition"], self.document["verifier"])
        if actual != self.document["source_sha256"]:
            raise ValueError("Suite input or private verifier revision changed since freezing")

    def task_record(self, task_id):
        return deepcopy(self._rows[identifier(task_id)])

    def tasks(self):
        return [Task(row["id"], row["instruction"], inside(self.manifest_path.parent, row["public_dir"]))
                for row in self._rows.values()]

    def prepare(self, task, workspace):
        row = self._rows[task.id]
        validate = getattr(self.suite, "validate_frozen_task", None)
        if validate is not None:
            validate(task.id, row["input_sha256"])
        source = inside(self.manifest_path.parent, row["public_dir"])
        if digest(encode(files(source))) != row["input_sha256"]:
            raise ValueError("Frozen public input digest differs")
        copy_public(source, Path(workspace))
        if digest(encode(files(workspace))) != row["input_sha256"]:
            raise ValueError("Copied public input digest differs from frozen inputs")
        return normalize_environment(row["execution"])

    def evaluate(self, task, workspace, execution, *, root):
        self._check_source()
        root = Path(root)
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        verifier = self.document["verifier"]
        if verifier:
            request = {"task_id": task.id, "workspace": str(Path(workspace).resolve())}
            outcome = execute(verifier["argv"], cwd=self.base, env=dict(os.environ), root=root,
                              timeout=verifier["timeout_seconds"], stdin=encode(request))
            if outcome["status"] != "completed":
                raise ValueError("Verifier failed; the reward is unknown, not zero")
            result = read_json(root / "stdout.log")
        else:
            result = self.suite.evaluate(self._original[task.id], Path(workspace), execution)
        normalized = normalize_outcome(result)
        write_json(root / "score.json", normalized)
        return normalized


def load_frozen_suite(manifest):
    return FrozenSuite(manifest)
