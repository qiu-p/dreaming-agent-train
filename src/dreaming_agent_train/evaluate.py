"""Resumeable fixed-endpoint evaluation through the real Uni-Agent task runner.

This path reports episode outcomes only. It does not run the training Gateway
and consequently makes no claims about sampled tokens or behavior logprobs.
"""

from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import math
import os
import re
import time
from pathlib import Path
from threading import BoundedSemaphore
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

from .data import fingerprint
from .data.models import canonical_json, reject_credentials
from .evaluation import paired_seed, validate_paired_row


def _read_plan(path: Path) -> list[dict]:
    rows = []
    cells = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            reject_credentials(row)
            task = row.get("tools_kwargs", {}).get("task", {})
            provenance = task.get("metadata", {}).get("dreaming", {})
            cell = provenance.get("cell_id")
            if (
                not isinstance(row.get("raw_prompt"), list)
                or not task.get("name")
                or provenance.get("split") != "eval"
                or not isinstance(cell, str)
                or not cell
                or not isinstance(provenance.get("held_out_harness"), bool)
                or not isinstance(provenance.get("harness"), str)
            ):
                raise ValueError(f"invalid frozen evaluation plan row at line {number}")
            if cell in cells:
                raise ValueError("evaluation plan contains duplicate cell_id values")
            cells.add(cell)
            rows.append(row)
    if not rows:
        raise ValueError("evaluation plan is empty")
    return rows


def _append(stream, row: dict) -> None:
    stream.write((canonical_json(row) + "\n").encode())
    stream.flush()
    os.fsync(stream.fileno())


def _restore_journal(stream, header: dict) -> dict[tuple[str, int], dict]:
    stream.seek(0)
    rows = []
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        # An interrupted final append is recoverable; never silently drop a complete bad row.
        if not line.endswith(b"\n"):
            stream.seek(start)
            stream.truncate()
            break
        rows.append(json.loads(line))
    if rows and rows[0] != header:
        raise ValueError("results journal belongs to a different plan, model, or endpoint")
    stream.seek(0, os.SEEK_END)
    if not rows:
        _append(stream, header)
    restored = {}
    for row in rows[1:]:
        if row.get("kind") != "episode" or row.get("status") not in {"completed", "failed"}:
            raise ValueError("invalid evaluation results journal")
        key = row["cell_id"], row["repeat"]
        if header["schema_version"] == 2:
            validate_paired_row(header, row)
            if restored.get(key, {}).get("status") == "completed":
                raise ValueError("Duplicate completed evaluation cell")
        restored[key] = row
    return restored


def _metric(value: Any, *, required: bool = False) -> float | None:
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("standalone evaluation requires finite episode metrics and a reward")
    return float(value)


def _summary(rows: list[dict], outcomes: dict, repeats: int, skipped: int) -> dict:
    by_harness = {}
    for row in rows:
        provenance = row["tools_kwargs"]["task"]["metadata"]["dreaming"]
        name = provenance["harness"]
        group = by_harness.setdefault(
            name,
            {
                "held_out_harness": provenance["held_out_harness"],
                "expected": 0,
                "completed": 0,
                "failed": 0,
                "finished": 0,
                "rewards": [],
                "accuracies": [],
            },
        )
        for repeat in range(repeats):
            group["expected"] += 1
            result = outcomes.get((provenance["cell_id"], repeat))
            if result is None:
                continue
            if result["status"] == "failed":
                group["failed"] += 1
                continue
            group["completed"] += 1
            group["finished"] += int(result["finished"] is True)
            group["rewards"].append(result["reward"])
            if result["accuracy"] is not None:
                group["accuracies"].append(result["accuracy"])
    for group in by_harness.values():
        for key, output in (("rewards", "mean_reward"), ("accuracies", "mean_accuracy")):
            values = group.pop(key)
            group[output] = sum(values) / len(values) if values else None
        group["pending"] = group["expected"] - group["completed"] - group["failed"]
    return {
        "expected": len(rows) * repeats,
        "completed": sum(group["completed"] for group in by_harness.values()),
        "failed": sum(group["failed"] for group in by_harness.values()),
        "resumed_completed": skipped,
        "by_harness": by_harness,
    }


async def run_evaluation(
    plan_path: str | Path,
    results_path: str | Path,
    *,
    base_url: str,
    model_name: str,
    api_key_env: str = "DREAM_EVAL_API_KEY",
    concurrency: int = 1,
    repeats: int = 1,
    checkpoint_id: str | None = None,
    seed_namespace: str = "evaluation",
    grading_concurrency: int | None = None,
    grade_only: bool = False,
) -> dict:
    """Execute frozen task/harness cells; resume completed (cell_id, repeat) pairs.

    Credentials are read in memory from api_key_env (EMPTY for unauthenticated
    local servers). Failed attempts are recorded by exception type only and
    retried on the next invocation. Keep the plan/model/endpoint fixed for a
    journal. Only legacy journals allow increasing the repeat count in place.
    Only one process may own a journal.

    Native tasks use Uni-Agent directly. Frozen Skill_RSI tasks select its
    task runner, including optional host interventions configured by the task.
    Each harness receives the selected model, endpoint and credential through
    its normal runtime binding.
    """
    for name, value in (("concurrency", concurrency), ("repeats", repeats)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    endpoint = urlsplit(base_url)
    if (
        endpoint.scheme not in {"http", "https"}
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("base_url must be an HTTP(S) endpoint without credentials, query, or fragment")
    if not model_name.strip() or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
        raise ValueError("a model name and valid API-key environment-variable name are required")
    plan = Path(plan_path).expanduser().resolve()
    results = Path(results_path).expanduser().resolve()
    if results == plan:
        raise ValueError("results_path must differ from the frozen evaluation plan")
    rows = _read_plan(plan)
    if checkpoint_id is not None and (not isinstance(checkpoint_id, str) or not checkpoint_id.strip()):
        raise ValueError("checkpoint_id must be a nonempty model revision")
    if not isinstance(seed_namespace, str) or not seed_namespace.strip():
        raise ValueError("seed_namespace must be nonempty")
    if grading_concurrency is not None and (type(grading_concurrency) is not int or grading_concurrency < 1):
        raise ValueError("grading_concurrency must be a positive integer")
    tasks = [row["tools_kwargs"]["task"] for row in rows]
    if (
        any(task.get("agent", {}).get("harness", {}).get("task_tools") for task in tasks)
        and not checkpoint_id
    ):
        raise ValueError("Structured evaluation requires an explicit checkpoint_id")
    if grade_only or grading_concurrency is not None:
        if not checkpoint_id or not all(task["name"] == "skill_rsi_suite" for task in tasks):
            raise ValueError("Separate grading requires a Skill_RSI plan and an explicit checkpoint_id")
    builders = BoundedSemaphore(concurrency)
    graders = BoundedSemaphore(grading_concurrency or concurrency)
    api_key = os.environ.get(api_key_env, "EMPTY")
    # The pinned native Mini SWE launcher fixes its alias/key. Skill_RSI's
    # external harnesses use explicit runtime binding and have no such limit.
    has_native_mini = any(
        row["tools_kwargs"]["task"]["name"] != "skill_rsi_suite"
        and row["tools_kwargs"]["task"].get("agent", {}).get("name") == "mini_swe_agent"
        for row in rows
    )
    if has_native_mini and model_name != "default":
        raise ValueError(
            "standalone native Mini SWE evaluation requires --model-name default: the pinned launcher "
            "uses openai/default; serve the policy endpoint with the model alias default"
        )
    if has_native_mini and api_key not in {"", "EMPTY", "not-needed"}:
        raise ValueError(
            "standalone native Mini SWE evaluation cannot honor authenticated --api-key-env: the pinned "
            "launcher uses a fixed placeholder key; use a local unauthenticated policy endpoint "
            "or the training Gateway integration"
        )
    header = {
        "kind": "run",
        "schema_version": 1,
        "plan_digest": fingerprint(rows),
        "model_name": model_name,
        "endpoint_digest": fingerprint(base_url.rstrip("/")),
    }
    if checkpoint_id:
        cells = {}
        for task in tasks:
            info = task["metadata"]["dreaming"]
            public = {k: info[k] for k in ("task_id", "revision", "harness", "task_digest", "harness_digest")}
            if task["name"] == "skill_rsi_suite":
                public["suite_sha256"] = task["suite_sha256"]
            cells[info["cell_id"]] = public
        header.update(
            schema_version=2,
            checkpoint_id=checkpoint_id,
            seed_namespace=seed_namespace,
            repeats=repeats,
            cells=cells,
        )
    results.parent.mkdir(parents=True, exist_ok=True)
    with results.open("a+b") as journal:
        try:
            fcntl.flock(journal.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another evaluation process owns this results journal") from exc
        outcomes = _restore_journal(journal, header)
        pending = []
        skipped = 0
        for row in rows:
            cell_id = row["tools_kwargs"]["task"]["metadata"]["dreaming"]["cell_id"]
            for repeat in range(repeats):
                if outcomes.get((cell_id, repeat), {}).get("status") == "completed":
                    skipped += 1
                else:
                    pending.append((row, repeat))
        jobs = iter(pending)

        async def worker():
            for row, repeat in jobs:
                provenance = row["tools_kwargs"]["task"]["metadata"]["dreaming"]
                entry = {
                    "kind": "episode",
                    "cell_id": provenance["cell_id"],
                    "repeat": repeat,
                    "harness": provenance["harness"],
                    "held_out_harness": provenance["held_out_harness"],
                    "task_id": provenance["task_id"],
                    "revision": provenance["revision"],
                }
                started = time.monotonic()
                try:
                    options = {}
                    tools_kwargs = copy.deepcopy(row["tools_kwargs"])
                    if checkpoint_id:
                        seed = paired_seed(seed_namespace, provenance["task_id"], repeat)
                        tools_kwargs["task"]["metadata"]["dreaming"]["evaluation_seed"] = seed
                        entry.update(
                            seed=seed,
                            checkpoint_id=checkpoint_id,
                            task_digest=provenance["task_digest"],
                            harness_digest=provenance["harness_digest"],
                        )
                    # Resolve only the selected task family. Ordinary tasks do
                    # not import Skill_RSI or install its host interventions.
                    if row["tools_kwargs"]["task"]["name"] == "skill_rsi_suite":
                        from skill_rsi.integrations.uni_agent import run_task

                        if checkpoint_id:
                            from skill_rsi.integrations.evaluation import EvaluationAttempt

                            identity = fingerprint([header, entry])
                            cache = results.parent / (results.name + ".builders") / (identity + ".json")
                            options["episode_root"] = str(results.parent / (results.name + ".episodes"))
                            options["evaluation_attempt"] = EvaluationAttempt(
                                builders, graders, cache, identity, grade_only
                            )
                            entry["suite_sha256"] = tools_kwargs["task"]["suite_sha256"]
                    else:
                        from uni_agent.framework.task_runner import run_task
                    result = await run_task(
                        session=SimpleNamespace(base_url=base_url),
                        tools_kwargs=tools_kwargs,
                        raw_prompt=copy.deepcopy(row["raw_prompt"]),
                        sample_index=repeat,
                        api_key=api_key,
                        model_name=model_name,
                        **options,
                    )
                    entry.update(
                        status="completed",
                        reward=_metric(result.reward, required=True),
                        accuracy=_metric(result.accuracy),
                        finished=result.finished,
                    )
                    if checkpoint_id:
                        info = (result.extra_info or {}).get("skill_rsi", {})
                        entry["regraded"] = info.get("regraded", False)
                        if info.get("execution_images"):
                            entry["execution_images"] = info["execution_images"]
                        entry["metrics"] = _public_metrics(info)
                except Exception as exc:
                    entry.update(status="failed", error_type=type(exc).__name__)
                entry["duration_seconds"] = time.monotonic() - started
                _append(journal, entry)
                outcomes[(entry["cell_id"], repeat)] = entry

        workers = concurrency + (grading_concurrency or 0)
        await asyncio.gather(*(worker() for _ in range(min(workers, len(pending)))))
        return _summary(rows, outcomes, repeats, skipped)


def _public_metrics(info: dict) -> dict:
    # Never copy arbitrary verifier output, error strings, prompts or credentials.
    metrics = {}
    for source, keys in (
        ("metrics", ("questions", "synthetic_reads", "active_files")),
        ("harness_info", ("steps", "num_tool_calls", "errors", "timeouts", "compactions")),
    ):
        for key in keys:
            value = info.get(source, {}).get(key)
            if type(value) in (float, int) and math.isfinite(value):
                metrics[key] = value
    return metrics


async def run_matrix(config, *, grade_only=False):
    """Evaluate one common plan against independently served checkpoint revisions."""
    import yaml

    from .reporting import compare

    path = Path(config).resolve(strict=True)
    matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
    reject_credentials(matrix)
    if not isinstance(matrix, dict) or set(matrix) - {
        "plan",
        "output",
        "models",
        "seed_namespace",
        "repeats",
        "concurrency",
        "grading_concurrency",
    }:
        raise ValueError("Invalid evaluation matrix settings")
    models = matrix.get("models")
    if not all(isinstance(matrix.get(k), str) and matrix[k].strip() for k in ("plan", "output")):
        raise ValueError("Matrix plan and output paths must be nonempty")
    if not isinstance(models, list) or not models:
        raise ValueError("A matrix requires at least one served model")
    required = {"id", "checkpoint_id", "base_url", "model_name"}
    for model in models:
        if (
            not isinstance(model, dict)
            or not required <= set(model)
            or set(model) - required - {"api_key_env"}
            or not all(isinstance(model[k], str) and model[k].strip() for k in required)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", model["id"])
        ):
            raise ValueError("Each model needs a safe id, checkpoint_id, model_name and base_url")
    for key in ("id", "checkpoint_id"):
        if len({m[key] for m in models}) != len(models):
            raise ValueError(f"Duplicate matrix {key}")
    plan = path.parent / matrix["plan"]
    output = path.parent / matrix["output"]
    summaries, comparisons = {}, {}
    baseline = None
    for model in models:
        journal = output / (model["id"] + ".jsonl")
        summaries[model["id"]] = await run_evaluation(
            plan,
            journal,
            base_url=model["base_url"],
            model_name=model["model_name"],
            checkpoint_id=model["checkpoint_id"],
            api_key_env=model.get("api_key_env", "DREAM_EVAL_API_KEY"),
            seed_namespace=matrix.get("seed_namespace", "evaluation"),
            repeats=matrix.get("repeats", 1),
            concurrency=matrix.get("concurrency", 1),
            grading_concurrency=matrix.get("grading_concurrency"),
            grade_only=grade_only,
        )
        if baseline is None:
            baseline = journal
        else:
            comparisons[model["id"]] = compare(baseline, journal)
    return {"models": summaries, "comparisons": comparisons}
