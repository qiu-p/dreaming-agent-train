"""Import frozen suites through the existing public Skill_RSI task bridge."""

from __future__ import annotations

from pathlib import Path

from ..data import Catalog, TaskRecord
from ..data.sampling import SamplingPlan
from ..evaluation import evaluation_plan, write_evaluation_plan
from ..training import SKILL_RSI_RUNNER_FQN


def prepare_suites(recipe, *, train, evaluation, timeout=5400):
    from skill_rsi.integrations.uni_agent import export_task_configs

    if recipe.get("runner_fqn") != SKILL_RSI_RUNNER_FQN:
        raise ValueError("Use the Skill_RSI task runner with frozen suites")
    if recipe["trainer"].get("resume"):
        raise ValueError("Continuation restores the checkpoint catalogue. Prepare only the initial recipe.")
    data = recipe["data"]
    harnesses = data["harnesses"]
    structured = {bool(item["agent"]["harness"].get("task_tools")) for item in harnesses}
    if len(structured) != 1:
        raise ValueError("All harnesses must agree on the suite's structured tool interface")
    records = []
    for split, suite in (("train", train), ("eval", evaluation)):
        configs = export_task_configs(
            suite,
            harness=harnesses[0]["agent"]["harness"],
            timeout_seconds=timeout,
            output_root=Path(recipe["output_dir"]) / "episodes",
        )
        for task in configs:
            # compose_task binds the chosen harness when the slot or cell is materialized.
            task.pop("agent")
            records.append(TaskRecord(task_id=task["task_id"], revision=1, split=split, task=task))
    if len({record.task_id for record in records}) != len(records):
        raise ValueError("Training and evaluation IDs must be disjoint")
    plan = SamplingPlan.load(data.get("sampling"))
    training = sorted((t for t in records if t.split == "train"), key=lambda t: t.task_id)
    plan.identity(training, data["slots"])
    catalog = Catalog(data["catalog"])
    existing = catalog.list_latest(enabled_only=False)
    if existing and existing != sorted(records, key=lambda record: record.task_id):
        raise ValueError("Use a separate catalogue for these frozen suites")
    inserted = catalog.import_records(records)
    rows = evaluation_plan(catalog, harnesses)
    write_evaluation_plan(data["validation"], rows)
    return {
        "inserted": inserted,
        "train": len(training),
        "eval": len(records) - len(training),
        "validation_cells": len(rows),
        "order_sha256": plan.sha256,
    }
