import json

import pytest

from dreaming_agent_train.data import Catalog, HarnessSpec, TaskRecord, compose_task
from dreaming_agent_train.evaluation import evaluation_plan, write_evaluation_plan


def test_exact_agent_parity_and_heldout_cartesian_matrix(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    task = {"name": "catalog_fixture", "prompt": [{"role": "user", "content": "Build."}]}
    catalog.import_records(
        [
            TaskRecord(task_id="train-only", revision=1, task=task),
            TaskRecord(task_id="eval-a", revision=1, split="eval", task=task),
            TaskRecord(task_id="eval-b", revision=1, split="eval", task=task),
        ]
    )
    harnesses = [
        HarnessSpec(
            name="native",
            agent={
                "name": "react",
                "max_steps": 12,
                "sampling_params_override": {"max_tokens_per_turn": 1024},
            },
        ),
        HarnessSpec(
            name="transfer", agent={"name": "mini_swe_agent", "step_limit": 10}, train=False, weight=0
        ),
        HarnessSpec(name="train-exclusive", agent={"name": "react"}, evaluate=False),
    ]
    rows = evaluation_plan(catalog, harnesses)
    assert len(rows) == 4
    assert {r["extra_info"]["dreaming"]["task_id"] for r in rows} == {"eval-a", "eval-b"}
    for row in rows:
        audit = row["extra_info"]["dreaming"]
        harness = next(h for h in harnesses if h.name == audit["harness"])
        expected = compose_task(catalog.get(audit["task_id"], 1), harness)
        assert row["tools_kwargs"]["task"]["agent"] == expected["agent"]
        assert audit["held_out_harness"] is (harness.name == "transfer")
        assert audit["harness_digest"] == expected["metadata"]["dreaming"]["harness_digest"]
    assert len({r["index"] for r in rows}) == 4
    assert evaluation_plan(catalog, harnesses) == rows
    path = tmp_path / "matrix.jsonl"
    write_evaluation_plan(path, rows)
    loaded = [json.loads(line) for line in path.read_text().splitlines()]
    assert loaded == rows
    with pytest.raises(ValueError, match="held-out"):
        evaluation_plan(catalog, harnesses, split="train")


def test_zero_weight_requires_explicit_training_exclusion():
    with pytest.raises(ValueError, match="positive weight"):
        HarnessSpec(name="bad", agent={"name": "react"}, weight=0)
