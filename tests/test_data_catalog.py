from concurrent.futures import ThreadPoolExecutor

import pytest

from dreaming_agent_train.data import Catalog, HarnessSpec, TaskRecord


def record(task_id="a", revision=1, **kwargs):
    return TaskRecord(
        task_id=task_id,
        revision=revision,
        task={
            "name": "catalog_fixture",
            "prompt": [{"role": "user", "content": "Organize source files."}],
            "documents": [{"path": "a.txt", "content": "A public fact."}],
            "questions": [{"question": "Private grading question", "answer": "hidden"}],
        },
        **kwargs,
    )


def harness(name="react", **kwargs):
    return HarnessSpec(name=name, agent={"name": name, "max_steps": 12}, **kwargs)


def test_atomic_import_idempotence_conflict_and_disable(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    assert catalog.import_records([record()]) == 1
    assert catalog.import_records([record()]) == 0
    generation = catalog.generation
    conflict = record().model_dump()
    conflict["task"]["prompt"] = [{"role": "user", "content": "changed"}]
    with pytest.raises(ValueError, match="immutable"):
        catalog.import_records([record("b"), conflict])
    assert [r.task_id for r in catalog.list_latest()] == ["a"]
    assert catalog.generation == generation
    catalog.import_records([record(revision=2, enabled=False)])
    assert catalog.list_latest() == []
    assert catalog.get("a", 1).enabled is True
    assert catalog.list_latest(enabled_only=False)[0].revision == 2


def test_jsonl_invalid_tail_rolls_back_whole_import(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    source = tmp_path / "new.jsonl"
    source.write_text(record().model_dump_json() + '\n{"not": "a task"}\n')
    with pytest.raises(ValueError, match="line 2"):
        catalog.import_jsonl(source)
    assert catalog.list_latest() == []


def test_split_identity_cannot_leak_from_train_into_evaluation(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    catalog.import_records([record()])
    with pytest.raises(ValueError, match="split cannot change"):
        catalog.import_records([record(revision=2, split="eval")])
    assert catalog.get("a", 1).split == "train"


def test_live_versions_and_durable_group_identity(tmp_path):
    path = tmp_path / "tasks.sqlite"
    catalog = Catalog(path)
    catalog.import_records([record()])
    options = dict(run_id="r1", seed=71, slots=10, harnesses=[harness(), harness("heldout", train=False)])
    first = catalog.sample_slot(slot=0, **options)
    catalog.import_records([record(revision=2, enabled=False), record("b")])
    # A new slot sees the new active corpus; resume preserves original task/harness.
    fresh = catalog.sample_slot(slot=1, **options)
    assert fresh["extra_info"]["dreaming"]["task_id"] == "b"
    assert fresh["extra_info"]["dreaming"]["catalog_generation"] == 2
    assert Catalog(path).sample_slot(slot=0, **options) == first
    assert first["agent_name"] == fresh["agent_name"] == "react"
    assert first["extra_info"]["dreaming"]["group_id"] != fresh["extra_info"]["dreaming"]["group_id"]
    assert first["raw_prompt"] == [{"role": "user", "content": "Organize source files."}]
    assert "hidden" not in str(first["raw_prompt"])
    with pytest.raises(ValueError, match="different sampling configuration"):
        catalog.sample_slot(slot=2, **(options | {"seed": 72}))


def test_parallel_duplicate_allocation_is_idempotent(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    catalog.import_records([record("a"), record("b")])
    options = dict(run_id="race", seed=2, slots=12, slot=4, harnesses=[harness(), harness("mini_swe_agent")])
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(lambda _: Catalog(catalog.path).sample_slot(**options), range(12)))
    assert all(row == rows[0] for row in rows)


def test_sample_does_not_mutate_stored_config_and_rejects_credentials(tmp_path):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    catalog.import_records([record()])
    row = catalog.sample_slot(run_id="x", slot=0, slots=2, seed=0, harnesses=[harness()])
    row["tools_kwargs"]["task"]["documents"][0]["content"] = "mutated"
    assert catalog.get("a", 1).task["documents"][0]["content"] == "A public fact."
    bad = record().model_dump()
    bad["task"]["evaluation"] = {"answerer": {"api_key": "do-not-store"}}
    with pytest.raises(ValueError, match="environment-variable"):
        TaskRecord.model_validate(bad)
    # Pydantic frozen models still contain mutable JSON mappings; revalidate at
    # the persistence boundary instead of trusting an earlier object validation.
    changed = record("changed")
    changed.task["api_key"] = "do-not-store"
    with pytest.raises(ValueError, match="environment-variable"):
        catalog.import_records([changed])
    changed_harness = harness()
    changed_harness.agent["api_key"] = "do-not-store"
    with pytest.raises(ValueError, match="environment-variable"):
        catalog.sample_slot(run_id="bad", slot=0, slots=2, seed=0, harnesses=[changed_harness])


def test_backup_includes_committed_wal_and_draw_journal(tmp_path):
    catalog = Catalog(tmp_path / "live.sqlite")
    catalog.import_records([record()])
    options = dict(run_id="checkpoint", slot=0, slots=2, seed=0, harnesses=[harness()])
    row = catalog.sample_slot(**options)
    backup = tmp_path / "checkpoint" / "catalog.sqlite"
    catalog.backup(backup)
    restored = Catalog(backup)
    assert restored.generation == catalog.generation
    assert restored.sample_slot(**options) == row
    catalog.import_records([record("new")])
    assert restored.generation != catalog.generation


def test_harness_runtime_changes_keep_task_identity_and_require_new_run(tmp_path):
    from copy import deepcopy

    from dreaming_agent_train.data import compose_task

    task = TaskRecord(task_id="memory", revision=1, task={
        "name": "skill_rsi_suite", "suite_manifest": "/data/suite.json",
        "suite_sha256": "a" * 64, "task_id": "memory",
        "prompt": [{"role": "user", "content": "Build a document workspace."}],
    })
    first = HarnessSpec(name="builder", agent={
        "name": "skill_rsi_harness", "harness": {
            "name": "custom", "version": "v1", "command": ["/opt/builder/bin/run"],
            "runtime": {"image": "builder@sha256:" + "1" * 64,
                        "mount_path": "/opt/builder", "mode": "volume"},
        },
    })
    updated = deepcopy(first.model_dump())
    updated["agent"]["harness"]["runtime"]["image"] = "builder@sha256:" + "2" * 64
    second = HarnessSpec.model_validate(updated)
    before, after = compose_task(task, first), compose_task(task, second)
    assert before["suite_manifest"] == after["suite_manifest"]
    assert before["suite_sha256"] == after["suite_sha256"]
    assert before["metadata"]["dreaming"]["task_digest"] == after["metadata"]["dreaming"]["task_digest"]
    assert before["metadata"]["dreaming"]["harness_digest"] != after["metadata"]["dreaming"]["harness_digest"]
    catalog = Catalog(tmp_path / "runtime.sqlite")
    catalog.import_records([task])
    options = dict(run_id="runtime-v1", seed=0, slots=3)
    original = catalog.sample_slot(slot=0, harnesses=[first], **options)
    assert original["tools_kwargs"]["task"]["agent"] == first.agent
    with pytest.raises(ValueError, match="different sampling configuration"):
        catalog.sample_slot(slot=1, harnesses=[second], **options)
    replacement = catalog.sample_slot(slot=0, harnesses=[second], **(options | {"run_id": "runtime-v2"}))
    assert replacement["tools_kwargs"]["task"]["agent"] == second.agent
