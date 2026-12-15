"""Exercise the Skill_RSI/Uni-Agent runner with a local deterministic task.

The task has no model or Docker dependency; these tests validate orchestration,
configuration injection, result persistence, and restart semantics, not RL scores.
"""

import asyncio
import fcntl
import json
import sys
from typing import ClassVar

import pytest

from dreaming_agent_train.data import Catalog, HarnessSpec, TaskRecord
from dreaming_agent_train.evaluate import run_evaluation
from dreaming_agent_train.evaluation import evaluation_plan, write_evaluation_plan

pytestmark = pytest.mark.upstream


@pytest.fixture
def local_task(monkeypatch):
    from skill_rsi.integrations.uni_agent import TASK_NAME, SkillRSISuiteTaskConfig
    from uni_agent.tasks.base import Task, TaskResult
    from uni_agent.tasks.registry import TASK_REGISTRY

    class LocalConfig(SkillRSISuiteTaskConfig):
        fail_once: bool = False

    class LocalTask(Task):
        name = TASK_NAME
        config_model = LocalConfig
        active: ClassVar[int] = 0
        peak: ClassVar[int] = 0
        calls: ClassVar[list] = []
        failed: ClassVar[set] = set()
        expected_model: ClassVar[str] = "test-policy"
        expected_key: ClassVar[str] = "private-key-must-not-persist"

        async def run(self):
            cls = type(self)
            cls.active += 1
            cls.peak = max(cls.peak, cls.active)
            try:
                assert self.config.agent.model.base_url == "http://127.0.0.1:9999/v1"
                assert self.config.agent.model.model_name == cls.expected_model
                assert self.config.agent.model.api_key == cls.expected_key
                assert self.config.prompt == [{"role": "user", "content": "Use the frozen prompt."}]
                provenance = self.config.metadata["dreaming"]
                budget = int(self.config.agent.harness["args"][-1])
                cls.calls.append((provenance["cell_id"], budget))
                await asyncio.sleep(0.01)
                if self.config.fail_once and provenance["cell_id"] not in cls.failed:
                    cls.failed.add(provenance["cell_id"])
                    raise RuntimeError("private-key-must-not-persist")
                return TaskResult(
                    reward=0.75,
                    accuracy=0.5,
                    finished=True,
                    extra_info={"do_not_serialize": "private-key-must-not-persist"},
                )
            finally:
                cls.active -= 1

    # Replace only task execution; the production Skill_RSI entrypoint and native
    # resolver still validate/configure the canonical serialized task contract.
    monkeypatch.setitem(TASK_REGISTRY, TASK_NAME, LocalTask)
    return LocalTask


def harness(name, budget, **kwargs):
    return HarnessSpec(name=name, agent={
        "name": "skill_rsi_harness",
        "harness": {
            "name": "custom", "id": name, "version": "synthetic-v1",
            "command": [sys.executable, "-c", "pass"], "args": ["--steps", str(budget)],
        },
    }, **kwargs)


def make_plan(tmp_path, harnesses=None):
    catalog = Catalog(tmp_path / "tasks.sqlite")
    catalog.import_records(
        [
            TaskRecord(
                task_id=name,
                revision=1,
                split="eval",
                task={
                    "name": "skill_rsi_suite",
                    "suite_manifest": str(tmp_path / "suite.json"),
                    "suite_sha256": "a" * 64,
                    "task_id": name,
                    "output_root": str(tmp_path / "episodes"),
                    "prompt": [{"role": "user", "content": "Use the frozen prompt."}],
                    "fail_once": name == "retry",
                },
            )
            for name in ("normal", "retry")
        ]
    )
    rows = evaluation_plan(
        catalog,
        harnesses
        or [
            harness("in_mix", 9),
            harness("transfer", 5, train=False),
        ],
    )
    plan = tmp_path / "eval.jsonl"
    write_evaluation_plan(plan, rows)
    return plan, rows


@pytest.mark.asyncio
async def test_real_runner_bounded_execution_resume_retries_and_secret_free_results(
    tmp_path, monkeypatch, local_task
):
    monkeypatch.setenv("EVAL_TEST_KEY", "private-key-must-not-persist")
    plan, rows = make_plan(tmp_path)
    output = tmp_path / "outcomes.jsonl"
    options = {
        "base_url": "http://127.0.0.1:9999/v1",
        "model_name": "test-policy",
        "api_key_env": "EVAL_TEST_KEY",
        "concurrency": 2,
        "repeats": 2,
    }
    first = await run_evaluation(plan, output, **options)
    assert first["expected"] == 8
    assert first["completed"] == 6 and first["failed"] == 2
    assert local_task.peak == 2
    assert {budget for _, budget in local_task.calls} == {5, 9}

    assert first["by_harness"]["transfer"]["held_out_harness"] is True
    second = await run_evaluation(plan, output, **options)
    assert second["completed"] == 8 and second["failed"] == 0
    assert second["resumed_completed"] == 6
    assert len(local_task.calls) == 10
    assert second["by_harness"]["in_mix"]["mean_reward"] == 0.75
    assert second["by_harness"]["transfer"]["mean_accuracy"] == 0.5
    assert "private-key-must-not-persist" not in output.read_text()
    persisted = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(persisted) == 11  # Header, 8 initial attempts, 2 successful retries.
    assert {item["cell_id"] for item in persisted[1:]} == {
        row["tools_kwargs"]["task"]["metadata"]["dreaming"]["cell_id"] for row in rows
    }
    assert not any("tokens" in key for item in persisted for key in item)
    again = await run_evaluation(plan, output, **options)
    assert again["resumed_completed"] == 8
    assert len(local_task.calls) == 10


@pytest.mark.asyncio
async def test_restart_recovers_partial_tail_and_rejects_cross_model_resume(
    tmp_path, monkeypatch, local_task
):
    monkeypatch.setenv("EVAL_TEST_KEY", "private-key-must-not-persist")
    plan, _ = make_plan(tmp_path)
    output = tmp_path / "outcomes.jsonl"
    options = {
        "base_url": "http://127.0.0.1:9999/v1",
        "model_name": "test-policy",
        "api_key_env": "EVAL_TEST_KEY",
    }
    await run_evaluation(plan, output, **options)
    with output.open("ab") as stream:
        stream.write(b'{"kind":"episode","partial":')
    result = await run_evaluation(plan, output, **options)
    assert result["completed"] == 4
    assert "partial" not in output.read_text()
    with pytest.raises(ValueError, match="different plan, model, or endpoint"):
        await run_evaluation(plan, output, **{**options, "model_name": "new-policy"})
    with output.open("a+b") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="another evaluation process"):
            await run_evaluation(plan, output, **options)


@pytest.mark.asyncio
async def test_rejects_unsafe_endpoint_and_overwriting_plan(tmp_path):
    plan, _ = make_plan(tmp_path)
    with pytest.raises(ValueError, match="without credentials"):
        await run_evaluation(
            plan, tmp_path / "out.jsonl", base_url="https://user:secret@host/v1", model_name="m"
        )
    with pytest.raises(ValueError, match="must differ"):
        await run_evaluation(plan, plan, base_url="http://localhost/v1", model_name="m")


@pytest.mark.asyncio
async def test_harnesses_receive_selected_model_alias_and_authenticated_endpoint(
    tmp_path, monkeypatch, local_task
):
    plan, _ = make_plan(tmp_path, harnesses=[harness("mini", 5), harness("react", 9)])
    output = tmp_path / "outcomes.jsonl"
    monkeypatch.setenv("EVAL_TEST_KEY", "private-key-must-not-persist")
    local_task.expected_model = "arbitrary-checkpoint"
    summary = await run_evaluation(
        plan, output, base_url="http://127.0.0.1:9999/v1",
        model_name="arbitrary-checkpoint", api_key_env="EVAL_TEST_KEY",
    )
    assert summary["completed"] == 2 and summary["failed"] == 2
    assert {budget for _, budget in local_task.calls} == {5, 9}
    assert "private-key-must-not-persist" not in output.read_text()


@pytest.mark.asyncio
async def test_missing_task_name_is_rejected_before_writing_results(tmp_path):
    plan, rows = make_plan(tmp_path)
    rows[0]["tools_kwargs"]["task"].pop("name")
    write_evaluation_plan(plan, rows)
    output = tmp_path / "outcomes.jsonl"
    with pytest.raises(ValueError, match="invalid frozen evaluation"):
        await run_evaluation(plan, output, base_url="http://localhost/v1", model_name="m")
    assert not output.exists()


@pytest.mark.asyncio
async def test_native_task_uses_original_runner_without_skill_rsi_dispatch(tmp_path, monkeypatch):
    from uni_agent.tasks.base import Task, TaskConfig, TaskResult
    from uni_agent.tasks.registry import TASK_REGISTRY

    # Make optional task-package imports fail even if earlier tests loaded it.
    monkeypatch.setitem(sys.modules, "skill_rsi", None)
    monkeypatch.setitem(sys.modules, "skill_rsi.integrations.uni_agent", None)

    class NativeTask(Task):
        name = "evaluation_native_fixture"
        config_model = TaskConfig

        async def run(self):
            assert self.config.agent.model.base_url == "http://localhost/v1"
            assert self.config.agent.model.model_name == "native-model"
            assert self.config.agent.model.api_key == "native-secret"
            return TaskResult(reward=0.8, accuracy=0.6, finished=True)

    monkeypatch.setitem(TASK_REGISTRY, NativeTask.name, NativeTask)
    monkeypatch.setenv("EVAL_TEST_KEY", "native-secret")
    catalog = Catalog(tmp_path / "native.sqlite")
    catalog.import_records([TaskRecord(task_id="native", revision=1, split="eval", task={
        "name": NativeTask.name,
        "prompt": [{"role": "user", "content": "Native task."}],
        "sandbox": {"provider": "docker"},
    })])
    rows = evaluation_plan(catalog, [HarnessSpec(name="react", agent={"name": "react", "max_steps": 3})])
    plan, output = tmp_path / "native.jsonl", tmp_path / "results.jsonl"
    write_evaluation_plan(plan, rows)
    summary = await run_evaluation(plan, output, base_url="http://localhost/v1",
                                   model_name="native-model", api_key_env="EVAL_TEST_KEY")
    assert summary["completed"] == 1
    assert summary["by_harness"]["react"]["mean_reward"] == 0.8
    assert summary["by_harness"]["react"]["mean_accuracy"] == 0.6
    assert "native-secret" not in output.read_text()


@pytest.mark.asyncio
async def test_native_mini_swe_keeps_upstream_alias_and_credential_preflight(tmp_path, monkeypatch):
    plan, rows = make_plan(tmp_path)
    for row in rows:
        task = row["tools_kwargs"]["task"]
        task["name"] = "native_fixture"
        task["agent"] = {"name": "mini_swe_agent", "step_limit": 5}
    write_evaluation_plan(plan, rows)
    output = tmp_path / "results.jsonl"
    options = {"base_url": "http://localhost/v1", "api_key_env": "EVAL_TEST_KEY"}
    monkeypatch.delenv("EVAL_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="requires --model-name default"):
        await run_evaluation(plan, output, model_name="other", **options)
    monkeypatch.setenv("EVAL_TEST_KEY", "native-secret")
    with pytest.raises(ValueError, match="local unauthenticated policy endpoint") as error:
        await run_evaluation(plan, output, model_name="default", **options)
    assert "native-secret" not in str(error.value)
    assert not output.exists()


@pytest.mark.asyncio
async def test_real_librarian_eval_uses_one_task_implementation_and_private_grader(tmp_path):
    pytest.importorskip("environments")
    pytest.importorskip("tinker_cookbook")
    from skill_rsi.benchmarks.librarian.prepare import materialize
    from skill_rsi.integrations.uni_agent import export_task_configs
    from skill_rsi.rollout.suites import freeze_suite

    materialize({"facts": {
        "corpus_id": "facts-v1",
        "documents": [{"path": "facts.txt", "content": "Capital: Paris\nRiver: Seine\n"}],
        "questions": [{"question": "Capital", "answer": "Paris"}],
        "evaluation": {"mode": "smoke"},
    }}, tmp_path / "bundle")
    suite = freeze_suite({
        "kind": "librarian", "manifest": "bundle/tasks.json",
        "private_manifest": "bundle/private/tasks.json", "grader_python": sys.executable,
    }, tmp_path, tmp_path / "suite")
    code = (
        "import os; from pathlib import Path; "
        "from skill_rsi.benchmarks.librarian.runtime import operate; "
        "assert os.environ['SKILL_RSI_MODEL'] == 'selected-model'; "
        "assert os.environ['OPENAI_BASE_URL'] == 'http://localhost:9999/v1'; "
        "assert not Path('private').exists(); "
        "assert 'Capital' not in Path(os.environ['SKILL_RSI_PROMPT_FILE']).read_text(); "
        "operate(Path.cwd(), 'create', {'title':'Facts', 'sources':['raw_docs/facts.txt']})"
    )
    harness_config = {"name": "custom", "id": "fixture", "version": "synthetic-v1",
                      "command": [sys.executable, "-c", code]}
    task = export_task_configs(suite, harness=harness_config, output_root=tmp_path / "episodes")[0]
    catalog = Catalog(tmp_path / "catalog.sqlite")
    catalog.import_records([TaskRecord(task_id="facts", revision=1, split="eval", task=task)])
    rows = evaluation_plan(catalog, [HarnessSpec(name="fixture", agent=task["agent"])])
    plan, output = tmp_path / "evaluation.jsonl", tmp_path / "results.jsonl"
    write_evaluation_plan(plan, rows)
    summary = await run_evaluation(plan, output, base_url="http://localhost:9999/v1",
                                   model_name="selected-model")
    assert summary["completed"] == 1 and summary["failed"] == 0
    assert summary["by_harness"]["fixture"]["mean_reward"] == 1
    assert summary["by_harness"]["fixture"]["mean_accuracy"] == 1
    receipts = list((tmp_path / "episodes").glob("*/receipt.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["status"] == "completed"
    assert receipt["capture_owner"] == "uni_agent_gateway"
    assert "Capital" not in output.read_text()
