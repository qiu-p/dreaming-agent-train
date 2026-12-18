"""Frozen Skill_RSI tasks executed through native Uni-Agent Gateway sessions.

Skill_RSI owns preparation, harness execution, verification and durable evidence.
Uni-Agent owns model request capture; VERL owns sampling groups and learning.
This module neither creates OpenEnv sessions nor imports completed rollout data.
Install the selected Uni-Agent/VERL runtime separately before importing it.
"""

from __future__ import annotations

import asyncio
import math
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, field_validator
from uni_agent.agents import AgentConfig
from uni_agent.tasks import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task

from ..evidence.io import identifier, write_json
from .evaluation import evaluation_attempt

TASK_NAME = "skill_rsi_suite"
RUNNER_FQN = "skill_rsi.integrations.uni_agent.run_task"


class SkillRSIHarnessConfig(AgentConfig):
    """Runtime model binding plus Skill_RSI's external, loop-owning harness."""

    name: Literal["skill_rsi_harness"] = "skill_rsi_harness"
    harness: dict[str, Any]

    @field_validator("harness")
    @classmethod
    def validate_harness(cls, value):
        from ..rollout.harness import normalize_harness

        return normalize_harness(value, require_version=True)



class SkillRSISuiteTaskConfig(TaskConfig):
    name: Literal["skill_rsi_suite"] = TASK_NAME
    agent: SkillRSIHarnessConfig
    # The frozen Skill_RSI execution spec owns the environment. Reject an
    # unrelated native Sandbox config instead of silently ignoring it.
    sandbox: None = None
    suite_manifest: str
    suite_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    task_id: str
    output_root: str
    timeout_seconds: float = Field(default=900, gt=0, allow_inf_nan=False)

    @field_validator("agent", mode="before")
    @classmethod
    def _resolve_agent(cls, value):
        # The Task owns this external harness; native build_agent is not used.
        # Override TaskConfig's registry-based resolver without registering a
        # pretend native agent implementation.
        return SkillRSIHarnessConfig.model_validate(value)

    @field_validator("suite_manifest", "output_root")
    @classmethod
    def absolute_path(cls, value):
        if not Path(value).is_absolute():
            raise ValueError("Worker paths must be absolute and available on its node")
        return value

    @field_validator("task_id")
    @classmethod
    def valid_task_id(cls, value):
        return identifier(value)


class SuiteExecutionError(RuntimeError):
    """Unknown reward or failed execution: do not turn this into a zero reward."""


@register_task(TASK_NAME)
class SkillRSISuiteTask(Task):
    config_model = SkillRSISuiteTaskConfig

    async def run(self) -> TaskResult:
        cancelled, lock, active = Event(), Lock(), {}
        worker = asyncio.create_task(asyncio.to_thread(self._execute, cancelled, lock, active))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancelled.set()
            with lock:
                executor = active.get("executor")
            if executor is not None:
                await asyncio.to_thread(executor.cancel)
            try:
                await asyncio.shield(worker)
            except Exception:
                pass  # The durable failed receipt is written by the worker.
            raise

    def _execute(self, cancelled, lock, active) -> TaskResult:
        from ..rollout.episode_launch import collect_intervention, prepare_episode_launch
        from ..rollout.execution import create_executor
        from ..rollout.harness import read_harness_result, record_environment
        from ..rollout.suites import load_frozen_suite

        config = self.config
        endpoint = config.agent.model.base_url
        model = config.agent.model.model_name
        if not endpoint or not model:
            raise ValueError("Native runner must bind the Gateway session endpoint and served model")
        suite = load_frozen_suite(Path(config.suite_manifest))
        if suite.digest != config.suite_sha256:
            raise ValueError("Frozen suite changed after this training task was exported")
        matches = [task for task in suite.tasks() if task.id == config.task_id]
        if len(matches) != 1:
            raise ValueError("Task ID is absent or ambiguous in the frozen suite")
        task = matches[0]
        if config.prompt != [{"role": "user", "content": task.instruction}]:
            raise ValueError("Dataset prompt differs from the authoritative frozen suite instruction")

        episode = Path(config.output_root) / f"{task.id}-{uuid4().hex}"
        episode.mkdir(parents=True, exist_ok=False, mode=0o700)
        attempt = evaluation_attempt.get()
        capture_owner = "standalone_evaluation" if attempt else "uni_agent_gateway"
        receipt = {
            "schema": "skill-rsi.uni-agent-task.v1", "task_id": task.id,
            "suite_sha256": suite.digest, "harness": deepcopy(config.agent.harness),
            "capture_owner": capture_owner, "status": "started", "reward": None,
            "harness_version_source": "operator_assertion",
        }
        write_json(episode / "receipt.json", receipt)
        executor = None
        executor_closed = False
        try:
            workspace = episode / "workspace"
            if attempt and attempt.restore(episode, receipt):
                execution = receipt["execution"]
                harness_result = execution.get("harness_result")
            else:
                with attempt.builders if attempt else nullcontext():
                    spec = suite.prepare(task, workspace)
                    executor = create_executor(
                        spec, workspace=workspace, root=episode, runtime=config.agent.harness.get("runtime"),
                    )
                    with lock:
                        active["executor"] = executor
                    if cancelled.is_set():
                        raise SuiteExecutionError("Task cancelled before execution")
                    executor.start()
                    if cancelled.is_set():
                        executor.cancel()
                        raise SuiteExecutionError("Task cancelled during environment startup")
                    (episode / "prompt.txt").write_text(task.instruction, encoding="utf-8")
                    launch, intervention_identity = prepare_episode_launch(
                        config.agent.harness, {"model": model, "execution": spec.to_dict()},
                        episode.name, workspace, episode, task.instruction,
                        executor=executor, timeout=config.timeout_seconds,
                        model_base_url=endpoint, model_api_key=config.agent.model.api_key,
                        task_tools=suite.task_record(task.id).get("task_tools"),
                        rollout_seed=config.metadata.get("dreaming", {}).get("evaluation_seed"),
                    )
                    if intervention_identity is not None:
                        receipt["intervention_identity"] = intervention_identity
                    execution = executor.run(launch)
                    harness_result = read_harness_result(episode)
                    if config.agent.harness.get("task_tools") and harness_result is None:
                        raise SuiteExecutionError("Missing structured harness result")
                    if harness_result is not None:
                        execution["harness_result"] = harness_result
                    receipt["execution"] = execution
                    record_environment(receipt, executor)
                    if intervention_identity is not None:
                        receipt["intervention"] = collect_intervention(episode, intervention_identity)
                        execution["intervention"] = receipt["intervention"]
                    if execution.get("status") != "completed" or cancelled.is_set():
                        raise SuiteExecutionError("Harness failed, timed out or was cancelled")
                    # Archive the public result before the private evaluator runs. The
                    # evaluator inherits the host's environment, never the builder's
                    # session URL/key overrides.
                    manifest = executor.snapshot(episode / "artifacts")
                    write_json(episode / "artifacts.json", manifest)
                    executor.close()
                    executor_closed = True
                    record_environment(receipt, executor)
                    if attempt:
                        attempt.publish(episode, receipt, manifest)
            with attempt.graders if attempt else nullcontext():
                if cancelled.is_set():
                    raise SuiteExecutionError("Task cancelled before verification")
                score = suite.evaluate(task, workspace, execution, root=episode / "verification")
            write_json(episode / "score.json", score)
            if cancelled.is_set():
                raise SuiteExecutionError("Task cancelled during verification")
            reward = score.get("reward")
            if type(reward) not in {int, float} or not math.isfinite(reward):
                raise SuiteExecutionError("Private verifier did not produce a finite known reward")
            receipt.update(status="completed", reward=reward)
            info = {"skill_rsi": {
                "task_id": task.id, "suite_sha256": suite.digest,
                "harness_id": config.agent.harness.get("id", config.agent.harness["name"]),
                "harness_version": config.agent.harness["version"],
                "receipt": str(episode / "receipt.json"), "capture_owner": capture_owner,
                "metrics": deepcopy(score.get("metrics", {})),
            }}
            if "execution_images" in receipt:
                info["skill_rsi"]["execution_images"] = deepcopy(receipt["execution_images"])
            if attempt:
                info["skill_rsi"]["regraded"] = "regraded_from" in receipt
                info["skill_rsi"]["harness_info"] = deepcopy((harness_result or {}).get("info", {}))
            if "intervention_identity" in receipt:
                info["skill_rsi"]["intervention_identity"] = deepcopy(receipt["intervention_identity"])
            info["skill_rsi"]["train_target"] = config.agent.harness.get("intervention", {}).get(
                "train_target", "task_agent",
            )
            dreaming = config.metadata.get("dreaming")
            if isinstance(dreaming, dict):
                info["dreaming"] = deepcopy(dreaming)
                split = dreaming.get("split")
                if split in {"train", "eval", "val"}:
                    info["dreaming_split"] = "val" if split == "eval" else split
            return TaskResult(
                reward=float(reward), accuracy=score.get("metrics", {}).get("accuracy"),
                finished=harness_result["finished"] if harness_result is not None else True,
                extra_info=info,
            )
        except Exception as exc:
            receipt.update(status="failed", reward=None, error_type=type(exc).__name__)
            raise SuiteExecutionError(
                f"Skill_RSI task failed; retained receipt: {episode / 'receipt.json'}"
            ) from exc
        finally:
            try:
                if executor is not None:
                    try:
                        if not executor_closed:
                            executor.close()
                    finally:
                        record_environment(receipt, executor)
            except Exception as exc:
                receipt.update(status="failed", reward=None, cleanup_error=type(exc).__name__)
                raise SuiteExecutionError(
                    f"Skill_RSI cleanup failed; retained receipt: {episode / 'receipt.json'}"
                ) from exc
            finally:
                with lock:
                    active.pop("executor", None)
                write_json(episode / "receipt.json", receipt)


async def run_task(**kwargs) -> TaskResult:
    """Import registration in each Ray worker, then delegate the original runner."""
    from uni_agent.framework.task_runner import run_task as native_run_task

    sample = (kwargs.get("tools_kwargs") or {}).get("task")
    if not isinstance(sample, dict) or sample.get("name") != TASK_NAME:
        raise ValueError("Skill_RSI runner requires tools_kwargs.task.name=skill_rsi_suite")
    episode_root = kwargs.pop("episode_root", None)
    if episode_root is not None:
        # Runtime output routing can change on continuation without rewriting
        # the frozen task, the catalogue or any previously allocated draws.
        kwargs["tools_kwargs"] = {**kwargs["tools_kwargs"], "task": {**sample, "output_root": episode_root}}
    attempt = kwargs.pop("evaluation_attempt", None)
    if attempt and sample.get("metadata", {}).get("dreaming", {}).get("split") != "eval":
        raise ValueError("Builder snapshots are exclusive to standalone held-out evaluation")
    token = evaluation_attempt.set(attempt)
    try:
        return await native_run_task(**kwargs)
    finally:
        evaluation_attempt.reset(token)


def export_task_configs(
    suite_manifest: str | Path, *, harness: dict[str, Any], output_root: str | Path,
    timeout_seconds: float = 900,
) -> list[dict[str, Any]]:
    """Export task configurations for fresh native rollouts, not prior trajectories.

    A dataset may place each config at tools_kwargs.task and its prompt at
    raw_prompt. Group repeats remain owned by the native trainer. Frozen suite
    public input paths and private evaluator dependencies must exist on workers.
    """
    from ..rollout.suites import load_frozen_suite

    suite = load_frozen_suite(Path(suite_manifest).expanduser().resolve())
    result = []
    for task in suite.tasks():
        if harness.get("runtime") and suite.task_record(task.id)["execution"]["kind"] != "docker":
            raise ValueError("harness.runtime requires a Docker task execution environment")
        if bool(harness.get("task_tools")) != ("task_tools" in suite.task_record(task.id)):
            raise ValueError("Harness and frozen suite disagree about structured task tools")
        config = SkillRSISuiteTaskConfig(
            agent=SkillRSIHarnessConfig(harness=harness), suite_manifest=str(suite.manifest_path),
            suite_sha256=suite.digest, task_id=task.id,
            output_root=str(Path(output_root).expanduser().resolve()),
            timeout_seconds=timeout_seconds, prompt=[{"role": "user", "content": task.instruction}],
            metadata={"skill_rsi": {"suite_sha256": suite.digest, "task_id": task.id}},
        )
        row = config.model_dump(mode="json", exclude_defaults=True)
        # Literal defaults are required as explicit serialized registry keys.
        row["name"] = TASK_NAME
        row["agent"]["name"] = "skill_rsi_harness"
        result.append(row)
    return result
