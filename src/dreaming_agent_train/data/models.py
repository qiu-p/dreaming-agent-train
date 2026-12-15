"""Small, serialization-only contracts shared by ingestion, training and evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def reject_credentials(value: Any, path: str = "config") -> None:
    """Persist environment-variable names, never inline credential fields."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"api_key", "api_token", "access_token", "password", "secret", "token"}:
                if item not in (None, ""):
                    raise ValueError(f"{path}.{key}: use a credential environment-variable reference")
            reject_credentials(item, f"{path}.{key}")
    elif isinstance(value, list):
        for item in value:
            reject_credentials(item, path)
    elif isinstance(value, str) and value.startswith(("http://", "https://")):
        parsed = urlsplit(value)
        if parsed.username or parsed.password:
            raise ValueError(f"{path}: URLs must not contain credentials")


class TaskRecord(BaseModel):
    """Every change, including disabling a task, requires a new integer revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str = Field(min_length=1)
    revision: int = Field(ge=1, strict=True)
    task: dict[str, Any]
    split: Literal["train", "eval"] = "train"
    weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    enabled: bool = True

    @field_validator("task_id")
    @classmethod
    def valid_id(cls, value: str) -> str:
        if value != value.strip() or any(ord(c) < 32 for c in value):
            raise ValueError("task_id must be printable and have no surrounding whitespace")
        return value

    @field_validator("task")
    @classmethod
    def task_contract(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value.get("name"), str) or not value["name"]:
            raise ValueError("task.name must name a registered Uni-Agent Task")
        if not isinstance(value.get("prompt", []), list):
            raise ValueError("task.prompt must be a message list")
        if not isinstance(value.get("metadata", {}), dict):
            raise ValueError("task.metadata must be a mapping")
        if "dreaming" in value.get("metadata", {}):
            raise ValueError("task.metadata.dreaming is reserved for sampling provenance")
        reject_credentials(value)
        canonical_json(value)
        return copy.deepcopy(value)


class HarnessSpec(BaseModel):
    """The exact agent configuration is shared by training and evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    agent: dict[str, Any]
    weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    train: bool = True
    evaluate: bool = True

    @model_validator(mode="after")
    def training_weight(self) -> HarnessSpec:
        if self.train and self.weight <= 0:
            raise ValueError("training harnesses require positive weight; use train=false to exclude one")
        return self

    @field_validator("agent")
    @classmethod
    def agent_contract(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value.get("name"), str) or not value["name"]:
            raise ValueError("harness.agent.name is required")
        reject_credentials(value)
        canonical_json(value)
        return copy.deepcopy(value)


def normalize_harnesses(values: list[HarnessSpec | dict[str, Any]]) -> list[HarnessSpec]:
    result = [HarnessSpec.model_validate(v.model_dump() if isinstance(v, HarnessSpec) else v) for v in values]
    if len({v.name for v in result}) != len(result):
        raise ValueError("harness names must be unique")
    return result


def compose_task(record: TaskRecord, harness: HarnessSpec) -> dict[str, Any]:
    """Replace the harness as one unit; never merge incompatible tool/budget defaults."""
    task = copy.deepcopy(record.task)
    task["agent"] = copy.deepcopy(harness.agent)
    task.setdefault("metadata", {})["dreaming"] = {
        "task_id": record.task_id,
        "revision": record.revision,
        "split": record.split,
        "task_digest": fingerprint(record.task),
        "harness": harness.name,
        "harness_digest": fingerprint(harness.agent),
    }
    return task


def task_row(record: TaskRecord, harness: HarnessSpec, *, index: int | str) -> dict[str, Any]:
    """Raw prompts are encoded only by Uni-Agent's Gateway, never reconstructed here."""
    task = compose_task(record, harness)
    provenance = dict(task["metadata"]["dreaming"])
    return {
        "raw_prompt": copy.deepcopy(task.get("prompt", [])),
        "tools_kwargs": {"task": task},
        "interaction_kwargs": {},
        "agent_name": harness.name,
        "data_source": task["name"],
        "reward_model": {"style": "rule", "ground_truth": None},
        "index": index,
        "extra_info": {"index": index, "dreaming": provenance},
    }
