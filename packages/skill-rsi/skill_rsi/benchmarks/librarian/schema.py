"""The public corpus and fixed-model contract, independent of Uni-Agent."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def document_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or value != str(path)
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or "\x00" in value
        or any(part.startswith(".") for part in path.parts)
    ):
        raise ValueError(
            "document path must be a normalized relative path without hidden/traversal parts"
        )
    return value


def validate_snapshot_paths(payload: dict[str, Any]) -> None:
    """Validate untrusted names before upstream materializes them on the host.

    Original generated node IDs and slugs contain only letters, digits and
    underscores. Upstream's loader validates raw paths but not these names.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        raise TypeError("snapshot must contain a files list")
    for record in payload["files"]:
        if not isinstance(record, dict):
            raise TypeError("snapshot files must contain objects")
        for key in ("node_id", "slug"):
            value = record.get(key)
            if (
                not isinstance(value, str)
                or not value
                or not all(c.isalnum() or c == "_" for c in value)
            ):
                raise ValueError(
                    f"unsafe snapshot {key}: expected one alphanumeric/underscore path component"
                )


class SourceDocument(StrictModel):
    path: str
    content: str

    _path = field_validator("path")(document_path)


class EvaluationQuestion(StrictModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class FixedModel(StrictModel):
    backend: Literal["vllm", "gemini", "openrouter"] = "vllm"
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    max_output_tokens: int = Field(default=512, gt=0)

    @field_validator("base_url")
    @classmethod
    def fixed_endpoint(cls, value: str) -> str:
        if value:
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("fixed model base_url must be an HTTP(S) URL")
            if "/sessions/" in parsed.path:
                raise ValueError(
                    "fixed helper models must not use a trainable Gateway session"
                )
            if parsed.username or parsed.password:
                raise ValueError("put credentials in api_key_env, not in the URL")
        return value

    def require_endpoint(self) -> None:
        if not self.base_url or not self.model:
            raise ValueError(
                "model evaluation/execution requires an explicit fixed base_url and model"
            )


class ExecutorConfig(FixedModel):
    # Extractive is a frozen, reproducible baseline, not a learned summarizer.
    mode: Literal["extractive", "model", "builder"] = "extractive"
    max_source_chars: int = Field(default=16000, gt=0)

    @model_validator(mode="after")
    def model_ready(self) -> ExecutorConfig:
        if self.mode == "model":
            self.require_endpoint()
        return self


class EvaluationConfig(StrictModel):
    python_executable: str | None = Field(
        default=None,
        description="Host grader Python; fallback: SKILL_RSI_LIBRARIAN_PYTHON, then current interpreter.",
    )
    mode: Literal["model", "smoke"] = "model"
    answerer: FixedModel = Field(default_factory=FixedModel)
    judge: FixedModel = Field(default_factory=FixedModel)
    reward_mode: Literal["exact", "hybrid", "llm"] = "exact"
    repeats: int = Field(default=1, gt=0, le=32)
    max_turns: int = Field(default=32, gt=0)
    timeout_seconds: float = Field(default=180, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def models_ready(self) -> EvaluationConfig:
        if self.mode == "model":
            self.answerer.require_endpoint()
            if self.reward_mode != "exact":
                self.judge.require_endpoint()
        elif self.reward_mode != "exact":
            raise ValueError(
                "smoke evaluation only supports deterministic exact scoring"
            )
        return self


class PrivateTask(StrictModel):
    """Trusted verifier inputs. This complete record must never enter a workspace."""

    corpus_id: str = Field(min_length=1)
    interface: Literal["cli", "tools"] = "cli"
    documents: list[SourceDocument] = Field(min_length=1)
    questions: list[EvaluationQuestion] = Field(min_length=1)
    executor: ExecutorConfig = Field(default_factory=ExecutorConfig)
    evaluation: EvaluationConfig
    initial_snapshot: dict[str, Any] | None = None

    @model_validator(mode="after")
    def unique_documents(self) -> PrivateTask:
        if self.interface == "tools":
            if self.executor.mode == "builder":
                raise ValueError("Structured tools require a frozen executor")
            if self.executor.api_key_env or self.executor.backend == "gemini":
                raise ValueError("Use a credential-free fixed endpoint or a proxy for container tools")
            url = urlsplit(self.executor.base_url)
            if url.query or url.fragment:
                raise ValueError("The tool model endpoint must not contain query parameters or fragments")
        paths = [document.path for document in self.documents]
        if len(paths) != len(set(paths)):
            raise ValueError("document paths must be unique")
        return self

    def public_manifest(self) -> dict[str, Any]:
        return {
            "corpus_id": self.corpus_id,
            "paths": [document.path for document in self.documents],
            "executor": self.executor.model_dump(),
            "initial_snapshot": self.initial_snapshot,
        }
