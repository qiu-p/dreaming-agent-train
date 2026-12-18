"""Host-only handoff between a completed evaluation builder and the private grader."""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore

from ..benchmarks.files import copy_public, files
from ..evidence.io import digest, encode, read_json, write_json


@dataclass(frozen=True)
class EvaluationAttempt:
    builders: BoundedSemaphore
    graders: BoundedSemaphore
    cache: Path
    identity: str
    grade_only: bool = False

    def publish(self, episode, receipt, inventory):
        # Publish only after the harness has terminated, Docker cleanup succeeded
        # and a complete public snapshot was copied into the host evidence tree.
        record = {
            "identity": self.identity,
            "episode": episode.name,
            "task_id": receipt["task_id"],
            "suite_sha256": receipt["suite_sha256"],
            "harness": receipt["harness"],
            "execution": receipt["execution"],
            "execution_images": receipt.get("execution_images"),
            "artifacts_sha256": digest(encode(inventory)),
        }
        write_json(episode / "built.json", record)
        self.cache.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(self.cache, {"episode": episode.name, "sha256": digest(encode(record))})

    def restore(self, episode, receipt):
        if not self.cache.exists():
            if self.grade_only:
                raise ValueError("No verified builder snapshot for this evaluation cell")
            return False
        pointer = read_json(self.cache)
        name = pointer["episode"]
        if not re.fullmatch(re.escape(receipt["task_id"]) + r"-[a-f0-9]{32}", name):
            raise ValueError("Invalid cached episode name")
        source = episode.parent / name
        if source.is_symlink():
            raise ValueError("Cached episode cannot be a symbolic link")
        record = read_json(source / "built.json")
        if (
            record["identity"] != self.identity
            or digest(encode(record)) != pointer["sha256"]
            or record["episode"] != name
            or record["execution"]["status"] != "completed"
            or any(record[key] != receipt[key] for key in ("task_id", "suite_sha256", "harness"))
        ):
            raise ValueError("Cached builder identity mismatch")
        copy_public(source / "artifacts", episode / "workspace")
        if digest(encode(files(episode / "workspace"))) != record["artifacts_sha256"]:
            raise ValueError("Cached public workspace digest mismatch")
        receipt.update(regraded_from=name, execution=record["execution"])
        if record.get("execution_images"):
            receipt["execution_images"] = record["execution_images"]
        return True


# Explicitly provided by standalone evaluation only. asyncio.to_thread copies
# the per-task context. Neither semaphores nor cache paths enter model requests.
evaluation_attempt: ContextVar[EvaluationAttempt | None] = ContextVar("evaluation_attempt", default=None)
