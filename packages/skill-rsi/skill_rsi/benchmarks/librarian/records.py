"""Host-only, digest-bound per-corpus records for large structured Librarian suites."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from ...evidence.io import digest, identifier, inside
from .schema import ExecutorConfig, PrivateTask

INDEX_SCHEMA = "librarian.private-index.v1"


class IndexedRecords(Mapping):
    """The small index is frozen once. Opening an episode reads only its own corpus."""

    def __init__(self, path: Path, index: dict):
        self.root = path.parent
        if set(index) != {"schema", "executor", "tasks"}:
            raise ValueError("Unexpected Librarian private index fields")
        self.executor = ExecutorConfig.model_validate(index["executor"])
        self.entries = index["tasks"]
        if not isinstance(self.entries, dict) or not self.entries:
            raise ValueError("Missing indexed Librarian tasks")
        for task_id, entry in self.entries.items():
            identifier(task_id)
            if (
                not isinstance(entry, dict)
                or set(entry) != {"private_sha256", "input_sha256"}
                or not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in entry.values())
            ):
                raise ValueError("Invalid indexed task digests")

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __getitem__(self, task_id):
        entry = self.entries[task_id]
        raw = inside(self.root, f"records/{task_id}.json").read_bytes()
        if digest(raw) != entry["private_sha256"]:
            raise ValueError("Private Librarian record changed after indexing")
        try:
            record = PrivateTask.model_validate_json(raw)
        except ValidationError:
            raise ValueError("Invalid indexed Librarian record") from None
        if record.interface != "tools" or record.corpus_id != task_id or record.executor != self.executor:
            raise ValueError("Indexed Librarian task identity or tool configuration changed")
        return record
