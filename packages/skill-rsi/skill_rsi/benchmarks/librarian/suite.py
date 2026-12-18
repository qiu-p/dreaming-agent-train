"""Public workspace preparation and private continuous reward evaluation."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from pydantic import ValidationError

from ...evidence.io import digest, encode
from ..files import contained, file_sha, files
from ..local import ManifestBenchmark
from .grading import grade_in_subprocess
from .records import INDEX_SCHEMA, IndexedRecords
from .schema import PrivateTask, validate_snapshot_paths

LIBRARIAN_REVISION = "27c9d86391b5da9c04e88b920076fa3867782bb9"


class LibrarianBenchmark(ManifestBenchmark):
    def __init__(self, config: dict, base: Path):
        allowed = {
            "kind",
            "manifest",
            "private_manifest",
            "grader_python",
            "image",
            "network",
            "user",
            "security_profile",
        }
        if set(config) - allowed:
            raise ValueError("unsupported Librarian benchmark configuration fields")
        base = Path(base)
        self.private_path = (base / config["private_manifest"]).resolve(strict=True)
        raw = self.private_path.read_bytes()
        self.private_sha256 = digest(raw)
        private = json.loads(raw)
        if not isinstance(private, dict) or not private:
            raise ValueError(
                "private_manifest must be a nonempty object keyed by task id"
            )
        try:
            if private.get("schema") == INDEX_SCHEMA:
                self.records = IndexedRecords(self.private_path, private)
            else:
                self.records = {
                    key: PrivateTask.model_validate(value) for key, value in private.items()
                }
        except ValidationError:
            raise ValueError("invalid private Librarian task definition") from None
        self.grader_python = config.get("grader_python")
        if self.grader_python and (
            "/" in self.grader_python or "\\" in self.grader_python
        ):
            # Resolving bin/python's symlink would escape its virtual environment.
            self.grader_python = os.path.abspath(base / self.grader_python)
        super().__init__(
            base / config["manifest"],
            image=config.get("image"),
            network=config.get("network", "bridge"),
            user=config.get("user"),
            security_profile=config.get("security_profile", "hardened"),
        )
        if set(self.records) != set(self.rows):
            raise ValueError("public and private task ids must match exactly")
        for task in self.tasks():
            if self.private_path.is_relative_to(task.public_dir.resolve()):
                raise ValueError("private evaluation data must be outside public_dir")
            if not isinstance(self.records, IndexedRecords):
                self._validate_public(task)

    def _validate_public(self, task):
        record = self.records[task.id]
        root = task.public_dir
        allowed = {"manifest.json", "state.json", "runtime.json", ".lock"}
        allowed.update("raw_docs/" + item.path for item in record.documents)
        inventory = files(root)
        if set(inventory) != allowed:
            raise ValueError(
                "public Librarian workspace contains missing or unexpected files"
            )
        if isinstance(self.records, IndexedRecords):
            if digest(encode(inventory)) != self.records.entries[task.id]["input_sha256"]:
                raise ValueError("Public Librarian input changed after indexing")
        for document in record.documents:
            if (
                contained(root, "raw_docs/" + document.path).read_bytes()
                != document.content.encode()
            ):
                raise ValueError(
                    "public corpus differs from the trusted verifier corpus"
                )
        if json.loads((root / "manifest.json").read_text()) != record.public_manifest():
            raise ValueError("public manifest differs from the trusted task definition")
        if json.loads((root / "runtime.json").read_text()) != {
            "executor": record.executor.model_dump()
        }:
            raise ValueError(
                "public executor configuration differs from the trusted task definition"
            )
        snapshot = json.loads((root / "state.json").read_text())
        validate_snapshot_paths(snapshot)
        if snapshot.get("question_id") != record.corpus_id:
            raise ValueError("public snapshot has a different corpus identity")
        if set(snapshot.get("visible_raw_doc_paths", [])) != {
            item.path for item in record.documents
        }:
            raise ValueError("public snapshot has a different document set")

    def configuration(self):
        # Only opaque content digests leave the private evaluator domain.
        if file_sha(self.private_path) != self.private_sha256:
            raise RuntimeError(
                "private verifier configuration changed after suite construction"
            )
        if isinstance(self.records, IndexedRecords):
            # The private index already commits to both sides of every corpus.
            # Full inventories are checked when freezing, then again per selected task.
            value = {
                "class": type(self).__name__,
                "manifest_sha256": file_sha(self.manifest),
                "index_schema": INDEX_SCHEMA,
            }
        else:
            value = super().configuration()
        value.update(
            kind="librarian",
            librarian_revision=LIBRARIAN_REVISION,
            private_verifier_sha256=self.private_sha256,
        )
        return value

    def prepare(self, task, workspace):
        self._validate_public(task)
        return super().prepare(task, workspace)

    def validate_frozen_task(self, task_id, input_sha256):
        if isinstance(self.records, IndexedRecords):
            if self.records.entries[task_id]["input_sha256"] != input_sha256:
                raise ValueError("Frozen public input differs from the private index")
            # Fail before invoking a builder when the matching private shard changed.
            self.records[task_id]

    def task_tools(self, task):
        if isinstance(self.records, IndexedRecords):
            executor = self.records.executor
        else:
            record = self.records[task.id]
            if record.interface == "cli":
                return None
            executor = record.executor
        from .prompts import builder_instruction
        from .tools import LibrarianTools

        if task.instruction != builder_instruction(executor.mode, "tools"):
            raise ValueError("Structured tool prompt differs from the trusted task definition")
        binding = {"manifest": LibrarianTools.manifest()}
        if executor.mode == "model":
            binding["base_url"] = executor.base_url
        return binding

    def evaluate(self, task, workspace, execution):
        if file_sha(self.private_path) != self.private_sha256:
            raise RuntimeError(
                "private verifier configuration changed after suite construction"
            )
        record = self.records[task.id]
        snapshot_path = contained(workspace, "state.json")
        if not snapshot_path.is_file():
            return {"reward": 0.0, "metrics": {"status": "missing_snapshot"}}
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        validate_snapshot_paths(snapshot)
        evaluation = record.evaluation.model_dump()
        if self.grader_python:
            evaluation["python_executable"] = self.grader_python
        result = asyncio.run(
            grade_in_subprocess(
                {
                    "corpus_id": record.corpus_id,
                    "snapshot": snapshot,
                    "documents": [item.model_dump() for item in record.documents],
                    "questions": [item.model_dump() for item in record.questions],
                    "evaluation": evaluation,
                },
                timeout=record.evaluation.timeout_seconds,
            )
        )
        return {
            "reward": result.pop("reward"),
            "metrics": {"status": "scored", **result},
        }
