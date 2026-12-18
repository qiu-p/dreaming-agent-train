"""A small transactional wrapper around the pinned Librarian filesystem.

This module intentionally uses the original library. No local emulation of its
state graph, executor, or Tinker tool interfaces is substituted.
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .schema import ExecutorConfig, document_path, validate_snapshot_paths


def upstream():
    try:
        from environments.synthetic_fs.workspace import (
            FrozenSyntheticFileExecutor,
            SyntheticFilesystemState,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Librarian runtime is missing. Install the pinned librarian-agents[builder] dependencies "
            "or use the supplied librarian Docker image."
        ) from exc
    return SyntheticFilesystemState, FrozenSyntheticFileExecutor


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".state-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def locked(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def initialize(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    state_cls, _ = upstream()
    allowed = {"corpus_id", "paths", "executor", "initial_snapshot"}
    if set(manifest) - allowed:
        raise ValueError(
            "builder manifest contains unsupported fields; privileged questions belong on the host"
        )
    paths = [document_path(path) for path in manifest["paths"]]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("manifest requires nonempty, unique document paths")
    corpus_id = manifest["corpus_id"]
    if not isinstance(corpus_id, str) or not corpus_id.strip():
        raise ValueError("corpus_id must be nonempty")
    executor = ExecutorConfig.model_validate(manifest.get("executor", {}))
    raw_root = (root / "raw_docs").resolve()
    for path in paths:
        resolved = (raw_root / path).resolve()
        if not resolved.is_relative_to(raw_root) or not resolved.is_file():
            raise ValueError(f"source document is missing or escapes raw_docs: {path}")
    with locked(root):
        state_path = root / "state.json"
        if state_path.exists():
            raise ValueError(
                "workspace already initialized; use a fresh sandbox per attempt"
            )
        snapshot = manifest.get("initial_snapshot")
        if snapshot is not None:
            validate_snapshot_paths(snapshot)
        state = (
            state_cls.from_snapshot(snapshot, raw_doc_root=raw_root)
            if snapshot is not None
            else state_cls(raw_root, paths, corpus_id)
        )
        if state.question_id != corpus_id or set(state.visible_raw_doc_paths) != set(
            paths
        ):
            raise ValueError(
                "initial snapshot identity/documents differ from the corpus"
            )
        atomic_json(root / "runtime.json", {"executor": executor.model_dump()})
        atomic_json(state_path, state.to_snapshot())
    return {"initialized": True, "corpus_id": corpus_id, "documents": len(paths)}


def operate(root: Path, operation: str, args: dict[str, Any]) -> dict[str, Any]:
    state_cls, executor_cls = upstream()
    with locked(root):
        state_path = root / "state.json"
        snapshot = json.loads(state_path.read_text(encoding="utf-8"))
        validate_snapshot_paths(snapshot)
        state = state_cls.from_snapshot(
            snapshot, raw_doc_root=(root / "raw_docs").resolve()
        )
        if operation == "snapshot":
            return state.to_snapshot()
        if operation == "list":
            return state.list_entries(args.get("path", "."))
        if operation == "read":
            return state.read_lines(
                args["path"], args.get("start_line", 1), args.get("num_lines", 100)
            )
        config = ExecutorConfig.model_validate(
            json.loads((root / "runtime.json").read_text())["executor"]
        )
        executor = (
            None
            if config.mode == "builder"
            else executor_cls(
                backend=config.backend,
                model="local-extractive-v1"
                if config.mode == "extractive"
                else config.model,
                base_url=os.environ.get("SKILL_RSI_TOOL_BASE_URL", config.base_url),
                api_key_env=config.api_key_env,
                deterministic=config.mode == "extractive",
                max_source_chars=config.max_source_chars,
                max_output_tokens=config.max_output_tokens,
                temperature=0,
            )
        )
        if operation == "create":
            text = args.get("text", "")
            if executor is not None:
                text = executor.generate_cluster_text(
                    state=state,
                    title=args["title"],
                    input_paths=args["sources"],
                    generation_instructions=args.get("instructions", ""),
                )
            result = state.create_cluster(
                title=args["title"],
                input_paths=args["sources"],
                cluster_text=text,
                parent_path=args.get("parent"),
            )
        elif operation == "merge":
            text = args.get("text", "")
            if executor is not None:
                text = executor.generate_merge_summary_text(
                    state=state,
                    title=args["title"],
                    child_paths=args["children"],
                    generation_instructions=args.get("instructions", ""),
                )
            result = state.merge_clusters(
                title=args["title"],
                child_paths=args["children"],
                merge_summary_text=text,
                parent_path=args.get("parent"),
            )
        elif operation == "delete":
            result = state.delete(
                target_paths=args["paths"], reason=args.get("reason", "")
            )
        else:
            raise ValueError(f"unknown filesystem operation: {operation}")
        # A failed operation never publishes its partially mutated in-memory state.
        atomic_json(state_path, state.to_snapshot())
        return result
