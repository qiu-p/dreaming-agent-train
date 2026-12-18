"""Typed builder interface to the transactional Librarian workspace."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ConfigDict, Field, ValidationError

from ...rollout.tools import ToolResult, ToolSpec, manifest
from .schema import StrictModel


class Arguments(StrictModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Listing(Arguments):
    path: str = "raw_docs"


class Reading(Arguments):
    path: str
    start_line: int = Field(default=1, ge=1)
    num_lines: int = Field(default=30, ge=1, le=100)


class Create(Arguments):
    label: str = Field(min_length=1)
    sources: list[str] = Field(min_length=1)
    instructions: str = ""


class Merge(Arguments):
    label: str = Field(min_length=1)
    children: list[str] = Field(min_length=1)
    instructions: str = ""


class Delete(Arguments):
    paths: list[str] = Field(min_length=1)
    reason: str


class Finish(Arguments):
    pass


_OPERATIONS = {
    "list": (Listing, "List raw_docs or synthetic_fs and their source handles."),
    "read": (Reading, "Read a file by its path or handle."),
    "create": (
        Create,
        "Create a grounded synthetic file from raw sources. A frozen writer follows instructions.",
    ),
    "merge": (Merge, "Combine existing synthetic files into an index using handles from create or merge."),
    "delete": (Delete, "Delete redundant synthetic files by handle, preserving original documents."),
    "finish": (Finish, "Finish constructing the workspace when it is ready for future questions."),
}


class LibrarianTools:
    specs = tuple(
        ToolSpec(name, description, model.model_json_schema())
        for name, (model, description) in _OPERATIONS.items()
    )

    def __init__(self, workspace):
        self.workspace = Path(workspace)

    @classmethod
    def manifest(cls):
        return manifest("librarian", "1", cls.specs)

    def call(self, name: str, arguments: dict) -> ToolResult:
        if name not in _OPERATIONS:
            return ToolResult("Unknown builder operation", "error")
        try:
            values = _OPERATIONS[name][0].model_validate(arguments).model_dump()
        except ValidationError as exc:
            return ToolResult(str(exc)[:350], "error")
        if name == "finish":
            return ToolResult("Workspace submitted.")
        if "label" in values:
            values["title"] = values.pop("label")
        from .runtime import operate

        try:
            observation = operate(self.workspace, name, values)
        except (ValueError, KeyError, IndexError, FileNotFoundError) as exc:
            # Only recoverable errors in the builder's arguments are observations.
            if isinstance(exc, (json.JSONDecodeError, ValidationError)) or (
                isinstance(exc, FileNotFoundError) and exc.filename
            ):
                raise
            return ToolResult(str(exc)[:350], "error")
        text = json.dumps(observation, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        limit = 12000 if name == "list" else 4800
        if len(text) > limit:
            text = text[:limit] + "\n[observation clipped]"
        return ToolResult(text)
