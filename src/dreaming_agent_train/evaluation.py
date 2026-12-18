"""Frozen task-by-harness evaluation matrices using the training config composer."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from .data import Catalog, HarnessSpec, fingerprint, normalize_harnesses, task_row
from .data.models import canonical_json


def paired_seed(namespace: str, task_id: str, repeat: int) -> int:
    """Share the initial random draw across models and harnesses for the same task."""
    key = f"{namespace}:{task_id}:{repeat}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 2147483647


def validate_paired_row(header, row):
    """Check the public identity even when both journals stop before the last cell."""
    repeat = row["repeat"]
    cell = header["cells"].get(row["cell_id"])
    if (
        not cell
        or any(row.get(k) != v for k, v in cell.items())
        or row.get("kind") != "episode"
        or row.get("checkpoint_id") != header["checkpoint_id"]
        or row.get("status") not in {"completed", "failed"}
        or type(repeat) is not int
        or not 0 <= repeat < header["repeats"]
        or row.get("seed") != paired_seed(header["seed_namespace"], cell["task_id"], repeat)
    ):
        raise ValueError("Invalid paired evaluation row")


def evaluation_plan(
    catalog: Catalog, harnesses: list[HarnessSpec | dict], *, split: str = "eval"
) -> list[dict]:
    """Materialize every held-out task under every evaluation-enabled harness.

    No evaluation-specific agent overrides are accepted: prompts, tools, context
    and turn budgets remain exactly those in HarnessSpec.agent. Evaluation-only
    harnesses (train=False) label transfer cells without entering the train mix.
    """
    if split != "eval":
        raise ValueError("evaluation_plan requires the held-out eval split")
    specs = sorted((h for h in normalize_harnesses(harnesses) if h.evaluate), key=lambda h: h.name)
    tasks = catalog.list_latest("eval")
    if not tasks or not specs:
        raise ValueError("evaluation requires enabled held-out tasks and evaluation-enabled harnesses")
    rows = []
    for record in tasks:
        for harness in specs:
            cell = fingerprint([record.task_id, record.revision, record.task, harness.name, harness.agent])
            row = task_row(record, harness, index=cell)
            audit = {"cell_id": cell, "trained_harness": harness.train, "held_out_harness": not harness.train}
            row["extra_info"]["dreaming"].update(audit)
            row["tools_kwargs"]["task"]["metadata"]["dreaming"].update(audit)
            rows.append(row)
    return rows


def write_evaluation_plan(path: str | Path, rows: list[dict]) -> None:
    """Publish an evaluation dataset atomically; no half-written JSONL is observable."""
    if not rows:
        raise ValueError("cannot publish an empty evaluation plan")
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(canonical_json(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
