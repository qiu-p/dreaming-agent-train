"""Compile a private corpus specification into deterministic public task inputs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from ...evidence.io import identifier, write_json
from .prompts import builder_instruction
from .runtime import initialize
from .schema import PrivateTask


def materialize(source: dict, output: Path) -> Path:
    """Create a new bundle; existing bundles are never mutated or overwritten."""
    if not isinstance(source, dict) or not source:
        raise ValueError("source must be a nonempty object keyed by task id")
    records = {
        identifier(key): PrivateTask.model_validate(value)
        for key, value in source.items()
    }
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(f"output bundle already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".librarian-prepare-", dir=output.parent
    ) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir(mode=0o700)
        rows, private = [], {}
        for task_id, record in sorted(records.items()):
            public = bundle / "public" / task_id
            for document in record.documents:
                path = public / "raw_docs" / document.path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(document.content, encoding="utf-8")
            manifest = record.public_manifest()
            write_json(public / "manifest.json", manifest)
            initialize(public, manifest)
            rows.append(
                {
                    "id": task_id,
                    "instruction": builder_instruction(record.executor.mode),
                    "public_dir": f"public/{task_id}",
                }
            )
            private[task_id] = record.model_dump()
        write_json(bundle / "tasks.json", rows)
        (bundle / "private").mkdir(mode=0o700)
        private_path = bundle / "private/tasks.json"
        write_json(private_path, private)
        private_path.chmod(0o600)
        os.rename(bundle, output)
    return output / "tasks.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = materialize(
        json.loads(args.source.read_text(encoding="utf-8")), args.output
    )
    print(json.dumps({"manifest": str(manifest)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
