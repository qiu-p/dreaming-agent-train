"""Compile BrowseComp-Plus indices into two query-blind Librarian bundles."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from pydantic import ValidationError

from ...evidence.io import identifier, write_json
from .schema import PrivateTask, document_path


def _path(root: Path, name: str) -> Path:
    candidate = root / document_path(name)
    if candidate.resolve(strict=True) != candidate or not candidate.is_file():
        raise ValueError("Corpus inputs must be ordinary files inside their declared directory")
    return candidate


def _directory(root, row, field, expected):
    path = root / row[field]
    if path.resolve(strict=True) != root / expected or not path.is_dir():
        raise ValueError(f"Unexpected {field} for corpus")
    return root / expected


def _iter_split(directory: Path, settings: dict):
    if set(settings) != {"executor", "evaluation"}:
        raise ValueError("Expected executor and evaluation configuration")
    root = Path(directory).resolve(strict=True)
    tasks = set()
    with _path(root, "index.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            qid = identifier(str(row["question_id"]))
            if qid in tasks or qid in {".", ".."}:
                raise ValueError("Duplicate or invalid corpus identifier")
            public = _directory(root, row, "agent_query_dir", f"agent_data/{qid}")
            private = _directory(root, row, "privileged_query_dir", f"privileged_data/{qid}")
            documents = [
                {
                    "path": item["relative_path"],
                    "content": _path(public, item["relative_path"]).read_text(encoding="utf-8"),
                }
                for item in row["files"]
            ]
            question = _path(private, "query.txt").read_text(encoding="utf-8").strip()
            answer = _path(private, "answer.txt").read_text(encoding="utf-8").strip()
            try:
                record = PrivateTask(
                    corpus_id=qid,
                    interface="tools",
                    documents=documents,
                    questions=[{"question": question, "answer": answer}],
                    **settings,
                )
            except ValidationError:
                # ValidationError may embed the original private inputs.
                raise ValueError(f"Invalid private Librarian task for corpus {qid}") from None
            tasks.add(qid)
            yield qid, record
    if not tasks:
        raise ValueError("Empty BrowseComp-Plus split")


def read_split(directory: Path, settings: dict) -> dict:
    return {key: record.model_dump() for key, record in _iter_split(directory, settings)}


def convert(train, heldout, output, settings, *, seed=42):
    from .prepare import materialize_indexed

    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".browsecomp-") as tmp:
        bundle = Path(tmp) / "bundles"
        training = materialize_indexed(_iter_split(train, settings), bundle / "train")
        evaluation = materialize_indexed(_iter_split(heldout, settings), bundle / "eval")
        if set(training).intersection(evaluation):
            raise ValueError("Training and held-out corpus identifiers overlap")
        # Match the published experiment order: shuffle index order, not sorted IDs.
        order = list(training)
        random.Random(seed).shuffle(order)
        write_json(bundle / "order.json", order)
        bundle.rename(output)
    return {"train": len(training), "eval": len(evaluation), "seed": seed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "output", "settings"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    print(json.dumps(convert(args.train, args.heldout, args.output, settings, seed=args.seed)))


if __name__ == "__main__":
    main()
