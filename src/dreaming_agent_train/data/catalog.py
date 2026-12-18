"""Transactional, append-only task versions and durable live-dataset draw identities."""

from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .models import HarnessSpec, TaskRecord, canonical_json, fingerprint, normalize_harnesses, task_row


class Catalog:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value INTEGER NOT NULL);
                INSERT OR IGNORE INTO metadata VALUES ('schema_version', 1);
                INSERT OR IGNORE INTO metadata VALUES ('generation', 0);
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT NOT NULL, revision INTEGER NOT NULL, split TEXT NOT NULL,
                    enabled INTEGER NOT NULL, weight REAL NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (task_id, revision)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    namespace TEXT PRIMARY KEY, config TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS draws (
                    namespace TEXT NOT NULL REFERENCES runs(namespace), slot INTEGER NOT NULL,
                    generation INTEGER NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (namespace, slot)
                );
            """)
            if db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0] != 1:
                raise ValueError("unsupported catalogue schema version")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def backup(self, destination: str | Path) -> None:
        """Take a consistent SQLite snapshot, including committed WAL and draw history."""
        target = Path(destination).expanduser().resolve()
        if target == self.path:
            raise ValueError("backup destination must differ from the live catalogue")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as source:
            destination_db = sqlite3.connect(target)
            try:
                source.backup(destination_db)
            finally:
                destination_db.close()

    @property
    def generation(self) -> int:
        with self._connect() as db:
            return db.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()[0]

    def import_records(self, records: list[TaskRecord | dict]) -> int:
        """Validate the entire batch first, then commit all versions or none."""
        parsed = [
            TaskRecord.model_validate(v.model_dump() if isinstance(v, TaskRecord) else v) for v in records
        ]
        inserted = 0
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for record in parsed:
                payload = canonical_json(record.model_dump())
                old = db.execute(
                    "SELECT payload FROM tasks WHERE task_id=? AND revision=?",
                    (record.task_id, record.revision),
                ).fetchone()
                if old:
                    if old[0] != payload:
                        raise ValueError(
                            f"immutable task revision conflict: {record.task_id}@{record.revision}"
                        )
                    continue
                # Keep train/eval identity disjoint even if the task changes later.
                split = db.execute(
                    "SELECT split FROM tasks WHERE task_id=? LIMIT 1", (record.task_id,)
                ).fetchone()
                if split and split[0] != record.split:
                    raise ValueError(f"task split cannot change: {record.task_id}")
                db.execute(
                    "INSERT INTO tasks VALUES (?,?,?,?,?,?)",
                    (record.task_id, record.revision, record.split, record.enabled, record.weight, payload),
                )
                inserted += 1
            if inserted:
                db.execute("UPDATE metadata SET value=value+1 WHERE key='generation'")
        return inserted

    def import_jsonl(self, path: str | Path) -> int:
        records = []
        with Path(path).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    records.append(TaskRecord.model_validate(json.loads(line)))
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"invalid task record at line {number}") from exc
        return self.import_records(records)

    @staticmethod
    def _latest(db: sqlite3.Connection, split: str | None, enabled_only: bool) -> list[TaskRecord]:
        rows = db.execute("""
            SELECT t.payload FROM tasks t JOIN
            (SELECT task_id, MAX(revision) AS revision FROM tasks GROUP BY task_id) latest
            USING (task_id,revision) ORDER BY t.task_id
        """).fetchall()
        records = [TaskRecord.model_validate_json(row[0]) for row in rows]
        return [r for r in records if (split is None or r.split == split) and (r.enabled or not enabled_only)]

    def list_latest(self, split: str | None = None, enabled_only: bool = True) -> list[TaskRecord]:
        if split not in {None, "train", "eval"}:
            raise ValueError("split must be train or eval")
        with self._connect() as db:
            return self._latest(db, split, enabled_only)

    def get(self, task_id: str, revision: int) -> TaskRecord:
        with self._connect() as db:
            row = db.execute(
                "SELECT payload FROM tasks WHERE task_id=? AND revision=?", (task_id, revision)
            ).fetchone()
        if row is None:
            raise KeyError((task_id, revision))
        return TaskRecord.model_validate_json(row[0])

    def sample_slot(
        self,
        *,
        run_id: str,
        slot: int,
        seed: int,
        slots: int,
        harnesses: list[HarnessSpec],
        split: str = "train",
    ) -> dict:
        """First read allocates a slot atomically. Retries/resumes return its exact original row.

        Catalogue changes affect only unallocated slots. Keep this SQLite database with
        the trainer checkpoint. A new run_id starts new draws; it does not erase history.
        """
        if not run_id or not 0 <= slot < slots:
            raise ValueError("run_id and a slot within the configured virtual epoch are required")
        selected_harnesses = sorted(
            (h for h in normalize_harnesses(harnesses) if h.train), key=lambda h: h.name
        )
        if split != "train":
            raise ValueError("live sampling is train-only; materialize evaluation_plan for held-out tasks")
        if not selected_harnesses:
            raise ValueError("at least one training harness is required")
        namespace = f"{run_id}:{split}"
        run_config = canonical_json(
            {
                "seed": seed,
                "slots": slots,
                "split": split,
                "harnesses": [h.model_dump() for h in selected_harnesses],
            }
        )
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT config FROM runs WHERE namespace=?", (namespace,)).fetchone()
            if old and old[0] != run_config:
                raise ValueError("run_id already has a different sampling configuration; use a new run_id")
            db.execute("INSERT OR IGNORE INTO runs VALUES (?,?)", (namespace, run_config))
            previous = db.execute(
                "SELECT payload FROM draws WHERE namespace=? AND slot=?", (namespace, slot)
            ).fetchone()
            if previous:
                return json.loads(previous[0])
            records = self._latest(db, split, True)
            if not records:
                raise ValueError("no enabled training tasks in catalogue")
            generation = db.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()[0]
            rng = random.Random(fingerprint([seed, slot, generation, run_config]))
            if run_id.startswith("builder-ab-"):
                # Immutable, shuffled order for the paired benchmark. Never resample a corpus.
                if generation != 1 or slot >= len(records):
                    raise ValueError("benchmark catalog changed or exhausted")
                record = sorted(records, key=lambda r: r.task_id)[slot]
            else:
                record = rng.choices(records, weights=[r.weight for r in records], k=1)[0]
            harness = rng.choices(selected_harnesses, weights=[h.weight for h in selected_harnesses], k=1)[0]
            row = task_row(record, harness, index=slot)
            audit = {
                "run_id": run_id,
                "slot": slot,
                "catalog_generation": generation,
                "group_id": fingerprint([namespace, slot, record.task_id, record.revision, harness.name]),
            }
            row["extra_info"]["dreaming"].update(audit)
            row["tools_kwargs"]["task"]["metadata"]["dreaming"].update(audit)
            db.execute(
                "INSERT INTO draws VALUES (?,?,?,?)", (namespace, slot, generation, canonical_json(row))
            )
            return row
