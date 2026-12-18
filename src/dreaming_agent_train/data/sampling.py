"""Choose a training task without encoding experiment names in the catalogue."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .models import TaskRecord, fingerprint


def normalize_sampling(value, *, base: Path | None = None) -> dict:
    if value is None:
        return {"strategy": "weighted_random"}
    if not isinstance(value, dict) or set(value) - {"strategy", "order_file", "sha256"}:
        raise ValueError("Invalid data.sampling settings")
    strategy = value.get("strategy")
    if strategy not in {"weighted_random", "sequential", "fixed_order"}:
        raise ValueError("Unknown sampling strategy")
    if strategy != "fixed_order":
        if len(value) != 1:
            raise ValueError("Only fixed_order uses an order_file")
        return dict(value)
    path = value.get("order_file")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("fixed_order requires an order_file")
    result = {
        "strategy": strategy,
        "order_file": str(((base or Path.cwd()) / Path(path).expanduser()).resolve()),
    }
    if "sha256" in value:
        result["sha256"] = value["sha256"]
    return result


@dataclass(frozen=True)
class SamplingPlan:
    strategy: str = "weighted_random"
    order: tuple[str, ...] = ()
    sha256: str | None = None

    @classmethod
    def load(cls, value=None) -> SamplingPlan:
        config = normalize_sampling(value)
        if config["strategy"] != "fixed_order":
            return cls(strategy=config["strategy"])
        data = Path(config["order_file"]).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if config.get("sha256", actual) != actual:
            raise ValueError("Sampling order_file digest changed")
        order = json.loads(data)
        if (
            not isinstance(order, list)
            or not order
            or not all(isinstance(key, str) and key.strip() for key in order)
            or len(set(order)) != len(order)
        ):
            raise ValueError("order_file must contain a nonempty array of unique task IDs")
        return cls(config["strategy"], tuple(order), actual)

    def identity(self, records: list[TaskRecord], slots: int) -> dict:
        if self.strategy == "weighted_random":
            # Preserve historical config text, PRNG seeds and draw journals.
            return {}
        if slots > len(records):
            raise ValueError("Ordered sampling would exhaust the frozen task set")
        if self.strategy == "fixed_order" and set(self.order) != {r.task_id for r in records}:
            raise ValueError("Sampling order must match all enabled training tasks exactly")
        return {
            "sampling": {
                "strategy": self.strategy,
                "order_sha256": self.sha256,
                "tasks_sha256": fingerprint([r.model_dump() for r in records]),
            }
        }

    def select(self, records: list[TaskRecord], slot: int, rng) -> TaskRecord:
        if self.strategy == "fixed_order":
            return next(record for record in records if record.task_id == self.order[slot])
        if self.strategy == "sequential":
            return records[slot]  # _latest is ordered by task_id
        return rng.choices(records, weights=[r.weight for r in records], k=1)[0]
