"""Pinned verl Dataset contract with live SQLite allocation and frozen evaluation rows.

A run is one finite virtual epoch. Size slots for the planned number of prompt
allocations (including refill headroom), disable dataloader shuffling/workers,
and checkpoint the catalogue alongside verl. An already allocated slot never
changes; future slots see atomically imported revisions. This is intentionally
not an IterableDataset or a second training queue.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import torch
from torch.utils.data import Dataset

from .catalog import Catalog
from .models import normalize_harnesses, reject_credentials
from .sampling import SamplingPlan


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_plain(v) for v in value]
    return value


class LiveTaskDataset(Dataset):
    """Constructed by verl.create_rl_dataset, not by a custom trainer.

    data_files is either ["catalog:///absolute/path.sqlite?split=train"] or one
    or more JSONL files emitted by write_evaluation_plan. No tokenizer is called:
    Uni-Agent's Gateway exclusively owns initial prompt encoding and exact
    generation-time token/logprob capture.
    """

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = _plain(config)
        self.data_files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.serialize_dataset = True
        self.catalog = None
        self.rows = None
        self._completed_live_pass = False
        if not self.data_files:
            raise ValueError("data_files must contain a catalogue URI or evaluation JSONL files")
        live = [p for p in self.data_files if str(p).startswith("catalog:")]
        if live:
            if len(self.data_files) != 1:
                raise ValueError("a live dataset must use exactly one catalogue URI")
            uri = urlsplit(str(live[0]))
            if uri.netloc or not uri.path.startswith("/"):
                raise ValueError("catalogue URI must use an absolute local path: catalog:///path.sqlite")
            query = parse_qs(uri.query, strict_parsing=True)
            if set(query) - {"split"} or query.get("split", ["train"]) != ["train"]:
                raise ValueError("live catalogue URI only supports split=train; freeze evaluation rows")
            path = Path(unquote(uri.path)).expanduser()
            if not path.is_file():
                raise ValueError(f"catalogue does not exist: {path}")
            options = self.config.get("dreaming", {})
            self.run_id = options.get("run_id")
            if not isinstance(self.run_id, str) or not self.run_id.strip():
                raise ValueError("data.dreaming.run_id is required for durable resume identities")
            self.seed = options.get("seed", 0)
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise ValueError("data.dreaming.seed must be an integer")
            self.slots = options.get("slots")
            if isinstance(self.slots, bool) or not isinstance(self.slots, int) or self.slots < 1:
                raise ValueError("data.dreaming.slots must be a positive virtual epoch length")
            if max_samples > 0:
                self.slots = min(self.slots, max_samples)
            self.harnesses = normalize_harnesses(options.get("harnesses", []))
            if not any(h.train for h in self.harnesses):
                raise ValueError("the live dataset needs at least one training harness")
            self.catalog = Catalog(path)
            self.sampling = SamplingPlan.load(options.get("sampling"))
            if self.sampling.strategy != "weighted_random":
                self.sampling.identity(self.catalog.list_latest("train"), self.slots)
        else:
            self.rows = []
            for path in self.data_files:
                with Path(path).expanduser().open(encoding="utf-8") as stream:
                    for number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict) or not isinstance(row.get("raw_prompt"), list):
                            raise ValueError(f"invalid evaluation row in {path}:{number}")
                        task = row.get("tools_kwargs", {}).get("task")
                        if not isinstance(task, dict) or not task.get("name"):
                            raise ValueError(f"evaluation row missing tools_kwargs.task in {path}:{number}")
                        reject_credentials(row)
                        self.rows.append(row)
            if max_samples > 0:
                self.rows = self.rows[:max_samples]
            if not self.rows:
                raise ValueError("evaluation dataset is empty")

    def __len__(self):
        return self.slots if self.catalog is not None else len(self.rows)

    def __getitem__(self, item):
        if not isinstance(item, int) or isinstance(item, bool) or not 0 <= item < len(self):
            raise IndexError(item)
        if self.catalog is not None:
            # The pinned async trainer wraps its DataLoader after StopIteration,
            # independently of total_epochs. Replaying this instance would turn a
            # live dataset into a silent static cycle. A resumed process creates
            # a fresh instance and recovers its cursor from StatefulDataLoader.
            if self._completed_live_pass:
                raise RuntimeError(
                    "live dataset virtual slots exhausted; reserve more refill headroom "
                    "under a new run_id instead of recycling allocated slots"
                )
            row = self.catalog.sample_slot(
                run_id=self.run_id, slot=item, seed=self.seed, slots=self.slots, harnesses=self.harnesses,
                sampling=self.sampling,
            )
            self._completed_live_pass = item == len(self) - 1
        else:
            row = copy.deepcopy(self.rows[item])
        # Match pinned verl RLHFDataset.__getitem__: Gateway handles all real tokens.
        row["dummy_tensor"] = torch.tensor([0], dtype=torch.uint8)
        row.setdefault("tools_kwargs", {})
        row.setdefault("interaction_kwargs", {})
        row.setdefault("index", item)
        return row

    def resume_dataset_state(self):
        """torchdata restores its cursor; our durable slot journal supplies original rows."""
        if self.catalog is not None and not self.catalog.path.is_file():
            raise FileNotFoundError("resume requires the original catalogue and draw journal")
