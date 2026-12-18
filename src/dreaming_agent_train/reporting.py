"""Paired evaluation summaries over versioned, append-only outcome journals."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .evaluation import validate_paired_row


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        header = json.loads(next(stream, "{}"))
        if (
            header.get("kind") != "run"
            or header.get("schema_version") != 2
            or not header.get("checkpoint_id")
            or not header.get("cells")
            or type(header.get("repeats")) is not int
            or header["repeats"] < 1
        ):
            raise ValueError("Paired reporting requires versioned evaluation journals")
        rows = {}
        for line in stream:
            row = json.loads(line)
            key = (row["task_id"], row["revision"], row["harness"], row["repeat"])
            validate_paired_row(header, row)
            if key in rows and rows[key]["status"] == "completed":
                raise ValueError("Duplicate completed evaluation cell")
            rows[key] = row
    return header, rows


def compare(baseline, candidate):
    left, control = _read(baseline)
    right, treatment = _read(candidate)
    if any(left[key] != right[key] for key in ("plan_digest", "seed_namespace", "cells", "repeats")):
        raise ValueError("Paired results must use the same plan, repeats and seed namespace")
    if left["checkpoint_id"] == right["checkpoint_id"]:
        raise ValueError("Use two distinct checkpoint identities")
    by_harness = defaultdict(lambda: {"incomplete": 0, "pairs": [], "task_deltas": defaultdict(list)})
    expected = {
        (cell["task_id"], cell["revision"], cell["harness"], repeat)
        for cell in left["cells"].values()
        for repeat in range(left["repeats"])
    }
    if len(expected) != len(left["cells"]) * left["repeats"]:
        raise ValueError("Duplicate task and harness in the paired plan")
    for key in sorted(expected):
        a, b = control.get(key), treatment.get(key)
        group = by_harness[key[2]]
        if not a or not b or a["status"] != "completed" or b["status"] != "completed":
            group["incomplete"] += 1
            continue
        if any(
            a.get(k) != b.get(k)
            for k in ("seed", "cell_id", "harness_digest", "suite_sha256", "task_digest", "execution_images")
        ):
            raise ValueError("Incompatible paired tasks, harnesses, images or verifier revisions")
        group["pairs"].append((a, b))
        group["task_deltas"][key[0]].append(b["reward"] - a["reward"])
    for group in by_harness.values():
        pairs = group.pop("pairs")
        deltas = [fmean(values) for values in group.pop("task_deltas").values()]
        group.update(
            paired_episodes=len(pairs),
            paired_tasks=len(deltas),
            baseline_reward=fmean(a["reward"] for a, _ in pairs) if pairs else None,
            candidate_reward=fmean(b["reward"] for _, b in pairs) if pairs else None,
            mean_task_reward_delta=fmean(deltas) if deltas else None,
            wins=sum(d > 0 for d in deltas),
            ties=sum(d == 0 for d in deltas),
            losses=sum(d < 0 for d in deltas),
        )
        metrics = defaultdict(list)
        for a, b in pairs:
            for name in ("accuracy", "finished"):
                if a.get(name) is not None and b.get(name) is not None:
                    metrics[name].append(float(b[name]) - float(a[name]))
            for name in a.get("metrics", {}).keys() & b.get("metrics", {}).keys():
                metrics[name].append(b["metrics"][name] - a["metrics"][name])
        group["mean_episode_deltas"] = {name: fmean(values) for name, values in metrics.items()}
    return {
        "baseline": left["checkpoint_id"],
        "candidate": right["checkpoint_id"],
        "by_harness": dict(by_harness),
    }
