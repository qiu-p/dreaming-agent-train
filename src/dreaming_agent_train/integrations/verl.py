"""Explicit, revision-bound integration with the pinned verl v1 worker.

This module is importable without torch. Only the three opt-in call sites in
patches/verl/integration.patch import the runtime helpers. No global monkeypatches.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from ..bootstrap import read_lock, source_status


def patch_status(upstream: Path, action: str = "check") -> dict:
    root = Path(__file__).resolve().parents[3]
    patch = root / "patches/verl"
    version = json.loads((patch / "manifest.json").read_text())
    source = next(item for item in read_lock(root / "upstream.lock.json") if item["name"] == "verl")
    upstream = Path(upstream).resolve(strict=True)
    checkout = upstream / "verl"
    entry = {**source, "destination": "verl"}
    if version["commit"] != source["commit"] or not source_status(upstream, entry)["valid"]:
        raise ValueError("Select the pinned verl checkout from upstream.lock.json")
    if action not in {"check", "apply", "revert"}:
        raise ValueError("Unknown patch action")

    def state():
        states = set()
        for name, expected in version["files"].items():
            path = checkout / name
            if path.resolve(strict=True) != path or not path.is_relative_to(checkout):
                raise ValueError("Unexpected path in verl patch")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual not in expected.values():
                raise ValueError(
                    f"Unexpected verl source hash for {name}. Keep local modifications separate."
                )
            states.add("original" if actual == expected["original"] else "patched")
        if len(states) != 1:
            raise ValueError("Partial verl patch detected")
        return states.pop()

    current = state()
    target = {"apply": "patched", "revert": "original"}.get(action, current)
    if current != target:
        command = ["git", "-c", "core.autocrlf=false", "apply", "--no-index", "--whitespace=error"]
        if action == "revert":
            command.append("--reverse")
        diff = (patch / "integration.patch").read_text(encoding="utf-8").encode()
        for options in (["--check"], []):
            result = subprocess.run([*command, *options, "-"], input=diff, cwd=checkout, capture_output=True)
            if result.returncode:
                raise ValueError(f"Cannot {action} verl patch: {result.stderr.decode(errors='replace')}")
        if state() != target:
            raise RuntimeError("Unexpected post-patch state")
    return {"commit": version["commit"], "status": target}


def require_integration(config, upstream):
    options = config.data.dreaming
    if options.get("guard_empty_batches") or options.get("observers", {}).get("rollout", {}).get("enabled"):
        if patch_status(upstream)["status"] != "patched":
            raise ValueError("This recipe requires 'dream-train verl-patch --apply' on all training nodes")


def _flat(tensor):
    return tensor.values() if tensor.is_nested else tensor


def valid_batches(dataloader, group, device):
    """Agree on positions before any backward or scheduler update on any DP rank."""
    import torch

    batches = list(dataloader)
    if not batches:
        raise RuntimeError("No mini-batches to train")
    flags = [
        _flat(batch["loss_mask"] if "loss_mask" in batch else batch["response_mask"]).any()
        for batch in batches
    ]
    keep = torch.stack(flags).to(device=device, dtype=torch.int32)
    torch.distributed.all_reduce(keep, op=torch.distributed.ReduceOp.MAX, group=group)
    valid = [batch for batch, flag in zip(batches, keep.tolist(), strict=True) if flag]
    if not valid:
        raise RuntimeError("Training step has no globally valid response tokens")
    return valid, len(batches) - len(valid)


def guarded_loss(original, config, output, data, group):
    """Preserve the autograd graph for an empty local shard, even for nonfinite logits."""
    from verl.utils.metric.utils import AggregationType, Metric

    empty = not _flat(data["response_mask"]).any()
    if empty:
        if not data["batch_num_tokens"] > 0:
            raise RuntimeError("Training step has no globally valid response tokens")
        # Sum an empty view instead of multiplying potentially infinite values by zero.
        loss = sum(_flat(output[key]).reshape(-1)[:0].float().sum() for key in ("log_probs", "sc_correction"))
        stats = {"actor/pg_loss": Metric(value=0.0, aggregation=AggregationType.SUM)}
    else:
        loss, stats = original(config, output, data, group)
    stats["actor/empty_microbatch"] = Metric(value=float(empty), aggregation=AggregationType.SUM)
    return loss, stats


def aggregate_metrics(metrics):
    """TIS diagnostic means may have fewer observations on a partially empty rank."""
    from verl.utils.metric.utils import AggregationType, Metric

    if len({len(m.values) for m in metrics}) > 1 and all(
        m.aggregation == AggregationType.MEAN for m in metrics
    ):
        values = [v for m in metrics for v in m.values]
        return float(sum(values) / len(values))
    return Metric.aggregate_dp(metrics)
