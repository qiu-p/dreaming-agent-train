"""Instance-scoped observation of submission, selection and completed steps."""

from __future__ import annotations

import math
from functools import wraps
from pathlib import Path
from uuid import uuid4

from .checkpoint import atomic_json


def completed(directory, task_result, trajectories):
    """Persist only public IDs, scores and counts after trajectory validation."""
    info = task_result.extra_info
    provenance = info.get("dreaming", {})
    if info.get("dreaming_split") != "train":
        return
    key = uuid4().hex
    atomic_json(
        Path(directory) / "rollouts" / f"{key}.json",
        {
            "id": key,
            "slot": provenance.get("slot"),
            "task_id": provenance.get("task_id"),
            "group_id": provenance.get("group_id"),
            "harness": provenance.get("harness"),
            "finished": task_result.finished,
            "reward": task_result.reward,
            "accuracy": task_result.accuracy,
            "receipt": info.get("skill_rsi", {}).get("receipt"),
            "trajectories": len(trajectories),
            "sampled_tokens": sum(int(sum(t.response_mask)) for t in trajectories),
        },
    )


def verify_groups(submitted, selected, keys, repeats):
    """One session may yield multiple trajectory segments after compaction."""
    if (
        len(set(submitted)) != len(submitted)
        or len(selected) != len(submitted)
        or set(selected) != set(submitted)
    ):
        raise ValueError("Selected prompt UIDs differ from the submitted synchronous batch")
    sessions = {uid: set() for uid in submitted}
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate trajectory key")
    for key in keys:
        uid, session, segment = key.rsplit("_", 2)
        if uid not in sessions or not segment.isdigit() or not session.isdigit():
            raise ValueError("Unexpected Gateway trajectory key")
        sessions[uid].add(session)
    expected = {str(index) for index in range(repeats)}
    if any(group != expected for group in sessions.values()):
        raise ValueError("Incomplete rollout group")


def install(trainer):
    """Called once by the pinned trainer in its Ray actor. No dataset import side effects."""
    if getattr(trainer, "_dreaming_observed", False):
        return
    observers = trainer.config.data.dreaming.observers
    rollout = observers.get("rollout", {})
    root = Path(trainer.config.trainer.default_local_dir) / "observations"
    if rollout.get("enabled"):
        from verl.utils import tensordict_utils as tu

        dispatch = trainer._submit_batch_to_rollout
        materialize = trainer.replay_buffer._materialize_batch
        compute = trainer._compute_metrics
        current = {}

        def emit(event, data):
            step = int(trainer.global_steps)
            path = root / f"step_{step}" / f"{event}-{uuid4().hex}.json"
            atomic_json(path, {"step": step, "event": event, **data})

        @wraps(dispatch)
        def submit(batch):
            slots = [int(i) for i in tu.get(batch, "index")]
            uids = [str(uid) for uid in tu.get(batch, "uid")]
            if rollout.get("verify_groups"):
                start = (int(trainer.global_steps) - 1) * trainer.config.data.train_batch_size
                if slots != list(range(start, start + trainer.config.data.train_batch_size)):
                    raise ValueError("Synchronous prompt slots differ from the trainer cursor")
            current.update(zip(uids, slots, strict=True))
            emit("submitted", {"uids": uids, "slots": slots})
            return dispatch(batch)

        @wraps(materialize)
        def select(partition_id, selected_prompt_uids, partition_snapshot):
            result = materialize(partition_id, selected_prompt_uids, partition_snapshot)
            if partition_id == "train":
                uids = list(map(str, selected_prompt_uids))
                keys = list(map(str, result.keys))
                if rollout.get("verify_groups"):
                    verify_groups(list(current), uids, keys, trainer.config.actor_rollout_ref.rollout.n)
                emit(
                    "selected",
                    {
                        "uids": uids,
                        "slots": [current.pop(uid, None) for uid in uids],
                        "keys": keys,
                        "versions": [
                            [int(tag["min_global_steps"]), int(tag["max_global_steps"])]
                            for tag in result.tags
                        ],
                    },
                )
            return result

        @wraps(compute)
        def record_metrics(batch, metrics, *args, **kwargs):
            result = compute(batch, metrics, *args, **kwargs)
            numeric = {}
            for key, value in metrics.items():
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(number):
                    numeric[key] = number
            emit("completed", {"metrics": numeric})
            return result

        trainer._submit_batch_to_rollout = submit
        trainer.replay_buffer._materialize_batch = select
        trainer._compute_metrics = record_metrics
    trainer._dreaming_observed = True
