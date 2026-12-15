"""Export complete groups without retokenization or duplicate shared prefixes."""

from collections import defaultdict
from pathlib import Path

from ..evidence.io import digest, encode, inside, read_json, write_bytes, write_json
from . import SCHEMA
from .contract import finite, training_sequences, training_trace
from .harness import execution_images


def read_rollout(root):
    root = Path(root)
    receipt = read_json(root / "receipt.json")
    if (receipt.get("schema") != SCHEMA or receipt.get("trainable") is not True
            or receipt.get("status") != "completed" or not finite(receipt.get("reward"))):
        raise ValueError("Rollout did not complete with a valid reward and training capture")
    identity = execution_images(receipt.get("environment", {}))
    if identity is not None and identity != receipt.get("execution_images"):
        raise ValueError("Execution image identities disagree with environment provenance")
    if receipt.get("harness", {}).get("runtime") and (
        identity is None or not all(identity.values())
    ):
        raise ValueError("Tool-image rollout is missing resolved execution image identities")
    required = {"capture.json", "trace-entries.json", "training-trace.json", "score.json",
                "capture-status.json", "artifacts.json", "training-sequences.json"}
    if not required <= receipt["files"].keys():
        raise ValueError("Rollout receipt is missing required files")
    for name, expected in receipt["files"].items():
        raw = inside(root, name).read_bytes()
        if {"sha256": digest(raw), "bytes": len(raw)} != expected:
            raise ValueError(f"Archived file changed: {name}")
    if read_json(root / "score.json")["reward"] != receipt["reward"]:
        raise ValueError("Reward and verifier receipt disagree")
    document = read_json(root / "capture.json")
    if document["session_id"] != receipt["rollout_id"]:
        raise ValueError("Rollout identity mismatch")
    if read_json(root / "capture-status.json").get("upstream_errors", 0):
        raise ValueError("Upstream errors remain unresolved")
    trace = training_trace(document, read_json(root / "trace-entries.json"),
                           model=receipt["model"], sampling=receipt["sampling"])
    if trace != read_json(root / "training-trace.json"):
        raise ValueError("Training trace differs from its captured source")
    if training_sequences(document) != read_json(root / "training-sequences.json"):
        raise ValueError("Training sequences differ from their captured source")
    return receipt, trace


def export_batch(batch_path, output):
    batch_path, output = Path(batch_path).resolve(), Path(output).resolve()
    if batch_path.is_dir():
        batch_path /= "batch.json"
    batch = read_json(batch_path)
    if batch.get("schema") != SCHEMA or batch.get("status") != "completed":
        raise ValueError("Export requires a completed rollout batch")
    groups, rejected, rows = defaultdict(list), [], []
    for item in batch["attempts"]:
        root = Path(item["path"]).resolve()
        if not root.is_relative_to(batch_path.parent / "rollouts"):
            raise ValueError("Rollout path is outside this batch")
        try:
            receipt, trace = read_rollout(root)
            groups[receipt["group_id"]].append((receipt, trace, read_json(root / "training-sequences.json")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected.append({"path": str(root), "reason": str(exc)})
    for group_id, members in sorted(groups.items()):
        first = members[0][0]
        keys = ("task_id", "group_size", "policy_version", "model", "sampling", "input_sha256", "harness")
        if any(not {*keys, "replica_index"} <= receipt.keys() for receipt, _, _ in members):
            rejected.append({"group_id": group_id, "reason": "missing required group metadata"})
            continue
        optional_keys = (
            "suite_sha256", "task_revision", "execution_spec", "execution_images", "intervention_identity",
        )
        optional = tuple(key for key in optional_keys if any(key in member[0] for member in members))
        expected = {key: first[key] for key in keys}
        expected.update({key: first.get(key) for key in optional})
        if (len(members) != first["group_size"]
                or {r["replica_index"] for r, _, _ in members} != set(range(first["group_size"]))
                or any(any(r[key] != expected[key] for key in keys)
                       or any(r.get(key) != expected[key] for key in optional) for r, _, _ in members)):
            rejected.append({"group_id": group_id, "reason": "incomplete or inconsistent group"})
            continue
        for receipt, trace, sequences in sorted(members, key=lambda member: member[0]["replica_index"]):
            rows.append({"schema": SCHEMA, "rollout_id": receipt["rollout_id"], "group_id": group_id,
                         "replica_index": receipt["replica_index"], **expected,
                         "reward": receipt["reward"], "coverage": receipt["coverage"],
                         "termination": receipt.get("termination", {}),
                         "policy_version_source": receipt["policy_version_source"],
                         "training_trace": trace, "training_sequences": sequences})
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    # One row is ONE rollout, containing each selected model call once. A trainer
    # assigns group advantages at rollout level, not independently to each turn.
    for name, values in (("rollouts.jsonl", rows), ("rejected.jsonl", rejected)):
        write_bytes(output / name, b"".join(encode(row) + b"\n" for row in values))
    manifest = {"schema": SCHEMA, "batch_id": batch["batch_id"],
                "batch_sha256": digest(batch_path.read_bytes()),
                "rollouts": len(rows), "groups": len({row["group_id"] for row in rows}),
                "rejections": len(rejected), "files": {}}
    for name in ("rollouts.jsonl", "rejected.jsonl"):
        raw = (output / name).read_bytes()
        manifest["files"][name] = {"sha256": digest(raw), "bytes": len(raw)}
    write_json(output / "manifest.json", manifest)
    return {**manifest, "output": str(output)}


def load_training_trace(rollout_directory):
    """Return the native OpenEnv typed object, e.g. for a trainer's dataset adapter."""
    from openenv.core.harness.training import TrainingTrace
    _, trace = read_rollout(rollout_directory)
    return TrainingTrace.model_validate(trace)
