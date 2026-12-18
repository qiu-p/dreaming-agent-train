"""Pair a native FSDP checkpoint with the exact consumed catalogue and draw journal."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from ..data import Catalog, fingerprint, normalize_harnesses
from ..data.models import canonical_json
from ..data.sampling import SamplingPlan

SCHEMA = "dreaming.checkpoint.v1"


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(canonical_json(data) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalog_path(config):
    (uri,) = config.data.train_files
    parsed = urlsplit(uri)
    if parsed.scheme != "catalog" or parsed.netloc:
        raise ValueError("Expected a local training catalogue")
    return Path(unquote(parsed.path))


def _plain(value):
    from omegaconf import OmegaConf

    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def contract(config):
    """Pin learning semantics independently of checkpoint and episode output paths."""
    data = config.data
    options = data.dreaming
    model = config.actor_rollout_ref.model
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    specs = normalize_harnesses(_plain(options.harnesses))
    plan = SamplingPlan.load(_plain(options.get("sampling")))
    return {
        "run_id": options.run_id,
        "seed": options.seed,
        "slots": options.slots,
        "sampling": plan.strategy,
        "order_sha256": plan.sha256,
        "harnesses_sha256": fingerprint([h.model_dump() for h in specs]),
        "batch": data.train_batch_size,
        "gen_batch": data.gen_batch_size,
        "mini_batch": actor.ppo_mini_batch_size,
        "n": rollout.n,
        "model": model.path,
        "lora_rank": model.lora_rank,
        "lora_alpha": model.lora_alpha,
        "merge": model.lora.merge,
        "save_lora_only": actor.checkpoint.get("save_lora_only", False),
        "optimizer": {
            k: actor.optim.get(k)
            for k in (
                "lr",
                "lr_scheduler_type",
                "lr_warmup_steps",
                "lr_warmup_steps_ratio",
                "weight_decay",
            )
        },
        "world_size": config.trainer.nnodes * config.trainer.n_gpus_per_node,
        "backend": actor.strategy,
        "mode": config.trainer.v1.trainer_mode,
        "correction": fingerprint(_plain(config.algorithm.rollout_correction)),
        "guard_empty_batches": options.get("guard_empty_batches", False),
        "lengths": [data.max_prompt_length, data.max_response_length],
        "temperature": rollout.temperature,
        "topk": rollout.topk_log_probs,
    }


def inspect_journal(path, identity, *, snapshot=False):
    """Read without updating the original sqlite file or allocating another draw."""
    namespace = identity["run_id"] + ":train"
    # Only a standalone backup is immutable. A live DB may still have a WAL.
    flags = "?mode=ro&immutable=1" if snapshot else "?mode=ro"
    db = sqlite3.connect(Path(path).resolve().as_uri() + flags, uri=True)
    try:
        db.execute("BEGIN")
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Invalid catalogue snapshot")
        row = db.execute("SELECT config FROM runs WHERE namespace=?", (namespace,)).fetchone()
        if not row:
            raise ValueError("Missing training run in draw journal")
        config = json.loads(row[0])
        if config["slots"] != identity["slots"] or config["seed"] != identity["seed"]:
            raise ValueError("Unexpected catalogue sampling configuration")
        if config.get("sampling", {}).get("order_sha256") != identity["order_sha256"]:
            raise ValueError("Sampling order digest differs from journal")
        draws = db.execute(
            "SELECT slot, generation, payload FROM draws WHERE namespace=? ORDER BY slot", (namespace,)
        ).fetchall()
        if [r[0] for r in draws] != list(range(len(draws))):
            raise ValueError("Non-contiguous training draw journal")
        tasks = db.execute("SELECT payload FROM tasks ORDER BY task_id, revision").fetchall()
        return {
            "next_slot": len(draws),
            "draws_sha256": fingerprint(draws),
            "config_sha256": fingerprint(config),
            "tasks_sha256": fingerprint(tasks),
        }
    finally:
        db.close()


def _inventory(folder, identity):
    names = ["data.pt", "catalog.sqlite"]
    world = identity["world_size"]
    for rank in range(world):
        for part in ("model", "optim", "extra_state"):
            names.append(f"actor/{part}_world_size_{world}_rank_{rank}.pt")
    # Preserve the metadata needed to convert native LoRA shards for inference.
    for name in ("actor/fsdp_config.json", "actor/lora_train_meta.json"):
        if (folder / name).exists():
            names.append(name)
    hf = folder / "actor/huggingface"
    names.extend(p.relative_to(folder).as_posix() for p in sorted(hf.rglob("*")) if p.is_file())
    if identity["mode"] != "sync":
        queue = folder / "transfer_queue"
        files = sorted(p for p in queue.rglob("*") if p.is_file())
        if not files:
            raise ValueError("Missing asynchronous TransferQueue state")
        names.extend(p.relative_to(folder).as_posix() for p in files)
    for name in names:
        path = folder / name
        if (
            not path.is_file()
            or path.resolve() != path
            or (not path.stat().st_size and not path.is_relative_to(hf))
        ):
            raise ValueError(f"Missing or unsafe checkpoint file {name}")
    if "actor/fsdp_config.json" in names:
        fsdp = json.loads((folder / "actor/fsdp_config.json").read_bytes())
        if fsdp["world_size"] != world or fsdp["FSDP_version"] != 2:
            raise ValueError("FSDP checkpoint topology differs from training")
    if "actor/lora_train_meta.json" in names:
        lora = json.loads((folder / "actor/lora_train_meta.json").read_bytes())
        if (lora["r"], lora["lora_alpha"]) != (identity["lora_rank"], identity["lora_alpha"]):
            raise ValueError("LoRA checkpoint metadata differs from training")
    return names


def verify_training_state(folder, identity, step, cursor):
    """Read only a just-saved local checkpoint in the trusted trainer process."""
    import torch

    data = torch.load(folder / "data.pt", map_location="cpu", weights_only=False)
    if data["_num_yielded"] * identity["gen_batch"] != cursor:
        raise ValueError("Dataloader cursor differs from committed draws")
    if identity["mode"] == "sync" and cursor != step * identity["batch"]:
        raise ValueError("Synchronous checkpoint does not match step and batch size")
    world = identity["world_size"]
    updates = set()
    scheduler_epochs = set()
    nonzero_lora_b = False

    def finite_shard(value):
        # Checking a local FSDP2 shard must not initiate a collective in the driver.
        shard = value.to_local() if hasattr(value, "to_local") else value
        if not torch.is_tensor(shard) or not torch.isfinite(shard).all():
            raise ValueError("Invalid or nonfinite checkpoint tensor")
        return shard

    for rank in range(world):

        def load(part, rank=rank):
            return torch.load(
                folder / "actor" / f"{part}_world_size_{world}_rank_{rank}.pt",
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )

        extra = load("extra_state")
        if "rng" not in extra or not isinstance(extra.get("lr_scheduler"), dict):
            raise ValueError("Missing scheduler or RNG state")
        if not isinstance(extra["lr_scheduler"].get("last_epoch"), int):
            raise ValueError("Invalid scheduler state")
        scheduler_epochs.add(extra["lr_scheduler"]["last_epoch"])
        model = load("model")
        if not model or (identity["lora_rank"] and not any("lora_B" in name for name in model)):
            raise ValueError("Missing model or LoRA tensors")
        for name, tensor in model.items():
            if "lora_" in name:
                shard = finite_shard(tensor)
                if "lora_B" in name and torch.count_nonzero(shard).item():
                    nonzero_lora_b = True
        optim = load("optim")
        if not optim.get("state") or not optim.get("param_groups"):
            raise ValueError("Missing optimizer state")
        for state in optim["state"].values():
            if not {"step", "exp_avg", "exp_avg_sq"} <= state.keys():
                raise ValueError("Checkpoint lacks Adam moments")
            finite_shard(state["exp_avg"])
            finite_shard(state["exp_avg_sq"])
            updates.add(int(state["step"]))
        del model, optim, extra
    if len(updates) != 1 or min(updates) < 1:
        raise ValueError("Optimizer shards have inconsistent steps")
    if len(scheduler_epochs) != 1:
        raise ValueError("Scheduler shards have inconsistent epochs")
    return {
        "optimizer_step": updates.pop(),
        "scheduler_epoch": scheduler_epochs.pop(),
        "nonzero_lora_b": nonzero_lora_b if identity["lora_rank"] else None,
    }


def save_snapshot(config, step):
    options = config.data.dreaming.observers.checkpoint
    folder = (Path(config.trainer.default_local_dir) / f"global_step_{step}").resolve(strict=True)
    identity = contract(config)
    target = folder / "catalog.sqlite"
    if target.exists() or (folder / "dreaming.json").exists():
        raise FileExistsError("Refusing to replace an existing checkpoint journal")
    Catalog(catalog_path(config)).backup(target)
    journal = inspect_journal(target, identity, snapshot=True)
    files = _inventory(folder, identity)
    report = {
        "schema": SCHEMA,
        "step": step,
        "identity": identity,
        "journal": journal,
        "planned_steps": config.trainer.total_training_steps,
    }
    if options.get("verify_files", True):
        report.update(verify_training_state(folder, identity, step, journal["next_slot"]))
    report["files"] = {name: checksum(folder / name) for name in files}
    atomic_json(folder / "dreaming.json", report)
    return report


def verify_snapshot(folder):
    """Verify the archived files without unpickling model or optimizer tensors."""
    folder = Path(folder).resolve(strict=True)
    report = json.loads((folder / "dreaming.json").read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA or folder.name != f"global_step_{report['step']}":
        raise ValueError("Invalid checkpoint identity")
    identity = report["identity"]
    names = _inventory(folder, identity)
    if set(report["files"]) != set(names):
        raise ValueError("Checkpoint file list changed")
    for name in names:
        if report["files"].get(name) != checksum(folder / name):
            raise ValueError(f"Checkpoint hash mismatch for {name}")
    if inspect_journal(folder / "catalog.sqlite", identity, snapshot=True) != report["journal"]:
        raise ValueError("Checkpoint draw journal mismatch")
    return report


def verify_resume(config, *, restore=False):
    """Compare all receipts before verl is allowed to restore any training state."""
    folder = Path(config.trainer.resume_from_path).resolve(strict=True)
    report = verify_snapshot(folder)
    identity = contract(config)
    if identity != report["identity"]:
        raise ValueError("Checkpoint model, LoRA, harness, training or sampling configuration changed")
    step = report["step"]
    if folder.name != f"global_step_{step}" or step >= config.trainer.total_training_steps:
        raise ValueError("Resume needs a matching checkpoint and a later training target")
    if report["planned_steps"] != config.trainer.total_training_steps:
        optim = identity["optimizer"]
        if optim["lr_scheduler_type"] != "constant" or optim["lr_warmup_steps_ratio"]:
            raise ValueError("Extending total_steps requires a constant schedule without relative warmup")
    source = folder / "catalog.sqlite"
    destination = catalog_path(config)
    if destination.exists():
        if inspect_journal(destination, identity) != report["journal"]:
            raise ValueError(
                "Existing live catalogue differs. Choose a fresh catalogue path for restoration."
            )
    elif restore:
        # Never mutate a checkpoint, replace an existing live DB or rewrite task payloads.
        import shutil

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".restore-{uuid4().hex}.sqlite")
        try:
            shutil.copyfile(source, temporary)
            if checksum(temporary) != report["files"]["catalog.sqlite"]:
                raise ValueError("Restored catalogue digest differs")
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "step": step,
        "next_slot": report["journal"]["next_slot"],
        "planned_steps": config.trainer.total_training_steps,
        "scheduler": identity["optimizer"],
    }
