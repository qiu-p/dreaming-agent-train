"""Grouped independent rollouts, private verification and durable failure receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from uuid import uuid4

from ..arguments.config import load_config
from ..benchmarks.files import files
from ..evidence.io import digest, encode, identifier, read_json, write_bytes, write_json
from . import OPENENV_REVISION, SCHEMA
from .contract import check_audit, finite, training_sequences, training_trace
from .episode_launch import collect_intervention, prepare_episode_launch
from .execution import create_executor, normalize_environment
from .harness import normalize_harness, read_harness_result, record_environment, version
from .proxy import CaptureClient, env_secret, http_url
from .suites import _verifier_config, freeze_suite, load_frozen_suite


def bundle_files(root):
    result = {}
    for item in sorted(root.rglob("*")):
        name = item.relative_to(root).as_posix()
        if name == "receipt.json" or name.startswith("workspace/"):
            continue
        if item.is_file() and not item.is_symlink():
            raw = item.read_bytes()
            result[name] = {"sha256": digest(raw), "bytes": len(raw)}
    return result


def _positive(value, name, *, integer=False):
    if not finite(value) or value <= 0 or (integer and type(value) is not int):
        raise ValueError(f"{name} must be a positive {'integer' if integer else 'number'}")
    return value


def read_config(path):
    path = Path(path).resolve()
    config = load_config(path)
    allowed = {"proxy_url", "llm_url", "model", "policy_version", "tasks", "output", "harnesses",
               "sampling", "group_size", "concurrency", "max_model_calls", "timeout_seconds",
               "api_key_env", "admin_key_env", "verifier", "require_call_audit", "purpose",
               "provider", "auth_header", "benchmark", "execution"}
    if set(config) - allowed:
        raise ValueError(f"Unknown rollout settings: {sorted(set(config) - allowed)}")
    for key in ("model", "policy_version"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{key} is required; freeze the served checkpoint for the whole batch")
    for key in ("proxy_url", "llm_url"):
        config[key] = http_url(config[key])
    for key in ("api_key_env", "admin_key_env"):
        env_secret(config.get(key))
    config.setdefault("purpose", "train")
    if config["purpose"] not in {"train", "eval", "auto"}:
        raise ValueError("purpose must be train, eval or auto")
    if config.get("provider", "openai") not in {"openai", "anthropic", "hf", "vllm"}:
        raise ValueError("Unknown inference provider")
    if "auth_header" in config and (not isinstance(config["auth_header"], str) or not config["auth_header"]):
        raise ValueError("auth_header must be a nonempty string")
    for key, default in (("group_size", 4), ("concurrency", 2), ("max_model_calls", 64)):
        config[key] = _positive(config.get(key, default), key, integer=True)
    config["timeout_seconds"] = _positive(config.get("timeout_seconds", 900), "timeout_seconds")
    sampling = config.get("sampling", {"temperature": 1.0, "top_p": 1.0, "top_k": -1})
    if (not isinstance(sampling, dict) or set(sampling) - {"temperature", "top_p", "top_k"}
            or sampling.get("top_p", 1) != 1 or sampling.get("top_k", -1) != -1):
        raise ValueError("Training sampling supports temperature with top_p=1 and top_k=-1")
    config["sampling"] = {"temperature": _positive(sampling.get("temperature", 1), "temperature"),
                          "top_p": 1.0, "top_k": -1}
    if type(config.get("require_call_audit", False)) is not bool:
        raise ValueError("require_call_audit must be boolean")
    harnesses = config.get("harnesses")
    if not isinstance(harnesses, list) or not harnesses:
        raise ValueError("harnesses must be a nonempty list")
    names = set()
    for index, value in enumerate(harnesses):
        harness = normalize_harness(value, base=path.parent)
        if harness["id"] in names:
            raise ValueError("Duplicate harness ID")
        names.add(harness["id"])
        harness["version"] = version(harness)
        harnesses[index] = harness
    if ("tasks" in config) == ("benchmark" in config):
        raise ValueError("Provide exactly one of tasks or benchmark")
    verifier = config.get("verifier")
    if verifier is not None:
        config["verifier"] = _verifier_config(
            verifier, path.parent, timeout_error="verifier timeout must be a positive number",
        )
    elif "tasks" in config:
        raise ValueError("Legacy tasks configuration requires a verifier")
    if "execution" in config:
        normalize_environment(config["execution"])
    config["output"] = str((path.parent / config["output"]).resolve())
    if "benchmark" in config:
        from ..benchmarks.registry import create_benchmark
        suite = create_benchmark(config["benchmark"], path.parent)
        tasks = [{"id": task.id, "instruction": task.instruction, "public_dir": str(task.public_dir)}
                 for task in suite.tasks()]
        tasks_base = path.parent
    else:
        tasks_path = (path.parent / config["tasks"]).resolve()
        tasks = read_json(tasks_path)
        config["tasks"] = str(tasks_path)
        tasks_base = tasks_path.parent
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must name a nonempty JSON array")
    seen = set()
    for task in tasks:
        if set(task) != {"id", "instruction", "public_dir"}:
            raise ValueError("Each task contains exactly id, instruction and public_dir")
        identifier(task["id"])
        if task["id"] in seen or not isinstance(task["instruction"], str) or not task["instruction"].strip():
            raise ValueError("Duplicate task ID or empty instruction")
        seen.add(task["id"])
        task["public_dir"] = str((tasks_base / task["public_dir"]).resolve(strict=True))
    return config, tasks, path.parent


def _attempt(config, task, harness, group_id, replica, root, suite_manifest):
    root.mkdir(mode=0o700)
    session_id = "r" + uuid4().hex
    client = CaptureClient(config["proxy_url"], admin_key=env_secret(config.get("admin_key_env")))
    receipt = {"schema": SCHEMA, "rollout_id": session_id, "task_id": task["id"],
               "group_id": group_id, "replica_index": replica, "group_size": config["group_size"],
               "harness": harness, "policy_version": config["policy_version"], "model": config["model"],
               "policy_version_source": "operator_assertion", "sampling": config["sampling"],
               "harness_version_source": ("operator_assertion" if harness["name"] == "custom"
                                          or harness.get("runtime") else "host_cli_probe"),
               "status": "started", "trainable": False, "reward": None, "errors": [],
               "coverage": {"routing": "configured", "independent_check": "not_provided"},
               "files": {}}
    write_json(root / "receipt.json", receipt)
    created = False
    executor = None
    try:
        workspace = root / "workspace"
        suite = load_frozen_suite(suite_manifest)
        frozen_task = next(item for item in suite.tasks() if item.id == task["id"])
        spec = suite.prepare(frozen_task, workspace)
        receipt.update(suite_sha256=suite.digest, task_revision=suite.task_record(task["id"])["revision"],
                       execution_spec=spec.to_dict())
        executor = create_executor(spec, workspace=workspace, root=root, runtime=harness.get("runtime"))
        receipt["input_sha256"] = digest(encode(files(workspace)))
        write_bytes(root / "prompt.txt", task["instruction"].encode())
        created = True
        session = client.create(session_id, config, {"task_id": task["id"], "group_id": group_id,
                                "policy_version": config["policy_version"], "harness": harness["id"]})
        write_json(root / "session.json", session)
        receipt.update(capture_level=session["capture_level"], rollout_type=session["rollout_type"])
        if session["rollout_type"] == "eval":
            receipt["sampling"] = None  # Preserve harness sampling, no training override.
        launch, intervention_identity = prepare_episode_launch(
            harness, {**config, "execution": spec.to_dict()}, session_id,
            workspace, root, task["instruction"], executor=executor, timeout=config["timeout_seconds"],
            task_tools=suite.task_record(task["id"]).get("task_tools"),
        )
        if intervention_identity is not None:
            receipt["intervention_identity"] = intervention_identity
        executor.start()
        receipt["execution"] = executor.run(launch)
        result = read_harness_result(root)
        if harness.get("task_tools") and result is None:
            raise ValueError("Missing structured harness result")
        if result is not None:
            receipt["execution"]["harness_result"] = result
        record_environment(receipt, executor)
        if intervention_identity is not None:
            receipt["intervention"] = collect_intervention(root, intervention_identity)
            receipt["execution"]["intervention"] = receipt["intervention"]
        if receipt["execution"]["status"] != "completed":
            raise ValueError("Harness failed or timed out; partial capture will be retained")
        # Freeze public artifacts BEFORE running the private verifier.
        write_json(root / "artifacts.json", executor.snapshot(root / "artifacts"))
        executor.close()
        record_environment(receipt, executor)
        executor = None
        score = suite.evaluate(frozen_task, workspace, receipt["execution"], root=root / "verification")
        write_json(root / "score.json", score)
        receipt["reward"] = score["reward"]
        receipt["status"] = "completed"
    except Exception as exc:
        receipt["status"] = "failed"
        receipt["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if executor is not None:
            try:
                executor.close()
            except Exception as exc:
                receipt["status"] = "failed"
                receipt["errors"].append(f"execution cleanup: {type(exc).__name__}")
            finally:
                record_environment(receipt, executor)
        if created:
            try:
                document, entries, status = client.capture(session_id, root)
                receipt["termination"] = {
                    "proxy_budget_stop_count": document.get("budget_stop_count", 0),
                    "output_truncated_calls": [turn["node_id"] for turn in document["turns"]
                                               if turn.get("finish_reason") == "length"],
                }
                if status.get("upstream_errors", 0):
                    raise ValueError("Capture has upstream errors; review before training")
                if document["rollout_type"] == "train":
                    audit = root / "call-audit.json"
                    if audit.is_file():
                        receipt["coverage"]["independent_check"] = check_audit(document, read_json(audit))
                    elif config.get("require_call_audit"):
                        raise ValueError("Independent harness call audit is required")
                    trace = training_trace(
                        document, entries, model=config["model"], sampling=config["sampling"],
                    )
                    write_json(root / "training-trace.json", trace)
                    write_json(root / "training-sequences.json", training_sequences(document))
                    receipt["trainable"] = receipt["status"] == "completed" and finite(receipt["reward"])
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                receipt["errors"].append(f"capture: {type(exc).__name__}: {exc}")
        receipt["files"] = bundle_files(root)
        write_json(root / "receipt.json", receipt)
        # Archive first, release the session afterward. No failed examples are deleted.
        if created:
            try:
                client.delete(session_id)
            except RuntimeError:
                receipt["errors"].append("capture session cleanup failed")
                write_json(root / "receipt.json", receipt)
    return {"path": str(root), "status": receipt["status"], "trainable": receipt["trainable"]}


def collect(path):
    config, tasks, base = read_config(path)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    definition = config.get("benchmark") or {"kind": "manifest", "manifest": config["tasks"],
                                              "allow_external_public_paths": True}
    suite_manifest = freeze_suite(definition, base, output / "suite", verifier=config.get("verifier"),
                                  execution=config.get("execution"))
    suite = load_frozen_suite(suite_manifest)
    tasks = [{"id": task.id, "instruction": task.instruction, "public_dir": str(task.public_dir)}
             for task in suite.tasks()]
    batch = {"schema": SCHEMA, "batch_id": uuid4().hex, "tested_openenv_revision": OPENENV_REVISION,
             "config": config, "suite_manifest": str(suite_manifest), "suite_sha256": suite.digest,
             "status": "running", "attempts": []}
    write_json(output / "batch.json", batch)
    jobs = []
    for task in tasks:
        for harness in config["harnesses"]:
            group_id = digest(encode([batch["batch_id"], task["id"], harness["id"]]))[:24]
            for replica in range(config["group_size"]):
                root = output / "rollouts" / f"{group_id}-{replica:04d}"
                jobs.append((task, harness, group_id, replica, root))
                batch["attempts"].append({"path": str(root), "status": "pending", "trainable": False})
    (output / "rollouts").mkdir(mode=0o700)
    write_json(output / "batch.json", batch)
    with ThreadPoolExecutor(max_workers=config["concurrency"]) as pool:
        futures = {pool.submit(_attempt, config, *job, suite_manifest): index
                   for index, job in enumerate(jobs)}
        for future in as_completed(futures):
            index = futures[future]
            try:
                batch["attempts"][index] = future.result()
            except Exception as exc:
                batch["attempts"][index].update(status="failed", error=type(exc).__name__)
            write_json(output / "batch.json", batch)
    batch["status"] = "completed"
    batch["trainable_rollouts"] = sum(row["trainable"] for row in batch["attempts"])
    batch["completed_rollouts"] = sum(row["status"] == "completed" for row in batch["attempts"])
    write_json(output / "batch.json", batch)
    return {"batch": str(output / "batch.json"), "rollouts": len(jobs),
            "trainable_rollouts": batch["trainable_rollouts"], "purpose": config["purpose"],
            "completed_rollouts": batch["completed_rollouts"]}
