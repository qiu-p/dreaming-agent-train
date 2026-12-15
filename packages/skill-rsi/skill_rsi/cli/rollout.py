"""OpenEnv capture and token-faithful data production commands."""

from pathlib import Path

from . import command


def _collect(args):
    from ..rollout.collect import collect
    return collect(args.config)


def _export(args):
    from ..rollout.export import export_batch
    return export_batch(args.batch, args.output)


def _serve(args):
    from ..rollout.proxy import serve
    return serve(args)


def _freeze(args):
    from ..arguments.config import load_config
    from ..rollout.suites import freeze_suite, load_frozen_suite

    config = load_config(args.config)
    base = args.config.resolve().parent
    if ("benchmark" in config) == ("tasks" in config):
        raise ValueError("Provide exactly one of benchmark or tasks in the configuration")
    definition = config.get("benchmark") or {"kind": "manifest", "manifest": config["tasks"],
                                              "allow_external_public_paths": True}
    path = freeze_suite(definition, base, args.output, verifier=config.get("verifier"),
                        execution=config.get("execution"))
    suite = load_frozen_suite(path)
    return {"suite_manifest": str(path), "suite_sha256": suite.digest, "tasks": len(suite.tasks())}


def _export_tasks(args):
    from ..evidence.io import encode, read_json, write_bytes
    try:
        from ..integrations.uni_agent import export_task_configs
    except ImportError as exc:
        raise RuntimeError("Run export-tasks in the selected Uni-Agent runtime with Skill_RSI installed") from exc

    if args.revision < 1:
        raise ValueError("Task revision must be positive")
    tasks = export_task_configs(args.suite, harness=read_json(args.harness),
                                output_root=args.output_root, timeout_seconds=args.timeout_seconds)
    rows = [{"task_id": task["task_id"], "revision": args.revision,
             "split": args.split, "task": task} for task in tasks]
    write_bytes(args.output, b"".join(encode(row) + b"\n" for row in rows), replace=False)
    return {"output": str(args.output.resolve()), "tasks": len(rows), "split": args.split,
            "capture_owner": "uni_agent_gateway", "contains_generated_trajectories": False}


def register(routes):
    parser = command(routes, "rollout", "Capture and export exact-token training rollouts")
    commands = parser.add_subparsers(dest="rollout_command", required=True)
    server = command(commands, "serve", "Start the pinned OpenEnv capture proxy", _serve)
    server.add_argument("--llm-url", required=True)
    server.add_argument("--model", required=True)
    server.add_argument("--provider", choices=("openai", "anthropic", "hf", "vllm"), default="openai")
    server.add_argument("--auth-header")
    server.add_argument("--bind", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8100)
    server.add_argument("--max-output-tokens", type=int, default=8192)
    server.add_argument("--api-key-env")
    server.add_argument("--admin-key-env")
    sampling = command(commands, "collect", "Run grouped harness attempts and private verifiers", _collect)
    sampling.add_argument("--config", type=Path, required=True)
    sampling.set_defaults(exit_status=lambda result: 0 if result[
        "trainable_rollouts" if result["purpose"] == "train" else "completed_rollouts"] else 1)
    export = command(commands, "export", "Validate and export complete training groups", _export)
    export.add_argument("--batch", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.set_defaults(exit_status=lambda result: 0 if result["rollouts"] else 1)
    freeze = command(commands, "freeze", "Freeze plugin tasks and verifier revisions for reusable rollouts", _freeze)
    freeze.add_argument("--config", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True, help="new host-side suite directory")
    tasks = command(commands, "export-tasks", "Export frozen task inputs for fresh Uni-Agent rollouts", _export_tasks)
    tasks.add_argument("--suite", type=Path, required=True)
    tasks.add_argument("--harness", type=Path, required=True, help="one pinned Skill_RSI harness JSON object")
    tasks.add_argument("--output", type=Path, required=True, help="new TaskRecord JSONL path")
    tasks.add_argument("--output-root", type=Path, required=True, help="durable per-episode receipts on workers")
    tasks.add_argument("--split", choices=("train", "eval"), default="train")
    tasks.add_argument("--revision", type=int, default=1)
    tasks.add_argument("--timeout-seconds", type=float, default=900)
