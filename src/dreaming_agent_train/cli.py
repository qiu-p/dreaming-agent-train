"""Control-plane CLI; heavy training dependencies load only when needed."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys
from pathlib import Path

import yaml


def _project(value: str | None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    for candidate in (Path.cwd(), *Path(__file__).resolve().parents):
        if (candidate / "upstream.lock.json").is_file():
            return candidate
    raise ValueError("cannot find project root; pass --project")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Dynamic tasks and harnesses on Uni-Agent and verl")
    result.add_argument("--project", help="project root (auto-detected from checkout)")
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("bootstrap", help="fetch and verify immutable upstream sources")
    commands.add_parser("doctor", help="read-only dependency and device diagnostics")
    patch = commands.add_parser("verl-patch", help="check or explicitly change the pinned verl integration")
    patch.add_argument("--upstream-dir", type=Path)
    options = patch.add_mutually_exclusive_group()
    options.add_argument("--apply", action="store_true")
    options.add_argument("--revert", action="store_true")
    ingest = commands.add_parser("import-tasks", help="atomically append task revisions to a live catalogue")
    ingest.add_argument("input", type=Path)
    ingest.add_argument("--catalog", type=Path, required=True)
    suites = commands.add_parser("prepare-suites", help="import frozen train and evaluation suites")
    suites.add_argument("--config", type=Path, required=True)
    suites.add_argument("--train-suite", type=Path, required=True)
    suites.add_argument("--eval-suite", type=Path, required=True)
    suites.add_argument("--timeout", type=float, default=5400)
    report = commands.add_parser("compare", help="compare two paired evaluation journals")
    report.add_argument("--baseline", type=Path, required=True)
    report.add_argument("--candidate", type=Path, required=True)
    matrix = commands.add_parser(
        "evaluate-matrix", help="evaluate fixed model revisions against a shared plan"
    )
    matrix.add_argument("--config", type=Path, required=True)
    matrix.add_argument("--grade-only", action="store_true")
    backup = commands.add_parser("backup-catalog", help="consistent SQLite checkpoint including draw journal")
    backup.add_argument("--catalog", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify-checkpoint", help="verify saved shards and the draw journal")
    verify.add_argument("checkpoint", type=Path)
    plan = commands.add_parser("eval-plan", help="freeze held-out tasks × exact configured harnesses")
    plan.add_argument("--config", type=Path, required=True, help="training recipe supplying harnesses")
    plan.add_argument("--output", type=Path)
    train = commands.add_parser("train", help="validate and invoke the pinned native trainer")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--upstream-dir", type=Path)
    train.add_argument("--dry-run", action="store_true", help="native Hydra validation, no model load")
    train.add_argument(
        "--show-config", action="store_true", help="print composed config without starting Ray"
    )
    train.add_argument("--override", action="append", default=[], help="one native Hydra argv override")
    evaluate = commands.add_parser("evaluate", help="run a frozen matrix against a policy endpoint")
    evaluate.add_argument("--plan", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--model-base-url", required=True)
    evaluate.add_argument("--model-name", required=True)
    evaluate.add_argument("--api-key-env", default="DREAM_EVAL_API_KEY")
    evaluate.add_argument("--concurrency", type=int, default=1)
    evaluate.add_argument("--repeats", type=int, default=1)
    evaluate.add_argument("--checkpoint-id", help="immutable model revision for paired evaluation")
    evaluate.add_argument("--seed-namespace", default="evaluation")
    evaluate.add_argument("--grading-concurrency", type=int)
    evaluate.add_argument("--grade-only", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        root = _project(args.project)
        if args.command == "bootstrap":
            from .bootstrap import bootstrap

            output = bootstrap(root / "upstream.lock.json", root / "vendor")
        elif args.command == "verl-patch":
            from .integrations.verl import patch_status

            action = "apply" if args.apply else "revert" if args.revert else "check"
            output = patch_status(args.upstream_dir or root / "vendor/uni-agent", action)
        elif args.command == "doctor":
            from .doctor import diagnose

            output = diagnose(root)
        elif args.command in {"import-tasks", "backup-catalog"}:
            from .data import Catalog

            catalog = Catalog(args.catalog)
            if args.command == "import-tasks":
                output = {"inserted": catalog.import_jsonl(args.input), "generation": catalog.generation}
            else:
                catalog.backup(args.output)
                output = {"backup": str(args.output.resolve())}
        elif args.command == "verify-checkpoint":
            from .observers.checkpoint import verify_snapshot

            output = verify_snapshot(args.checkpoint)
        elif args.command == "prepare-suites":
            from .integrations.skill_rsi import prepare_suites
            from .training import load_recipe

            output = prepare_suites(
                load_recipe(args.config),
                train=args.train_suite,
                evaluation=args.eval_suite,
                timeout=args.timeout,
            )
        elif args.command == "compare":
            from .reporting import compare

            output = compare(args.baseline, args.candidate)
        elif args.command == "evaluate-matrix":
            from .evaluate import run_matrix

            output = asyncio.run(run_matrix(args.config, grade_only=args.grade_only))
        elif args.command == "eval-plan":
            from .data import Catalog
            from .evaluation import evaluation_plan, write_evaluation_plan
            from .training import load_recipe

            recipe = load_recipe(args.config)
            rows = evaluation_plan(Catalog(recipe["data"]["catalog"]), recipe["data"]["harnesses"])
            path = args.output or Path(recipe["data"]["validation"])
            write_evaluation_plan(path, rows)
            output = {"cells": len(rows), "output": str(path.resolve())}
        elif args.command == "train":
            from .bootstrap import verify_sources
            from .training import compose_recipe, launch, load_recipe

            upstream = args.upstream_dir or root / "vendor" / "uni-agent"
            if not args.upstream_dir and not all(
                item["valid"] for item in verify_sources(root / "upstream.lock.json", root / "vendor")
            ):
                raise ValueError("pinned sources unavailable; run bootstrap first")
            recipe = load_recipe(args.config)
            if args.show_config:
                from omegaconf import OmegaConf

                print(OmegaConf.to_yaml(compose_recipe(recipe, upstream, extra_overrides=args.override)))
                return 0
            command = launch(
                recipe, upstream_dir=upstream, extra_overrides=args.override, dry_run=args.dry_run
            )
            if args.dry_run:
                print(shlex.join(command))
            return 0
        else:
            from .evaluate import run_evaluation

            output = asyncio.run(
                run_evaluation(
                    args.plan,
                    args.output,
                    base_url=args.model_base_url,
                    model_name=args.model_name,
                    api_key_env=args.api_key_env,
                    concurrency=args.concurrency,
                    repeats=args.repeats,
                    checkpoint_id=args.checkpoint_id,
                    seed_namespace=args.seed_namespace,
                    grading_concurrency=args.grading_concurrency,
                    grade_only=args.grade_only,
                )
            )
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, ImportError, yaml.YAMLError) as error:
        print(f"dream-train: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
