"""Identical filesystem action surface for any shell-capable agent harness."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .runtime import initialize, operate


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--root", type=Path, default=Path(os.environ.get("SKILL_RSI_WORKSPACE", "."))
    )
    commands = result.add_subparsers(dest="operation", required=True)
    init = commands.add_parser("init")
    init.add_argument("--manifest", type=Path, required=True)
    listing = commands.add_parser("list")
    listing.add_argument("path", nargs="?", default=".")
    read = commands.add_parser("read")
    read.add_argument("path")
    read.add_argument("--start-line", type=int, default=1)
    read.add_argument("--num-lines", type=int, default=100)
    create = commands.add_parser("create")
    create.add_argument("--title", required=True)
    create.add_argument("--source", dest="sources", action="append", required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--title", required=True)
    merge.add_argument("--child", dest="children", action="append", required=True)
    for command in [create, merge]:
        command.add_argument("--text", default="")
        command.add_argument("--instructions", default="")
        command.add_argument("--parent")
    delete = commands.add_parser("delete")
    delete.add_argument("paths", nargs="+")
    delete.add_argument("--reason", default="")
    commands.add_parser("snapshot")
    return result


def main(argv: list[str] | None = None) -> int:
    args = vars(parser().parse_args(argv))
    root, operation = args.pop("root").resolve(), args.pop("operation")
    try:
        payload = (
            initialize(root, json.loads(args["manifest"].read_text(encoding="utf-8")))
            if operation == "init"
            else operate(root, operation, args)
        )
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
