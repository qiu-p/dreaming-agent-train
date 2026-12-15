"""Standalone host verifier using Skill_RSI's stdin task/workspace contract."""

import argparse
import json
import sys
from pathlib import Path

from .suite import LibrarianBenchmark


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config_path = args.config.resolve(strict=True)
    suite = LibrarianBenchmark(json.loads(config_path.read_text()), config_path.parent)
    request = json.load(sys.stdin)
    if set(request) - {"task_id", "workspace", "environment"}:
        raise ValueError("unsupported verifier request fields")
    task = suite.rows[request["task_id"]]
    result = suite.evaluate(
        task,
        Path(request["workspace"]),
        {"environment": request.get("environment", {})},
    )
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 - redact any private-data exception at this process boundary
        # Private config validation may contain hidden labels in exception text.
        print(f"Librarian verifier failed: {type(error).__name__}", file=sys.stderr)
        raise SystemExit(2) from None
