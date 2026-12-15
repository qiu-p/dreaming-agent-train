"""Synthetic wiring example, not a benchmark or a semantic quality metric."""

import json
from pathlib import Path
import sys

request = json.load(sys.stdin)
output = Path(request["workspace"]) / "knowledge/overview.md"
text = output.read_text() if output.is_file() else ""
checks = {"current_date": "December 17" in text, "current_owner": "Lin" in text,
          "source_reference": "notes.md" in text}
print(json.dumps({"reward": sum(checks.values()) / len(checks), "checks": checks}))
