"""Scripted endpoints, real SDK: check probe timing, compaction and visibility."""

import asyncio
import json
import os
import runpy
import tempfile
from pathlib import Path

fixture = runpy.run_path("packages/skill-rsi/tests/rollout/test_structured_runners.py")
exercise = fixture["exercise"]
with tempfile.TemporaryDirectory() as d:
    s = fixture["Session"]()
    s.workspace = Path(d) / "workspace"
    s.workspace.mkdir()
    (s.workspace / "state.json").write_text('{"files":[],"marker":"private-test-marker"}')
    os.environ["PI_CA_TURNS"] = "compaction"
    script = [[("list", {})] for _ in range(7)] + [[("finish", {})]]
    r, requests, summaries, calls = asyncio.run(exercise("pi", script, session=s))
    assert r["finished"] and r["info"]["compactions"] > 0
    ca = Path(d) / "ca"
    turns = json.loads((ca / "turns.json").read_text())
    assert sum(t["probe"] for t in turns) == r["info"]["compactions"]
    assert all(
        (ca / f"probe-{t['turn_idx']}/state.json").is_file() == t["probe"] == t["compact_after"]
        for t in turns
    )
    assert "private-test-marker" not in str(requests) + str(summaries)
    print("PASS SDK", len(turns), "turns", len(summaries), "compactions", turns[-1]["reason"])
