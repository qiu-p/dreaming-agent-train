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
    os.environ["PI_CA_TURNS"] = "4,4"
    script = [[("list", {})] for _ in range(7)] + [[("finish", {})]]
    r, requests, summaries, calls = asyncio.run(exercise("pi", script, session=s))
    assert r["finished"] and r["info"]["compactions"] > 0
    ca = Path(d) / "ca"
    turns = json.loads((ca / "turns.json").read_text())
    assert [x["turn_idx"] for x in turns if x["probe"]] == [4]
    assert (ca / "probe-4/state.json").is_file() and not (ca / "probe-8").exists()
    assert "private-test-marker" not in str(requests) + str(summaries)
    print("PASS SDK", len(turns), "turns", len(summaries), "compactions", turns[-1]["reason"])
