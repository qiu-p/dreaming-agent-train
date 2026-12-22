import csv
import hashlib
import itertools
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import yaml
from backup import copy, dest, root, sha

from dreaming_agent_train.reporting import compare

out = root / "paired"

models = [m["id"] for m in yaml.safe_load((Path(os.environ["C"]) / "evaluation.yaml").read_text())["models"]]
reports = {}
rows = {}
ids = {
    str(json.loads(x)["question_id"])
    for x in (Path(os.environ["B"]) / "heldout50/index.jsonl").read_text().splitlines()
}
assert len(ids) == 50
expected = {(q, i) for q in ids for i in range(4)}
for name in models:
    file = out / (name + ".jsonl")
    if not file.exists():
        sys.exit(2)
    header, *data = map(json.loads, file.read_text().splitlines())
    good = {}
    for x in data:
        k = (x["task_id"], x["repeat"])
        assert k in expected and x["harness"] == "pi"
        if x["status"] != "completed":
            continue
        assert k not in good and x["accuracy"] in (0, 0.25, 0.5, 0.75, 1)
        assert (
            x["seed"]
            == int(hashlib.sha256(f"heldout50:{k[0]}:{k[1]}".encode()).hexdigest()[:8], 16) % 2147483647
        )
        good[k] = x
    print(name, len(good), "attempts", len(data))
    if set(good) != expected:
        sys.exit(2)
    rows[name] = [statistics.mean(good[q, i]["accuracy"] for i in range(4)) for q in sorted(ids)]
    reports[name] = dict(
        accuracy=statistics.mean(rows[name]),
        completed=len(good),
        attempts=len(data),
        finished=sum(bool(x["finished"]) for x in good.values()),
    )
for a, b in itertools.combinations(models, 2):
    r = compare(out / (a + ".jsonl"), out / (b + ".jsonl"))["by_harness"]["pi"]
    assert r["paired_tasks"] == 50 and r["paired_episodes"] == 200 and r["incomplete"] == 0
    d = np.array(rows[b]) - np.array(rows[a])
    r["delta_accuracy"] = d.mean()
    r["paired_95ci"] = np.quantile(
        np.random.default_rng(42).choice(d, (10000, 50)).mean(axis=1), [0.025, 0.975]
    ).tolist()
    reports[f"{b} vs {a}"] = r
with (out / "paired_50.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["question_id", *models])
    w.writerows(zip(sorted(ids), *rows.values(), strict=True))
(out / "comparison.json").write_text(json.dumps(reports, indent=2))
print(json.dumps(reports))
for p in [
    out / "paired_50.csv",
    *(out / (m + ".jsonl") for m in models),
    root / "pi-30/audit.json",
    root / "pi-60/audit.json",
    out / "comparison.json",
]:
    if dest:
        copy(p, dest / p.relative_to(root), sha(p))
