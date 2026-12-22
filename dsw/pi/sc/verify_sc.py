"""Independent audit of the actual one-step VERL batch."""

import collections
import csv
import json
import math
import statistics
from pathlib import Path

import torch
import yaml


def load(p):
    return json.loads(Path(p).read_text())


def eq(x, y):
    assert math.isclose(x, y, abs_tol=2e-6), (x, y)


root = Path("smoke-ca")
dst = root / "reports"
dst.mkdir(exist_ok=True)
cfg = yaml.safe_load((root / "sc.yaml").read_text())
b = torch.load(root / "batch-0/actual.pt", weights_only=True, map_location="cpu")
mask = b["mask"].bool()
idx = {k: i for i, k in enumerate(b["keys"])}
assert not b["advantages"][~mask].count_nonzero() and not mask[b["synthetic"]].any()
groups = load(root / "batch-0/groups.json")
assert len(groups) == 8
sessions = []
probes = []
result = []
for g in groups:
    traces = g["sessions"]
    sessions.extend(traces)
    assert len(traces) == 4
    vals = [s["terminal"] for s in traces]
    mean = statistics.mean(vals)
    std = statistics.stdev(vals)
    for s in traces:
        rec = load(s["receipt"])
        m = len(s["segments"])
        assert rec["execution"]["harness_result"]["info"]["compactions"] + 1 == m == len(s["probes"]) + 1
        assert [t["turn_idx"] for t in s["turns"] if t["compact_after"]] == [
            p["turn_idx"] for p in s["probes"]
        ]
        probes.extend(s["probes"])
        values = [0] + [p["score"] for p in s["probes"]] + [s["terminal"]]
        assert rec["reward"] == values[-1]
        reward = 0
        loc = 0
        for j, seg in enumerate(s["segments"]):
            i = idx[f"{s['uid']}_{s['sid']}_{j}"]
            r = values[j + 1] - values[j]
            mode = s["probes"][j]["mode"] if j < m - 1 else s["terminal_mode"]
            if mode == "unchanged":
                assert r == 0
            if mode == "empty":
                assert values[j + 1] == 0
            local = r - values[-1] / m
            reward += r
            loc += local
            a = (values[-1] - mean) / (std + 1e-6) if s["finished"] else 0.0
            final = a + cfg["lambda"] * local if s["finished"] else 0.0
            assert (
                j == seg["idx"]
                and int(mask[i].sum()) == seg["active_tokens"]
                and bool(mask[i].any()) == s["finished"]
            )
            eq(a, seg["A_global"])
            eq(final, seg["A_final"])
            eq(local, seg["A_local"])
            eq(r, seg["r"])
            if m == 1:
                assert local == 0 and torch.equal(b["baseline"][i].float(), b["advantages"][i])
            assert torch.allclose(b["advantages"][i], mask[i].float() * final, atol=2e-6)
            result.append(dict(task=s["task_id"], slot=s["slot"], sid=s["sid"], M=m, mode=mode, **seg))
        eq(reward, values[-1])
        eq(loc, 0.0)
assert len(sessions) == 32 and len(result) + len(b["synthetic"]) == len(idx)
active = [r for r in result if r["active_tokens"]]
nonzero = [r for r in active if r["A_local"] != 0.0]
assert (
    len({(r["slot"], r["sid"]) for r in active if r["M"] > 1}) >= 2
    and any(r["M"] == 1 for r in active)
    and nonzero
)
with (dst / "segments.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(result[0]))
    w.writeheader()
    w.writerows(result)
api = [json.loads(line) for line in Path("fixed.log").read_text().splitlines() if line.startswith("{")]
answers = [x for x in api if x["probe"] and x["port"] == 8102]
end = 0
union = 0
for a, z in sorted((x["t"] - x["duration"], x["t"]) for x in answers):
    union += max(0.0, z - max(a, end))
    end = max(end, z)
audit = load("runs/librarian/pi-smoke/audit.json")
assert audit["steps"][0]["grad"] > 0 and audit["optimizer_step"] >= 1
summary = dict(
    audit=audit,
    episodes=len(sessions),
    compacted=sum(bool(s["probes"]) for s in sessions),
    probes=collections.Counter(p["mode"] for p in probes),
    terminal=collections.Counter(s["terminal_mode"] for s in sessions),
    segments=len(result),
    active=len(active),
    nonzero_local=len(nonzero),
    nonzero_sessions=len({(r["slot"], r["sid"]) for r in nonzero}),
    answerer_requests=len(answers),
    answerer_sum_s=sum(x["duration"] for x in answers),
    answerer_union_s=union,
    masked_nonzero=int(b["advantages"][~mask].count_nonzero()),
    failed=sum(x["status"] != 200 for x in api),
)
(dst / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
