"""Independent audit of actual VERL tensors, API usage and native checkpoint."""

import collections
import csv
import json
import math
import statistics
from pathlib import Path

import torch


def load(p):
    return json.loads(Path(p).read_text())


def span_seconds(pairs):
    res = 0
    last = 0
    for a, b in sorted(pairs):
        res += max(0, b - max(last, a))
        last = max(last, b)
    return res


root = Path("smoke-ca")
d = root / "batch-0"
out = root / "reports"
out.mkdir(exist_ok=True)
cfg = load(root / "ca.json")
batch = torch.load(d / "actual.pt", map_location="cpu", weights_only=True)
mask = batch["mask"].bool()
advs = batch["advantages"]
rtg = batch["returns"]
assert not advs[~mask].count_nonzero() and not rtg[~mask].count_nonzero()
keys = {k: i for i, k in enumerate(batch["keys"])}
assert not mask[batch["synthetic"]].any()
groups = load(d / "groups.json")
assert len(groups) == 8
sessions = []
stats = []
turns = []
probes = []
checked = torch.zeros_like(mask)
for g in groups:
    ss = g["sessions"]
    assert len(ss) == 4
    sessions += ss
    vals = []
    for s in ss:
        probes += s["probes"]
        ts = s["turns"]
        r = [0.0] * len(ts)
        prev = 0.0
        assert [p["turn_idx"] for p in s["probes"]] == list(range(4, len(ts), 4))[:4]
        for p in [*s["probes"], dict(turn_idx=len(ts), score=s["terminal"])]:
            score = p["score"]
            r[p["turn_idx"] - 1] = score - prev
            prev = score
        assert sum(r) == s["terminal"]
        assert len(ts) == load(s["receipt"])["execution"]["harness_result"]["info"]["steps"]
        for i, t in enumerate(ts):
            G = sum(cfg["gamma"] ** j * x for j, x in enumerate(r[i:]))
            assert math.isclose(t["G"], G, abs_tol=1e-7) and r[i] == t["r"]
            if t["active_tokens"]:
                vals.append(G)
    std = statistics.stdev(vals) if len(vals) > 1 else 0
    assert math.isclose(g["std"], std, abs_tol=1e-7)
    al = []
    for s in ss:
        for t in s["turns"]:
            j = keys[f"{s['uid']}_{s['sid']}_{t['segment_idx']}"]
            a = t["begin"]
            b = a + t["active_tokens"]
            A = (t["G"] - statistics.fmean(vals)) / (std + 1e-6) if std and a < b else 0.0
            assert math.isclose(t["A"], A, abs_tol=1e-6)
            assert mask[j, a:b].all() and not checked[j, a:b].any()
            checked[j, a:b] = True
            assert torch.allclose(advs[j, a:b], torch.full_like(advs[j, a:b], A), atol=1e-6)
            assert torch.allclose(rtg[j, a:b], torch.full_like(rtg[j, a:b], t["G"]), atol=1e-6)
            if a < b:
                al.append(A)
            turns.append(dict(task=s["task_id"], session=s["sid"], **t))
    stats.append(
        dict(
            task=ss[0]["task_id"],
            slot=ss[0]["slot"],
            valid_turns=len(vals),
            mean_G=g["mean"],
            std_G=std,
            min_G=min(vals, default=None),
            max_G=max(vals, default=None),
            min_A=min(al, default=None),
            max_A=max(al, default=None),
        )
    )
assert torch.equal(checked, mask)


def hist(v):
    return collections.Counter(round(float(x), 6) for x in v)


observed = collections.Counter()
for p in (root / "loss").glob("*.pt"):
    x = torch.load(p, weights_only=True, map_location="cpu")
    m = x["mask"].bool()
    assert x["advantages"].shape == m.shape and not x["advantages"][~m].count_nonzero()
    observed.update(hist(x["advantages"][m]))
expected = hist(advs[mask])
assert observed == expected, (len(observed), len(expected), observed.total(), expected.total())
api = [json.loads(line) for line in Path("fixed.log").read_text().splitlines() if line.startswith("{")]
probe_api = [x for x in api if x["probe"]]
answers = [x for x in probe_api if x["port"] == 8102]
judges = [x for x in probe_api if x["port"] == 8103]
examples = [
    s
    for s in sessions
    if s["finished"]
    and s["probes"]
    and len(s["segments"]) > 1
    and any(t["compact_after"] for t in s["turns"])
]
assert examples
sample = max(
    examples,
    key=lambda s: (
        any(p["mode"] == "graded" for p in s["probes"]),
        any(t["r"] < 0 for t in s["turns"]),
        any(t["r"] for t in s["turns"] if t["probe"]),
        len(set(t["A"] for t in s["turns"])),
        len(s["probes"]),
    ),
)


def dump(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


dump("turns.csv", turns)
dump("groups.csv", sorted(stats, key=lambda s: s["slot"]))
dump("example.csv", sample["turns"])
timed = [(p["started"], p["ended"]) for p in probes if p["mode"] == "graded"]
summary = dict(
    episodes=len(sessions),
    finished=sum(s["finished"] for s in sessions),
    excluded_sessions=sum(not s["finished"] for s in sessions),
    cover=sum(bool(s["probes"]) for s in sessions),
    cover_graded=sum(any(p["mode"] == "graded" for p in s["probes"]) for s in sessions),
    probes=len(probes),
    mean_probes=len(probes) / 32,
    modes=dict(collections.Counter(p["mode"] for p in probes)),
    probe_active_readers=len(timed) * 4,
    probe_answerer_calls=len(answers),
    probe_judge_calls=len(judges),
    answerer_seconds=sum(x["duration"] for x in answers),
    answerer_union_s=span_seconds([(x["t"] - x["duration"], x["t"]) for x in answers]),
    probe_grader_wall_sum_s=sum(b - a for a, b in timed),
    probe_grader_union_s=span_seconds(timed),
    extra_retries=sum(x["attempt"] > 0 for x in probe_api),
    failed_requests=sum(x["status"] != 200 for x in api),
    selected_segments=len(keys) - len(batch["synthetic"]),
    padding_rows=len(batch["synthetic"]),
    masked_nonzeros=int(advs[~mask].count_nonzero()),
    valid_tokens=observed.total(),
    loss_match=True,
    loss_microbatches=len(list((root / "loss").glob("*.pt"))),
    valid_turns=sum(x["valid_turns"] for x in stats),
    turns=len(turns),
    mean_turns=len(turns) / 32,
    negative_deltas=sum(t["r"] < 0 for t in turns),
    zero_std_groups=sum(not g["std_G"] for g in stats),
    example_task=sample["task_id"],
    example_sid=sample["sid"],
    probe_and_compaction=len(examples),
    mean_terminal=statistics.mean(s["terminal"] for s in sessions),
    audit=load("runs/librarian/pi-smoke/audit.json"),
)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
