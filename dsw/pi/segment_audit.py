"""Check the ordered token spans reaching the actual policy loss after dynamic packing."""

import json
import statistics
from pathlib import Path

import torch

root = Path("smoke-ca")
out = root / "reports"
b = torch.load(root / "batch-0/actual.pt", weights_only=True, map_location="cpu")
mask = b["mask"].bool()
adv = b["advantages"]
idx = {key: i for i, key in enumerate(b["keys"])}
groups = json.loads((root / "batch-0/groups.json").read_text())
need = []
for g in groups:
    for s in g["sessions"]:
        for seg in s["segments"]:
            j = idx[f"{s['uid']}_{s['sid']}_{seg['idx']}"]
            z = mask[j].nonzero().flatten()
            if not len(z):
                continue
            window = slice(int(z[0]), int(z[-1]) + 1)
            need.append((j, mask[j, window], adv[j, window]))
need.sort(key=lambda x: -len(x[1]))
packed = []
for p in (root / "loss").glob("*.pt"):
    x = torch.load(p, weights_only=True, map_location="cpu")
    m = x["mask"].reshape(-1).bool()
    a = x["advantages"].reshape(-1)
    assert not a[~m].count_nonzero()
    packed.append((m, a, torch.zeros_like(m)))
for j, w, v in need:
    found = False
    for m, a, seen in packed:
        if len(m) < len(w):
            continue
        candidates = (m & (~seen) & (a == v[0])).nonzero().flatten()
        for k in candidates.tolist():
            if k + len(w) > len(m):
                break
            win = slice(k, k + len(w))
            if seen[win].any() or not torch.equal(m[win], w) or not torch.equal(a[win], v):
                continue
            seen[win] = True
            found = True
            break
        if found:
            break
    assert found, ("active segment missing from loss", j)
assert all(not m[~seen].any() for m, a, seen in packed)


def api(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]

    def counts(records):
        return dict(
            requests=len(records),
            tokens=sum((r.get("usage") or {}).get("total_tokens", 0) for r in records),
            seconds=sum(r["duration"] for r in records),
            failed=sum(r["status"] != 200 for r in records),
        )

    result = {"all": counts(rows)}
    for port, name in [(8101, "writer"), (8102, "answerer"), (8103, "judge")]:
        for probe in (False, True):
            group = [r for r in rows if r["probe"] == probe and r["port"] == port]
            if group:
                result[("probe_" if probe else "baseline_") + name] = counts(group)
    return result


sessions = [s for g in groups for s in g["sessions"]]
meta = dict(
    matched_active_segments=len(need),
    all_ordered_segments_match=True,
    padding=len(b["synthetic"]),
    active_tokens=int(mask.sum()),
    inactive_positions=int((~mask).sum()),
    excluded_turns=sum(len(s["turns"]) for s in sessions if not s["finished"]),
    finished_mean_turns=statistics.mean(len(s["turns"]) for s in sessions if s["finished"]),
    finished_no_probe=sum(s["finished"] and not s["probes"] for s in sessions),
    graded_and_compacted=sum(
        s["finished"]
        and len(s["segments"]) > 1
        and any(t["compact_after"] for t in s["turns"])
        and any(p["mode"] == "graded" for p in s["probes"])
        for s in sessions
    ),
    api={k: api(Path(d) / "fixed.log") for k, d in [("completed", ".")]},
)
(out / "ordered.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta))
