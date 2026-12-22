"""Host only: score frozen states, join sessions and install turn returns."""

import collections
import concurrent.futures
import hashlib
import os
import re
import statistics
import time
from pathlib import Path

from dreaming_agent_train.credit_common import load, permit, require, write
from dreaming_agent_train.credit_common import run_grade as run_grade


def settings():
    root = Path(os.environ["PI_CA_DIR"])
    cfg = load(root / "ca.json")
    require(
        cfg["estimator"] == "pi_turn_rtg_v1" and cfg["group_size"] == 4 and cfg["repeats"] == 4,
        "invalid recipe",
    )
    return root, cfg


def score(suite, task, workspace, execution, episode):
    root, cfg = settings()
    ca = episode / "ca"
    turns = load(ca / "turns.json")
    require(
        [x["turn_idx"] for x in turns if x["probe"]]
        == list(range(cfg["interval"], len(turns), cfg["interval"]))[: cfg["max_per_episode"]],
        "probe schedule",
    )
    probe_plans = []
    last_writes = 0

    def grade_probe(row):
        n = row["turn_idx"]
        with permit(root, cfg["max_live_probe_graders"]):
            start = time.time()
            result = suite.suite.evaluate(suite._original[task.id], ca / f"probe-{n}", execution)
            end = time.time()
        metrics = result["metrics"]
        require(
            metrics["active_files"] == row["active_files"] and metrics["questions"] == 1,
            "probe state mismatch",
        )
        return dict(score=metrics["accuracy"], started=start, ended=end, wall_s=end - start)

    # Builder and its tool process have already exited. Terminal and intermediate
    # grades share the native isolated grader, with no callback to the policy.
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["max_per_episode"]) as pool:
        for t in turns:
            if not t["probe"]:
                continue
            n = t["turn_idx"]
            state = load(ca / f"probe-{n}" / "state.json")
            active = sum(bool(f["active"]) for f in state["files"])
            mode = "empty" if active == 0 else ("unchanged" if t["writes"] == last_writes else "graded")
            row = dict(turn_idx=n, active_files=active, mode=mode)
            last_writes = t["writes"]
            probe_plans.append((row, pool.submit(grade_probe, row) if mode == "graded" else None))
        final = suite.evaluate(task, workspace, execution, root=episode / "verification")
        terminal = final["metrics"]["accuracy"]
        require(
            final["reward"] == terminal and final["metrics"]["questions"] == 1, "terminal metric mismatch"
        )
        probes = []
        previous = 0.0
        for row, future in probe_plans:
            if future:
                row.update(future.result())
            else:
                row.update(score=0.0 if row["mode"] == "empty" else previous, wall_s=0.0)
            probes.append(row)
            previous = row["score"]
    attach_returns(turns, probes, terminal, cfg)
    write(ca / "scored.json", dict(turns=turns, probes=probes, terminal=terminal))
    return final


def attach_returns(turns, probes, terminal, cfg):
    require(turns and all(t["turn_idx"] == i for i, t in enumerate(turns, 1)), "nonconsecutive turns")
    for row in turns:
        row["r"] = 0.0
    previous = 0.0
    for p in [*probes, dict(turn_idx=len(turns), score=terminal)]:
        s = p["score"]
        require(s in (0, 0.25, 0.5, 0.75, 1), "score must be mean of four binary outcomes")
        delta = s - previous
        turns[p["turn_idx"] - 1]["r"] = delta if abs(delta) >= cfg["min_abs"] else 0.0
        previous = s
    require(sum(t["r"] for t in turns) == terminal, "telescoping failed")
    g = 0.0
    for row in reversed(turns):
        g = row["r"] + cfg["gamma"] * g
        require(-1.000000001 <= g <= 1.000000001, "return outside theoretical bounds")
        row["G"] = g


def spans(mask):
    starts = []
    prev = 0
    for j, v in enumerate([*mask, 0]):
        require(v in (0, 1), "nonbinary mask")
        if v and not prev:
            start = j
        if not v and prev:
            starts.append([start, j])
        prev = v
    return starts


def ledger(root, uid, sid):
    digest = hashlib.sha256(str(uid).encode()).hexdigest()
    return root / "sessions" / f"{digest}-{int(sid)}.json"


def capture(uid, sid, trajectories, result):
    root, cfg = settings()
    info = result.extra_info
    if info.get("dreaming_split") != "train":
        return
    receipt = Path(info["skill_rsi"]["receipt"])
    meta = load(receipt.parent / "ca" / "scored.json")
    turns = meta["turns"]
    require(meta["terminal"] == result.reward, "score was altered")
    segments = []
    pos = 0
    for j, tr in enumerate(trajectories):
        ranges = spans(list(tr.response_mask))
        extra = tr.extra_fields or {}
        require(not extra.get("rollback_count"), "rollback not supported")
        count = extra.get("ca_generations")
        if count is not None:
            require(count == len(ranges), "Gateway generation / mask span mismatch")
        segrows = turns[pos : pos + len(ranges)]
        require(len(segrows) == len(ranges), "extra token spans")
        for t, (a, b) in zip(segrows, ranges, strict=True):
            t.update(segment_idx=j, begin=a, end=b, source_tokens=b - a)
        pos += len(ranges)
        segments.append(
            dict(
                idx=j,
                source_length=len(tr.response_mask),
                spans=ranges,
                prompt_tokens=len(tr.prompt_ids),
                gateway_turns=count,
            )
        )
    # A hard context stop may return one final zero-decode request. No guessing
    # of alignment for a finished session or an interior missing span.
    if pos != len(turns):
        require(
            not result.finished
            and pos + 1 == len(turns)
            and turns[-1]["reason"] == "token_limit"
            and turns[-1]["output_tokens"] in (None, 0),
            "missing generation",
        )
        turns[-1].update(segment_idx=len(segments) - 1, begin=0, end=0, source_tokens=0)
    meta.update(
        uid=str(uid),
        sid=int(sid),
        task_id=info["dreaming"]["task_id"],
        slot=int(info["dreaming"]["slot"]),
        finished=bool(result.finished),
        segments=segments,
        receipt=str(receipt),
    )
    write(ledger(root, uid, sid), meta)


def advantages(data, keys, num_repeat):
    import torch

    root, cfg = settings()
    require(num_repeat == 4, "need four sessions")
    mask = data.batch["response_mask"]
    adv = torch.zeros_like(mask, dtype=torch.float32)
    returns = torch.zeros_like(adv)
    groups = collections.defaultdict(lambda: collections.defaultdict(dict))
    synthetic = []
    require(len(keys) == mask.shape[0] and len(set(keys)) == len(keys), "invalid batch keys")
    for i, key in enumerate(keys):
        u, s, j = key.rsplit("_", 2)
        if re.fullmatch(r"pad[0-9a-f]{32}", u):
            require(j == "0" and s.isdecimal() and not mask[i].any(), "invalid synthetic padding")
            synthetic.append(i)
            continue
        parts = groups[u][int(s)]
        require(int(j) not in parts, "duplicate segment key")
        parts[int(j)] = i
    report = []
    for uid, sessions in groups.items():
        require(sorted(sessions) == list(range(4)), "incomplete group")
        traces = []
        active = []
        for sid, parts in sorted(sessions.items()):
            trace = load(ledger(root, uid, sid))
            traces.append(trace)
            require(trace["uid"] == uid and trace["sid"] == sid, "wrong session")
            require(sorted(parts) == list(range(len(trace["segments"]))), "missing segment")
            for seg in trace["segments"]:
                idx = seg["idx"]
                i = parts[idx]
                observed = spans(mask[i].tolist())
                width = min(mask.shape[1], seg["source_length"])
                expected = [[a, min(b, width)] for a, b in seg["spans"] if a < width]
                if trace["finished"]:
                    require(observed == expected, "non-prefix truncation or changed mask")
                else:
                    require(not observed, "unfinished session must be masked")
                seg["observed"] = observed
                seg["clipped"] = seg["source_length"] > width
                rows = [t for t in trace["turns"] if t["segment_idx"] == idx]
                for t in rows:
                    a, b = t["begin"], min(t["end"], width)
                    t.update(active_tokens=max(0, b - a) if trace["finished"] else 0, A=0.0)
                    if t["active_tokens"]:
                        active.append((t, i, a, b))
        require(len({(x["slot"], x["task_id"]) for x in traces}) == 1, "mixed question")
        values = [t["G"] for t, _, _, _ in active]
        mu = statistics.fmean(values) if values else 0.0
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        for t, i, a, b in active:
            t["A"] = (t["G"] - mu) / (std + cfg["epsilon"]) if std else 0.0
            adv[i, a:b] = t["A"]
            returns[i, a:b] = t["G"]
        report.append(dict(uid=uid, valid_turns=len(values), mean=mu, std=std, sessions=traces))
    require(sum(g["valid_turns"] for g in report) > 0, "no trainable turns")
    require(
        sum(t["active_tokens"] for g in report for s in g["sessions"] for t in s["turns"]) == int(mask.sum()),
        "unassigned token",
    )
    require(
        torch.isfinite(adv).all()
        and not adv[mask == 0].count_nonzero()
        and not returns[mask == 0].count_nonzero(),
        "invalid tensor",
    )
    data.batch["advantages"] = adv
    data.batch["returns"] = returns
    slot = min(s["slot"] for g in report for s in g["sessions"])
    directory = root / f"batch-{slot}"
    directory.mkdir(exist_ok=False)
    torch.save(
        dict(
            keys=list(keys), synthetic=synthetic, mask=mask.cpu(), advantages=adv.cpu(), returns=returns.cpu()
        ),
        directory / "actual.pt",
    )
    write(directory / "groups.json", report)
    print(
        "PI_CA",
        len(report),
        "groups, masked sessions",
        sum(not s["finished"] for g in report for s in g["sessions"]),
        flush=True,
    )
    return data
