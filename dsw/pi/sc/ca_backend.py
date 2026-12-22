"""Host only: score frozen states, join sessions and add centered compaction deltas."""

import collections
import concurrent.futures
import hashlib
import math
import os
import re
import time
from contextvars import ContextVar
from pathlib import Path

from dreaming_agent_train.credit_common import load, permit, read, require, write
from dreaming_agent_train.credit_common import run_grade as run_grade

cached_terminal = ContextVar("sc_cached", default=None)


def settings():
    root = Path(os.environ["PI_CA_DIR"])
    import yaml

    cfg = yaml.safe_load(read(root / "sc.yaml"))
    require(
        cfg["estimator"] == "pi_segment_centered_v1" and cfg["group_size"] == 4 and cfg["repeats"] == 4,
        "invalid recipe",
    )
    require(math.isfinite(cfg["lambda"]) and cfg["lambda"] >= 0, "lambda")
    return root, cfg


def score(suite, task, workspace, execution, episode):
    root, cfg = settings()
    ca = episode / "ca"
    turns = load(ca / "turns.json")
    require(
        turns and all(t["probe"] == t["compact_after"] for t in turns) and not turns[-1]["probe"],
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg["max_live_probe_graders"]) as pool:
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
        state = load(Path(workspace) / "state.json")
        active = sum(bool(f["active"]) for f in state["files"])
        mode = "empty" if active == 0 else ("unchanged" if turns[-1]["writes"] == last_writes else "graded")

        def terminal_score():
            return suite.evaluate(task, workspace, execution, root=episode / "verification")

        final = terminal_score() if mode == "graded" else None
        probes = []
        previous = 0.0
        for row, future in probe_plans:
            if future:
                row.update(future.result())
            else:
                row.update(score=0.0 if row["mode"] == "empty" else previous, wall_s=0.0)
            probes.append(row)
            previous = row["score"]
        if final is None:
            require(not active or probes, "nonempty at initial state")
            token = cached_terminal.set(
                (str(Path(workspace).resolve()), active, 0.0 if mode == "empty" else previous, mode)
            )
            try:
                final = terminal_score()
            finally:
                cached_terminal.reset(token)
        terminal = final["metrics"]["accuracy"]
        require(
            final["reward"] == terminal
            and final["metrics"]["questions"] == 1
            and final["metrics"]["active_files"] == active,
            "terminal metric mismatch",
        )
        if mode == "unchanged":
            require(terminal == previous, "reuse failed")
        if mode == "empty":
            require(terminal == 0.0, "empty failed")
    segments = decompose(probes, terminal)
    write(
        ca / "scored.json",
        dict(turns=turns, probes=probes, terminal_mode=mode, terminal=terminal, segments=segments),
    )
    return final


def decompose(probes, terminal):
    prev = 0.0
    segments = []
    for j, score in enumerate([x["score"] for x in probes] + [terminal]):
        require(score in (0, 0.25, 0.5, 0.75, 1), "invalid repeat score")
        segments.append(dict(idx=j, V_prev=prev, V_curr=score, r=score - prev))
        prev = score
    require(sum(s["r"] for s in segments) == terminal, "non-telescoping")
    for s in segments:
        s["A_local"] = s["r"] - terminal / len(segments)
    require(abs(sum(s["A_local"] for s in segments)) < 1e-10, "local centering")
    return segments


def ledger(root, uid, sid):
    digest = hashlib.sha256(str(uid).encode()).hexdigest()
    return root / "sessions" / f"{digest}-{int(sid)}.json"


def check_rollback(rows, mask, extra):
    # The gateway drops the latest assistant generation and its version
    # marker together. Rewritten history is observation-only.
    n = extra["rollback_count"]
    dropped = extra.get("rollback_dropped_trainable_tokens_total")
    original = [r["output_tokens"] for r in rows]
    require(
        isinstance(n, int) and n > 0 and isinstance(dropped, int) and dropped > 0, "invalid rollback counters"
    )
    require(all(isinstance(v, int) and v > 0 for v in original), "missing turn lengths")
    require(extra.get("ca_generations") == len(rows) - n, "rollback generation mismatch")
    kept = []
    run = 0
    for v in mask:
        require(v == 0 or v == 1, "invalid rollback response mask")
        if v:
            run += 1
        elif run:
            kept.append(run)
            run = 0
    if run:
        kept.append(run)
    require(kept and len(kept) == len(rows) - n, "rollback span count mismatch")
    require(sum(kept) + dropped == sum(original), "rollback token count mismatch")
    source = iter(original)
    require(all(length in source for length in kept), "rollback span order mismatch")
    return dict(rollback_count=n, dropped_tokens=dropped, retained_tokens=sum(kept))


def capture(uid, sid, trajectories, result):
    root, cfg = settings()
    info = result.extra_info
    if info.get("dreaming_split") != "train":
        return
    receipt = Path(info["skill_rsi"]["receipt"])
    meta = load(receipt.parent / "ca" / "scored.json")
    turns = meta["turns"]
    require(meta["terminal"] == result.reward, "score was altered")
    m = 1 + sum(t["compact_after"] for t in turns)
    require(
        len(trajectories) == len(meta["segments"]) == m == 1 + len(meta["probes"]),
        f"segment alignment uid={uid} sid={sid}, expected {m} got {len(trajectories)}",
    )
    boundaries = [t["turn_idx"] for t in turns if t["compact_after"]] + [len(turns)]
    start = 0
    for j, tr in enumerate(trajectories):
        extra = tr.extra_fields or {}
        count = extra.get("ca_generations")
        if extra.get("rollback_count"):
            stats = check_rollback(turns[start : boundaries[j]], tr.response_mask, extra)
            meta["segments"][j].update(stats)
            print("SC_ROLLBACK", uid, sid, j, stats, flush=True)
        elif result.finished:
            require(count == boundaries[j] - start, "generation count mismatch")
        meta["segments"][j].update(
            source_length=len(tr.response_mask), gateway_turns=count, turn_end=boundaries[j]
        )
        start = boundaries[j]
    meta.update(
        uid=str(uid),
        sid=int(sid),
        task_id=info["dreaming"]["task_id"],
        slot=int(info["dreaming"]["slot"]),
        finished=bool(result.finished),
        receipt=str(receipt),
    )
    write(ledger(root, uid, sid), meta)


def advantages(data, keys, num_repeat, baseline):
    import torch

    root, cfg = settings()
    require(num_repeat == 4, "need four sessions")
    mask = data.batch["response_mask"]
    adv = torch.zeros_like(mask, dtype=torch.float32)
    require(baseline.shape == mask.shape, "baseline shape mismatch")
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
        for sid, parts in sorted(sessions.items()):
            x = load(ledger(root, uid, sid))
            traces.append(x)
            require(x["uid"] == uid and x["sid"] == sid, "wrong session")
            m = len(x["segments"])
            require(
                sorted(parts) == list(range(m))
                and m == 1 + sum(t["compact_after"] for t in x["turns"]) == len(x["probes"]) + 1,
                "segment mismatch",
            )
            require(
                decompose(x["probes"], x["terminal"])
                == [
                    {k: v for k, v in seg.items() if k in ("idx", "V_prev", "V_curr", "r", "A_local")}
                    for seg in x["segments"]
                ],
                "score mismatch",
            )
            global_a = None
            for seg in x["segments"]:
                i = parts[seg["idx"]]
                active = mask[i].bool()
                n = int(active.sum())
                require(bool(n) == x["finished"], "unexpected zero-mask or unfinished leakage")
                if n:
                    values = baseline[i, active]
                    if global_a is None:
                        global_a = float(values[0])
                    require(bool((values == global_a).all()), "native broadcast mismatch")
                value = (global_a or 0.0) + cfg["lambda"] * seg["A_local"] if n else 0.0
                adv[i] = mask[i] * value
                seg.update(
                    active_tokens=n,
                    A_global=global_a or 0.0,
                    A_final=value,
                    clipped=seg["source_length"] > mask.shape[1],
                )
        require(len({(x["slot"], x["task_id"]) for x in traces}) == 1, "mixed question")
        report.append(dict(uid=uid, sessions=traces))
    require(
        mask.sum() > 0 and torch.isfinite(adv).all() and not adv[mask == 0].count_nonzero(), "invalid tensor"
    )
    data.batch["advantages"] = adv
    data.batch["returns"] = adv
    slot = min(s["slot"] for g in report for s in g["sessions"])
    directory = root / f"batch-{slot}"
    directory.mkdir(exist_ok=False)
    torch.save(
        dict(
            keys=list(keys),
            synthetic=synthetic,
            mask=mask.cpu(),
            advantages=adv.cpu(),
            baseline=baseline.cpu(),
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
