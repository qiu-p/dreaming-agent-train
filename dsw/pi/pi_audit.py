"""Read-only audit of a completed Pi smoke pair. Emits aggregates only."""
import collections
import json
import math
import sys
from pathlib import Path
import yaml

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def audit_episode(folder, n, answers, accepted=None):
    log = rows(folder/"turns.jsonl")
    turns = [e for e in log if e["kind"]=="turn"]
    assert len(turns)==n and 1<=n<=32
    assert [e["step"] for e in turns] == list(range(1,n+1))
    assert all(e["usage"]["output"]<=1024 for e in turns)
    errors = rows(folder/"errors.jsonl")
    readers = rows(folder/"reader.jsonl")
    assert all(r["used_raw_docs"] is False for r in readers)
    if accepted is None:
        assert not errors and len(readers)==answers
    else:
        assert all(e["op"]=="grade" for e in errors)
        assert len(readers)>=answers
        assert [r["read_paths"] for r in readers[len(readers)-answers:]]==accepted["read_paths"]
    stats = collections.Counter(steps=n, answers=answers, episodes=1,
                                previous_reader_events=len(readers)-answers, service_errors=len(errors),
                                compactions=len(log)-n, generated_tokens=sum(e["usage"]["output"] for e in turns))
    for e in rows(folder/"api.jsonl"):
        assert e["ok"]
        if e.get("finish")=="length":
            stats[e["op"]+"_truncated"]+=1
    for e in rows(folder/"actions.jsonl"):
        if e["op"] in ("create","merge","read","delete","list"):
            stats[e["op"]]+=1
        if isinstance(e.get("result"),dict) and "tool_error" in e["result"]:
            stats["tool_errors"]+=1
    return stats

def audit(ev,run):
    assert read(ev/"finished.json")["cells"]==4
    spec=read(ev/"summary.json")
    assert spec["smoke"] and spec["harness"]=="pi"
    results=[read(p) for p in sorted(ev.glob("cells/*/result.json"))]
    assert len(results)==4
    assert {r["cell"] for r in results}=={r["cell"] for r in read(ev/"plan.json")}
    assert len({r["q"] for r in results})==2
    counts=collections.Counter()
    for r in results:
        assert r["harness"]=="pi"
        assert r["answers"]==(0 if r["empty"] else 4)
        counts.update(audit_episode(ev/"episodes"/r["q"]/r["uid"],r["steps"],r["answers"],r))
    evidence = dict(harness="pi", helper=spec["helper"], evaluation=dict(
        counts=counts,results=[{k:r[k] for k in ("q","model","finished","steps","answers","accuracy","active_files")} for r in results],
        retry_events=sum(len(rows(p)) for p in ev.glob("cells/*/failures.jsonl"))))
    if not run:
        return evidence
    recipe=yaml.safe_load((run/"recipe.yaml").read_text())
    assert recipe["trainer"]["mode"]=="sync" and recipe["trainer"]["total_steps"]==1
    assert recipe["data"]["harnesses"][0]["agent"]["name"]=="pi"
    assert not {r["q"] for r in results}.intersection(read(run/"order.json"))
    assert (run/"checkpoint/latest_checkpointed_iteration.txt").read_text().strip()=="1"
    assert not (run/"checkpoint/global_step_2").exists()
    selected=read(run/"selected.json")
    verify=read(run/"verified.json")
    summary=read(run/"summary.json")
    assert len(verify)==2 and all(v["nonzero_lora_B"]>0 for v in verify)
    qids=selected["qids"]
    assert len(set(qids))==len(qids)==8
    counts=collections.Counter()
    for q in qids:
        files=list((run/"episodes"/q).glob("*/receipt.json"))
        assert len(files)==4
        for f in files:
            r=read(f)
            assert r["harness"]=="pi" and r["qid"]==q
            counts.update(audit_episode(f.parent,r["info"]["steps"],4 if r["metrics"]["active_files"] else 0))
            counts["finished"]+=int(r["finished"])
    grad=summary["metrics"]["actor/grad_norm"]
    assert math.isfinite(grad) and grad>0
    evidence["training"]=dict(global_steps=1,groups=8,counts=counts,
        mean_reward=summary["average_reward"],variable_groups=summary["variable_groups"],
        gradient_norm=grad,segments=len(selected["keys"]),ranks=verify,
        wall_seconds=summary["wall_seconds"],helper_model=read(run/"helper-settings.json")["model"])
    return evidence

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None),
                     ensure_ascii=False,indent=2,allow_nan=False))
