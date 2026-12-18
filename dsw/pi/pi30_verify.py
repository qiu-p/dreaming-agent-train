"""Step verification shared by the independent smoke test and formal Pi30."""
import collections
import json
import math
from pathlib import Path

from formal_observe import put

ROOT = Path(__file__).resolve().parent
def read(f):
    return json.loads(f.read_bytes())

def rows(f):
    if f.is_file():
        for line in f.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                yield json.loads(line)


def verify_checkpoint(d, n, expected, restore=False):
    import torch
    from torchdata.stateful_dataloader import StatefulDataLoader
    torch.set_num_threads(1)
    ck = d / "checkpoint" / f"global_step_{n}"
    cursor = torch.load(ck/"data.pt", map_location="cpu", weights_only=False)
    assert cursor["_num_yielded"] == n
    loader = StatefulDataLoader(list(range(680)), batch_size=8, drop_last=True,
                                shuffle=False, num_workers=0)
    loader.load_state_dict(cursor)
    assert next(iter(loader)).tolist() == list(range(8*n,8*n+8))
    result = []
    def local(t):
        return getattr(t, "_local_tensor", t)
    for rank in range(2):
        def get(which):
            return torch.load(ck/"actor"/f"{which}_world_size_2_rank_{rank}.pt",
                              map_location="cpu", mmap=True, weights_only=False)
        model = get("model")
        assert len(model)==560 and all(torch.isfinite(local(t)).all() for t in model.values())
        count = sum(torch.count_nonzero(local(t)).item() for k,t in model.items() if "lora_B" in k)
        assert count > 0
        opt = get("optim")
        steps = {int(v["step"]) for v in opt["state"].values()}
        assert steps == {expected}, (steps,expected)
        extra = get("extra_state")
        assert "rng" in extra and "lr_scheduler" in extra
        if restore:
            # CPU round-trip with actual optimizer moments and sampler state.
            slots = opt["state"]
            assert len(slots) == len(model)
            # The group also contains frozen base parameters without Adam slots.
            params = [torch.nn.Parameter(torch.zeros_like(local(slots[i]["exp_avg"])))
                      if i in slots else torch.nn.Parameter(torch.empty(0),requires_grad=False)
                      for i in opt["param_groups"][0]["params"]]
            for state in slots.values():
                for key,t in state.items():
                    if torch.is_tensor(t):
                        state[key] = local(t)
                        assert torch.isfinite(state[key]).all()
            adam = torch.optim.AdamW(params)
            adam.load_state_dict(opt)
            assert len(adam.state)==len(slots)
            assert {int(v["step"]) for v in adam.state.values()}=={expected}
            sched=torch.optim.lr_scheduler.LambdaLR(adam, lambda step:1.)
            sched.load_state_dict(extra["lr_scheduler"])
            assert sched.last_epoch == extra["lr_scheduler"]["last_epoch"]
            del adam, sched, slots, params
        result.append(dict(rank=rank,nonzero_lora_B=count,optimizer=expected))
        del model,opt,extra
    return dict(ranks=result,next_slot=8*n,cpu_optimizer_restore=restore)


def collect(d, selection, step):
    qids = selection["qids"]
    assert len(qids)==len(set(qids))==8
    assert set(qids)==set(read(d/"order.json")[(step-1)*8:step*8])
    stats=collections.Counter()
    roles=collections.defaultdict(collections.Counter)
    rewards={}
    folders=[]
    for q in qids:
        if "receipts" in selection:
            paths=[d/"episodes"/q/uid for uid in selection["receipts"][q]]
        else:
            paths=[p.parent for p in (d/"episodes"/q).glob("*/receipt.json")]
        assert len(set(paths))==len(paths)==4
        rewards[q]=[]
        for folder in paths:
            folders.append(folder)
            r=read(folder/"receipt.json")
            assert r["harness"]=="pi" and r["qid"]==q and r["episode"]==folder.name
            rewards[q].append(r["metrics"]["reward"])
            assert 0<=rewards[q][-1]<=1 and r["metrics"]["evaluation_mode"]=="model"
            t=list(rows(folder/"turns.jsonl"))
            turns=[x for x in t if x["kind"]=="turn"]
            assert len(turns)==r["info"]["steps"] and 1<=len(turns)<=32
            assert all(x["usage"]["output"]<=1024 for x in turns)
            stats.update(episodes=1,finished=int(r["finished"]),turns=len(turns),
                         output_tokens=sum(x["usage"]["output"] for x in turns),
                         files=r["metrics"]["active_files"],empty=int(not r["metrics"]["active_files"]))
            a=list(rows(folder/"reader.jsonl"))
            assert all(not x["used_raw_docs"] for x in a)
            assert len(a)==(4 if r["metrics"]["active_files"] else 0)
            stats["answers"]+=len(a)
            for key in ("errors","retries","filtered"):
                stats[key]+=sum(1 for _ in rows(folder/(key+".jsonl")))
            for fn in ("api.jsonl","grading_api.jsonl"):
                for x in rows(folder/fn):
                    k="executor" if x["op"] in ("create","merge") else x["op"]
                    u=x.get("usage",{})
                    roles[k].update(calls=1,failures=int(not x["ok"]),limited=int(x.get("finish")=="length"),
                                    input_tokens=u.get("prompt_tokens",0),output_tokens=u.get("completion_tokens",0))
    assert stats["episodes"]==32 and not stats["errors"]
    stats["variable_groups"]=sum(len(set(v))>1 for v in rewards.values())
    return dict(step=step,rewards=rewards,mean_reward=sum(map(sum,rewards.values()))/32,
                usage=roles,**stats), folders


def verify_smoke(d):
    s=read(d/"summary.json")
    selection=read(d/"selected.json")
    evidence,_=collect(d,selection,1)
    assert evidence["variable_groups"]>0
    assert all(evidence["usage"][k]["calls"] for k in ("executor","compact","answerer","judge"))
    assert all(v["failures"]==0 for v in evidence["usage"].values())
    m=s["metrics"]
    assert math.isfinite(m["actor/grad_norm"]) and m["actor/grad_norm"]>0
    assert math.isfinite(m["actor/loss"])
    segments=len(selection["keys"])
    total=math.ceil(segments/32)-int(m.get("actor/skipped_empty_batches",0))
    assert total>0
    evidence.update(grad=m["actor/grad_norm"],loss=m["actor/loss"],seconds=s["wall_seconds"],
                    segments=segments,checkpoint=verify_checkpoint(d,1,total,True))
    put(d/"smoke_passed.json",evidence)
    print(json.dumps(evidence),flush=True)

if __name__=="__main__":
    import sys
    verify_smoke(ROOT/"runs"/sys.argv[1])
