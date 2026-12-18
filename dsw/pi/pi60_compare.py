"""Pair the 200 new builds with cached Pi30 and Base using the exact same seeds."""
from pi30_verify import ROOT,read,rows
from heldout_report import publish,as_json
import numpy as np
from pathlib import Path
import os,sys

old=ROOT/'runs/pi30-heldout50'
new=ROOT/'runs/pi60-heldout50'
def index(data,model):
    items=[r for r in data if r["model"]==model]
    x={(r["q"],r["repeat"]):r for r in items}
    assert len(x)==len(items)==200
    return x

if __name__=='__main__':
    prev=list(rows(old/'trajectories.jsonl'))
    prior={m:index(prev,m) for m in ('base','pi_rl30')}
    if 'plan' in sys.argv:
        from heldout_eval import frozen_plan
        jobs,ids=frozen_plan()
        assert len(ids)==50 and len(jobs)==200
        assert set(ids).isdisjoint(read(ROOT/'runs/pi30/order.json'))
        latest=index(jobs,'pi_rl60')
    else:
        latest=index(rows(new/'trajectories.jsonl'),'pi_rl60')
    for model,p in prior.items():
        assert p.keys()==latest.keys() and all(p[k]['seed']==latest[k]['seed'] for k in p)
    if 'plan' in sys.argv:
        print('PAIRED_PLAN_OK',len(latest))
        sys.exit()
    assert os.path.ismount('/mnt/data')
    summary=read(new/'summary.json')
    baseline=read(old/'summary.json')
    assert summary['helper']==baseline['helper'] and summary['harness']==baseline['harness']=='pi'
    ids=sorted(set(k[0] for k in latest))
    assert len(ids)==50
    def scores(p):
        return np.array([np.mean([p[q,i]['accuracy'] for i in range(4)]) for q in ids])
    boot=np.random.default_rng(42).integers(50,size=(10000,50))
    result=dict(models={**baseline['models'],**summary['models']},paired={},cached_from=old.name)
    for m,p in prior.items():
        delta=scores(latest)-scores(p)
        result['paired'][m]=dict(delta=float(delta.mean()),
            ci95=np.quantile(delta[boot].mean(axis=1),[.025,.975]).tolist(),
            wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))
    for dest in [new,Path('/mnt/data/dreaming-agent')/new.name]:
        publish(dest/'comparison.json',as_json(result))
        assert read(dest/'comparison.json')==result
    print(result)
