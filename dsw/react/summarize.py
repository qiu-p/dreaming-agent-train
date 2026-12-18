"""Check one-step artifacts, calculate comparable timings and separate unused prefetch."""
from pathlib import Path
from statistics import mean,pstdev
from collections import Counter
import sys,json,csv,math
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
def main(out):
    ids=read(out/'selected.json')['qids']
    assert len(ids)==len(set(ids))==8
    metrics=[m for m in lines(out/'metrics.jsonl') if m['step']==1][-1]['data']
    assert 'timing_s/step' in metrics
    scores={q:[] for q in ids}
    extra=0
    counts=Counter(); times=[]; api=Counter(); comp=0
    for p in sorted((out/'episodes').glob('*/*/receipt.json')):
        r=read(p);q=r['qid']
        if q not in scores:extra+=1;continue
        scores[q].append(r['metrics']['reward'])
        counts['finished']+=int(r['finished'])
        counts['turns']+=r['info']['steps']
        counts['reader_repeats']+=len(lines(p.with_name('reader.jsonl')))
        counts['files']+=r['metrics']['active_files']
        times.append(r['end']-r['start'])
        for a in lines(p.with_name('actions.jsonl')):counts[a['op']]+=1
        for a in lines(p.with_name('api.jsonl')):
            api['calls']+=1;api['failures']+=int(not a['ok']);api['tokens']+=a.get('usage',{}).get('total_tokens',0)
    assert all(len(v)==4 for v in scores.values()),[(k,len(v)) for k,v in scores.items()]
    ckpt=out/'checkpoint/global_step_1'
    assert (ckpt/'data.pt').is_file()
    files={p.name:p.stat().st_size for p in (ckpt/'actor').glob('*.pt')}
    world=2 if read_config(out)['trainer']['mode']=='sync' else 1
    for kind in ('optim','model','extra_state'):
        for i in range(world):assert files.get(f'{kind}_world_size_{world}_rank_{i}.pt',0)>0
    gpu={}
    for fields in csv.reader((out/'gpu.csv').read_text().splitlines()):
        if len(fields)!=5:continue
        try:g=fields[1].strip();mem=float(fields[2]);util=float(fields[3])
        except ValueError:continue
        gpu.setdefault(g,[]).append((mem,util))
    result=dict(qids=ids,rewards=scores,average_reward=mean(v for group in scores.values() for v in group),
        variable_groups=sum(pstdev(g)>0 for g in scores.values()),counts=dict(counts),helper_usage=dict(api),
        avg_episode_seconds=mean(times),wall_seconds=float((out/'ended').read_text())-float((out/'started').read_text()),
        submitted_groups=len(read(out/'submitted.json')['ids']),extra_completed_episodes=extra,ckpt_bytes=sum(files.values()),
        gpu={g:dict(peak_MiB=max(x[0] for x in v),avg_util_pct=mean(x[1] for x in v)) for g,v in gpu.items()},
        metrics={k:v for k,v in metrics.items() if k.startswith(('timing_s/','actor/','training/off_policy/','critic/score','perf/'))})
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps(result,indent=2))
def read_config(out):
    import yaml
    return yaml.safe_load((out/'recipe.yaml').read_text())
if __name__=='__main__':main(Path(__file__).resolve().parent/'runs'/sys.argv[1])

