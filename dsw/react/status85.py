"""Small read-only progress probe. No prompts, answers or secrets in output."""
import json,os,sys,time,math,shutil,collections,subprocess
from pathlib import Path
from snapshot import readrows
root=Path(__file__).resolve().parent
d=root/'runs/builder85'
def read(p,default=None):
    if not p.is_file():return default
    return json.loads(p.read_text())
def text(p):
    return p.read_text().strip() if p.exists() else ''
def stepdir(n):return d/'steps'/f'{n:03d}'
def alive(p):
    try:
        s=Path('/proc')/text(p)/'stat'
        return bool(text(p)) and s.is_file() and s.read_text().split()[2]!='Z'
    except OSError:return False
def metric(n):
    saved=read(stepdir(n)/'saved.json')
    if not saved:return None
    return next((m['data'] for m in readrows(d/('metrics-'+saved['attempt']+'.jsonl')) if m['step']==n),None)
def now():
    stamp=time.time()
    a=text(d/'attempt_id')
    status=dict(run='builder85',time=stamp,attempt=a,launcher=alive(d/'launcher.pid'),
                archive_worker=alive(d/'archive.pid'),target=85,free_gib=round(shutil.disk_usage(d).free/2**30,1))
    code=text(d/f'exit-{a}')
    if code:status['exit']=int(code)
    n=int(text(d/'checkpoint/latest_checkpointed_iteration.txt') or 0)
    current=read(d/'current.json',{})
    if current.get('attempt')!=a:current={}
    step=current.get('step',n+1 if n<85 else 85)
    status.update(current=step,checkpoint=n,oss_verified=int(text(d/'archived') or 0))
    st=stepdir(step)
    start=current.get('time',read(d/'attempt.json',{}).get('started',stamp))
    end=read(st/'selected.json',{})
    counts=collections.Counter();groups=collections.Counter()
    latest=start
    for q in current.get('qids',[]):
        for f in (d/'episodes'/q).glob('*/state.json'):
            if f.stat().st_mtime<start-0.02:continue
            counts['started']+=1
            for k in ['actions.jsonl','turns.jsonl','reader.jsonl','receipt.json','api.jsonl','errors.jsonl','retries.jsonl']:
                p=f.with_name(k)
                if not p.exists():continue
                latest=max(latest,p.stat().st_mtime)
                if k=='receipt.json':
                    counts['scored']+=1;groups[q]+=1
                elif k=='api.jsonl':
                    for x in readrows(p):
                        op='compact' if x['op']=='compact' else 'executor'
                        counts[op]+=1
                        if not x['ok']:counts['api_errors']+=1
                        if x.get('finish')=='length':counts[op+'_limited']+=1
                elif k not in ('actions.jsonl','turns.jsonl'):
                    counts[{'reader.jsonl':'answers','errors.jsonl':'errors','retries.jsonl':'retries'}[k]]+=len(p.read_bytes().splitlines())
                elif k=='turns.jsonl':counts['events']+=len(p.read_bytes().splitlines())
    status.update(counts=dict(counts),groups=sum(v==4 for v in groups.values()),step_elapsed_s=int(stamp-start))
    if end.get('attempt')==a:latest=max(latest,end['time'])
    for f in (st/'saved.json',d/f'metrics-{a}.jsonl'):
        if f.exists():latest=max(latest,f.stat().st_mtime)
    status['last_activity_s']=int(stamp-latest)
    phase='starting' if not current else ('updating' if end.get('attempt')==a else 'rollout')
    if n==step and n:phase='saving'
    if code:phase='complete' if code=='0' and n==85 else 'failed'
    elif not status['launcher']:phase='stopped'
    status['phase']=phase
    if n:
        m=metric(n)
        if m:
            status['last_metrics']={k:round(m[k],6) if isinstance(m.get(k),(int,float)) else None for k in ('actor/grad_norm','actor/loss','timing_s/step','timing_s/gen','timing_s/update_actor','critic/score/mean')}
    if (d/'archive-error.json').exists():status['archive_error']=read(d/'archive-error.json')
    return status
def show():
    s=now()
    print(json.dumps(s,ensure_ascii=False),flush=True)
    try:
        print(subprocess.check_output(['/usr/bin/nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=8,text=True).strip())
    except Exception:print('GPU sample unavailable')
    if s['oss_verified']:
        print(json.dumps(read(stepdir(s['oss_verified'])/'summary.json',{}),ensure_ascii=False))
if __name__=='__main__':show()

