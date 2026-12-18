"""Read completed training steps, verify local model/optimizer and publish each OSS manifest last."""
from status85 import *
import fcntl,hashlib,tarfile,sqlite3,statistics,traceback
from formal_observe import put
dst=Path('/mnt/data/dreaming-agent/builder85')
def oss_file(p,rel):
    assert p.is_file() and not p.is_symlink()
    q=dst/rel
    q.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256()
    with p.open('rb') as src,q.open('wb') as out:
        for chunk in iter(lambda:src.read(4194304),b''):
            h.update(chunk);out.write(chunk)
    expected=h.hexdigest()
    with q.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise IOError('OSS readback mismatch '+str(rel))
    return dict(size=p.stat().st_size,sha256=expected)
def remote_json(rel,obj):
    p=dst/rel;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
def inspect(n,m):
    import torch
    torch.set_num_threads(1)
    order=read(d/'order.json')
    st=stepdir(n);sel=read(st/'selected.json')
    qids=sel['qids']
    assert len(qids)==8 and set(qids)==set(order[8*(n-1):8*n])
    assert len(set(order))==len(order)==680
    with sqlite3.connect(f"file:{st/'catalog.sqlite'}?mode=ro",uri=True) as db:
        assert db.execute('SELECT COUNT(*) FROM draws').fetchone()[0]==8*n
    segments=len(sel['keys'])
    planned = math.ceil(segments / 32)
    skipped = m.get('actor/skipped_empty_batches', 0)
    assert skipped == int(skipped) and 0 <= skipped < planned
    previous = read(stepdir(n-1)/'summary.json')['optimizer'] if n > 1 else 0
    total = previous + planned - int(skipped)
    ck=d/'checkpoint'/f'global_step_{n}'
    assert (ck/'data.pt').stat().st_size>0
    def get(k,i):
        return torch.load(ck/'actor'/f'{k}_world_size_2_rank_{i}.pt',map_location='cpu',weights_only=False,mmap=True)
    ranks=[]
    for i in range(2):
        sd=get('model',i)
        mats=[t._local_tensor if hasattr(t,'_local_tensor') else t for k,t in sd.items() if 'lora_B' in k]
        assert mats and all(torch.isfinite(t).all() for t in mats)
        nonzero=sum(torch.count_nonzero(t).item() for t in mats)
        del sd,mats
        opt=get('optim',i)
        steps={int(x['step']) for x in opt['state'].values() if 'step' in x}
        del opt
        extra=get('extra_state',i)
        assert steps=={total} and 'rng' in extra and 'lr_scheduler' in extra,(steps,total)
        ranks.append(dict(rank=i,nonzero_lora_B=nonzero,optim_step=total))
    counts=collections.Counter();rewards={};folders=[]
    for q in qids:
        rewards[q]=[]
        for uid in sel['receipts'][q]:
            p=d/'episodes'/q/uid
            folders.append(p)
            r=read(p/'receipt.json');assert r['qid']==q
            rewards[q].append(r['metrics']['reward'])
            counts['finished']+=int(r['finished'])
            counts['files']+=r['metrics']['active_files']
            counts['turns']+=r['info']['steps']
            answers=readrows(p/'reader.jsonl')
            assert not any(x['used_raw_docs'] for x in answers)
            counts['answers']+=len(answers)
            counts['empty']+=int(r['metrics']['active_files']==0)
            counts['errors']+=len(readrows(p/'errors.jsonl'))
            counts['retries']+=len(readrows(p/'retries.jsonl'))
            counts['filtered']+=len(readrows(p/'filtered.jsonl'))
            for x in readrows(p/'api.jsonl'):
                who='compact' if x['op']=='compact' else 'executor'
                counts[who]+=1
                if x.get('finish')=='length':counts[who+'_limited']+=1
                if not x['ok']:counts['api_errors']+=1
    assert len(folders)==32 and all(len(v)==4 for v in rewards.values())
    for k in ('actor/grad_norm','actor/loss','timing_s/step','actor/rollout_corr/rollout_is_mean','actor/sc_correction'):
        assert math.isfinite(m[k]),k
    summary=dict(step=n,covered=8*n,reward=round(statistics.mean(a for b in rewards.values() for a in b),6),
        variable_groups=sum(len(set(arr))>1 for arr in rewards.values()),segments=segments,optimizer=total,
        grad=round(m['actor/grad_norm'],6),loss=round(m['actor/loss'],6),seconds=round(m['timing_s/step'],1),**counts)
    put(st/'verified.json',dict(ranks=ranks,rewards=rewards,step=n,segments=segments))
    put(st/'summary.json',summary);put(st/'metrics.json',m)
    with tarfile.open(st/'episodes.tar.gz','w:gz',compresslevel=2) as tar:
        for p in folders:
            for name in ['runtime.json','state.json','actions.jsonl','turns.jsonl','receipt.json','api.jsonl','reader.jsonl','errors.jsonl','retries.jsonl','filtered.jsonl']:
                f=p/name
                if f.is_file() and not f.is_symlink():tar.add(f,arcname=f.relative_to(d),recursive=False)
    print('LOCAL_STEP',json.dumps(summary),flush=True)
    return summary
def publish(n,m):
    st=stepdir(n)
    summary=inspect(n,m)
    folder=f'steps/{n:03d}'
    done=dst/folder/'complete.json'
    if not done.exists():
        files=[st/name for name in ['selected.json','submitted.json','catalog.sqlite','verified.json','summary.json','metrics.json','saved.json','episodes.tar.gz']]
        files.extend(f for f in (d/'checkpoint'/f'global_step_{n}').rglob('*') if f.is_file() and not f.is_symlink())
        manifest={str(f.relative_to(d)):oss_file(f,f.relative_to(d)) for f in files}
        remote_json(folder+'/complete.json',manifest)
        assert read(done)==manifest
    else:
        manifest=read(done)
        assert read(dst/folder/'summary.json')==summary
        for rel,meta in manifest.items():
            p=Path(rel)
            assert not p.is_absolute() and '..' not in p.parts
            with (dst/p).open('rb') as s:assert hashlib.file_digest(s,'sha256').hexdigest()==meta['sha256']
    put(st/'oss_verified.json',dict(step=n,files=len(manifest),bytes=sum(x['size'] for x in manifest.values()),time=time.time()))
    remote_json('latest.json',dict(step=n,checkpoint=f'checkpoint/global_step_{n}',manifest=folder+'/complete.json',summary=summary,time=time.time()))
    put(d/'archived',n)
    print('OSS_STEP_OK',n,len(manifest),flush=True)
def serve():
    lock=(d/'archive.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    put(d/'archive.pid',os.getpid())
    first=True;faults=0
    while True:
        try:
            assert os.path.ismount('/mnt/data')
            if first:
                files=[(d/name,name) for name in ['order.json','recipe.yaml','overrides.json','helper-settings.json','composed.yaml','started']]
                files.extend([(root/'formal85.zip','formal85.zip'),(root/'monitor85.zip','monitor85.zip'),(root/'model_verified.json','model_verified.json')])
                if not (dst/'setup.json').exists():remote_json('setup.json',{name:oss_file(f,name) for f,name in files})
                else:assert read(dst/'order.json')==read(d/'order.json') and text(dst/'started')==text(d/'started')
                first=False
            s=now()
            remote_json('progress.json',s)
            n=s['oss_verified']+1
            if n<=s['checkpoint'] and (m:=metric(n)) is not None:
                publish(n,m); faults=0
                (d/'archive-error.json').unlink(missing_ok=True)
                continue
            if s['phase']=='complete' and s['oss_verified']==85:
                remote_json('finished.json',read(d/'finished.json'));return
            if s['phase'] in ('stopped','failed'):return
            faults=0
            (d/'archive-error.json').unlink(missing_ok=True)
        except Exception as exc:
            traceback.print_exc()
            faults+=1
            put(d/'archive-error.json',dict(time=time.time(),error=type(exc).__name__,count=faults))
        time.sleep(30)
if __name__=='__main__':serve()

