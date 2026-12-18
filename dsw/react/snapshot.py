"""Summarize only measured activity. Never read key, document text, answer contents or prompts."""
from pathlib import Path
import time,json,sys,os,collections
root=Path(__file__).resolve().parent
def readrows(p):
    if not p.exists():return []
    data=[]
    for s in p.read_text().splitlines():
        try:data.append(json.loads(s))
        except ValueError:continue
    return data
def snapshot(tag):
    d=root/'runs'/tag
    assert d.is_dir() and d.parent==root/'runs' and tag not in ['.','..']
    counts=collections.Counter()
    calls=collections.Counter();limited=collections.Counter(); groups=collections.Counter()
    stats={}
    for p in (d/'episodes').glob('*/*/state.json'):
        q=p.parent.parent.name
        counts['started']+=1
        if p.with_name('receipt.json').exists():
            groups[q]+=1
            counts['scored']+=1
        for x in readrows(p.with_name('turns.jsonl')):
            counts[x['kind']]+=1
        for a in readrows(p.with_name('api.jsonl')):
            calls[a['op']]+=1
            if not a['ok']:counts['failed_api']+=1
            if a.get('finish')=='length':limited[a['op']]+=1
        counts['answers']+=len(readrows(p.with_name('reader.jsonl')))
        counts['errors']+=len(readrows(p.with_name('errors.jsonl')))
    for k,key in [('selected','qids'),('submitted','ids')]:
        values=readrows(d/(k+'.json'))
        if values:stats[k]=values[0][key] if k=='selected' else len(values[0][key])
    stats.update(run=tag,time=time.time(),episodes=dict(counts),groups_scored=sum(v==4 for v in groups.values()),api_by_op=dict(calls),output_limit=dict(limited),checkpoint=(d/'checkpoint/global_step_1/data.pt').exists(),ended=(d/'ended').exists())
    if (d/'started').exists():stats['elapsed_s']=int((float((d/'ended').read_text()) if stats['ended'] else time.time())-float((d/'started').read_text()))
    return stats
if __name__=='__main__':
    tag=sys.argv[1]
    out=json.dumps(snapshot(tag))
    print(out,flush=True)
    if '--oss' in sys.argv:
        assert os.path.ismount('/mnt/data')
        p=Path('/mnt/data/dreaming-agent/smoke-1211')/tag
        p.mkdir(exist_ok=True,parents=True)
        (p/'progress.json').write_text(out+'\n')

