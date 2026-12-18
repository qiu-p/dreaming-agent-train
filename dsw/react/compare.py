"""Extract a small measured comparison from only the two single-step runs."""
import json,sys,math,statistics,collections
from pathlib import Path
from summarize import read,lines,read_config
root=Path(__file__).resolve().parent
def examine(d):
    s=read(d/'summary.json')
    assert len(s['qids'])==8
    assert s['counts']['init']==32 and s['counts']['grade']==32
    tune=read_config(d)
    agg=collections.Counter()
    episodes=[]
    for p in sorted((d/'episodes').glob('*/*/state.json')):
        f=p.parent
        selected=f.parent.name in s['qids']
        for a in lines(f/'api.jsonl'):
            group='used' if selected else 'prefetch'
            agg[group+'_api_calls']+=1
            agg[group+'_api_tokens']+=a.get('usage',{}).get('total_tokens',0)
            agg[group+'_api_errors']+=int(not a['ok'])
            if a.get('finish')=='length':agg[group+'_'+a['op']+'_length']+=1
        if not selected:continue
        r=read(f/'receipt.json')
        actions=lines(f/'actions.jsonl')
        files=r['metrics']['active_files']
        turns=lines(f/'turns.jsonl')
        assert len(lines(f/'reader.jsonl'))==(4 if files else 0)
        episodes.append(dict(qid=r['qid'],episode=r['episode'],finished=r['finished'],reward=r['metrics']['reward'],files=files,
            turns=r['info']['steps'],compactions=sum(a['op']=='compact' for a in actions),
            tool_errors=sum(isinstance(a.get('result'),dict) and 'tool_error' in a['result'] for a in actions),
            builder_s=round(r['generated']-r['start'],2),grading_s=round(r['end']-r['generated'],2)))
    assert len(episodes)==32
    s.update(run=d.name,mode=tune['trainer']['mode'],episodes=episodes,executor_compaction_api=dict(agg),verified=read(d/'verified.json'),
             empty_workspaces=sum(e['files']==0 for e in episodes),
             avg_builder_s=statistics.mean(a['builder_s'] for a in episodes),
             avg_grading_s=statistics.mean(a['grading_s'] for a in episodes))
    return s
if __name__=='__main__':
    a,b=[examine(root/'runs'/t) for t in sys.argv[1:]]
    assert a['mode']=='separate_async' and b['mode']=='sync'
    assert set(a['qids'])==set(b['qids'])
    out={'separate_async':a,'sync':b}
    (root/'comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for m,s in out.items():print(m,s['wall_seconds'],s['metrics']['timing_s/step'],s['average_reward'],s['variable_groups'],s['counts'],s['executor_compaction_api'])

