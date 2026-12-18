"""Compare measured Sync runs. Keep indicators restricted to the selected rollouts."""
import json,statistics,sys,re,collections
from pathlib import Path
from compare import examine
from export_view import export
from summarize import read,lines,read_config
root=Path(__file__).resolve().parent
def measured(d,limit):
    s=examine(d)
    assert s['mode']=='sync' and len(s['episodes'])==32 and s['submitted_groups']==8
    calls=collections.defaultdict(list)
    active_chars=[]
    reader_chars=[]
    for episode in s['episodes']:
        f=d/'episodes'/episode['qid']/episode['episode']
        settings=read(f/'runtime.json')['executor']
        assert settings['max_output_tokens']==limit
        assert settings['model']=='deepseek-v4-1-flash-261017'
        active_chars.extend(len(x['content']) for x in read(f/'state.json')['files'] if x['active'])
        for row in lines(f/'reader.jsonl'):
            assert not row['used_raw_docs']
            reader_chars.append(row['synthetic_chars_read'])
        a=lines(f/'api.jsonl')
        for row in a:
            calls[row['op']].append(row)
        episode['executor_calls']=sum(t['op'] in ('create','merge') for t in a)
        episode['executor_length']=sum(t['op'] in ('create','merge') and t['finish']=='length' for t in a)
    def summary(rows):
        ok=[a for a in rows if a['ok']]
        clipped=sum(a['finish']=='length' for a in ok)
        completions=[a['usage']['completion_tokens'] for a in ok]
        return dict(calls=len(rows),success=len(ok),limited=clipped,limited_pct=100*clipped/len(ok) if ok else None,
                    completion_tokens=sum(completions),mean_tokens=statistics.mean(completions) if ok else None,
                    max_tokens=max(completions,default=None),mean_seconds=statistics.mean(a['elapsed'] for a in ok) if ok else None)
    s['executor_limit']=limit
    s['calls']={op:summary(calls[op]) for op in ['create','merge','compact']}
    s['calls']['executor']=summary(calls['create']+calls['merge'])
    s['avg_file_chars']=statistics.mean(active_chars) if active_chars else None
    s['avg_reader_chars']=statistics.mean(reader_chars) if reader_chars else None
    s['tool_errors']=sum(e['tool_errors'] for e in s['episodes'])
    s['per_qid_mean']={q:statistics.mean(group) for q,group in s['rewards'].items()}
    return s
def render(out,traces,dest):
    def js(x):
        return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    page=(root/'viewer.html').read_text(encoding='utf8')
    page=page.replace('Builder 实验观察看板','Builder · Sync 输出上限对比').replace('D.separate_async,S=D.sync','D.sync512,S=D.sync1024')
    page=page.replace("'Async':'Sync'","'512':'1024'").replace('>Async</button>','>512 tokens</button>').replace('>Sync</button>','>1024 tokens</button>')
    page=page.replace("['模式','提交题包'","['上限','提交题包'").replace('let mode=A,idx=0','let mode=S,idx=0')
    page=page.replace('<section><h2>运行指标',"""<section><h2>Executor 输出与截断</h2><div id="caps" class="scroll"></div><div class="sub">分母为成功的模型请求数，截断依据 API 返回的 length。历史压缩单独统计，具体上限见各次运行的配置记录。</div></section><section><h2>运行指标""")
    page=page.replace("const gpu=",r"""const rate=x=>x.success?x.limited+' / '+x.success+' ('+x.limited_pct.toFixed(1)+'%)':'—';
$('caps').innerHTML='<table><thead><tr>'+['上限','Create 截断','Merge 截断','合计截断','平均输出 tokens','平均请求秒数','压缩截断'].map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+[A,S].map(r=>'<tr>'+[r.executor_limit,rate(r.calls.create),rate(r.calls.merge),rate(r.calls.executor),num(r.calls.executor.mean_tokens),num(r.calls.executor.mean_seconds),rate(r.calls.compact)].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const gpu=""")
    page=page.replace("['原文 '+view.source_count","['Executor 截断 '+e.executor_length+' / '+e.executor_calls,'原文 '+view.source_count")
    page=page.replace('仅展示本步实际入选的 32 条轨迹','每组仅展示本步实际入选的 32 条轨迹').replace('两组使用同一批题包','各组使用同一批题包，轨迹独立采样')
    if 'sync2048' in out:
        page=page.replace('S=D.sync1024,','S=D.sync1024,T=D.sync2048,').replace('[A,S].map','[A,S,T].map')
        page=page.replace("r===A?'512':'1024'","r.executor_limit").replace("r===A?'blue':'teal'","r===A?'blue':r===S?'teal':'purple'")
        page=page.replace('</style>','.purple{color:#7748af}</style>').replace('let mode=S,idx=0','let mode=T,idx=0')
        page=page.replace('<select id="qid"', '<button id="t">2048 tokens</button><select id="qid"')
        page=page.replace("$('a').classList.toggle","$('t').classList.toggle('on',mode===T);$('a').classList.toggle")
        page=page.replace("$('a').onclick=", "$('t').onclick=()=>{mode=T;show()};$('a').onclick=")
        page=page.replace("Math.max(A.metrics['timing_s/step'],S.metrics['timing_s/step'])","Math.max(...[A,S,T].map(r=>r.metrics['timing_s/step']))")
        page=page.replace("'平均请求秒数','压缩截断'","'平均请求秒数','合计输出 tokens','平均文件字符数','压缩截断'").replace("num(r.calls.executor.mean_seconds),rate(r.calls.compact)","num(r.calls.executor.mean_seconds),r.calls.executor.completion_tokens,Math.round(r.avg_file_chars),rate(r.calls.compact)")
        page=page.replace('<section><h2>单步耗时分解','<section><h2>各题包平均奖励</h2><div class="scroll" id="groups"></div></section><section><h2>单步耗时分解')
        page=page.replace("$('qid').innerHTML=", """$('groups').innerHTML='<table><thead><tr><th>题包</th><th>512</th><th>1024</th><th>2048</th></tr></thead><tbody>'+A.qids.map(q=>'<tr><td><button data-q="'+esc(q)+'">'+esc(q)+'</button></td>'+[A,S,T].map(r=>'<td>'+num(r.per_qid_mean[q])+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
$('groups').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('qid').value=b.dataset.q;idx=0;show();$('qid').scrollIntoView({block:'center'})});
$('qid').innerHTML=""")
    assert 'Async' not in page
    page=page.replace('__DATA__',js(out),1).replace('__VIEW__',js(traces),1)
    assert page.count('</script>')==1 and not re.search(r'(?:ark-|sk-)[A-Za-z0-9_-]{20,}|Bearer\s+\S{12,}',page)
    dest.write_bytes(page.encode())
if __name__=='__main__':
    runs=[root/'runs'/name for name in sys.argv[1:]]
    assert len(runs) in (2,3) and len(set(runs))==len(runs)
    a,b=runs[0],runs[-1]
    out={};traces={}
    for run,limit in zip(runs,[512,1024,2048]):
        assert run.parent==root/'runs' and run.name not in ('','.','..')
        assert read(a/'order.json')==read(run/'order.json') and read(a/'overrides.json')==read(run/'overrides.json')
        assert (a/'recipe.yaml').read_text().replace(a.name,run.name)==(run/'recipe.yaml').read_text()
        s=measured(run,limit)
        assert set(s['qids'])==set(read(a/'order.json')[:8])
        out['sync'+str(limit)]=s
        traces.update(export(run.name))
    assert len(traces)==32*len(runs)
    for s in out.values():
        assert all(traces[e['episode']]['q']==e['qid'] for e in s['episodes'])
        print(s['run'],s['average_reward'],s['counts'],s['calls'],s['verified'][0],s['wall_seconds'],s['metrics']['timing_s/step'])
    render(out,traces,b/'executor-dashboard.html')
    (b/'executor-comparison.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2))

