"""Export only the selected task traces. Do not include hidden questions, answers or raw documents."""
import json,gzip,re,sys
from pathlib import Path
from summarize import lines,read
root=Path(__file__).resolve().parent
def export(tag):
 d=root/'runs'/tag
 data={}
 for q in read(d/'selected.json')['qids']:
  for p in (d/'episodes'/q).glob('*/receipt.json'):
   folder=p.parent
   state=read(folder/'state.json')
   actions=[]
   for a in lines(folder/'actions.jsonl'):
    if a['op'] in ('init','grade'):continue
    val=a['result']
    actions.append([a['op'],a['args'],round(a['elapsed'],2),val.get('tool_error') if isinstance(val,dict) else None])
   data[folder.name]=dict(q=q,files=state['files'],actions=actions,source_count=len(state['visible_raw_doc_paths']))
 assert len(data)==32
 return data
if __name__=='__main__':
 out={k:v for tag in sys.argv[1:] for k,v in export(tag).items()}
 assert len(out)==64
 payload=json.dumps(out,ensure_ascii=False,separators=(',',':')).encode()
 assert not re.search(rb'(?:ark-|sk-)[a-zA-Z0-9_-]{20,}|Bearer\s+\S{12,}',payload)
 (root/'viewer.json.gz').write_bytes(gzip.compress(payload))
 print('Trace export',len(out),len(payload))

