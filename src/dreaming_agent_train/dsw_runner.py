"""DSW builders with typed Librarian tools only. No model-generated shell commands."""
import json, time, uuid
from pathlib import Path
import aiohttp
from pydantic import BaseModel, Field
from uni_agent.agents.react.agent import ReActAgent, ReActConfig
from uni_agent.tools.base import Tool, ToolResult, ToolError, register_tool
from uni_agent.tasks.base import TaskResult

class Listing(BaseModel):
    path: str = 'raw_docs'
class Reading(BaseModel):
    path: str
    start_line: int=Field(default=1,ge=1)
    num_lines: int=Field(default=30,ge=1,le=100)
class Create(BaseModel):
    label: str
    sources: list[str]=Field(min_length=1)
    instructions: str=''
class Merge(BaseModel):
    label: str
    children: list[str]=Field(min_length=1)
    instructions: str=''
class Delete(BaseModel):
    paths: list[str]=Field(min_length=1)
    reason: str
class Finish(BaseModel):
    pass

class LibraryTool(Tool):
    async def run(self,args,*,timeout=None):
        if self.name=='finish':return ToolResult(text='Workspace submitted.')
        params=dict(args)
        if 'label' in params:params['title']=params.pop('label')
        if self.name=='list':params.setdefault('path','raw_docs')
        v=await self.sandbox.call(self.name,params)
        if isinstance(v,dict) and 'tool_error' in v:raise ToolError(v['tool_error'])
        msg=json.dumps(v,ensure_ascii=False,separators=(',',':'))
        limit=12000 if self.name=='list' else 4800
        if len(msg)>limit:msg=msg[:limit]+'\n[observation clipped]'
        return ToolResult(text=msg)

TOOLS=[]
for name,model,description in [
    ('list',Listing,'List raw_docs or synthetic_fs and their source handles.'),
    ('read',Reading,'Read a file by its path or handle.'),
    ('create',Create,'Create a grounded synthetic file from selected raw source handles or paths. A frozen writer follows your instructions.'),
    ('merge',Merge,'Combine existing synthetic files into a directory index. Use child handles returned by create or merge.'),
    ('delete',Delete,'Delete redundant synthetic files by handle, preserving original documents.'),
    ('finish',Finish,'Finish constructing the workspace when it is ready for future questions.')]:
    key='libdsw_'+name
    cls=type('DSW'+name.capitalize(),(LibraryTool,),dict(name=name,args_model=model,description=description))
    globals()[cls.__name__]=register_tool(key)(cls)
    TOOLS.append(dict(name=key))

class Episode:
    def __init__(self,client,out,q,uid):
        self.client,self.q,self.uid=client,q,uid
        self.folder=out/'episodes'/q/uid
        self.folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.fatal=None
    async def call(self,op,args):
        try:
            async with self.client.post('http://localhost/task',json=dict(q=self.q,uid=self.uid,op=op,args=args)) as resp:
                if resp.status!=200:raise RuntimeError(f'helper {op} failed: HTTP {resp.status}')
                return await resp.json()
        except Exception as exc:
            self.fatal=type(exc).__name__
            raise
    def log(self,**kw):
        with (self.folder/'turns.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'time':time.time(),**kw},ensure_ascii=False)+'\n')

class CompactReAct(ReActAgent):
    async def step(self,cfg,model,toolbox,transcript,info):
        ep=self.episode
        if ep.fatal:raise RuntimeError('helper failed')
        if len(transcript)>3 and (info.get('total_tokens',0)>6000 or len(json.dumps(transcript,ensure_ascii=False))>21000):
            last=max(i for i,x in enumerate(transcript) if x['role']=='assistant')
            if last>1:
                summary=await ep.call('compact',dict(messages=transcript[1:last]))
                ep.log(kind='compact',summary=summary,step=info['steps'])
                transcript[:last]=[transcript[0],dict(role='user',content='Workspace progress so far:\n'+summary)]
        before=len(transcript); start=time.time()
        reason=await super().step(cfg,model,toolbox,transcript,info)
        ep.log(kind='turn',messages=transcript[before:],step=info['steps'],elapsed=time.time()-start,reason=reason,tokens=info['total_tokens'])
        return reason

async def run_builder(harness, ep, endpoint, model, prompt, *, seed=None):
    if harness == "pi":
        from .pi_runner import run_pi
        return await run_pi(ep, endpoint, model, prompt, TOOLS, seed=seed)
    if harness != "react":
        raise ValueError(f"Unexpected builder {harness}")
    params = dict(max_tokens_per_turn=1024)
    if seed is not None:
        params.update(temperature=1.0, top_p=1.0, top_k=-1)
    cfg = ReActConfig(model=dict(base_url=endpoint,api_key='EMPTY',model_name=model),
                      tools=TOOLS,max_steps=32,sampling_params_override=params)
    agent = CompactReAct(cfg)
    agent.episode = ep
    return await agent.run(sandbox=ep, messages=list(prompt))


async def run_task(*,session,tools_kwargs,raw_prompt,model_name=None,**kwargs):
    task=tools_kwargs['task']; meta=task['metadata']; q=meta['qid']; out=Path(meta['out'])
    uid=uuid.uuid4().hex
    harness = task['agent']['name']
    if meta['dreaming']['split']!='train' or harness not in ('react','pi') or task['agent']['max_steps']!=32:
        raise RuntimeError('Unexpected smoke input')
    start=time.time()
    async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(out/'helper.sock')),timeout=aiohttp.ClientTimeout(total=3600)) as client:
        ep=Episode(client,out,q,uid)
        await ep.call('init',{})
        result=await run_builder(harness, ep, session.base_url, model_name or 'policy', list(raw_prompt))
        if ep.fatal or 'error' in result.info:raise RuntimeError('Builder failed, refusing to attach an artificial score')
        generated=time.time()
        score=await ep.call('grade',{})
        receipt=dict(qid=q,episode=uid,harness=harness,start=start,generated=generated,end=time.time(),finished=result.finished,
                     info=result.info,metrics=score,slot=meta['dreaming']['slot'])
        (ep.folder/'receipt.json').write_text(json.dumps(receipt))
        return TaskResult(reward=score['reward'],accuracy=score['accuracy'],finished=result.finished,
                          extra_info=dict(dreaming_split='train',episode=uid,qid=q))

