from pathlib import Path
from tempfile import TemporaryDirectory
import asyncio,sys,os,json,hashlib
ROOT=Path(__file__).resolve().parent

def check_helper():
    import helper as h
    from skill_rsi.benchmarks.librarian.runtime import operate
    from skill_rsi.benchmarks.librarian.grading import score_snapshot
    from skill_rsi.benchmarks.librarian.schema import validate_snapshot_paths
    with TemporaryDirectory(dir=ROOT) as temp:
        q=next(iter(h.rows));d=Path(temp)
        r=h.initialize(d,q)
        assert r['documents']==h.rows[q]['num_docs']
        result=operate(d,'list',{'path':'raw_docs'})
        path='raw_docs/'+h.rows[q]['files'][0]['relative_path']
        assert operate(d,'read',{'path':path,'num_lines':1})
        assert (d/'raw_docs').resolve()==Path(h.rows[q]['agent_query_dir'])
        print('public-only',q,r['documents'],len(json.dumps(result)))
    with TemporaryDirectory(dir=ROOT) as temp:
        d=Path(temp);(d/'raw_docs').mkdir()
        docs=[dict(path='a.txt',content='City: Paris'),dict(path='b.txt',content='River: Seine')]
        for row in docs:(d/'raw_docs'/row['path']).write_text(row['content'])
        h.runtime.initialize(d,dict(corpus_id='offline',paths=['a.txt','b.txt'],executor=dict(mode='builder')))
        for name,row in zip(['Facts','Geography'],docs):
            operate(d,'create',{'title':name,'sources':['raw_docs/'+row['path']],'text':row['content']})
        snapshot=json.loads((d/'state.json').read_text());validate_snapshot_paths(snapshot)
        score=asyncio.run(score_snapshot(dict(corpus_id='offline',documents=docs,snapshot=snapshot,
            questions=[dict(question='City',answer='Paris')],evaluation=dict(mode='smoke',reward_mode='exact',repeats=4))))
        assert score['reward']==1 and score['active_files']==2
        print('fixture_only',score)
    print('GRADER_PREFLIGHT_OK')

def check_train():
    import numpy as np
    from dreaming_agent_train.data.dataset import LiveTaskDataset
    from dreaming_agent_train.dsw_runner import CompactReAct,TOOLS
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
    from verl.utils import tensordict_utils as tu
    from uni_agent.tools.base import Toolbox
    from uni_agent.agents.react.agent import ReActConfig
    import yaml
    for tag in ['check-sync','check-async']:
        out=ROOT/'runs'/tag
        r=yaml.safe_load((out/'recipe.yaml').read_text())
        data=r['data']
        ds=LiveTaskDataset(['catalog://'+data['catalog']+'?split=train'],None,{'dreaming':dict(run_id=r['run_id'],seed=42,slots=680,harnesses=data['harnesses'])})
        ids=[ds[i]['tools_kwargs']['task']['metadata']['qid'] for i in range(680)]
        assert len(set(ids))==680 and ids==json.loads((out/'order.json').read_text())
        print('verified full 680-id permutation',tag,ids[:8])
    from dreaming_agent_train.dsw_observe import observe
    with TemporaryDirectory(dir=ROOT) as temp:
        p=Path(temp);(p/'order.json').write_text(json.dumps(ids))
        PPOTrainer._submit_batch_to_rollout=lambda self,batch:len(batch)
        class MockBatch:keys=['a_0_0','b_0_0']
        ReplayBuffer._materialize_batch=lambda *a:MockBatch()
        observe(p)
        b=tu.get_tensordict({'index':np.array([0,1]),'uid':np.array(['a','b'],dtype=object)})
        assert PPOTrainer._submit_batch_to_rollout(None,b)==2
        ReplayBuffer._materialize_batch(None,'train',['b','a'],{})
        assert json.loads((p/'selected.json').read_text())['qids']==[ids[1],ids[0]]
    class Stub:
        fatal=None
        async def call(self,op,args):
            if op=='compact':return 'compressed'
            assert op=='create' and args['title']=='Topic' and args['sources']==['R1']
            return {'created':True}
        def log(self,**kw):pass
    class Model:
        async def query(self,*a,**kw):
            return '',[dict(id='t',type='function',function=dict(name='create',arguments=json.dumps(dict(label='Topic',sources=['R1']))))],dict(prompt_tokens=200,completion_tokens=10,finish_reason='tool_calls')
    async def one():
        cfg=ReActConfig(tools=TOOLS,max_steps=32,sampling_params_override={'max_tokens_per_turn':1024})
        agent=CompactReAct(cfg);agent.episode=Stub()
        transcript=[dict(role='user',content='initial'),dict(role='assistant',content='old'),dict(role='user',content='old'),dict(role='assistant',content='last'),dict(role='tool',content='observation')]
        info=dict(total_tokens=7000,steps=3,num_tool_calls=0,timeouts=0,errors=0)
        r=await agent.step(cfg,Model(),Toolbox.from_specs(TOOLS,sandbox=agent.episode),transcript,info)
        assert info['errors']==0 and r=='completed' and 'compressed' in transcript[1]['content'] and 'created' in transcript[-1]['content']
    asyncio.run(one())
    print('REACT_PREFLIGHT_OK')
def verify_model():
    files=json.loads((ROOT/'downloads/model.json').read_text())['Data']['Files']
    result={}
    for f in files:
        p=ROOT/'models/Qwen3-14B'/f['Path']
        if not p.name.endswith(('.json','.txt','.safetensors')):continue
        if not p.is_file() or p.stat().st_size!=f['Size']:raise FileNotFoundError(p)
        with p.open('rb') as fp: sha=hashlib.file_digest(fp,'sha256').hexdigest()
        if sha!=f['Sha256'].lower():raise ValueError(p)
        result[p.name]=sha
    assert len([n for n in result if n.endswith('.safetensors')])==8
    (ROOT/'model_verified.json').write_text(json.dumps(result,indent=2));print('MODEL_VERIFIED',len(result))
if __name__=='__main__':{'train':check_train,'helper':check_helper,'weights':verify_model}[sys.argv[1]]()

