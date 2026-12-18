"""Sync-only per-step bookkeeping. No changes to rewards, sampling or gradients."""
import json,os,time
from pathlib import Path
from functools import wraps

def put(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False))
    tmp.replace(p)
def install(out):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
    from verl.utils import tensordict_utils as tu
    from dreaming_agent_train.data.catalog import Catalog
    if getattr(PPOTrainer,'_formal_observed',False):return
    dispatch=PPOTrainer._submit_batch_to_rollout
    materialize=ReplayBuffer._materialize_batch
    save=PPOTrainer._save_checkpoint
    order=json.loads((out/'order.json').read_text())
    assert len(set(order))==len(order)==680 and os.environ['BUILDER_FORMAL']=='1'
    current={}
    @wraps(dispatch)
    def capture(self,batch):
        step=int(self.global_steps)
        slots=[int(i) for i in tu.get(batch,'index')]
        assert slots==list(range(8*(step-1),8*step)) and 1<=step<=85,(step,slots)
        uids=[str(u) for u in tu.get(batch,'uid')]
        assert len(set(uids))==8
        qids=[order[i] for i in slots]
        d=out/'steps'/f'{step:03d}'
        current.update(step=step,time=time.time(),attempt=os.environ['BUILDER_ATTEMPT'],qids=qids,slots=slots,ids=dict(zip(uids,qids,strict=True)))
        put(d/'submitted.json',current)
        put(out/'current.json',current)
        return dispatch(self,batch)
    @wraps(materialize)
    def remember(self,partition_id,selected_prompt_uids,partition_snapshot):
        result=materialize(self,partition_id,selected_prompt_uids,partition_snapshot)
        if partition_id=='train':
            uids=list(map(str,selected_prompt_uids))
            assert set(uids)==set(current['ids']) and len(uids)==8
            keys=list(result.keys)
            pairs={tuple(k.split('_')[:2]) for k in keys}
            assert len(pairs)==32 and all(sum(u==uid for u,_ in pairs)==4 for uid in uids),('Incomplete group',len(pairs))
            receipts={}
            for q in current['qids']:
                ps=sorted((out/'episodes'/q).glob('*/receipt.json'))
                receipts[q]=[p.parent.name for p in ps if p.stat().st_mtime>=current['time']-0.01]
                assert len(receipts[q])==4,(q,len(receipts[q]))
            d=out/'steps'/f"{current['step']:03d}"
            put(d/'selected.json',dict(step=current['step'],time=time.time(),uids=uids,keys=keys,
                qids=[current['ids'][u] for u in uids],receipts=receipts,attempt=current['attempt']))
        return result
    @wraps(save)
    def durable(self):
        step=int(self.global_steps)
        assert current['step']==step
        d=out/'steps'/f'{step:03d}'
        assert (d/'selected.json').is_file()
        Catalog(out/'tasks.sqlite').backup(d/'catalog.sqlite')
        result=save(self)
        ck=out/'checkpoint'/f'global_step_{step}'
        assert (ck/'data.pt').stat().st_size>0
        for rank in range(2):
            for k in ('model','optim','extra_state'):
                assert (ck/'actor'/f'{k}_world_size_2_rank_{rank}.pt').stat().st_size>0
        put(d/'saved.json',dict(step=step,time=time.time(),attempt=current['attempt']))
        return result
    PPOTrainer._submit_batch_to_rollout=capture
    PPOTrainer._save_checkpoint=durable
    ReplayBuffer._materialize_batch=remember
    PPOTrainer._formal_observed=True

