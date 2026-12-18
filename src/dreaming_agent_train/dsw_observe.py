"""Read-only instrumentation of the prompt IDs actually selected by verl."""
import json,time
from functools import wraps

def observe(out):
    import mask_guard
    if out.name in ('builder85','pi30','pi60'):
        from formal_observe import install
        return install(out)
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
    from verl.utils import tensordict_utils as tu
    if getattr(PPOTrainer,'_paired_observed',False):return
    dispatch=PPOTrainer._submit_batch_to_rollout
    materialize=ReplayBuffer._materialize_batch
    submitted={}
    @wraps(dispatch)
    def capture(self,batch):
        order=json.loads((out/'order.json').read_text())
        for uid,index in zip(tu.get(batch,'uid'),tu.get(batch,'index'),strict=True):
            submitted[str(uid)]=order[int(index)]
        (out/'submitted.json').write_text(json.dumps(dict(time=time.time(),ids=submitted)))
        return dispatch(self,batch)
    @wraps(materialize)
    def remember(self,partition_id,selected_prompt_uids,partition_snapshot):
        result=materialize(self,partition_id,selected_prompt_uids,partition_snapshot)
        if partition_id=='train':
            (out/'selected.json').write_text(json.dumps(dict(time=time.time(),uids=selected_prompt_uids,
                qids=[submitted[str(u)] for u in selected_prompt_uids],keys=list(result.keys))))
        return result
    PPOTrainer._submit_batch_to_rollout=capture
    ReplayBuffer._materialize_batch=remember
    PPOTrainer._paired_observed=True
