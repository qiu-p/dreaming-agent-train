"""Keep all-zero local micro-batches in FSDP backward without applying TIS to an empty set."""
import torch, numpy as np
from verl.trainer.ppo import score_centering as sc
from verl.utils.metric.utils import Metric, AggregationType
original=sc.ppo_loss
def flat(x):
    return x.values() if x.is_nested else x
def guarded(config,model_output,data,dp_group=None):
    mask=flat(data['response_mask'])
    if mask.any():
        loss,stats=original(config,model_output,data,dp_group)
        stats['actor/empty_microbatch']=Metric(value=0.,aggregation=AggregationType.SUM)
        return loss,stats
    if not data['batch_num_tokens']>0:
        raise RuntimeError('No globally valid response tokens')
    # FSDP still participates in exactly one backward. No invented training targets.
    loss=sum(flat(model_output[k]).float().sum()*0. for k in ('log_probs','sc_correction'))
    print('DSW_MASK_GUARD: zero-gradient local microbatch',flush=True)
    return loss,{'actor/pg_loss':Metric(value=0.,aggregation=AggregationType.SUM),
                 'actor/empty_microbatch':Metric(value=1.,aggregation=AggregationType.SUM)}
sc.ppo_loss=guarded
# TIS diagnostics have no values on empty micro-batches. Pool only observed means.
base_dp=Metric.aggregate_dp
def aggregate(cls,metric_lists):
    if metric_lists and all(m.aggregation==AggregationType.MEAN for m in metric_lists) and len({len(m.values) for m in metric_lists})>1:
        return float(np.mean([v for m in metric_lists for v in m.values]))
    return base_dp(metric_lists)
Metric.aggregate_dp=classmethod(aggregate)
if __name__=='__main__':
    out={k:torch.randn(5,requires_grad=True) for k in ('log_probs','sc_correction')}
    data={'response_mask':torch.zeros(5,dtype=torch.bool),'batch_num_tokens':3}
    loss,metrics=guarded(None,out,data)
    loss.backward()
    assert loss.item()==0 and all(torch.equal(v.grad,torch.zeros_like(v)) for v in out.values())
    a=Metric(value=1.,aggregation=AggregationType.MEAN);b=Metric(value=2.,aggregation=AggregationType.MEAN);b.append(3.)
    assert Metric.aggregate_dp([a,b])==2
    print('MASK_GUARD_OK')

