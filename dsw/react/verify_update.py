"""Check optimizer and adapter tensors written by this experiment. No further training."""
import torch,sys,math,json,gc
from pathlib import Path
from summarize import read,read_config
root=Path(__file__).resolve().parent
d=root/'runs'/sys.argv[1]
ck=d/'checkpoint/global_step_1'
cfg=read_config(d)
world=cfg['trainer']['gpus_per_node']
segments=len(read(d/'selected.json')['keys'])
mb=cfg['trainer']['mini_batch_size']*cfg['rollout']['n']
expected=math.ceil(segments/mb)
assert (d/'checkpoint/latest_checkpointed_iteration.txt').read_text().strip()=='1'
def cpu(t):
    return t._local_tensor if hasattr(t,'_local_tensor') else t
def get(kind,i):
    return torch.load(ck/'actor'/f'{kind}_world_size_{world}_rank_{i}.pt',map_location='cpu',weights_only=False,mmap=True)
stats=[]
for i in range(world):
    state=get('model',i)
    mats=[cpu(t) for k,t in state.items() if 'lora_B' in k]
    assert mats and all(torch.isfinite(t).all() for t in mats)
    count=sum(torch.count_nonzero(t).item() for t in mats)
    assert count>0
    del state,mats
    optim=get('optim',i)
    steps={int(v['step']) for v in optim['state'].values() if 'step' in v}
    assert steps=={expected},(steps,expected)
    del optim
    extra=get('extra_state',i)
    stats.append(dict(rank=i,nonzero_lora_B=count,optim_steps=sorted(steps),extra_state_keys=list(extra),segments=segments,padding=expected*mb-segments))
    del extra
    gc.collect()
s=read(d/'summary.json')
assert math.isfinite(s['metrics']['actor/grad_norm']) and s['metrics']['actor/grad_norm']>0
assert (ck/'data.pt').stat().st_size
(d/'verified.json').write_text(json.dumps(stats,indent=2))
print('UPDATE_CONFIRMED',stats)

