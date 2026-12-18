"""One persistent native Sync trainer. Continue the same run only from its committed local checkpoint."""
from pathlib import Path
import os,sys,json,time,subprocess
from paired import make,ROOT,training
from formal_observe import put
d=ROOT/'runs/builder85'
a=os.environ['BUILDER_ATTEMPT']
assert os.environ['BUILDER_FORMAL']=='1'
mode=sys.argv[1]
assert mode in ('new','resume')
ck=d/'checkpoint'; pointer=ck/'latest_checkpointed_iteration.txt'
if mode=='new':
    assert not (d/'started').exists() and not pointer.exists()
else:
    assert (d/'started').exists() and (d/'tasks.sqlite').exists()
n=int(pointer.read_text().strip()) if pointer.exists() else 0
assert 0<=n<85
if n:
    last=ck/f'global_step_{n}'
    assert (last/'data.pt').stat().st_size>0 and (d/'steps'/f'{n:03d}'/'saved.json').is_file()
    for rank in range(2):
        for k in ('optim','model','extra_state'):assert (last/'actor'/f'{k}_world_size_2_rank_{rank}.pt').stat().st_size>0
assert not (d/'steps'/f'{n+1:03d}'/'saved.json').exists()
recipe,extra,out,upstream=make('sync','builder85',formal=True)
assert out==d and (ROOT/'model_verified.json').exists()
if not n and not (d/'started').exists():(d/'started').write_text(str(time.time()))
os.environ['DREAM_AB_DIR']=str(d)
os.environ['VERL_FILE_LOGGER_PATH']=str(d/f'metrics-{a}.jsonl')
if not (d/'helper.sock').is_socket():raise RuntimeError('Helper unavailable')
put(d/'attempt.json',dict(id=a,resume_step=n,started=time.time(),pid=os.getpid()))
print('FORMAL_SYNC',a,'resume from',n,'through 85',flush=True)
os.chdir(d)
training.launch(recipe,upstream_dir=upstream,extra_overrides=extra)
assert pointer.read_text().strip()=='85' and (d/'steps/085/saved.json').is_file()
put(d/'finished.json',dict(step=85,ended=time.time()))

