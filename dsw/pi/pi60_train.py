"""Resume the exact Pi30 training state in its own output tree."""
import os, shutil, sqlite3, sys, time
from pathlib import Path
import yaml
from pi30_verify import ROOT, read, put, verify_checkpoint
from pi30_archive import sha

src=ROOT/'runs/pi30'
d=ROOT/'runs/pi60'
oss=Path('/mnt/data/dreaming-agent')
ck=d/'checkpoint'
pointer=ck/'latest_checkpointed_iteration.txt'

def prepare():
    assert os.path.ismount('/mnt/data')
    assert read(src/'finished.json')['step']==read(src/'archived')==30
    assert not any((base/name).exists() for base in [oss,ROOT/'runs'] for name in ['pi60','pi60-heldout50'])
    assert read(src/'checkpoint/latest_checkpointed_iteration.txt')==30
    manifest=read(oss/'pi30/steps/030/complete.json')
    order=read(src/'order.json')
    assert len(set(order))==len(order)==680
    assert order==read(ROOT/'runs/builder85/order.json')
    assert not set(order[:240]) & set(order[240:480])
    d.mkdir(mode=0o700)
    for name in ['order.json','smoke_passed.json']:
        shutil.copy2(src/name,d/name)
    (d/'steps/030').mkdir(parents=True)
    for name in ['summary.json','saved.json']:
        shutil.copy2(src/'steps/030'/name,d/'steps/030'/name)
    shutil.copytree(src/'checkpoint/global_step_30',ck/'global_step_30')
    shutil.copy2(src/'steps/030/catalog.sqlite',d/'tasks.sqlite')
    for rel,meta in manifest.items():
        if rel=='steps/030/catalog.sqlite':
            assert sha(d/'tasks.sqlite')==meta['sha256']
        elif rel.startswith('checkpoint/') or rel in ('steps/030/summary.json','steps/030/saved.json'):
            assert sha(d/rel)==meta['sha256']
    # Relocate only the output path of tasks in the copied catalog. Retain all prior draws.
    with sqlite3.connect(d/'tasks.sqlite') as db:
        assert db.execute('SELECT namespace FROM runs').fetchall()==[('builder-ab-pi30:train',)]
        assert db.execute('SELECT slot FROM draws ORDER BY slot').fetchall()==[(i,) for i in range(240)]
        assert db.execute('UPDATE tasks SET payload=replace(payload,?,?) WHERE instr(payload,?)>0',
                          (str(src),str(d),str(src))).rowcount==680
        assert db.execute('SELECT count(*) FROM tasks WHERE json_extract(payload, "$.task.metadata.out")=?',(str(d),)).fetchone()==(680,)
        assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    state=verify_checkpoint(d,30,read(d/'steps/030/summary.json')['optimizer'],True)
    assert state['next_slot']==240
    pointer.write_text('30')
    put(d/'archived',30)
    put(d/'continuation.json',dict(source='pi30',manifest='pi30/steps/030/complete.json',from_step=30,to_step=60,
                                  state=state,next_task_ids=order[240:248]))
    print('PREPARED',state,flush=True)

def launch():
    from paired import make, training
    assert os.environ['DSW_HARNESS']=='pi' and os.environ['BUILDER_FORMAL']=='1'
    assert os.environ['PI_CONTINUE_60']=='1' and not os.getenv('PI_LOCAL_HELPER')
    assert (d/'helper.sock').is_socket() and (ROOT/'model_verified.json').is_file()
    assert read(d/'helper-settings.json')==read(src/'helper-settings.json')
    assert not (d/'finished.json').exists()
    a=os.environ['BUILDER_ATTEMPT']
    n=read(pointer)
    assert 30<=n<60 and n%5==0 and read(d/'archived')==n
    assert read(d/f'steps/{n:03d}/saved.json')['step']==n
    assert (ck/f'global_step_{n}/data.pt').is_file()
    recipe,extra,out,upstream=make('sync','pi60',formal=True)
    expected=yaml.safe_load((src/'recipe.yaml').read_text().replace(str(src),str(d)))
    expected['trainer']['total_steps']=60
    assert recipe==expected and out==d
    assert extra==read(src/'overrides.json') and 'trainer.resume_mode=auto' in extra
    os.environ['DREAM_AB_DIR']=str(d)
    os.environ['VERL_FILE_LOGGER_PATH']=str(d/f'metrics-{a}.jsonl')
    put(d/'attempt.json',dict(id=a,resume_step=n,started=time.time(),pid=os.getpid()))
    if not (d/'started').exists():put(d/'started',time.time())
    print('PI60_TRAIN resume',n,'to 60',flush=True)
    os.chdir(d)
    result=training.launch(recipe,upstream_dir=upstream,extra_overrides=extra)
    assert result.returncode==0 and read(pointer)==60 and read(d/'steps/060/saved.json')['step']==60
    put(d/'finished.json',dict(step=60,ended=time.time()))

if __name__=='__main__':
    {'prepare':prepare,'launch':launch}[sys.argv[1]]()
