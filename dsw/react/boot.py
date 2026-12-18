"""Initialize the actual one-step topology and weights only. No data collection or update."""
import os,sys,time
from paired import make,ROOT,training
mode,tag=sys.argv[1:]
assert (ROOT/'model_verified.json').exists()
r,extra,out,up=make(mode,tag)
assert not (out/'boot-start').exists()
(out/'boot-start').write_text(str(time.time()))
os.environ['VERL_FILE_LOGGER_PATH']=str(out/'boot.jsonl')
os.environ['DREAM_AB_DIR']=str(out)
extra=extra+['trainer.total_training_steps=0','trainer.v1.separate_async.num_warmup_batches=0']
cfg=training.compose_recipe(r,up,extra_overrides=extra)
assert cfg.trainer.total_training_steps==0 and not cfg.trainer.val_before_train
assert cfg.trainer.v1.separate_async.num_warmup_batches==0
training.launch(r,upstream_dir=up,extra_overrides=extra)
assert not (out/'submitted.json').exists()
print('BOOT_ONLY_OK',mode,flush=True)
