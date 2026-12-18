"""Run the 30-step Sync job from base, or resume this run's own committed checkpoint."""
import json, os, sys, time
from paired import ROOT, make, training
from pi30_verify import read, put

d=ROOT/"runs/pi30"
mode=sys.argv[1]
assert mode in ("new","resume")
assert os.environ["DSW_HARNESS"]=="pi" and os.environ["BUILDER_FORMAL"]=="1"
assert not os.getenv("PI_LOCAL_HELPER")
assert read(d/"smoke_passed.json")["checkpoint"]["cpu_optimizer_restore"]
a=os.environ["BUILDER_ATTEMPT"]
ck=d/"checkpoint"
pointer=ck/"latest_checkpointed_iteration.txt"
n=int(pointer.read_text().strip()) if pointer.is_file() else 0
if mode=="new":
    assert not (d/"started").exists() and not ck.exists()
else:
    assert (d/"started").is_file() and (d/"tasks.sqlite").is_file()
    assert not (d/"finished.json").exists()
    assert 0<=n<30 and n%5==0
    if n:
        assert (d/f"steps/{n:03d}/saved.json").is_file()
        last=ck/f"global_step_{n}"
        assert (last/"data.pt").stat().st_size>0
        for rank in range(2):
            for kind in ("model","optim","extra_state"):
                assert (last/f"actor/{kind}_world_size_2_rank_{rank}.pt").stat().st_size>0
recipe,extra,out,upstream=make("sync","pi30",formal=True)
assert out==d and (ROOT/"model_verified.json").is_file()
assert recipe["data"]["harnesses"][0]["agent"]["name"]=="pi"
assert recipe["trainer"]["total_steps"]==30 and recipe["trainer"]["save_freq"]==5
assert (d/"helper.sock").is_socket()
assert read(d/"order.json")==read(ROOT/"runs/builder85/order.json")
if mode=="new": (d/"started").write_text(str(time.time()))
os.environ["DREAM_AB_DIR"]=str(d)
os.environ["VERL_FILE_LOGGER_PATH"]=str(d/f"metrics-{a}.jsonl")
put(d/"attempt.json",dict(id=a,resume_step=n,started=time.time(),pid=os.getpid()))
print("PI30_TRAIN",mode,n,"to 30",flush=True)
os.chdir(d)
training.launch(recipe,upstream_dir=upstream,extra_overrides=extra)
assert pointer.read_text().strip()=="30" and (d/"steps/030/saved.json").is_file()
put(d/"finished.json",dict(step=30,ended=time.time()))
