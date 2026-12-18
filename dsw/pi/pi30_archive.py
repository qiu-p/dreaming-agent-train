"""Verify each Pi30 update and publish each trajectory bundle, checkpoint only every fifth."""
import fcntl, hashlib, json, math, os, sqlite3, tarfile, time, traceback
from pathlib import Path
from pi30_verify import ROOT, read, rows, put, collect, verify_checkpoint

target=60 if os.getenv('PI_CONTINUE_60')=='1' else 30
d=ROOT/f"runs/pi{target}"
dst=Path("/mnt/data/dreaming-agent")/d.name
def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()

def upload(src,rel):
    assert src.is_file() and not src.is_symlink() and src.resolve().is_relative_to(d.resolve())
    assert os.path.ismount("/mnt/data") and not rel.is_absolute() and ".." not in rel.parts
    target=dst/rel
    target.parent.mkdir(exist_ok=True,parents=True)
    h=hashlib.sha256()
    with target.open("wb") as out,src.open("rb") as inp:
        for chunk in iter(lambda:inp.read(4194304),b""):
            h.update(chunk)
            out.write(chunk)
    assert sha(target)==h.hexdigest()
    return dict(size=src.stat().st_size,sha256=h.hexdigest())

def publish_json(rel,data):
    assert os.path.ismount("/mnt/data")
    path=dst/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,allow_nan=False))
    assert read(path)==data

def publish(n,selected,m):
    folder=d/f"steps/{n:03d}"
    previous=read(d/f"steps/{n-1:03d}/summary.json")["optimizer"] if n>1 else 0
    segments=len(selected["keys"])
    skipped=m.get("actor/skipped_empty_batches",0)
    assert int(skipped)==skipped and 0<=skipped<=math.ceil(segments/32)
    total=previous+math.ceil(segments/32)-int(skipped)
    stats,episodes=collect(d,selected,n)
    for k in ("actor/grad_norm","actor/loss","timing_s/step"):
        assert math.isfinite(m[k]),k
    stats.update(segments=segments,optimizer=total,grad=m["actor/grad_norm"],loss=m["actor/loss"],
                 seconds=m["timing_s/step"],covered=n*8,attempt=selected["attempt"])
    files=[folder/name for name in ("submitted.json","selected.json","summary.json","metrics.json","episodes.tar.gz")]
    if n%5==0:
        assert read(folder/"saved.json")["attempt"]==selected["attempt"]
        with sqlite3.connect(f"file:{folder/'catalog.sqlite'}?mode=ro",uri=True) as db:
            assert db.execute("SELECT COUNT(*) FROM draws").fetchone()[0]==8*n
        stats["checkpoint"]=verify_checkpoint(d,n,total)
        files.extend([folder/"saved.json",folder/"catalog.sqlite"])
        files.extend(p for p in (d/f"checkpoint/global_step_{n}").rglob("*") if p.is_file() and not p.is_symlink())
    put(folder/"summary.json",stats)
    put(folder/"metrics.json",m)
    with tarfile.open(folder/"episodes.tar.gz","w:gz",compresslevel=2) as tar:
        for ep in episodes:
            for name in ("runtime.json","state.json","actions.jsonl","turns.jsonl","receipt.json",
                         "api.jsonl","grading_api.jsonl","reader.jsonl","errors.jsonl","retries.jsonl","filtered.jsonl"):
                f=ep/name
                if f.is_file() and not f.is_symlink():
                    tar.add(f,arcname=f.relative_to(d),recursive=False)
    manifest={str(f.relative_to(d)):upload(f,f.relative_to(d)) for f in files}
    publish_json(f"steps/{n:03d}/complete.json",manifest)
    last=n-n%5
    publish_json("latest.json",dict(step=n,checkpoint=f"checkpoint/global_step_{last}" if last else None,
                                    summary=stats,time=time.time()))
    put(folder/"oss_verified.json",dict(step=n,attempt=selected["attempt"],files=len(files),time=time.time()))
    put(d/"archived",n)
    print("ARCHIVED",n,"reward",stats["mean_reward"],"gradient",stats["grad"],flush=True)

def watch():
    lock=(d/"archive.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    faults=0
    setup=False
    while True:
        try:
            assert os.path.ismount("/mnt/data")
            if not (d/"started").exists():
                if (d/"training.exit").exists(): raise RuntimeError("Trainer did not start")
                time.sleep(5)
                continue
            if not setup:
                names=["order.json","recipe.yaml","overrides.json","helper-settings.json","started","smoke_passed.json"]
                if target==60:names.append("continuation.json")
                if (dst/"setup.json").exists():
                    assert read(dst/"order.json")==read(d/"order.json") and read(dst/"started")==read(d/"started")
                else:
                    publish_json("setup.json",{k:upload(d/k,Path(k)) for k in names})
                setup=True
            n=read(d/"archived")+1 if (d/"archived").is_file() else 1
            if n>target:
                if (d/"finished.json").exists():
                    publish_json("finished.json",read(d/"finished.json"))
                    return
            else:
                st=d/f"steps/{n:03d}"
                if (st/"selected.json").exists():
                    sel=read(st/"selected.json")
                    a=sel["attempt"]
                    m=next((row["data"] for row in rows(d/f"metrics-{a}.jsonl") if row["step"]==n),None)
                    if m is not None and (n%5 or (st/"saved.json").exists()):
                        publish(n,sel,m)
                        faults=0
                        continue
            if (d/"training.exit").is_file() and int((d/"training.exit").read_text())!=0:
                return
            faults=0
        except Exception as exc:
            traceback.print_exc()
            faults+=1
            put(d/"archive-error.json",dict(faults=faults,reason=type(exc).__name__,time=time.time()))
            if faults>=10:raise
        time.sleep(10)

if __name__=="__main__":watch()
