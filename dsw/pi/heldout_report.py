"""Publish held-out evaluation progress and paired, question-level final estimates."""
import csv
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
from eval_settings import OUT as RUN, MODELS, QCOUNT, REPEATS, CELLS, HARNESS, SMOKE, HELPER
OSS=Path("/mnt/data/dreaming-agent") / RUN.name

def read(p):
    return json.loads(p.read_bytes())

def publish(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(content)
    os.replace(tmp,path)

def as_json(value):
    return json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode()

def current():
    built=Counter(read(p)["model"] for p in RUN.glob("cells/*/built.json"))
    results=[read(p) for p in RUN.glob("cells/*/result.json")]
    graded=Counter(x["model"] for x in results)
    rows=(RUN/"gpu.csv").read_text().splitlines()[-24:] if (RUN/"gpu.csv").exists() else []
    util={}
    for i in (0,1):
        values=[float(v[3]) for line in rows if len(v:=line.split(","))==5 and int(v[1])==i]
        if values:util[i]=round(statistics.mean(values),1)
    progress=dict(time=time.time(),built={k:built[k] for k in MODELS},graded={k:graded[k] for k in MODELS},
                  expected_per_builder=QCOUNT*REPEATS,latest_gpu_util_pct=util,complete=(RUN/"finished.json").is_file(),
                  failed_attempts=sum(len(p.read_bytes().splitlines()) for p in RUN.glob("cells/*/failures.jsonl")))
    return progress,results

def summarize(results):
    plan=read(RUN/"plan.json")
    assert len(plan)==len(results)==CELLS and {r["cell"] for r in results}=={x["cell"] for x in plan}
    ids=sorted({r["q"] for r in results})
    assert len(ids)==QCOUNT
    pairs=[]; groups={}; scores={}
    for model in MODELS:
        cells=[row for row in results if row["model"]==model]
        grades=[]
        for q in ids:
            group=sorted((c for c in cells if c["q"]==q),key=lambda c:c["repeat"])
            assert [c["repeat"] for c in group]==list(range(REPEATS))
            assert all(c["answers"]==(0 if c["empty"] else 4) and (not c["empty"] or c["accuracy"]==0) for c in group)
            score=statistics.mean(c["accuracy"] for c in group)
            grades.append(score)
            pairs.append(dict(question_id=q,builder=model,accuracy=score,
                              empty_trajectories=sum(c["empty"] for c in group),
                              mean_active_files=statistics.mean(c["active_files"] for c in group),
                              mean_turns=statistics.mean(c["steps"] for c in group)))
        scores[model]=np.asarray(grades)
        groups[model]=dict(question_count=len(grades),trajectories=len(cells),accuracy=float(np.mean(grades)),
                           training_hybrid_reward=statistics.mean(c["reward"] for c in cells),
                           empty_count=sum(c["empty"] for c in cells),empty_rate=statistics.mean(c["empty"] for c in cells),
                           finished_rate=statistics.mean(c["finished"] for c in cells),
                           mean_active_files=statistics.mean(c["active_files"] for c in cells),
                           mean_turns=statistics.mean(c["steps"] for c in cells),
                           mean_distinct_reader_paths_per_trajectory=statistics.mean(len({p for paths in c["read_paths"] for p in paths}) for c in cells),
                           answers=sum(c["answers"] for c in cells),gpu_assignments=dict(Counter(c["gpu"] for c in cells)))
    samples = 0 if SMOKE else 10000
    bootstrap=np.random.default_rng(42).integers(len(ids),size=(samples,len(ids)))
    for model in MODELS[1:]:
        delta=scores[model]-scores["base"]
        if not SMOKE:
            groups[model].update(paired_difference_vs_base=float(delta.mean()),
                                 paired_95pct_percentile_ci=np.quantile(delta[bootstrap].mean(axis=1),[.025,.975]).tolist())
    import io
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    return as_json(dict(models=groups,harness=HARNESS,helper=HELPER,smoke=SMOKE,question_bootstrap_resamples=samples,plan_sha256=hashlib.sha256((RUN/"plan.json").read_bytes()).hexdigest())),f.getvalue().encode()

def main():
    if SMOKE:
        assert (RUN/"finished.json").exists()
        results=[read(p) for p in RUN.glob("cells/*/result.json")]
        summary,pairs=summarize(results)
        publish(RUN/"summary.json",summary)
        publish(RUN/"by_question.csv",pairs)
        return
    while True:
        if not os.path.ismount("/mnt/data"):raise RuntimeError("OSS mount missing")
        progress,rows=current()
        for folder in (RUN,OSS):publish(folder/"progress.json",as_json(progress))
        if progress["complete"]:
            summary,pairs=summarize(rows)
            trajectories=b"".join(json.dumps(row,ensure_ascii=False,sort_keys=True).encode()+b"\n"
                                  for row in sorted(rows,key=lambda r:r["cell"]))
            for folder in (RUN,OSS):
                for name,content in (("summary.json",summary),("by_question.csv",pairs),("trajectories.jsonl",trajectories)):
                    publish(folder/name,content);assert (folder/name).read_bytes()==content
            publish(OSS/"finished.json",as_json(read(RUN/"finished.json")))
            return
        if (RUN/"exit").exists() and (RUN/"exit").read_text().strip()!="0":return
        time.sleep(30)

if __name__=="__main__":
    main()
