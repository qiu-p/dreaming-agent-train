"""Paired, restartable held-out evaluation with independent builder and grading queues."""
import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

import aiohttp
from dreaming_agent_train.dsw_runner import CompactReAct, Episode, ReActConfig, TOOLS
from uni_agent.agents.react.model import OpenAICompatibleChatModel
from formal_observe import put
from paired import PROMPT

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"runs/builder-heldout50"
MODELS = ("base","rl30","rl60","rl85")
SEED = ContextVar("builder_sampling_seed")
original_post = OpenAICompatibleChatModel._post_chat_completion

async def seeded_post(self, body):
    # Pair the initial sampling seed across models and use a new seed on each turn.
    seed, index = SEED.get()
    body.update(seed=(seed + index) % 2147483647, chat_template_kwargs={"enable_thinking":False})
    SEED.set((seed,index+1))
    return await original_post(self,body)

OpenAICompatibleChatModel._post_chat_completion = seeded_post

def frozen_plan():
    corpus=Path("/var/tmp/librarian/data/BrowseComp-Plus/browsecomp_plus/heldout50/index.jsonl")
    ids=sorted(str(r["question_id"]) for r in map(json.loads,corpus.read_text().splitlines()))
    assert len(ids)==len(set(ids))==50 and set(ids).isdisjoint(json.loads((ROOT/"runs/builder85/order.json").read_text()))
    jobs=[]
    for q in ids:
        for rep in range(4):
            seed=int(hashlib.sha256(f"heldout50:{q}:{rep}".encode()).hexdigest()[:8],16)%2147483647
            for model in MODELS:
                jobs.append(dict(cell=f"{model}-{q}-{rep}",model=model,q=q,repeat=rep,seed=seed))
    random.Random(42).shuffle(jobs)
    return jobs,ids

async def wait_for_services():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
        for _ in range(180):
            try:
                for gpu in (0,1):
                    async with client.get(f"http://127.0.0.1:{18450+gpu}/v1/models") as response:
                        response.raise_for_status()
                        models={r["id"] for r in (await response.json())["data"]}
                        assert models==set(MODELS),models
                return
            except (aiohttp.ClientError,TimeoutError):
                await asyncio.sleep(5)
    raise RuntimeError("Builder servers did not become ready")

async def run():
    jobs,ids=frozen_plan()
    plan=OUT/"plan.json"
    if plan.exists():assert json.loads(plan.read_text())==jobs
    else:put(plan,jobs)
    put(OUT/"current.json",{"qids":ids})
    cells=OUT/"cells";cells.mkdir(exist_ok=True)
    builders=asyncio.Queue();graders=asyncio.Queue()
    for job in jobs:
        cell=cells/job["cell"];cell.mkdir(exist_ok=True)
        if (cell/"result.json").exists():continue
        (graders if (cell/"built.json").exists() else builders).put_nowait(job)
    await wait_for_services()
    print("SERVICES_READY",builders.qsize(),graders.qsize(),flush=True)
    failures=[]
    async def worker(queue, stage, client, gpu=None):
        while True:
            job=await queue.get()
            cell=cells/job["cell"]
            try:
                for attempt in range(1,4):
                    try:
                        if stage=="build":
                            uid=uuid.uuid4().hex
                            ep=Episode(client,OUT,job["q"],uid)
                            put(ep.folder/"identity.json",dict(**job,gpu=gpu,attempt=attempt))
                            await ep.call("init",{})
                            SEED.set((job["seed"],0))
                            cfg=ReActConfig(model=dict(base_url=f"http://127.0.0.1:{18450+gpu}/v1",api_key="EMPTY",model_name=job["model"]),
                                            tools=TOOLS,max_steps=32,sampling_params_override=dict(max_tokens_per_turn=1024,temperature=1.0,top_p=1.0,top_k=-1))
                            agent=CompactReAct(cfg);agent.episode=ep
                            result=await agent.run(sandbox=ep,messages=[dict(role="user",content=PROMPT)])
                            if ep.fatal or "error" in result.info:
                                raise RuntimeError(result.info.get("error",ep.fatal))
                            put(cell/"built.json",dict(**job,uid=uid,gpu=gpu,finished=result.finished,steps=result.info["steps"],tool_calls=result.info["num_tool_calls"]))
                            graders.put_nowait(job)
                        else:
                            built=json.loads((cell/"built.json").read_text())
                            ep=Episode(client,OUT,job["q"],built["uid"])
                            reads=ep.folder/"reader.jsonl"
                            offset=reads.stat().st_size if reads.exists() else 0
                            score=await ep.call("grade",{})
                            events=[]
                            if reads.exists():
                                with reads.open("rb") as f:
                                    f.seek(offset);events=[json.loads(line) for line in f]
                            empty=score["active_files"]==0
                            assert len(events)==(0 if empty else 4) and all(e["used_raw_docs"] is False for e in events)
                            assert score["questions"]==1 and score["accuracy"] in (0,.25,.5,.75,1)
                            assert not empty or score["accuracy"]==0
                            put(cell/"result.json",dict(**built,**score,empty=empty,answers=len(events),read_paths=[e["read_paths"] for e in events]))
                        break
                    except Exception as error:
                        with (cell/"failures.jsonl").open("a") as f:
                            f.write(json.dumps(dict(stage=stage,time=time.time(),attempt=attempt,error=type(error).__name__,detail=str(error)[:400] if stage=="build" else type(error).__name__))+"\n")
                        if attempt==3:
                            failures.append((job["cell"],stage))
                            break
                        await asyncio.sleep(2**attempt)
            finally:
                queue.task_done()

    timeout=aiohttp.ClientTimeout(total=3600)
    def session(stage):
        return aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(OUT/(stage+".sock")),limit=160),timeout=timeout)
    async with session("builder") as b,session("grader") as g:
        tasks=[asyncio.create_task(worker(builders,"build",b,i)) for i in (0,1) for _ in range(48)]
        tasks += [asyncio.create_task(worker(graders,"grade",g)) for _ in range(40)]
        await builders.join()
        await graders.join()
        for t in tasks:t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
    if failures:raise RuntimeError(f"{len(failures)} incomplete cells; see per-cell failures")
    assert len(list(cells.glob("*/result.json")))==800
    put(OUT/"finished.json",dict(time=time.time(),cells=800))

if __name__=="__main__":
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(run())
