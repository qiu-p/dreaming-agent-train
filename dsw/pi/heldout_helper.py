"""Run the training filesystem and frozen grader against the held-out corpus."""
import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore

from aiohttp import web
import helper

root = Path(__file__).resolve().parent
from eval_settings import OUT as out
stage = sys.argv[1]
assert stage in ("builder", "grader")
helper.CORPUS = Path("/var/tmp/librarian/data/BrowseComp-Plus/browsecomp_plus/heldout50")
helper.rows = {str(r["question_id"]): r for r in map(json.loads, (helper.CORPUS/"index.jsonl").read_text().splitlines())}
helper.permitted = set(helper.rows)
training = json.loads((root/"runs/builder85/order.json").read_text())
assert len(helper.rows) == 50 and not helper.permitted.intersection(training)
for q,r in helper.rows.items():
    assert Path(r["privileged_query_dir"]).resolve() == (helper.CORPUS/"privileged_data"/q).resolve()
helper.formal = True
helper.out = out/"episodes"
helper.limiter = BoundedSemaphore(48 if stage == "builder" else 24)
if helper.LOCAL_PI:
    os.environ["ARK_API_KEY"] = "EMPTY"
else:
    os.environ["ARK_API_KEY"] = (out/"ark.key").read_text().strip()
    assert os.environ["ARK_API_KEY"].startswith("ark-")

async def handle(request):
    payload = await request.json()
    if (payload.get("op") == "grade") != (stage == "grader"):
        raise web.HTTPBadRequest()
    return await helper.handle(request)

async def pool(app):
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=64))

app = web.Application(client_max_size=5*1024*1024)
app.on_startup.append(pool)
app.router.add_post("/task", handle)
web.run_app(app, path=str(out/(stage+".sock")), access_log=None, print=None)
