import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import yaml
from skill_rsi.integrations.uni_agent import run_task

from dreaming_agent_train.data import Catalog, normalize_harnesses, task_row

base = Path("state/librarian")
order = json.loads((base / "inputs/order.json").read_text())
tasks = {t.task_id: t for t in Catalog(base / "pi-smoke/tasks.sqlite").list_latest("train")}
h = normalize_harnesses(
    yaml.safe_load(Path("configs/experiments/librarian/pi-smoke.yaml").read_text())["data"]["harnesses"]
)[0]


async def sample(i):
    t = task_row(tasks[order[i]], h, index=i)
    t["tools_kwargs"]["task"]["metadata"]["dreaming"]["evaluation_seed"] = 42 + i
    r = await run_task(
        session=SimpleNamespace(base_url="http://127.0.0.1:18450/v1"),
        tools_kwargs=t["tools_kwargs"],
        raw_prompt=t["raw_prompt"],
        sample_index=i,
        api_key="EMPTY",
        model_name="base",
        episode_root=str(Path("samples").resolve()),
    )
    print(i, r.reward, r.accuracy, r.finished)
    assert r.reward in (0, 0.25, 0.5, 0.75, 1) and r.accuracy is not None


async def main():
    await asyncio.gather(sample(0), sample(1))
    print("PASS")


asyncio.run(main())
