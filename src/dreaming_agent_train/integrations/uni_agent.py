"""Attach the dataset split to native Uni-Agent results before trajectory validation."""

from __future__ import annotations

from copy import deepcopy


async def run_task(*, tools_kwargs, **kwargs):
    from uni_agent.framework.task_runner import run_task as native_run_task

    provenance = deepcopy(tools_kwargs.get("task", {}).get("metadata", {}).get("dreaming"))
    if not isinstance(provenance, dict) or provenance.get("split") not in {"train", "eval", "val"}:
        raise ValueError("Missing trusted dataset split")
    split = "train" if provenance["split"] == "train" else "val"
    result = await native_run_task(tools_kwargs=tools_kwargs, **kwargs)
    info = dict(result.extra_info or {})
    claimed = info.get("dreaming_split", split)
    if ("val" if claimed == "eval" else claimed) != split:
        raise ValueError("Native task returned a contradictory dataset split")
    info.update(dreaming_split=split, dreaming=provenance)
    result.extra_info = info
    return result
