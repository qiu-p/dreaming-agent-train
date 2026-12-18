"""Run one native Pi SDK loop inside the task container."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

from skill_rsi.rollout.compaction import compact, from_environment
from skill_rsi.rollout.tools import ToolSession


async def exchange(process, init, session, *, timeout, compaction):
    async def send(value):
        process.stdin.write(json.dumps(value, allow_nan=False).encode() + b"\n")
        await process.stdin.drain()

    await send(init)
    transcript = list(init["prompt"])
    allowed = {item["function"]["name"] for item in session.schemas}
    steps = requests = 0
    while line := await process.stdout.readline():
        message = json.loads(line)
        kind = message["type"]
        if kind in ("tool_call", "compact"):
            requests += 1
            if message["id"] != requests:
                raise RuntimeError("Pi request out of order")
        if kind == "tool_call":
            if message["name"] not in allowed or steps >= init["maxSteps"]:
                raise RuntimeError("Unexpected Pi tool call")
            result = await session.call(message["name"], message["args"], timeout)
            await send({"type": "result", "id": requests, "status": result.status, "text": result.text})
        elif kind == "compact":
            if message["step"] != steps:
                raise RuntimeError("Pi compaction out of order")
            summary = await compact(transcript, message["tokens"], compaction)
            await send({"type": "result", "id": requests, "summary": summary})
        elif kind == "event":
            steps += 1
            if message["kind"] != "turn" or message["step"] != steps or steps > init["maxSteps"]:
                raise RuntimeError("Invalid Pi turn index")
            transcript.extend(message["messages"])
        elif kind == "error":
            raise RuntimeError("Pi loop failed: " + message["error"])
        elif kind == "done":
            process.stdin.close()
            info = message["info"]
            if (
                await asyncio.wait_for(process.wait(), 10)
                or not steps
                or steps != info["steps"]
                or message["finished"] is not (info["termination_reason"] == "finished")
            ):
                raise RuntimeError("Pi completion mismatch")
            return {"schema": "skill-rsi.harness-result.v1", "finished": message["finished"], "info": info}
        else:
            raise RuntimeError("Unknown Pi event")
    raise RuntimeError("Pi exited before completion")


async def run_pi(
    session,
    *,
    runner,
    node,
    prompt,
    endpoint,
    api_key,
    model,
    max_steps=32,
    max_tokens=1024,
    context_window=16384,
    timeout=120,
    timeout_budget=3,
    seed=None,
    compaction=None,
):
    if (
        max_steps <= 0
        or not 0 < max_tokens <= context_window
        or timeout_budget < 0
        or not math.isfinite(timeout)
        or timeout <= 0
        or not session.schemas
    ):
        raise ValueError("Invalid Pi budgets or missing task tools")
    init = {
        "type": "init",
        "prompt": [{"role": "user", "content": prompt}],
        "model": model,
        "endpoint": endpoint,
        "apiKey": api_key,
        "tools": session.schemas,
        "maxSteps": max_steps,
        "maxTokens": max_tokens,
        "contextWindow": context_window,
        "timeoutBudget": timeout_budget,
        "seed": seed,
        "compaction": bool(compaction),
    }
    process = await asyncio.create_subprocess_exec(
        node,
        str(runner),
        cwd=Path(runner).parent,
        env={k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME") if k in os.environ},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=8 * 1024 * 1024,
    )
    try:
        return await exchange(process, init, session, timeout=timeout, compaction=compaction)
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


async def run(args):
    if not os.environ.get("SKILL_RSI_TASK_TOOLS"):
        raise ValueError("Pi requires a task_tools suite")
    seed = os.environ.get("SKILL_RSI_ROLLOUT_SEED")
    async with ToolSession(Path(os.environ["SKILL_RSI_WORKSPACE"])) as session:
        return await run_pi(
            session,
            runner=Path("/opt/pi/runner.ts"),
            node="/opt/pi/bin/node",
            prompt=Path(os.environ["SKILL_RSI_PROMPT_FILE"]).read_text(encoding="utf-8"),
            endpoint=os.environ["OPENAI_BASE_URL"],
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.environ["SKILL_RSI_MODEL"],
            max_steps=args.max_steps,
            max_tokens=args.max_tokens,
            context_window=args.context_window,
            timeout=args.action_timeout,
            timeout_budget=args.timeout_budget,
            seed=int(seed) if seed is not None else None,
            compaction=from_environment(),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--context-window", type=int, default=16384)
    parser.add_argument("--action-timeout", type=float, default=120)
    parser.add_argument("--timeout-budget", type=int, default=3)
    result = asyncio.run(run(parser.parse_args(argv)))
    print("SKILL_RSI_HARNESS_RESULT " + json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
