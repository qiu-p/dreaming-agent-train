"""Bridge a single DSW episode to an isolated native Pi process."""
import asyncio
import json
import os
from pathlib import Path

from uni_agent.agents.base import AgentResult
from uni_agent.tools import Toolbox

RUNNER = Path(__file__).resolve().parents[2] / "harnesses/pi/runner.ts"


async def run_pi(episode, endpoint, model, prompt, tools, *, seed=None, max_steps=32):
    if not 1 <= max_steps <= 32 or len(prompt) != 1 or prompt[0]["role"] != "user":
        raise ValueError("Pi DSW expects one public user prompt and 1..32 turns")
    toolbox = Toolbox.from_specs(tools, sandbox=episode)
    schemas = toolbox.schemas()
    allowed = {f["function"]["name"] for f in schemas}
    if allowed != {"list", "read", "create", "merge", "delete", "finish"}:
        raise ValueError("Unexpected Librarian tools")
    init = dict(type="init", model=model, endpoint=endpoint, prompt=prompt, tools=schemas,
                maxSteps=max_steps, seed=seed)
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "TEMP", "TMP") if k in os.environ}
    async with toolbox.entered(retry=3, timeout=60):
        with (episode.folder / "pi.stderr").open("ab") as err:
            proc = await asyncio.create_subprocess_exec(
                os.environ.get("PI_NODE", "node"), str(RUNNER), cwd=RUNNER.parent, env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=err, limit=8 * 1024 * 1024)
        try:
            async with asyncio.timeout(5300):
                return await _exchange(proc, init, episode, toolbox, allowed)
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()


async def _exchange(proc, init, ep, toolbox, allowed):
    async def send(payload):
        proc.stdin.write((json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode())
        await proc.stdin.drain()

    await send(init)
    transcript = list(init["prompt"])
    steps = 0
    while line := await proc.stdout.readline():
        msg = json.loads(line)
        kind = msg.pop("type")
        if kind == "tool_call":
            if msg["name"] not in allowed:
                raise RuntimeError("Unsupported operation")
            result = await toolbox.call(msg["name"], msg["args"])
            if ep.fatal:
                raise RuntimeError("Librarian service failed")
            await send(dict(type="result", id=msg["id"], status=result.status, text=result.to_observation()))
        elif kind == "compact":
            if msg["step"] != steps:
                raise RuntimeError("Compaction out of order")
            last = max(i for i,m in enumerate(transcript) if m["role"] == "assistant")
            summary = None
            if len(transcript)>3 and last>1 and (
                msg["tokens"]>6000 or len(json.dumps(transcript, ensure_ascii=False))>21000
            ):
                summary = await ep.call("compact", {"messages": transcript[1:last]})
                if not isinstance(summary, str) or not summary.strip():
                    raise RuntimeError("Empty summary")
                ep.log(kind="compact", summary=summary, step=steps)
                transcript[1:last] = [dict(role="user", content="Workspace progress so far:\n"+summary)]
            await send(dict(type="result", id=msg["id"], summary=summary))
        elif kind == "event":
            steps += 1
            if msg["step"] != steps or steps > init["maxSteps"]:
                raise RuntimeError("Invalid Pi turn index")
            ep.log(**msg)
            transcript.extend(msg["messages"])
        elif kind == "error":
            raise RuntimeError(f"Pi: {msg['error']}")
        elif kind == "done":
            proc.stdin.close()
            if await asyncio.wait_for(proc.wait(), 10) or not steps or steps != msg["info"]["steps"]:
                raise RuntimeError("Pi completion mismatch")
            return AgentResult(transcript=transcript, info=msg["info"], finished=msg["finished"])
        else:
            raise RuntimeError("Unknown Pi event")
    raise RuntimeError("Pi exited before completion, see episode pi.stderr")
