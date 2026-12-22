"""Loopback-only relay. Only this process holds the Ark credential."""

import asyncio
import getpass
import json
import os
import sys
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

model = "deepseek-v4-1-flash-261017"
url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
sem = asyncio.Semaphore(32)

if not sys.stdin.isatty():
    raise RuntimeError("Enter the key via a private TTY")
key = getpass.getpass("Ark API key (relay process only): ").strip()
if not key:
    raise ValueError("Empty API key")


async def route(req):
    d = await req.json()
    alias = d.get("model")
    port = req.transport.get_extra_info("sockname")[1]
    if (
        alias != {8101: "fixed-writer", 8102: "fixed-answerer", 8103: "fixed-judge"}[port]
        or d.get("stream")
        or not 1 <= d.get("max_tokens", 0) <= 2048
    ):
        print("bad envelope", port, sorted(d))
        raise web.HTTPBadRequest()
    for k in ("chat_template_kwargs", "truncate_prompt_tokens", "truncation_side"):
        d.pop(k, None)
    d.update(model=model, thinking={"type": "disabled"})
    for i in range(4):
        start = time.time()
        try:
            async with (
                sem,
                req.app["client"].post(
                    url, headers={"Authorization": "Bearer " + key}, json=d, allow_redirects=False
                ) as r,
            ):
                x = await r.json(content_type=None)
                c = (x.get("choices") or [{}])[0]
                reason = c.get("finish_reason")
                print(
                    json.dumps(
                        dict(
                            t=time.time(),
                            duration=time.time() - start,
                            probe=req.path.startswith("/probe/"),
                            port=port,
                            status=r.status,
                            finish=reason,
                            usage=x.get("usage"),
                            attempt=i,
                            error=(x.get("error") or {}).get("code"),
                        )
                    )
                )
                if (
                    r.status == 200
                    and c.get("message")
                    and (port != 8101 or c["message"].get("content") or reason == "content_filter")
                ):
                    return web.json_response(x)
                if r.status in (401, 403, 404, 400):
                    break
        except (ClientError, TimeoutError, ValueError) as e:
            print(
                json.dumps(
                    dict(
                        t=time.time(),
                        duration=time.time() - start,
                        probe=req.path.startswith("/probe/"),
                        port=port,
                        status=0,
                        attempt=i,
                        error=type(e).__name__,
                    )
                )
            )
        await asyncio.sleep(2**i)
    raise web.HTTPBadGateway(text="Fixed endpoint unavailable")


async def main():
    async with ClientSession(timeout=ClientTimeout(total=125)) as s:
        app = web.Application(client_max_size=4 * 1024 * 1024)
        app["client"] = s
        app.router.add_post("/v1/chat/completions", route)
        app.router.add_post("/probe/v1/chat/completions", route)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        for p in (8101, 8102, 8103):
            await web.TCPSite(runner, "127.0.0.1", p).start()
        print("ready", os.getpid())
        await asyncio.Event().wait()


asyncio.run(main())
