"""Exercise the real Pi SDK and the DSW toolbox against scripted Chat Completions SSE."""
import asyncio
import json

from aiohttp import web
import pytest

from dreaming_agent_train.dsw_runner import TOOLS, run_builder
from dreaming_agent_train.pi_runner import run_pi

class FakeEpisode:
    def __init__(self, folder):
        self.folder, self.ops, self.events, self.fatal = folder, [], [], None

    async def call(self, op, args):
        self.ops.append(op)
        if op == "compact":
            return "saved context"
        if op == "read" and args["path"]=="missing":
            return {"tool_error":"missing"}
        return {"ok":True}

    def log(self, **kwargs):
        self.events.append(kwargs)


async def exercise(folder, script, max_steps=32, seed=42):
    requests = []
    async def handler(req):
        data = await req.json()
        requests.append(data)
        turn = len(requests)
        entry = script[turn-1]
        if entry == "fail":
            return web.json_response({"error":{"message":"fixture failure"}},status=400)
        if entry in ("text","length"):
            delta = {"content":"final"}
            reason = "length" if entry=="length" else "stop"
        else:
            reason = "tool_calls"
            delta = {"tool_calls":[dict(type="function", id=f"call{turn}_{i}", index=i,
                     function=dict(name=name,arguments=json.dumps(args))) for i,(name,args) in enumerate(entry)]}
        def chunk(delta, stop=None):
            d=dict(id="chat-x",model="policy",object="chat.completion.chunk",created=1,
                   choices=[dict(index=0,delta=delta,finish_reason=stop)])
            if stop:
                d["usage"]=dict(prompt_tokens=6100,completion_tokens=12,total_tokens=6112)
            return "data: "+json.dumps(d)+"\n\n"
        return web.Response(content_type="text/event-stream",
            text=chunk(dict(role="assistant"))+chunk(delta)+chunk({},reason)+"data: [DONE]\n\n")
    app = web.Application()
    app.router.add_post("/sessions/s/v1/chat/completions",handler)
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server,"127.0.0.1",0).start()
    episode = FakeEpisode(folder)
    try:
        endpoint="http://127.0.0.1:%d/sessions/s/v1" % server.addresses[0][1]
        prompt=[dict(role="user",content="Organize.")]
        if max_steps==32:
            result=await run_builder("pi",episode,endpoint,"policy",prompt,seed=seed)
        else:
            result=await run_pi(episode,endpoint,"policy",prompt,TOOLS,seed=seed,max_steps=max_steps)
        return episode, result, requests
    finally:
        await server.cleanup()


def test_pi_native(tmp_path):
    script=[[("list",{})],[("read",{"path":"missing"})],
            [("create",dict(label="a",sources=["s"])),("merge",dict(label="b",children=["a"]))],
            [("delete",dict(paths=["x"],reason="redundant")),("finish",{})]]
    ep,res,reqs=asyncio.run(exercise(tmp_path,script))
    assert res.finished and res.info["steps"]==4 and res.info["errors"]==1
    assert ep.ops==["list","read","compact","create","merge","compact","delete"]
    assert [r["seed"] for r in reqs]==[42,43,44,45]
    assert all(r["max_tokens"]==1024 and len(r["tools"])==6 for r in reqs)
    assert "saved context" in str(reqs[2]["messages"])
    assert reqs[1]["messages"][-1]["tool_call_id"]=="call1_0"
    assert reqs[0]["messages"]==[dict(role="user",content="Organize.")]


@pytest.mark.parametrize("script,reason", [
    (["text"],"finished"), (["length"],"token_limit"), ([[("list",{})]],"max_steps")])
def test_pi_termination(tmp_path,script,reason):
    ep,res,reqs=asyncio.run(exercise(tmp_path,script,max_steps=1,seed=None))
    assert res.info["termination_reason"]==reason
    assert res.finished == (reason=="finished")
    assert len(reqs)==1 and "seed" not in reqs[0]


def test_pi_service_error(tmp_path):
    with pytest.raises(RuntimeError,match="fixture failure"):
        asyncio.run(exercise(tmp_path,["fail"]))


def test_react_default_unchanged(tmp_path, monkeypatch):
    from uni_agent.agents.react.model import OpenAICompatibleChatModel

    async def scripted(self, body):
        assert body["max_tokens"] == 1024 and len(body["tools"]) == 6
        assert "seed" not in body and "temperature" not in body
        name = "list" if len(body["messages"]) == 1 else "finish"
        call = dict(id=name, type="function", function=dict(name=name, arguments="{}"))
        return {"choices":[dict(message=dict(content="",tool_calls=[call]),finish_reason="tool_calls")],
                "usage":dict(prompt_tokens=32,completion_tokens=8)}

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", scripted)
    ep = FakeEpisode(tmp_path)
    res = asyncio.run(run_builder("react",ep,"http://127.0.0.1/v1","policy",
                                  [dict(role="user", content="Organize.")]))
    assert res.finished and ep.ops == ["list"] and res.info["steps"] == 2
