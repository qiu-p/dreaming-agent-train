"""Native Pi over SSE -> real Gateway session -> learner trajectory, scripted backend."""
import json
import numpy as np
import pytest
from aiohttp import web

pytest.importorskip("verl")
from test_upstream_gateway import Backend, NonRoundtrippingTokenizer
from test_pi_dsw import FakeEpisode
from uni_agent.gateway.adapters.openai_chat import openai_stream_response, openai_to_internal
from uni_agent.gateway.session import GatewaySession, MessageCodec, SessionHandle
from uni_agent.tasks import TaskResult
from dreaming_agent_train.dsw_runner import run_builder
from dreaming_agent_train.trajectory import validate_trajectories


class ScriptedCodec(MessageCodec):
    async def decode_response(self, response_ids, *, tools=None, stop_reason=None):
        token, = response_ids
        name = {1000: "list", 1001: "finish"}[token]
        return {"role":"assistant","content":"","tool_calls":[{
            "id":f"call_{token}", "type":"function",
            "function":{"name":name,"arguments":{}}
        }]}, "tool_calls"


@pytest.mark.upstream
@pytest.mark.asyncio
async def test_pi_keeps_gateway_token_chain(tmp_path):
    session = GatewaySession(SessionHandle("pi-test"), ScriptedCodec(NonRoundtrippingTokenizer()),
                             sampling_params={"logprobs":True,"topk_log_probs":2})
    backend = Backend()
    payloads = []
    async def serve(request):
        body = await request.json()
        payloads.append(body)
        internal = openai_to_internal(body, base_sampling_params=dict(session.sampling_params),
                                      allowed_sampling_keys=frozenset({"max_tokens","stop"}))
        outcome = await session.run_generation(internal,backend)
        sse = openai_stream_response(outcome,model="policy")
        return web.Response(body=b"".join([chunk async for chunk in sse.body_iterator]),
                            content_type="text/event-stream")
    app = web.Application()
    app.router.add_post("/sessions/pi-test/v1/chat/completions", serve)
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server, "127.0.0.1", 0).start()
    try:
        ep = FakeEpisode(tmp_path)
        endpoint = "http://127.0.0.1:%d/sessions/pi-test/v1" % server.addresses[0][1]
        result = await run_builder("pi",ep,endpoint,"policy",[{"role":"user","content":"Organize."}])
    finally:
        await server.cleanup()
    assert result.finished and ep.ops == ["list"] and len(payloads) == 2
    assert all("seed" not in p and p["max_tokens"]==1024 and len(p["tools"])==6 for p in payloads)
    trajectories = await session.finalize()
    task = TaskResult(reward=1.,finished=True,extra_info={"dreaming_split":"train"})
    validated = validate_trajectories(trajectories,task_result=task,require_topk=True,topk_width=2)
    assert len(validated)==1, json.dumps(payloads[1]["messages"])
    t, = validated
    active = np.asarray(t.response_mask,dtype=bool)
    assert not active.all() and 1000 in backend.prompts[1]
    assert np.asarray(t.response_ids)[active].tolist()==[1000,1001]
    assert t.response_topk_ids[active,0].tolist()==[1000,1001]
