"""Exercise actual harness SDKs against a local scripted model, without credentials."""

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
from aiohttp import web
from skill_rsi.benchmarks.librarian.tools import LibrarianTools
from skill_rsi.rollout.compaction import normalize_compaction
from skill_rsi.rollout.runners.pi import run_pi
from skill_rsi.rollout.tools import ToolResult

RUNNER = Path(__file__).resolve().parents[4] / "harnesses/pi/runner.ts"


class Session:
    schemas = LibrarianTools.manifest()["tools"]
    failed = False

    def __init__(self):
        self.calls = []

    async def call(self, name, args, timeout):
        self.calls.append((name, args))
        if name == "read":
            return ToolResult("missing", "error")
        return ToolResult("ok")


def require_runner(name):
    if name == "react":
        pytest.importorskip("uni_agent.agents.react.agent")
    elif not shutil.which("node") or not (RUNNER.parent / "node_modules/@earendil-works").exists():
        pytest.skip("Install the locked Pi SDK and Node >=22.19")


async def exercise(name, script, *, seed=42, max_steps=32, session=None, launch=None, host="127.0.0.1"):
    session = session or Session()
    requests = []
    summaries = []

    async def handler(request):
        payload = await request.json()
        if request.path == "/fixed/v1/chat/completions":
            assert "Authorization" not in request.headers
            summaries.append(payload)
            return web.json_response({"choices": [{"message": {"content": "saved progress"}}]})
        assert request.headers["Authorization"] == "Bearer episode-key"
        requests.append(payload)
        turn = len(requests)
        item = script[turn - 1]
        if item == "fail":
            return web.json_response({"error": {"message": "fixture failure"}}, status=400)
        if isinstance(item, str):
            delta = {"content": item}
            reason = "length" if item == "length" else "stop"
        else:
            reason = "tool_calls"
            delta = {
                "tool_calls": [
                    {
                        "type": "function",
                        "id": f"call{turn}_{i}",
                        "index": i,
                        "function": {"name": operation, "arguments": json.dumps(args)},
                    }
                    for i, (operation, args) in enumerate(item)
                ]
            }
        usage = {"prompt_tokens": 6100, "completion_tokens": 12, "total_tokens": 6112}
        if not payload.get("stream"):
            return web.json_response(
                {
                    "choices": [{"message": {"role": "assistant", **delta}, "finish_reason": reason}],
                    "usage": usage,
                }
            )

        def chunk(value, stop=None):
            data = {
                "id": "chat-x",
                "model": "policy",
                "object": "chat.completion.chunk",
                "created": 1,
                "choices": [{"index": 0, "delta": value, "finish_reason": stop}],
            }
            if stop:
                data["usage"] = usage
            return "data: " + json.dumps(data) + "\n\n"

        return web.Response(
            content_type="text/event-stream",
            text=(chunk({"role": "assistant"}) + chunk(delta) + chunk({}, reason) + "data: [DONE]\n\n"),
        )

    app = web.Application()
    app.router.add_post("/sessions/s/v1/chat/completions", handler)
    app.router.add_post("/fixed/v1/chat/completions", handler)
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server, host, 0).start()
    base = f"http://{host}:{server.addresses[0][1]}"
    endpoint = base + "/sessions/s/v1"
    config = normalize_compaction({"model": "fixed", "base_url": base + "/fixed/v1"})
    try:
        if launch:
            result = await launch(endpoint, config)
        elif name == "pi":
            result = await run_pi(
                session,
                runner=RUNNER,
                node="node",
                prompt="Build.",
                endpoint=endpoint,
                api_key="episode-key",
                model="policy",
                seed=seed,
                max_steps=max_steps,
                compaction=config,
            )
        else:
            from skill_rsi.rollout.runners.react import run_structured
            from uni_agent.agents.react.agent import ReActConfig

            cfg = ReActConfig(
                model={"base_url": endpoint, "model_name": "policy", "api_key": "episode-key"},
                max_steps=max_steps,
                sampling_params_override={"max_tokens_per_turn": 1024},
            )
            outcome = await run_structured(cfg, session, "Build.", seed=seed, compaction=config)
            result = {"finished": outcome.finished, "info": outcome.info}
        return result, requests, summaries, getattr(session, "calls", None)
    finally:
        await server.cleanup()


@pytest.mark.parametrize("name", ["pi", "react"])
def test_tools_bound_to_the_real_harness(name):
    require_runner(name)
    script = [
        [("list", {})],
        [("read", {"path": "bad"})],
        [("create", {"label": "a", "sources": ["r"]}), ("merge", {"label": "b", "children": ["a"]})],
        [("delete", {"paths": ["b"], "reason": "old"}), ("finish", {})],
    ]
    result, requests, summaries, calls = asyncio.run(exercise(name, script))
    assert result["finished"] and result["info"]["steps"] == 4, result
    assert result["info"]["errors"] == 1
    assert result["info"]["compactions"] == len(summaries) == 2
    assert [x[0] for x in calls] == ["list", "read", "create", "merge", "delete", "finish"]
    assert [request["seed"] for request in requests] == [42, 43, 44, 45]
    assert all(r["max_tokens"] == 1024 and len(r["tools"]) == 6 for r in requests)
    assert requests[0]["messages"] == [{"role": "user", "content": "Build."}]
    assert requests[1]["messages"][-1]["tool_call_id"] == "call1_0"
    assert "saved progress" in str(requests[2]["messages"])
    assert all(r["model"] == "fixed" and "tools" not in r for r in summaries)


@pytest.mark.parametrize("name", ["pi", "react"])
@pytest.mark.parametrize(
    ("item", "reason"),
    [
        ("final", "finished"),
        ("length", "token_limit"),
        ("<tool_call>unfinished", "unparsed_tool_call"),
        ("incomplete <tool_call", "unparsed_tool_call"),
        ([("list", {})], "max_steps"),
    ],
)
def test_termination(name, item, reason):
    require_runner(name)
    result, requests, _, _ = asyncio.run(exercise(name, [item], seed=None, max_steps=1))
    assert result["info"]["termination_reason"] == reason
    assert result["finished"] == (reason == "finished")
    assert len(requests) == 1 and "seed" not in requests[0]


def test_pi_backend_error_never_becomes_reward():
    require_runner("pi")
    with pytest.raises(RuntimeError, match="fixture failure"):
        asyncio.run(exercise("pi", ["fail"]))


def test_private_credentials_stay_out_of_writer_and_failures_abort(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    pytest.importorskip("environments.synthetic_fs.workspace")
    from skill_rsi.benchmarks.librarian.prepare import materialize
    from skill_rsi.rollout.tools import ToolSession, fingerprint

    workspace = tmp_path / "bundle/public/facts"
    materialize(
        {
            "facts": {
                "interface": "tools",
                "corpus_id": "facts",
                "documents": [{"path": "facts.txt", "content": "Some facts\n"}],
                "questions": [{"question": "Private grader question", "answer": "private-answer"}],
                "executor": {"mode": "model", "model": "writer", "base_url": "http://writer.invalid/v1"},
                "evaluation": {"mode": "smoke"},
            }
        },
        tmp_path / "bundle",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "episode-secret")
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS", "librarian")
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS_SHA256", fingerprint(LibrarianTools.manifest()))
    calls = []

    async def writer(request):
        payload = await request.json()
        calls.append((request.headers.get("Authorization"), payload))
        if len(calls) > 1:
            return web.json_response({"error": "fixture"}, status=400)
        return web.json_response({"choices": [{"message": {"content": "Synthetic output"}}]})

    async def run():
        app = web.Application()
        app.router.add_post("/v1/chat/completions", writer)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            url = f"http://127.0.0.1:{server.addresses[0][1]}/v1"
            monkeypatch.setenv("SKILL_RSI_TOOL_BASE_URL", url)
            args = {"label": "Test", "sources": ["raw_docs/facts.txt"]}
            with pytest.raises(RuntimeError, match="worker exited"):
                async with ToolSession(workspace, python=sys.executable) as session:
                    assert (await session.call("create", args, 60)).status == "ok"
                    before = (workspace / "state.json").read_bytes()
                    assert b"Synthetic output" in before
                    await session.call("create", {**args, "label": "Next"}, 60)
            assert session.failed and session.process.returncode != 0
            assert (workspace / "state.json").read_bytes() == before
        finally:
            await server.cleanup()

    asyncio.run(run())
    assert len(calls) == 2 and all(auth is None and body["model"] == "writer" for auth, body in calls)
    assert "Some facts" in str(calls) and "private-answer" not in str(calls)


@pytest.mark.parametrize("name", ["pi", "react"])
def test_harness_writes_the_real_librarian_snapshot(name, tmp_path, monkeypatch):
    require_runner(name)
    pytest.importorskip("fcntl")
    pytest.importorskip("environments.synthetic_fs.workspace")
    from skill_rsi.benchmarks.librarian.prepare import materialize
    from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite
    from skill_rsi.rollout.tools import ToolSession, fingerprint

    materialize(
        {
            "facts": {
                "interface": "tools",
                "corpus_id": "facts",
                "documents": [{"path": "facts.txt", "content": "Capital: Paris\nRiver: Seine\n"}],
                "questions": [{"question": "Capital", "answer": "Paris"}],
                "evaluation": {"mode": "smoke"},
            }
        },
        tmp_path / "bundle",
    )
    suite = load_frozen_suite(
        freeze_suite(
            {
                "kind": "librarian",
                "manifest": "bundle/tasks.json",
                "image": "task:v1",
                "private_manifest": "bundle/private/tasks.json",
                "grader_python": sys.executable,
            },
            tmp_path,
            tmp_path / "suite",
        )
    )
    (task,) = suite.tasks()
    workspace = tmp_path / "replica"
    suite.prepare(task, workspace)
    spec = suite.task_record(task.id)["task_tools"]["manifest"]
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS", spec["provider"])
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS_SHA256", fingerprint(spec))
    script = [
        [("list", {})],
        [("create", {"label": "Facts", "sources": ["raw_docs/facts.txt"]})],
        [("finish", {})],
    ]

    async def episode():
        async with ToolSession(workspace, python=sys.executable) as session:
            result, requests, _, _ = await exercise(name, script, session=session)
            assert result["finished"] and result["info"]["errors"] == 0
            assert "facts.txt" in str(requests[1]["messages"])
            assert "Capital" not in str(requests[0])

    asyncio.run(episode())
    score = suite.evaluate(task, workspace, {}, root=tmp_path / "grade")
    assert score["reward"] == 1 and score["metrics"]["active_files"] == 1


@pytest.mark.parametrize("name", ["pi", "react"])
def test_split_image_through_uni_agent(name, tmp_path):
    """Opt in on a Linux Docker host with a scriptable bridge address and local images."""
    from types import SimpleNamespace

    host = os.environ.get("SKILL_RSI_TEST_DOCKER_BRIDGE")
    image = os.environ.get("SKILL_RSI_TEST_LIBRARIAN_TASK_IMAGE")
    runtime = os.environ.get(f"SKILL_RSI_TEST_{name.upper()}_TOOL_IMAGE")
    grader = os.environ.get("SKILL_RSI_LIBRARIAN_PYTHON")
    if not all((host, image, runtime, grader)):
        pytest.skip("Requires the Docker bridge address, split images and isolated Librarian grader")
    import subprocess

    from skill_rsi.integrations.uni_agent import export_task_configs, run_task
    from skill_rsi.rollout.suites import freeze_suite

    private = {
        "facts": {
            "interface": "tools",
            "corpus_id": "facts",
            "documents": [{"path": "facts.txt", "content": "Capital: Paris\n"}],
            "questions": [{"question": "CAPITAL", "answer": "Paris"}],
            "evaluation": {"mode": "smoke"},
        }
    }
    subprocess.run(
        [
            grader,
            "-c",
            (
                "import json,sys; from pathlib import Path; "
                "from skill_rsi.benchmarks.librarian.prepare import materialize; "
                "materialize(json.load(sys.stdin), Path(sys.argv[1]))"
            ),
            str(tmp_path / "bundle"),
        ],
        input=json.dumps(private),
        text=True,
        check=True,
    )
    manifest = freeze_suite(
        {
            "kind": "librarian",
            "manifest": "bundle/tasks.json",
            "image": image,
            "private_manifest": "bundle/private/tasks.json",
            "grader_python": grader,
        },
        tmp_path,
        tmp_path / "suite",
    )
    script = [
        [("list", {})],
        [("create", {"label": "Facts", "sources": ["raw_docs/facts.txt"]})],
        [("finish", {})],
    ]

    async def launch(endpoint, compaction):
        python = "/usr/local/bin/python" if name == "pi" else "/opt/react/bin/python"
        harness = {
            "name": "custom",
            "id": name,
            "version": "scripted-test",
            "task_tools": True,
            "command": [python, f"/opt/{name}/runner.py"],
            "compaction": compaction,
            "args": ["--max-steps", "4", "--max-tokens", "1024"],
            "runtime": {
                "image": runtime,
                "source_path": f"/opt/{name}",
                "mount_path": f"/opt/{name}",
                "mode": "volume",
                "pull_policy": "never",
            },
        }
        (row,) = export_task_configs(manifest, harness=harness, output_root=tmp_path / "episodes")
        return await run_task(
            session=SimpleNamespace(base_url=endpoint),
            tools_kwargs={"task": row},
            raw_prompt=row["prompt"],
            sample_index=0,
            api_key="episode-key",
            model_name="policy",
        )

    result, requests, summaries, _ = asyncio.run(exercise(name, script, launch=launch, host=host))
    assert result.finished and result.reward == 1
    assert len(requests) == 3 and len(summaries) == 1
    assert "facts.txt" in str(requests[1]) and "CAPITAL" not in str(requests)
    (receipt,) = (tmp_path / "episodes").glob("*/receipt.json")
    data = json.loads(receipt.read_text())
    assert data["environment"]["harness_runtime"]["read_only"]
    assert data["execution"]["harness_result"]["info"]["errors"] == 0
