"""CPU contract tests for the shared, image-local task tool boundary."""

import asyncio
import json
import sys

import pytest
from skill_rsi.benchmarks.librarian.browsecomp import read_split
from skill_rsi.benchmarks.librarian.tools import LibrarianTools
from skill_rsi.rollout.compaction import compact, normalize_compaction
from skill_rsi.rollout.harness import normalize_harness
from skill_rsi.rollout.tools import ToolSession, fingerprint


def test_builder_surface_rejects_private_and_unstructured_calls(tmp_path):
    tools = LibrarianTools(tmp_path)
    spec = tools.manifest()
    assert [schema["function"]["name"] for schema in spec["tools"]] == [
        "list",
        "read",
        "create",
        "merge",
        "delete",
        "finish",
    ]
    for name, args in [
        ("grade", {}),
        ("snapshot", {}),
        ("shell", {}),
        ("read", {"path": "x", "num_lines": 101}),
        ("create", {"label": "x", "sources": [], "text": "x"}),
        ("finish", {"answer": "x"}),
        ("list", {"operation": "snapshot"}),
        ("delete", {"paths": ["xx"]}),
    ]:
        assert tools.call(name, args).status == "error"
    assert tools.call("finish", {}).text == "Workspace submitted."


def test_worker_checks_image_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS", "librarian")
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS_SHA256", fingerprint(LibrarianTools.manifest()))

    async def run():
        async with ToolSession(tmp_path, python=sys.executable) as worker:
            assert worker.schemas == LibrarianTools.manifest()["tools"]
            assert (await worker.call("finish", {}, 5)).status == "ok"
            assert (await worker.call("grade", {}, 5)).status == "error"
        assert worker.process.returncode == 0

    asyncio.run(run())
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS_SHA256", "other")
    with pytest.raises(RuntimeError, match="differs"):
        asyncio.run(run())


def test_compaction_retains_complete_last_turn(monkeypatch):
    messages = [{"role": "user", "content": "Build."}]
    for turn in range(2):
        messages.extend(
            [
                {"role": "assistant", "tool_calls": [{"id": str(turn)}]},
                {"role": "tool", "tool_call_id": str(turn), "content": "ok"},
            ]
        )
    original = list(messages)
    config = normalize_compaction({"base_url": "http://fixed/v1", "model": "frozen"})
    calls = []
    monkeypatch.setattr(
        "skill_rsi.rollout.compaction.summarize", lambda cfg, history: calls.append(history) or "old results"
    )
    assert asyncio.run(compact(messages, 6000, config)) is None
    assert asyncio.run(compact(messages, 6001, config)) == "old results"
    assert messages[0] == original[0] and messages[-2:] == original[-2:]
    assert calls == [original[1:3]]
    assert asyncio.run(compact(messages, 6001, None)) is None
    for url in ("http://a/sessions/x/v1", "http://a?key=d", "https://k:p@a"):
        with pytest.raises(ValueError):
            normalize_compaction({"base_url": url, "model": "frozen"})
    with pytest.raises(ValueError, match="task_tools"):
        normalize_harness({"name": "custom", "command": ["run"], "version": "1", "task_tools": True})


def make_split(root, qid="1"):
    public = root / "agent_data" / qid
    private = root / "privileged_data" / qid
    public.mkdir(parents=True)
    private.mkdir(parents=True)
    (public / "facts.txt").write_text("Capital: Paris\n")
    (private / "answer.txt").write_text("Paris")
    (private / "query.txt").write_text("Capital")
    row = {
        "question_id": qid,
        "agent_query_dir": str(public),
        "privileged_query_dir": str(private),
        "files": [{"relative_path": "facts.txt"}],
    }
    (root / "index.jsonl").write_text(json.dumps(row) + "\n")
    return row


SETTINGS = {"executor": {"mode": "extractive"}, "evaluation": {"mode": "smoke"}}


@pytest.mark.parametrize("name", ["pi", "react"])
def test_docker_launch_binds_only_the_frozen_tools(name, tmp_path, monkeypatch):
    from skill_rsi.rollout.episode_launch import prepare_episode_launch
    from skill_rsi.rollout.execution import ExecutionSpec, create_executor

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("PRIVATE_GRADER_SECRET", "never-inherit")
    execution = ExecutionSpec(kind="docker", image="task:v1", network="bridge", user="1000:1000")
    command = ["/usr/local/bin/python" if name == "pi" else "/opt/react/bin/python", f"/opt/{name}/runner.py"]
    harness = normalize_harness(
        {
            "name": "custom",
            "id": name,
            "version": "test",
            "command": command,
            "args": ["--max-steps", "32", "--max-tokens", "1024"],
            "task_tools": True,
            "runtime": {
                "image": f"{name}:v1",
                "source_path": f"/opt/{name}",
                "mount_path": f"/opt/{name}",
                "mode": "volume",
                "pull_policy": "never",
            },
            "compaction": {"model": "writer", "base_url": "http://localhost:8101/v1"},
        }
    )
    executor = create_executor(execution, workspace=workspace, root=tmp_path, runtime=harness["runtime"])
    config = {"model": "policy", "execution": execution.to_dict()}
    spec = {"manifest": LibrarianTools.manifest(), "base_url": "http://127.0.0.1:8101/v1"}
    endpoint = "http://127.0.0.1:8888/sessions/test/v1"

    def launch(tools):
        return prepare_episode_launch(
            harness,
            config,
            "session",
            workspace,
            tmp_path,
            "Build.",
            executor=executor,
            timeout=180,
            task_tools=tools,
            model_base_url=endpoint,
            model_api_key="session-key",
            rollout_seed=42,
        )

    plan, identity = launch(spec)
    assert plan.argv == command + harness["args"] and identity is None
    env = {k: executor._path(executor._url(v)) for k, v in executor._environment(plan.env).items()}
    assert env["SKILL_RSI_WORKSPACE"] == "/workspace"
    assert env["SKILL_RSI_TASK_TOOLS_SHA256"] == fingerprint(spec["manifest"])
    assert env["SKILL_RSI_ROLLOUT_SEED"] == "42"
    assert (
        env["SKILL_RSI_TOOL_BASE_URL"]
        == env["SKILL_RSI_COMPACTION_BASE_URL"]
        == "http://host.docker.internal:8101/v1"
    )
    assert env["OPENAI_BASE_URL"] == endpoint.replace("127.0.0.1", "host.docker.internal")
    assert env["OPENAI_API_KEY"] == "session-key" and "PRIVATE_GRADER_SECRET" not in env
    with pytest.raises(ValueError, match="disagree"):
        launch(None)
    with pytest.raises(ValueError, match="Gateway"):
        launch({**spec, "base_url": endpoint})
    config["execution"]["pass_env"] = ["PRIVATE_GRADER_SECRET"]
    with pytest.raises(ValueError, match="isolated Docker"):
        launch(spec)
    config["execution"] = {"kind": "local"}
    with pytest.raises(ValueError, match="isolated Docker"):
        launch(spec)


def test_index_paths_and_identity_are_verified(tmp_path):
    row = make_split(tmp_path)
    record = read_split(tmp_path, SETTINGS)["1"]
    assert record["interface"] == "tools"
    assert record["questions"] == [{"question": "Capital", "answer": "Paris"}]
    assert record["documents"] == [{"path": "facts.txt", "content": "Capital: Paris\n"}]
    with pytest.raises(ValueError, match="Invalid private") as error:
        read_split(tmp_path, {**SETTINGS, "evaluation": {"mode": "bad"}})
    assert "Paris" not in str(error.value) and "Capital" not in str(error.value)
    index = tmp_path / "index.jsonl"
    index.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        read_split(tmp_path, SETTINGS)
    row["files"] = [{"relative_path": "../../privileged_data/1/query.txt"}]
    index.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        read_split(tmp_path, SETTINGS)


def test_frozen_docker_tools_grade_only_submitted_workspace(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    pytest.importorskip("environments.synthetic_fs.workspace")
    from skill_rsi.benchmarks.librarian.browsecomp import convert
    from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite

    make_split(tmp_path / "train", "123")
    make_split(tmp_path / "heldout", "456")
    output = tmp_path / "inputs"
    with pytest.raises(ValueError, match="overlap"):
        convert(tmp_path / "train", tmp_path / "train", output, SETTINGS)
    assert not output.exists()
    convert(tmp_path / "train", tmp_path / "heldout", output, SETTINGS)
    definition = {
        "kind": "librarian",
        "manifest": "train/tasks.json",
        "private_manifest": "train/private/tasks.json",
        "image": "task:v1",
    }
    with pytest.raises(ValueError, match="Docker"):
        freeze_suite(definition, output, tmp_path / "invalid", execution={"kind": "local"})
    manifest = freeze_suite(definition, output, tmp_path / "suite")
    suite = load_frozen_suite(manifest)
    (task,) = suite.tasks()
    row = suite.task_record(task.id)
    assert "Capital" not in json.dumps(row)
    assert "python -m" not in task.instruction
    workspace = tmp_path / "replica"
    assert suite.prepare(task, workspace).kind == "docker"
    assert not (workspace / "private").exists()
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS", "librarian")
    monkeypatch.setenv("SKILL_RSI_TASK_TOOLS_SHA256", fingerprint(row["task_tools"]["manifest"]))

    async def attempt():
        async with ToolSession(workspace, python=sys.executable) as worker:
            assert "facts.txt" in (await worker.call("list", {}, 60)).text
            assert "Paris" in (await worker.call("read", {"path": "raw_docs/facts.txt"}, 60)).text
            created = await worker.call("create", {"label": "places", "sources": ["raw_docs/facts.txt"]}, 60)
            assert created.status == "ok", created
            assert (await worker.call("finish", {}, 5)).status == "ok"

    asyncio.run(attempt())
    assert suite.evaluate(task, workspace, {}, root=tmp_path / "score")["reward"] == 1
    monkeypatch.setattr(LibrarianTools, "manifest", lambda: {"version": "2"})
    with pytest.raises(ValueError, match="changed since freezing"):
        load_frozen_suite(manifest)


def test_indexed_suite_loads_and_checks_only_the_selected_corpus(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    pytest.importorskip("environments.synthetic_fs.workspace")
    import random
    from pathlib import Path

    from skill_rsi.benchmarks.librarian.browsecomp import convert
    from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite

    training = tmp_path / "train"
    keys = ["91", "1", "27"]
    rows = [make_split(training, key) for key in keys]
    (training / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    make_split(tmp_path / "eval", "85")
    bundle = tmp_path / "inputs"
    convert(training, tmp_path / "eval", bundle, SETTINGS)
    random.Random(42).shuffle(keys)
    assert json.loads((bundle / "order.json").read_text()) == keys
    manifest = freeze_suite(
        {
            "kind": "librarian",
            "manifest": "train/tasks.json",
            "private_manifest": "train/private/tasks.json",
            "image": "task:v1",
        },
        bundle,
        tmp_path / "suite",
    )
    folder = bundle / "train/private/records"
    assert "Capital" not in (bundle / "train/private/tasks.json").read_text()
    assert "Capital" not in manifest.read_text()
    accessed = []
    original = Path.read_bytes

    def track(path):
        if path.parent == folder:
            accessed.append(path.name)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", track)
    suite = load_frozen_suite(manifest)
    assert not accessed
    task = next(task for task in suite.tasks() if task.id == "27")
    suite.prepare(task, tmp_path / "workspace")
    assert accessed == ["27.json"]
    (folder / "27.json").write_text("{}")
    with pytest.raises(ValueError, match="record changed"):
        suite.prepare(task, tmp_path / "other")
    with pytest.raises(ValueError, match="record changed"):
        suite.evaluate(task, tmp_path / "workspace", {}, root=tmp_path / "grade")
