"""Shared launch contracts and real scripted DSH SDK framing; no model service."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from skill_rsi.harnesses import ModelBinding, get_driver
from skill_rsi.rollout.harness import launch_spec, normalize_harness


class SharedDriverTests(unittest.TestCase):
    def test_managed_codex_and_claude_keep_native_launch_contract(self):
        from skill_rsi.adapters.claude_code import Adapter as Claude
        from skill_rsi.adapters.codex import Adapter as Codex

        options = {
            "command": "/tool/cli",
            "profile": "project",
            "model": "fixed",
            "args": ["--extra", "value"],
        }
        self.assertEqual(
            Codex().command_line("task", "prior", options),
            [
                "/tool/cli",
                "exec",
                "--profile",
                "project",
                "resume",
                "--json",
                "--skip-git-repo-check",
                "--model",
                "fixed",
                "--extra",
                "value",
                "--",
                "prior",
                "task",
            ],
        )
        self.assertEqual(
            Claude().command_line("task", "prior", options),
            [
                "/tool/cli",
                "--print",
                "--output-format",
                "stream-json",
                "--verbose",
                "--model",
                "fixed",
                "--resume",
                "prior",
                "--extra",
                "value",
                "--",
                "task",
            ],
        )
        for adapter in (Codex(), Claude()):
            driver = get_driver(adapter.name)
            with patch.object(driver, "command_line", return_value=["shared"]) as call:
                self.assertEqual(adapter.command_line("task", None, {}), ["shared"])
                call.assert_called_once_with("task", None, {"command": adapter.command})
            adapter.command = "/custom/native-cli"
            self.assertEqual(adapter.command_line("task", None, {})[0], "/custom/native-cli")


    def test_training_binding_wins_and_keeps_full_gateway_session(self):
        endpoint = "http://gateway:8000/sessions/sample/v1"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("codex", "claude_code"):
                with self.subTest(name=name):
                    argv, env = launch_spec(
                        {"name": name, "args": ["--model", "wrong"]},
                        {"model": "policy"},
                        "sample",
                        root,
                        root,
                        "task",
                        model_base_url=endpoint,
                        model_api_key="session-key",
                    )
                    positions = [i for i, arg in enumerate(argv) if arg == "--model"]
                    self.assertEqual(argv[positions[-1] + 1], "policy")
                    self.assertEqual(env["OPENAI_BASE_URL"], endpoint)
                    self.assertEqual(env["ANTHROPIC_BASE_URL"], endpoint[:-3])
                    self.assertEqual(env["OPENAI_API_KEY"], "session-key")
                    if name == "codex":
                        self.assertIn('model_providers.skill_rsi_capture.base_url="' + endpoint + '"', argv)
                        self.assertIn("model_providers.skill_rsi_capture.requires_openai_auth=false", argv)

    def test_plain_harness_path_does_not_import_memory_or_host_integrations(self):
        code = """from pathlib import Path
import sys
from skill_rsi.rollout.harness import normalize_harness, launch_spec
harness = normalize_harness({'name':'custom','version':'test','command':['native-cli']})
launch_spec(harness, {'model':'policy'}, 'session', Path('.'), Path('.'), 'task', model_base_url='http://gateway/v1')
for name in sys.modules:
    assert not name.startswith(('skill_rsi.runtime', 'skill_rsi.adapters', 'skill_rsi.rollout.interventions'))
"""
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)

    def test_dsh_driver_requires_explicit_binding_and_uses_controller_interpreter(self):
        value = normalize_harness(
            {
                "name": "dsh",
                "version": "fixture",
                "command": "/tool/dsh",
                "driver_python": "/tool/python",
                "args": ["--patch", "/public/extra.json"],
            }
        )
        argv = get_driver("dsh").command_line(
            "task",
            options=value,
            binding=ModelBinding("policy", "http://gateway/sessions/a/v1"),
        )
        self.assertEqual(argv[:4], ["/tool/python", "-m", "skill_rsi.harnesses.dsh", "--command"])
        self.assertEqual(argv[4], "/tool/dsh")
        self.assertEqual(argv[5:-2], ["--native-arg=" + arg for arg in value["args"]])
        self.assertEqual(argv[-2:], ["--", "task"])
        with self.assertRaises(ValueError):
            normalize_harness({"name": "codex", "driver_python": "python"})
        with self.assertRaises(ValueError):
            get_driver("dsh").command_line("task")

    def test_dsh_native_arguments_remain_visible_to_container_path_mapping(self):
        from skill_rsi.rollout.execution import ExecutionSpec, create_executor

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workspace = root / "workspace"
            workspace.mkdir()
            extra = workspace / "extra.json"
            extra.write_text("[]")
            argv = get_driver("dsh").command_line(
                "task",
                options={"args": ["--patch", str(extra)]},
                binding=ModelBinding("policy", "http://gateway/v1"),
            )
            executor = create_executor(
                ExecutionSpec(kind="docker", image="task:test"), workspace=workspace, root=root
            )
            try:
                mapped = executor.map_arguments(argv)
                self.assertIn("--native-arg=/workspace/extra.json", mapped)
                self.assertIn("--native-arg=--patch", mapped)
            finally:
                executor.close()

    def test_dsh_managed_adapter_reuses_shared_transport(self):
        from skill_rsi.adapters.dsh import sdk as managed
        from skill_rsi.harnesses import dsh_sdk

        self.assertIs(managed.SDK, dsh_sdk.SDK)
        self.assertIs(managed.SDKError, dsh_sdk.SDKError)

    def test_scripted_dsh_sdk_uses_task_namespace_and_bound_model_without_extensions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "fixture_dsh.py"
            native.write_text("""import json, os, sys
from pathlib import Path
if '--version' in sys.argv:
    print('fixture-dsh-1')
    raise SystemExit(0)
observed = {'cwd':os.getcwd(), 'base_url':os.environ['DEEPSEEK_BASE_URL'],
            'key':os.environ['DEEPSEEK_API_KEY'], 'home':os.environ['DSH_HOME'], 'argv':sys.argv[1:]}
session = None
for line in sys.stdin:
    row = json.loads(line)
    method = row['method']
    if method == 'initialize':
        observed['initialize'] = row['params']
    if method == 'session/prompt':
        session = row['params']['sessionId']
        observed['prompt'] = row['params']['contentBlocks'][0]['text']
    if method == 'session/wait':
        event = {'type':'turn/end','data':{'reason':{'kind':'completed'}}}
        notice = {'jsonrpc':'2.0','method':'session.event','params':{'sessionId':session,'event':event}}
        print(json.dumps(notice), flush=True)
        Path('native-observed.json').write_text(json.dumps(observed))
    print(json.dumps({'jsonrpc':'2.0','id':row['id'],'result':{}}), flush=True)
    if method == 'shutdown':
        break
""")
            executable = root / "fixture-dsh"
            executable.write_text('#!/bin/sh\nexec "$DSH_FIXTURE_PYTHON" "$DSH_FIXTURE_SCRIPT" "$@"\n')
            executable.chmod(0o755)
            env = {
                **os.environ,
                "DSH_FIXTURE_PYTHON": sys.executable,
                "DSH_FIXTURE_SCRIPT": str(native),
                "OPENAI_BASE_URL": "http://gateway/sessions/only-this/v1",
                "OPENAI_API_KEY": "ephemeral",
                "SKILL_RSI_MODEL": "policy-alias",
                "HOME": str(root / "home"),
                "SKILL_RSI_HARNESS_OUTPUT_DIR": str(root / "control"),
                "NATIVE_COMMAND": str(executable),
            }
            env.pop("SKILL_RSI_INTERVENTION_STATE_DIR", None)
            code = """import os, sys
from skill_rsi.harnesses.dsh import run
result = run('public task', os.environ['NATIVE_COMMAND'], [], timeout=10)
assert result['status']=='completed', result
assert result['returncode']==0, result
assert not any(n.startswith(('skill_rsi.adapters', 'skill_rsi.runtime')) for n in sys.modules)
"""
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=20
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            observed = json.loads((root / "native-observed.json").read_text())
            self.assertEqual(observed["cwd"], str(root.resolve()))
            self.assertEqual(observed["base_url"], env["OPENAI_BASE_URL"])
            self.assertEqual(observed["key"], "ephemeral")
            self.assertEqual(observed["initialize"]["provider"], "deepseek-official")
            self.assertEqual(observed["initialize"]["model"], "policy-alias")
            self.assertEqual(observed["prompt"], "public task")
            self.assertTrue(Path(observed["home"]).is_relative_to(root / "control"))
            patch_file = Path(observed["argv"][-1])
            patches = json.loads(patch_file.read_text())
            self.assertEqual(
                {p["id"] for p in patches},
                {
                    "llm-deepseek",
                    "agent-default-model",
                    "session-title",
                    "session-title-llm",
                    "session-persistence-jsonl",
                    "sdk-jsonrpc-server",
                },
            )
            self.assertFalse((root / ".codex").exists())
            self.assertFalse((root / ".claude").exists())
            argv = get_driver("dsh").command_line(
                "driver entry task",
                options={
                    "command": str(executable),
                    "driver_python": sys.executable,
                    "args": ["--extra", "example"],
                },
                binding=ModelBinding("policy-alias", env["OPENAI_BASE_URL"]),
            )
            launched = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(launched.returncode, 0, launched.stderr)
            repeated = json.loads((root / "native-observed.json").read_text())
            self.assertEqual(repeated["prompt"], "driver entry task")
            self.assertIn("--extra", repeated["argv"])
            self.assertIn("example", repeated["argv"])


if __name__ == "__main__":
    unittest.main()
