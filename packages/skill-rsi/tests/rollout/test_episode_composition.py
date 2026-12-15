"""Task/harness/intervention composition with real callbacks and scripted models."""

import json
import os
import subprocess
import sys
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from skill_rsi.rollout.episode_launch import collect_intervention, prepare_episode_launch
from skill_rsi.rollout.execution import ExecutionSpec, create_executor
from skill_rsi.rollout.harness import normalize_harness

ACTOR = r"""
import json, os, shlex, subprocess
from pathlib import Path
from urllib.request import Request, urlopen
assert 'PRIVATE_VERIFIER_KEY' not in os.environ
assert not Path('private').exists()
settings = json.loads(Path('.claude/settings.local.json').read_text())
text = '\n'.join(('ERROR line 80 ' if n == 80 else 'irrelevant ') + str(n) * 20 for n in range(160))
raw = {'hook_event_name':'PostToolUse', 'session_id':'synthetic-session', 'tool_use_id':'tool-1',
       'tool_name':'Read', 'tool_response':text, 'cwd':str(Path.cwd())}
responses = []
for group in settings['hooks']['PostToolUse']:
    for hook in group['hooks']:
        if 'skill_rsi.adapters.bridge' in hook.get('command', ''):
            response = subprocess.run(shlex.split(hook['command']), input=json.dumps(raw),
                                      text=True, capture_output=True, check=True)
            responses.append(json.loads(response.stdout))
assert len(responses) == 1
updated = responses[0]['hookSpecificOutput']['updatedToolOutput']
assert 'Skill RSI' in updated and len(updated) < len(text)
body = {'model':os.environ['SKILL_RSI_MODEL'], 'messages':[{'role':'user','content':updated}]}
request = Request(os.environ['OPENAI_BASE_URL'].rstrip('/') + '/chat/completions',
                  data=json.dumps(body).encode(), headers={'Content-Type':'application/json',
                  'Authorization':'Bearer ' + os.environ['OPENAI_API_KEY']})
with urlopen(request, timeout=10) as response: document = json.load(response)
if os.environ.get('SKILL_RSI_TRAIN_TARGET') == 'memory_policy':
    # This synthetic host acknowledges only after the projected text was sent
    # to and accepted by its scripted solver endpoint. Real CLI adapters need
    # their own delivery evidence; loading a hook alone is insufficient.
    from skill_rsi.runtime import Runtime
    runtime = Runtime(Path.cwd(), state_dir=os.environ['SKILL_RSI_INTERVENTION_STATE_DIR'])
    for decision in runtime.decisions('claude_code'):
        if decision.proposed_action:
            runtime.record_receipt(decision.operation_key, {'stage':'delivered', 'status':'applied',
                'receipt_ref':{'fixture':'synthetic-cli', 'request':'scripted-solver'},
                'model_input_visibility':'confirmed_in_synthetic_solver_request'})
Path('result.json').write_text(json.dumps({'answer':document['choices'][0]['message']['content']}))
"""


class ModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(
            {
                "path": self.path,
                "body": body,
                "authorization": self.headers.get("Authorization"),
                "operation_key": self.headers.get("X-Skill-RSI-Operation-Key"),
            }
        )
        if self.server.role == "policy":
            event = json.loads(body["messages"][-1]["content"])["event"]
            content = json.dumps(
                {
                    "reason": "model_compacted",
                    "action": {
                        "kind": "replace_tool_result",
                        "target": event["payload"]["target"],
                        "payload": {"text": "[Skill RSI] condensed public tool result"},
                    },
                }
            )
        else:
            content = "ok"
        raw = json.dumps(
            {
                "id": "fixture-response",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def server(test, role):
    result = ThreadingHTTPServer(("0.0.0.0", 0), ModelHandler)
    result.role, result.calls = role, []
    Thread(target=result.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    test.addCleanup(result.server_close)
    test.addCleanup(result.shutdown)
    return result


def component(root):
    path = root / "model-extension"
    path.mkdir()
    manifest = {
        "schema": "skill-rsi.component.v1",
        "component_id": "synthetic-memory",
        "version": "1.0.0",
        "form": "plugin",
        "engine": "model",
        "entrypoint": "prompt.txt",
        "required_capabilities": {"apply": ["replace_tool_result"]},
        "scope": {"hosts": ["claude_code"], "modes": ["apply"]},
        "trigger": {"boundaries": ["tool_result"]},
        "action": {"kind": "replace_tool_result", "writes": ["tool_result.content"]},
        "budget": {"max_decision_ms": 10000, "max_model_tokens": 256, "max_input_bytes": 65536},
        "fallback": "native",
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "prompt.txt").write_text("Condense the public tool result when useful.")
    return path


def intervention_harness(root, workspace, python, *, target="task_agent", solver_url=None):
    (workspace / "actor.py").write_text(ACTOR)
    value = {
        "name": "custom",
        "id": "synthetic-cc",
        "version": "synthetic-host-1",
        "command": [python, str(workspace / "actor.py")],
        "intervention": {
            "kind": "skill_rsi",
            "host": "claude_code",
            "host_command": python,
            "python": python,
            "required_capabilities": ["replace_tool_result"],
            "extensions": [
                {
                    "source": "builtin:tool-result-view",
                    "mode": "apply",
                    "options": {"min_lines": 10, "context_lines": 1},
                }
            ],
        },
    }
    if target == "memory_policy":
        value["intervention"].update(
            train_target=target,
            solver={"base_url": solver_url, "model": "fixed-solver", "api_key_env": "SYNTHETIC_SOLVER_KEY"},
        )
        value["intervention"]["extensions"] = [{"source": str(component(root)), "mode": "apply"}]
    return normalize_harness(value, require_version=True)


class EpisodeCompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.root / "prompt.txt").write_text("Solve the public synthetic task.")

    def test_plain_custom_harness_does_not_bootstrap_or_import_interventions(self):
        actor = self.workspace / "plain.py"
        actor.write_text(
            "import sys\nfrom pathlib import Path\n"
            "assert 'skill_rsi.runtime' not in sys.modules\n"
            "assert not Path('.claude/settings.local.json').exists()\n"
            "Path('result.txt').write_text('ordinary task')\n"
        )
        executor = create_executor(workspace=self.workspace, root=self.root).start()
        self.addCleanup(executor.close)
        harness = {"name": "custom", "command": [sys.executable, str(actor)], "version": "fixture"}
        launch, identity = prepare_episode_launch(
            harness,
            {"model": "task-model"},
            "session",
            self.workspace,
            self.root,
            "task",
            executor=executor,
            timeout=10,
            model_base_url="http://127.0.0.1:1/v1",
            model_api_key="key",
        )
        self.assertIsNone(identity)
        self.assertIsNone(launch.control_dir)
        self.assertEqual(executor.run(launch)["status"], "completed")
        self.assertFalse((self.root / "intervention-control").exists())
        self.assertEqual((self.workspace / "result.txt").read_text(), "ordinary task")

    def _composed(self, *, docker, target):
        fixed = server(self, "solver")
        training = server(self, "policy" if target == "memory_policy" else "solver")
        python = "python" if docker else sys.executable
        fixed_url = f"http://127.0.0.1:{fixed.server_port}/v1"
        harness = intervention_harness(self.root, self.workspace, python, target=target, solver_url=fixed_url)
        spec = (
            ExecutionSpec(kind="docker", image=os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"], network="bridge")
            if docker
            else ExecutionSpec()
        )
        executor = create_executor(spec, workspace=self.workspace, root=self.root).start()
        self.addCleanup(executor.close)
        url = f"http://127.0.0.1:{training.server_port}/sessions/episode-test/v1"
        with patch.dict(
            os.environ, {"SYNTHETIC_SOLVER_KEY": "fixed-only-secret", "PRIVATE_VERIFIER_KEY": "private-key"}
        ):
            launch, identity = prepare_episode_launch(
                harness,
                {"model": "trained-model"},
                "episode-test",
                self.workspace,
                self.root,
                "task",
                executor=executor,
                timeout=30,
                model_base_url=url,
                model_api_key="policy-only-secret",
            )
        self.assertNotIn(b"fixed-only-secret", launch.stdin)
        self.assertNotIn(b"policy-only-secret", launch.stdin)
        execution = executor.run(launch)
        metadata = executor.metadata()
        executor.close()
        self.assertEqual(execution["status"], "completed", (self.root / "stderr.log").read_text())
        receipt = collect_intervention(self.root, identity)
        self.assertTrue(receipt["verified"])
        self.assertEqual(receipt["cleanup_status"], "completed")
        self.assertEqual(json.loads((self.workspace / "result.json").read_text()), {"answer": "ok"})
        self.assertFalse((self.workspace / ".claude").exists())
        self.assertFalse((self.workspace / ".mcp.json").exists())
        self.assertEqual(len(training.calls), 1)
        self.assertEqual(training.calls[0]["path"], "/sessions/episode-test/v1/chat/completions")
        self.assertEqual(training.calls[0]["authorization"], "Bearer policy-only-secret")
        serialized = json.dumps(receipt)
        self.assertNotIn("fixed-only-secret", serialized)
        self.assertNotIn("policy-only-secret", serialized)
        if target == "memory_policy":
            self.assertEqual(len(fixed.calls), 1)
            self.assertEqual(fixed.calls[0]["path"], "/v1/chat/completions")
            self.assertEqual(fixed.calls[0]["authorization"], "Bearer fixed-only-secret")
            self.assertEqual(fixed.calls[0]["body"]["model"], "fixed-solver")
            self.assertEqual(training.calls[0]["body"]["model"], "trained-model")
            self.assertTrue(training.calls[0]["operation_key"])
            self.assertEqual(receipt["model_calls"][0]["status"], "completed")
        else:
            self.assertEqual(fixed.calls, [])
        if docker:
            self.assertNotEqual(
                subprocess.run(
                    ["docker", "inspect", metadata["container_id"]], capture_output=True
                ).returncode,
                0,
            )

    def test_local_static_intervention_uses_task_agent_gateway(self):
        self._composed(docker=False, target="task_agent")

    def test_local_memory_policy_has_separate_fixed_solver_and_training_gateway(self):
        self._composed(docker=False, target="memory_policy")

    @unittest.skipUnless(os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "enable real Docker image")
    def test_docker_static_intervention_and_public_artifact_cleanup(self):
        self._composed(docker=True, target="task_agent")

    @unittest.skipUnless(os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "enable real Docker image")
    def test_docker_memory_policy_keeps_only_policy_calls_on_training_gateway(self):
        self._composed(docker=True, target="memory_policy")


if __name__ == "__main__":
    unittest.main()
