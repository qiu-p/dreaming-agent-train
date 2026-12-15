"""Real Docker + native Mini SWE + OpenEnv + original Librarian; scripted model only.

Opt in with SKILL_RSI_TEST_LIBRARIAN_IMAGE and SKILL_RSI_LIBRARIAN_PYTHON.
This proves pipeline wiring and isolation, not model quality or learning gains.
"""

import importlib.util
import json
import os
import socket
import subprocess
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import ClassVar


class ScriptedEngine(BaseHTTPRequestHandler):
    actor_requests: ClassVar[list] = []
    actor_command_prefix: ClassVar[str] = ""
    actor_tool_name: ClassVar[str] = "bash"

    def log_message(self, *_):
        pass

    def send_json(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_json({"data": [{"id": "synthetic-library-policy"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = body.get("messages", [])
        actor = "Organize the provided documents" in json.dumps(messages)
        second = any(item.get("role") == "tool" for item in messages)
        prompt = [11, 12, 13, 71, 72, 14] if second else [11, 12, 13]
        sampled = [73, 74] if second else [71, 72]
        message = {"role": "assistant", "content": "Ready"}
        if actor:
            type(self).actor_requests.append(body)
            command = (
                "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                if second
                else type(self).actor_command_prefix
                + "python -m skill_rsi.benchmarks.librarian.cli --root . "
                "create --title Facts --source raw_docs/facts.txt"
            )
            message = {
                "role": "assistant",
                "content": "Build the reusable workspace.",
                "tool_calls": [
                    {
                        "id": "finish" if second else "create",
                        "type": "function",
                        "function": {
                            "name": type(self).actor_tool_name,
                            "arguments": json.dumps({"command": command}),
                        },
                    }
                ],
            }
        if actor and second and type(self).actor_tool_name == "shell":
            message = {"role": "assistant", "content": "STOP"}
        temperature = body.get("temperature") or 1
        logps = [
            {
                "token": f"token_id:{token}",
                "logprob": -0.25,
                "top_logprobs": [
                    {"token": "a", "logprob": -0.25},
                    {"token": "b", "logprob": -0.25 - 2 / temperature},
                ],
            }
            for token in sampled
        ]
        self.send_json(
            {
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": "synthetic-library-policy",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                        "token_ids": sampled,
                        "logprobs": {"content": logps},
                    }
                ],
                "prompt_token_ids": prompt,
                "usage": {
                    "prompt_tokens": len(prompt),
                    "completion_tokens": 2,
                    "total_tokens": len(prompt) + 2,
                },
            }
        )


class LibrarianDockerWorkflow:
    def assert_workflow(self, image, harness=None, command_prefix="", *, tool_name="bash", calls=2):
        from openenv.core.harness.capture.runner import CaptureServer
        from skill_rsi.evidence.io import read_json, write_json
        from skill_rsi.rollout.collect import collect
        from skill_rsi.rollout.export import export_batch

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = {
            "library": {
                "corpus_id": "public-corpus-v1",
                "documents": [{"path": "facts.txt", "content": "Capital: Paris\n"}],
                "questions": [{"question": "Capital", "answer": "Paris"}],
                "evaluation": {"mode": "smoke"},
                "executor": {"mode": "extractive"},
            }
        }
        write_json(root / "source.json", source)
        runtime = os.environ["SKILL_RSI_LIBRARIAN_PYTHON"]
        subprocess.run(
            [
                runtime,
                "-m",
                "skill_rsi.benchmarks.librarian.prepare",
                "--source",
                str(root / "source.json"),
                "--output",
                str(root / "bundle"),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        engine = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedEngine)
        ScriptedEngine.actor_requests = []
        ScriptedEngine.actor_command_prefix = command_prefix
        ScriptedEngine.actor_tool_name = tool_name
        Thread(target=engine.serve_forever, daemon=True).start()
        self.addCleanup(engine.server_close)
        self.addCleanup(engine.shutdown)
        with socket.socket() as connection:
            connection.bind(("127.0.0.1", 0))
            port = connection.getsockname()[1]
        proxy = CaptureServer(llm_url="", model="synthetic-library-policy", port=port)
        proxy.start()
        self.addCleanup(proxy.stop)
        config = {
            "proxy_url": f"http://127.0.0.1:{port}",
            "llm_url": f"http://127.0.0.1:{engine.server_port}",
            "model": "synthetic-library-policy",
            "policy_version": "scripted-fixture-v1",
            "purpose": "train",
            "benchmark": {
                "kind": "librarian",
                "manifest": "bundle/tasks.json",
                "private_manifest": "bundle/private/tasks.json",
                "grader_python": runtime,
                "image": image,
                "network": "bridge",
            },
            "harnesses": [
                harness or {
                    "name": "custom",
                    "id": "mini-swe",
                    "version": "mini-swe-agent@2.2.8",
                    "command": [
                        "/opt/librarian-harness/bin/python",
                        "-m",
                        "skill_rsi.rollout.runners.mini_swe",
                    ],
                    "args": ["--step-limit", "3"],
                }
            ],
            "output": "batch",
            "group_size": 2,
            "concurrency": 2,
            "max_model_calls": 3,
            "timeout_seconds": 120,
        }
        write_json(root / "rollout.json", config)
        result = collect(root / "rollout.json")
        batch = read_json(root / "batch/batch.json")
        attempt = Path(batch["attempts"][0]["path"])
        receipt = read_json(attempt / "receipt.json")
        self.assertEqual(result["completed_rollouts"], 2, receipt)
        self.assertEqual(result["trainable_rollouts"], 2, receipt)
        self.assertEqual(receipt["reward"], 1)
        self.assertEqual(len(ScriptedEngine.actor_requests), 2 * calls)
        for request in ScriptedEngine.actor_requests:
            if any(item.get("role") == "tool" for item in request["messages"]):
                self.assertIn("cluster_0001", json.dumps(request))
            else:
                first = json.dumps(request)
                self.assertNotIn("Paris", first)
                self.assertNotIn("Capital", first)
                self.assertNotIn("private", first)
        state = read_json(attempt / "artifacts/state.json")
        self.assertEqual(len(state["files"]), 1)
        self.assertEqual(export_batch(root / "batch", root / "export")["rollouts"], 2)
        for row in batch["attempts"]:
            environment = read_json(Path(row["path"]) / "environment.json")
            self.assertNotEqual(
                subprocess.run(
                    ["docker", "inspect", environment["container_id"]],
                    capture_output=True,
                    check=False,
                ).returncode,
                0,
            )

        return {"batch": batch, "attempt": attempt, "receipt": receipt}


@unittest.skipUnless(
    os.environ.get("SKILL_RSI_TEST_LIBRARIAN_IMAGE")
    and os.environ.get("SKILL_RSI_LIBRARIAN_PYTHON")
    and importlib.util.find_spec("openenv"),
    "requires opt-in Docker image and isolated grader",
)
class LibrarianDockerTests(LibrarianDockerWorkflow, unittest.TestCase):
    def test_capture_native_builder_original_reward_and_cleanup(self):
        self.assert_workflow(os.environ["SKILL_RSI_TEST_LIBRARIAN_IMAGE"])


if __name__ == "__main__":
    unittest.main()
