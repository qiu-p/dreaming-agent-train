"""Actual OpenEnv HTTP proxy + synthetic engine + subprocess harness + verifier."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from skill_rsi.evidence.io import read_json, write_json
from skill_rsi.rollout.collect import collect
from skill_rsi.rollout.export import export_batch, load_training_trace
from skill_rsi.rollout.proxy import CaptureClient, serve
from skill_rsi.rollout.contract import training_sequences, training_trace


class Engine(BaseHTTPRequestHandler):
    mode = "ok"
    last_stream = None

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
        self.send_json({"data": [{"id": "synthetic-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if Engine.mode == "anthropic":
            content = [{"type": "text", "text": "a  b\n"}]
            if body.get("tool_choice", {}).get("name") == "report_ok":
                content = [{"type": "tool_use", "id": "tool_probe", "name": "report_ok",
                            "input": {"value": "ok"}}]
            self.send_json({"id": "msg_test", "type": "message", "role": "assistant",
                            "model": body["model"], "content": content, "stop_reason": "end_turn",
                            "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 2}})
            return
        messages = body.get("messages", [])
        Engine.last_stream = body.get("stream")
        prompt = [11, 12, 13] if len(messages) <= 1 else [11, 12, 13, 71, 72, 14]
        sampled = [71, 72]
        if messages and str(messages[0].get("content", "")).startswith('{"test_tokens":'):
            special = json.loads(messages[0]["content"])["test_tokens"]
            prompt, sampled = special["prompt"], special["sampled"]
        if any(message.get("content") == "a b\n" for message in messages):
            prompt = [21, 22, 23, 24, 25, 26]
        temperature = body.get("temperature") or 1
        if Engine.mode == "raw":
            temperature = 1
        logps = [{"token": f"token_id:{token}", "logprob": -0.25,
                  "top_logprobs": [{"token": "a", "logprob": -0.25},
                                   {"token": "b", "logprob": -0.25 - 2 / temperature}]}
                 for token in sampled]
        if (Engine.mode == "misaligned" or (Engine.mode == "bad-first" and len(messages) == 1)) and "synthetic task" in json.dumps(messages):
            logps.pop()
        choice = {"index": 0, "message": {"role": "assistant", "content": "a  b\n"},
                  "finish_reason": "stop", "token_ids": sampled, "logprobs": {"content": logps}}
        value = {"id": "test-completion", "object": "chat.completion", "model": "synthetic-model",
                 "choices": [choice], "prompt_token_ids": prompt,
                 "usage": {"prompt_tokens": len(prompt), "completion_tokens": 2, "total_tokens": len(prompt) + 2}}
        if Engine.mode in {"text", "logprobs"}:
            value.pop("prompt_token_ids")
            choice.pop("token_ids")
            if Engine.mode == "text":
                choice.pop("logprobs")
        self.send_json(value)


@unittest.skipUnless(importlib.util.find_spec("openenv"), "install .[rollout] for real proxy integration")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        from openenv.core.harness.capture.runner import CaptureServer
        Engine.mode = "ok"
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        Thread(target=lambda: self.engine.serve_forever(poll_interval=0.05), daemon=True).start()
        self.addCleanup(self.engine.server_close)
        self.addCleanup(self.engine.shutdown)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.proxy = CaptureServer(llm_url="", model="synthetic-model", port=port)
        self.proxy.start()
        self.addCleanup(self.proxy.stop)
        public = self.root / "public"
        public.mkdir()
        (public / "source.txt").write_text("public input")
        write_json(self.root / "tasks.json", [{"id": "task", "instruction": "Do the synthetic task",
                                               "public_dir": "public"}])
        verifier = self.root / "verify.py"
        verifier.write_text('import json, sys\nfrom pathlib import Path\n'
                            'task = json.load(sys.stdin)\n'
                            'assert Path(task["workspace"], "result.txt").is_file()\n'
                            'print(json.dumps({"reward": 0.75}))\n')
        self.config = {"proxy_url": f"http://127.0.0.1:{port}",
                       "llm_url": f"http://127.0.0.1:{self.engine.server_port}",
                       "model": "synthetic-model", "policy_version": "synthetic-checkpoint-1",
                       "tasks": "tasks.json", "output": "batch", "group_size": 2, "concurrency": 2,
                       "require_call_audit": True,
                       "harnesses": [self.harness("messages"), self.harness("responses")],
                       "verifier": {"argv": [sys.executable, str(verifier)]}}

    def harness(self, dialect, mode="ok"):
        return {"name": "custom", "id": dialect, "version": "synthetic-v1",
                "command": [sys.executable, str(Path(__file__).with_name("mock_harness.py")), dialect, mode]}

    def run_batch(self):
        path = self.root / "config.json"
        write_json(path, self.config)
        return collect(path)

    def serve_args(self):
        return SimpleNamespace(llm_url=self.config["llm_url"], model="synthetic-model",
                               provider="openai", auth_header=None, bind="127.0.0.1",
                               port=8100, max_output_tokens=8192, api_key_env=None, admin_key_env=None)

    def test_serve_live_probe_and_management_auth(self):
        from fastapi.testclient import TestClient
        args = self.serve_args()
        args.bind = "0.0.0.0"
        args.admin_key_env = "RSI_TEST_CAPTURE_ADMIN"

        def inspect_app(app, **kwargs):
            self.assertEqual(kwargs["host"], "0.0.0.0")
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").json()["capture_level"], "tokens")
                self.assertEqual(client.post("/sessions", json={}).status_code, 401)
                response = client.post("/sessions", json={"session_id": "serve-test", "purpose": "train"},
                                       headers={"Authorization": "Bearer synthetic-admin"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["rollout_type"], "train")

        with patch.dict(os.environ, {"RSI_TEST_CAPTURE_ADMIN": "synthetic-admin",
                                     "OPENENV_ALLOW_RAW_LOGPROBS": "0"}), \
                patch("uvicorn.run", side_effect=inspect_app) as run:
            self.assertEqual(serve(args), {"status": "stopped"})
            run.assert_called_once()

    def test_serve_refuses_unprotected_binding_and_raw_bypass(self):
        args = self.serve_args()
        args.bind = "0.0.0.0"
        with patch.dict(os.environ, {"OPENENV_CAPTURE_ADMIN_KEY": "", "OPENENV_ALLOW_RAW_LOGPROBS": "0"}):
            with self.assertRaisesRegex(ValueError, "admin key"):
                serve(args)
        args.bind = "127.0.0.1"
        with patch.dict(os.environ, {"OPENENV_ALLOW_RAW_LOGPROBS": "true"}):
            with self.assertRaisesRegex(ValueError, "RAW_LOGPROBS"):
                serve(args)

    def test_native_anthropic_endpoint_is_evaluation_only(self):
        Engine.mode = "anthropic"
        self.config.update(provider="anthropic", purpose="auto", harnesses=[self.harness("messages")])
        result = self.run_batch()
        self.assertEqual((result["completed_rollouts"], result["trainable_rollouts"]), (2, 0))
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        receipt = read_json(Path(first["path"], "receipt.json"))
        self.assertEqual(receipt["capture_level"], "text")
        self.assertEqual(receipt["reward"], 0.75)
        self.assertEqual(export_batch(self.root / "batch", self.root / "dataset")["rollouts"], 0)

    def test_actual_proxy_four_dialects_grouped_rollouts_and_typed_export(self):
        self.config["harnesses"] += [self.harness("chat"), self.harness("google")]
        result = self.run_batch()
        self.assertEqual(result["trainable_rollouts"], 8)
        report = export_batch(self.root / "batch", self.root / "dataset")
        self.assertEqual((report["groups"], report["rollouts"]), (4, 8))
        rows = [json.loads(line) for line in (self.root / "dataset/rollouts.jsonl").read_text().splitlines()]
        self.assertEqual({row["reward"] for row in rows}, {0.75})
        for item in read_json(self.root / "batch/batch.json")["attempts"]:
            trace = load_training_trace(item["path"])
            self.assertEqual(len(trace.turns), 2)
            self.assertEqual(trace.turns[0].completion_token_ids, [71, 72])
            self.assertEqual(trace.turns[1].prompt_token_ids, [11, 12, 13, 71, 72, 14])
            self.assertTrue(Path(item["path"], "artifacts/result.txt").is_file())
            sequences = read_json(Path(item["path"], "training-sequences.json"))
            self.assertEqual(len(sequences), 1)
            self.assertEqual(sum(sequences[0]["loss_mask"]), 4)
        self.assertEqual(self.proxy.registry.list_ids(), [])

    def test_harness_failure_preserves_partial_capture_and_null_reward(self):
        self.config["harnesses"] = [self.harness("responses", "fail")]
        result = self.run_batch()
        self.assertEqual(result["trainable_rollouts"], 0)
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        receipt = read_json(Path(first["path"]) / "receipt.json")
        self.assertIsNone(receipt["reward"])
        self.assertTrue(Path(first["path"], "capture.json").is_file())
        self.assertEqual(export_batch(self.root / "batch", self.root / "dataset")["rollouts"], 0)

    def test_harness_whitespace_rewrite_keeps_original_sample_and_next_prompt(self):
        self.config["harnesses"] = [self.harness("responses", "rewrite")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 2)
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        trace = load_training_trace(first["path"])
        self.assertEqual(trace.turns[0].completion_token_ids, [71, 72])
        self.assertEqual(trace.turns[1].prompt_token_ids, [21, 22, 23, 24, 25, 26])
        self.assertEqual(trace.turns[0].response["choices"][0]["message"]["content"], "a  b\n")

    def test_text_only_engine_cannot_enter_training(self):
        Engine.mode = "text"
        self.config["harnesses"] = [self.harness("responses")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 0)
        self.assertEqual(export_batch(self.root / "batch", self.root / "dataset")["rollouts"], 0)

    def test_auto_mode_preserves_eval_rollouts_below_tokens_level(self):
        self.config.update(purpose="auto", harnesses=[self.harness("responses")])
        for level in ("text", "logprobs"):
            with self.subTest(level=level):
                Engine.mode = level
                self.proxy.app.state.upstreams._by_engine.clear()
                self.config["output"] = "batch-" + level
                result = self.run_batch()
                self.assertEqual(result["completed_rollouts"], 2)
                self.assertEqual(result["trainable_rollouts"], 0)
                batch = read_json(self.root / self.config["output"] / "batch.json")
                for item in batch["attempts"]:
                    receipt = read_json(Path(item["path"], "receipt.json"))
                    self.assertEqual(receipt["rollout_type"], "eval")
                    self.assertEqual(receipt["capture_level"], level)
                    self.assertEqual(receipt["reward"], 0.75)
                    self.assertFalse(Path(item["path"], "training-trace.json").exists())

    def test_bad_turn_remains_context_and_good_turn_remains_trainable(self):
        Engine.mode = "bad-first"
        self.config["harnesses"] = [self.harness("responses")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 2)
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        trace = load_training_trace(first["path"])
        self.assertEqual(len(trace.turns), 1)
        self.assertEqual(trace.turns[0].prompt_token_ids, [11, 12, 13, 71, 72, 14])
        sequences = read_json(Path(first["path"], "training-sequences.json"))
        self.assertEqual(sequences[0]["loss_mask"], [0, 0, 0, 0, 0, 0, 1, 1])
        self.assertEqual(sequences[0]["logprobs"][:6], [0.0] * 6)

    def test_raw_logprobs_probe_demotes_engine_to_eval(self):
        Engine.mode = "raw"
        self.config.update(purpose="auto", harnesses=[self.harness("responses")])
        self.assertEqual(self.run_batch()["trainable_rollouts"], 0)
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        self.assertEqual(read_json(Path(first["path"], "receipt.json"))["capture_level"], "logprobs")

    def proxy_session(self, session_id, max_calls=16):
        client = CaptureClient(self.config["proxy_url"])
        policy = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        client.create(session_id, {**self.config, "sampling": policy, "max_model_calls": max_calls}, {})
        return client, policy

    def model_call(self, session_id, prompt, sampled, *, stream=False):
        from urllib.request import Request, urlopen
        body = {"model": "synthetic-model", "stream": stream,
                "messages": [{"role": "user", "content": json.dumps({"test_tokens": {
                    "prompt": prompt, "sampled": sampled}})}]}
        request = Request(self.config["proxy_url"] + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Authorization": "Bearer " + session_id, "Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return response.headers.get("Content-Type"), response.read()

    def test_exact_prefix_graph_retry_subagent_and_compacted_roots(self):
        client, policy = self.proxy_session("graph-test")
        for prompt, sampled in [([10], [20]), ([10, 20, 30], [40]), ([10, 20, 30], [50]),
                                ([10, 20, 30, 50, 60], [70]), ([100, 101], [102]), ([200], [201])]:
            self.model_call("graph-test", prompt, sampled)
        document, entries, _ = client.capture("graph-test")
        self.assertEqual(document["stats"]["n_discarded"], 1)
        self.assertEqual(document["stats"]["n_roots"], 3)
        self.assertEqual(len(training_sequences(document)), 3)
        trace = training_trace(document, entries, model="synthetic-model", sampling=policy)
        self.assertEqual(len(trace["turns"]), 5)
        self.assertNotIn([40], [turn["completion_token_ids"] for turn in trace["turns"]])

    def test_budget_stop_is_not_recorded_and_streaming_is_replayed(self):
        client, _ = self.proxy_session("budget-test", max_calls=1)
        content_type, body = self.model_call("budget-test", [1], [2], stream=True)
        self.assertIn("text/event-stream", content_type)
        self.assertIn(b"data:", body)
        self.assertIs(Engine.last_stream, False)
        self.model_call("budget-test", [1, 2, 3], [4], stream=True)
        document, _, _ = client.capture("budget-test")
        self.assertEqual(document["stats"]["n_turns"], 1)
        self.assertEqual(document["budget_stop_count"], 1)

    def test_admin_key_and_registered_session_are_separate(self):
        from fastapi.testclient import TestClient
        from openenv.core.harness.capture.server import create_app
        with TestClient(create_app(admin_key="synthetic-admin")) as client:
            self.assertEqual(client.post("/sessions", json={}).status_code, 401)
            response = client.post("/sessions", json={}, headers={"Authorization": "Bearer synthetic-admin"})
            session_id = response.json()["session_id"]
            self.assertEqual(client.get("/sessions", headers={"Authorization": "Bearer " + session_id}).status_code, 401)
            self.assertEqual(client.post("/v1/chat/completions", json={},
                                         headers={"Authorization": "Bearer unknown"}).status_code, 401)

    def test_probability_misalignment_preserves_untrainable_capture(self):
        Engine.mode = "misaligned"
        self.config["harnesses"] = [self.harness("messages")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 0)
        for item in read_json(self.root / "batch/batch.json")["attempts"]:
            self.assertTrue(Path(item["path"], "capture.json").is_file())

    def test_call_audit_failure_rejects_capture(self):
        self.config["harnesses"] = [self.harness("responses", "bad-audit")]
        self.assertEqual(self.run_batch()["trainable_rollouts"], 0)

    def test_tampering_rejects_the_entire_group(self):
        self.config["harnesses"] = [self.harness("responses")]
        self.run_batch()
        first = read_json(self.root / "batch/batch.json")["attempts"][0]
        Path(first["path"], "training-trace.json").write_text("{}")
        report = export_batch(self.root / "batch", self.root / "dataset")
        self.assertEqual(report["rollouts"], 0)
        self.assertGreaterEqual(report["rejections"], 2)


if __name__ == "__main__":
    unittest.main()
