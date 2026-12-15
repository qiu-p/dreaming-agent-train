"""Opt-in memory policy inference, real HTTP routing and transactional races."""

import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from skill_rsi.components.manifest import artifact_digest, validate_manifest
from skill_rsi.runtime import Runtime, RuntimeEvent


class Host:
    def __init__(self):
        self.actions = []

    def capabilities(self, session=None):
        return {
            "host": "codex",
            "host_version": "fixture",
            "adapter_version": "1",
            "capabilities": ["append_context"],
            "boundaries": ["before_action"],
            "nodes": {"before_action": ["append_context"]},
            "reload_boundary": "any_event",
        }

    def deliver(self, action, key):
        self.actions.append((action, key))
        return {"stage": "delivered", "status": "success", "operation_key": key}


class ModelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        (self.project / "private-not-visible.txt").write_text("secret file content")
        self.runtime = Runtime(self.project, state_dir=self.root / "state")
        self.host = Host()
        self.started, self.release = Event(), Event()
        self.release.set()
        self.calls = []
        self.result = {
            "reason": "Keep the relevant context",
            "action": {
                "kind": "append_context",
                "target": "context.memory",
                "payload": {"text": "public memory"},
            },
            "state": {"count": 1},
        }
        self.finish_reason = "stop"
        self.response_status = 200
        self.response_metadata = {}
        owner = self

        class Engine(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.calls.append(
                    {
                        "path": self.path,
                        "body": body,
                        "authorization": self.headers.get("Authorization"),
                        "operation_key": self.headers.get("X-Skill-RSI-Operation-Key"),
                    }
                )
                owner.started.set()
                owner.release.wait(timeout=4)
                payload = json.dumps(
                    {
                        "id": "fixture-response",
                        "choices": [
                            {
                                "finish_reason": owner.finish_reason,
                                "message": {"role": "assistant", "content": json.dumps(owner.result)},
                                **owner.response_metadata,
                            }
                        ],
                    }
                ).encode()
                self.send_response(owner.response_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        self.thread = Thread(target=self.engine.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.engine.server_close)
        self.addCleanup(self.engine.shutdown)
        self.env = patch.dict(
            os.environ,
            {
                "SKILL_RSI_POLICY_BASE_URL": f"http://127.0.0.1:{self.engine.server_port}/sessions/policy/v1",
                "SKILL_RSI_POLICY_API_KEY": "policy-session-key",
                "SKILL_RSI_POLICY_MODEL": "memory-policy",
                "OPENAI_API_KEY": "solver-key-must-not-be-used",
                "PRIVATE_GRADER_KEY": "hidden-grader-key",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.component = self.component_source()
        self.installed = self.runtime.registry.install(self.component)
        self.runtime.enable("codex", "memory", "1", mode="apply", capabilities=self.host.capabilities())

    def component_source(self, *, name="memory", engine="model", budget=None):
        path = self.root / name
        path.mkdir()
        entrypoint = "prompt.md" if engine == "model" else "SKILL.md"
        (path / entrypoint).write_text("Use only the current public event to select useful memory.")
        manifest = {
            "schema": "skill-rsi.component.v1",
            "component_id": name,
            "version": "1",
            "form": "middleware" if engine == "model" else "skill",
            "engine": engine,
            "entrypoint": entrypoint,
            "scope": {"hosts": ["codex"], "modes": ["apply", "shadow"]},
            "trigger": {"boundaries": ["before_action"]},
            "required_capabilities": [],
            "action": {"kind": "append_context", "target": "context." + name, "writes": [name]},
            "state_version": "v1",
            "budget": budget
            if budget is not None
            else {
                "max_decision_ms": 3000,
                "max_model_tokens": 128,
            },
            "fallback": "native",
        }
        (path / "manifest.json").write_text(json.dumps(manifest))
        return path

    def event(self, event_id="e1", boundary="before_action"):
        return RuntimeEvent(
            "codex",
            event_id,
            boundary,
            "session-1",
            {"text": "public tool result"},
            input_version="input-v1",
            run_id="episode-1",
        )

    def test_real_http_exact_session_route_and_idempotent_delivery(self):
        decisions = self.runtime.dispatch(self.event(), self.host)
        self.assertEqual(len(decisions), 1)
        decision = decisions[0]
        self.assertEqual(decision.stage, "delivered")
        self.assertEqual(decision.costs["model_call"]["status"], "completed")
        self.assertEqual(decision.costs["model_call"]["response_id"], "fixture-response")
        self.assertEqual(self.calls[0]["path"], "/sessions/policy/v1/chat/completions")
        self.assertEqual(self.calls[0]["authorization"], "Bearer policy-session-key")
        self.assertEqual(self.calls[0]["operation_key"], decision.operation_key)
        self.assertEqual(self.calls[0]["body"]["model"], "memory-policy")
        self.assertEqual(self.calls[0]["body"]["max_tokens"], 128)
        visible = json.dumps(self.calls[0]["body"])
        self.assertNotIn("hidden-grader-key", visible)
        self.assertNotIn("secret file content", visible)
        self.assertNotIn(str(self.project), visible)
        self.assertEqual(self.runtime.dispatch(self.event(), self.host), decisions)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.host.actions), 1)
        with self.runtime.store.db.transaction() as connection:
            state = json.loads(connection.execute("SELECT value FROM policy_state").fetchone()[0])
        self.assertEqual(state, {"count": 1})

    def test_network_request_releases_db_lock_and_concurrent_replay_does_not_resample(self):
        self.release.clear()
        with ThreadPoolExecutor(max_workers=3) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            try:
                write = pool.submit(self.runtime.set_observe, "codex", True)
                self.assertTrue(write.result(timeout=1))
                repeated = pool.submit(self.runtime.dispatch, self.event(), self.host).result(timeout=1)
                self.assertEqual(repeated[0].status, "model_pending")
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.host.actions, [])
            finally:
                self.release.set()
            result = original.result(timeout=3)
        self.assertEqual(result[0].stage, "delivered")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len(self.host.actions), 1)

    def test_changed_binding_discards_inflight_model_proposal(self):
        self.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            try:
                self.runtime.disable("codex", "memory", capabilities=self.host.capabilities())
            finally:
                self.release.set()
            decision = original.result(timeout=3)[0]
        self.assertEqual(decision.reason, "model_policy_stale")
        self.assertEqual(decision.costs["model_call"]["status"], "stale")
        self.assertEqual(self.host.actions, [])
        with self.runtime.store.db.transaction() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM policy_state").fetchone()[0], 0)

    def test_newer_host_event_makes_slow_proposal_stale(self):
        self.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            try:
                newer = self.runtime.dispatch(self.event("e2", "turn_end"), self.host)
                self.assertEqual(newer[0].reason, "outside_trigger_boundary")
            finally:
                self.release.set()
            decision = original.result(timeout=3)[0]
        self.assertEqual(decision.reason, "model_policy_stale")
        self.assertEqual(self.host.actions, [])

    def test_changed_state_is_not_overwritten_by_slow_proposal(self):
        self.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            try:
                with self.runtime.store.db.transaction(write=True) as connection:
                    connection.execute(
                        "INSERT INTO policy_state VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            self.runtime.project_id,
                            "codex",
                            "memory",
                            "session-1",
                            "live",
                            "v1",
                            '{"count":99}',
                        ),
                    )
            finally:
                self.release.set()
            decision = original.result(timeout=3)[0]
        self.assertEqual(decision.reason, "model_policy_stale")
        with self.runtime.store.db.transaction() as connection:
            self.assertEqual(
                json.loads(connection.execute("SELECT value FROM policy_state").fetchone()[0]), {"count": 99}
            )

    def test_static_sibling_waits_until_whole_event_plan_is_ready(self):
        static = self.runtime.registry.install(self.component_source(name="static", engine="skill"))
        self.runtime.enable(
            "codex", static.component_id, "1", mode="apply", capabilities=self.host.capabilities()
        )
        self.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            self.assertEqual(self.host.actions, [])
            self.release.set()
            result = original.result(timeout=3)
        self.assertEqual({d.stage for d in result}, {"delivered"})
        self.assertEqual(len(self.host.actions), 2)

    def test_invalid_model_action_is_a_failed_policy_receipt(self):
        self.result["action"]["kind"] = "replace_tool_result"
        decision = self.runtime.dispatch(self.event(), self.host)[0]
        self.assertTrue(decision.reason.startswith("model_policy_error:"))
        self.assertEqual(decision.costs["model_call"]["status"], "failed")
        self.assertEqual(self.host.actions, [])
        self.runtime.dispatch(self.event(), self.host)
        self.assertEqual(len(self.calls), 1)

    def test_truncated_and_http_error_responses_are_not_valid_decisions(self):
        for index, (finish, status) in enumerate((("length", 200), ("stop", 503))):
            with self.subTest(finish=finish, status=status):
                self.finish_reason, self.response_status = finish, status
                decision = self.runtime.dispatch(self.event("bad-" + str(index)), self.host)[0]
                self.assertTrue(decision.reason.startswith("model_policy_error:"))
                self.assertEqual(decision.costs["model_call"]["status"], "failed")
        self.assertEqual(self.host.actions, [])

    def test_missing_policy_endpoint_does_not_fall_back_to_solver(self):
        with patch.dict(os.environ, {"SKILL_RSI_POLICY_BASE_URL": ""}):
            decision = self.runtime.dispatch(self.event(), self.host)[0]
        self.assertEqual(decision.costs["model_call"]["status"], "failed")
        self.assertEqual(self.calls, [])
        self.assertEqual(self.host.actions, [])

    def test_capability_change_invalidates_static_and_model_siblings(self):
        static = self.runtime.registry.install(self.component_source(name="static", engine="skill"))
        self.runtime.enable(
            "codex", static.component_id, "1", mode="apply", capabilities=self.host.capabilities()
        )
        self.release.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            original = pool.submit(self.runtime.dispatch, self.event(), self.host)
            self.assertTrue(self.started.wait(timeout=2))
            description = self.host.capabilities()
            description["capabilities"] = []
            self.host.capabilities = lambda session=None: description
            self.release.set()
            decisions = original.result(timeout=3)
        self.assertEqual({decision.reason for decision in decisions}, {"model_policy_stale"})
        self.assertEqual(self.host.actions, [])

    def test_wall_clock_timeout_keeps_failure_and_never_retries(self):
        from time import monotonic

        runtime = Runtime(self.project, state_dir=self.root / "deadline-state")
        source = self.component_source(name="deadline", budget={"max_decision_ms": 500})
        runtime.registry.install(source)
        runtime.enable("codex", "deadline", "1", mode="apply", capabilities=self.host.capabilities())
        self.release.clear()
        started = monotonic()
        try:
            decision = runtime.dispatch(self.event(), self.host)[0]
        finally:
            self.release.set()
        self.assertLess(monotonic() - started, 1.5)
        self.assertEqual(decision.costs["model_call"]["status"], "failed")
        self.assertEqual(decision.costs["model_call"]["error_type"], "TimeoutExpired")
        self.assertEqual(self.host.actions, [])
        runtime.dispatch(self.event(), self.host)
        self.assertEqual(len(self.calls), 1)

    def test_model_tool_replacement_preserves_original_with_runtime_owned_handle(self):
        source = self.component_source(name="projection")
        manifest = json.loads((source / "manifest.json").read_text())
        manifest["action"] = {"kind": "replace_tool_result", "target": "tool-1", "writes": ["tool-1"]}
        (source / "manifest.json").write_text(json.dumps(manifest))
        runtime = Runtime(self.project, state_dir=self.root / "projection-state")
        runtime.registry.install(source)
        description = self.host.capabilities()
        description["capabilities"] += ["replace_tool_result", "retrieve_original"]
        description["nodes"]["before_action"] += ["replace_tool_result", "retrieve_original"]
        self.host.capabilities = lambda session=None: description
        runtime.enable("codex", "projection", "1", mode="apply", capabilities=description)
        self.result["action"] = {
            "kind": "replace_tool_result",
            "target": "tool-1",
            "payload": {"text": "summary", "handle": "forged", "original_digest": "forged"},
        }
        decision = runtime.dispatch(self.event(), self.host)[0]
        self.assertEqual(decision.stage, "delivered")
        payload = decision.proposed_action["payload"]
        self.assertNotEqual(payload["handle"], "forged")
        self.assertNotEqual(payload["original_digest"], "forged")
        self.assertEqual(runtime.expand(payload["handle"])["text"], "public tool result")

    def test_large_topk_capture_envelope_does_not_count_against_action_budget(self):
        topk = [{"token": "candidate-" + str(index), "logprob": -0.25} for index in range(32)]
        self.response_metadata = {
            "token_ids": list(range(1024)),
            "logprobs": {"content": [{"token": "sampled", "logprob": -0.1, "top_logprobs": topk}] * 1024},
        }
        self.assertGreater(len(json.dumps(self.response_metadata)), 1024 * 1024)
        decision = self.runtime.dispatch(self.event(), self.host)[0]
        self.assertEqual(decision.stage, "delivered")
        self.assertEqual(decision.costs["model_call"]["status"], "completed")
        self.assertEqual(decision.proposed_action["payload"], {"text": "public memory"})
        self.assertNotIn("logprobs", decision.costs)

    def test_model_response_envelope_has_its_own_explicit_limit(self):
        runtime = Runtime(self.project, state_dir=self.root / "envelope-state")
        source = self.component_source(
            name="envelope", budget={"max_decision_ms": 3000, "max_model_response_bytes": 1024}
        )
        runtime.registry.install(source)
        runtime.enable("codex", "envelope", "1", mode="apply", capabilities=self.host.capabilities())
        self.result["action"]["target"] = "context.envelope"
        self.response_metadata = {"logprobs": {"content": ["capture-metadata"] * 1000}}
        decision = runtime.dispatch(self.event(), self.host)[0]
        self.assertEqual(decision.costs["model_call"]["status"], "failed")
        self.assertTrue(decision.reason.startswith("model_policy_error:"))
        self.assertEqual(self.host.actions, [])

    def test_envelope_allowance_does_not_relax_action_or_state_limits(self):
        for name in ("action", "state"):
            with self.subTest(payload=name):
                if name == "action":
                    self.result["action"]["payload"]["text"] = "x" * 65536
                else:
                    self.result["action"]["payload"]["text"] = "small action"
                    self.result["state"] = {"memory": "x" * 65536}
                decision = self.runtime.dispatch(self.event(name), self.host)[0]
                self.assertEqual(decision.costs["model_call"]["status"], "failed")
                self.assertTrue(decision.reason.startswith("model_policy_error:"))
        self.assertEqual(self.host.actions, [])

    def test_model_manifest_requires_explicit_bounded_budget(self):
        manifest = dict(self.installed.manifest)
        for budget in (
            {},
            {"max_decision_ms": 0},
            {"max_decision_ms": 120001},
            {"max_decision_ms": 1000, "max_model_tokens": 0},
            {"max_decision_ms": 1000, "max_model_response_bytes": 0},
            {"max_decision_ms": 1000, "max_model_response_bytes": 64 * 1024 * 1024 + 1},
        ):
            with self.subTest(budget=budget):
                manifest["budget"] = budget
                manifest["artifact_digest"] = artifact_digest(manifest)
                with self.assertRaises(ValueError):
                    validate_manifest(manifest)

    def test_static_policy_keeps_existing_behavior_without_model_environment(self):
        runtime = Runtime(self.project, state_dir=self.root / "static-state")
        static = runtime.registry.install(self.component_source(name="ordinary", engine="skill"))
        runtime.enable("codex", static.component_id, "1", mode="apply", capabilities=self.host.capabilities())
        with patch.dict(os.environ, {}, clear=True):
            result = runtime.dispatch(self.event(), self.host)
        self.assertEqual(result[0].stage, "delivered")
        self.assertNotIn("model_call", result[0].costs)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
