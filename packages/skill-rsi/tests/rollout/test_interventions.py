"""Actual Skill_RSI registration/callbacks, with a synthetic native CLI only."""

import json
import os
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from skill_rsi.rollout.interventions import (
    normalize_intervention,
    prepare_intervention,
    read_intervention_receipt,
)

CLI = r"""
import json, os, shlex, subprocess
from pathlib import Path
assert Path(os.environ['HOME']).name == 'home'
assert 'PRIVATE_VERIFIER_KEY' not in os.environ
settings = json.loads(Path('.claude/settings.local.json').read_text())
text = '\n'.join(('ERROR line 80 ' if n == 80 else 'irrelevant ') + str(n) * 20 for n in range(160))
raw = {'hook_event_name':'PostToolUse', 'session_id':'synthetic-session', 'tool_use_id':'tool-1',
       'tool_name':'Read', 'tool_response':text, 'cwd':str(Path.cwd())}
responses = []
for group in settings['hooks']['PostToolUse']:
    for hook in group['hooks']:
        if 'skill_rsi.adapters.bridge' in hook.get('command', ''):
            result = subprocess.run(shlex.split(hook['command']), input=json.dumps(raw), text=True,
                                    capture_output=True, check=True)
            responses.append(json.loads(result.stdout))
assert len(responses) == 1, responses
updated = responses[0]['hookSpecificOutput']['updatedToolOutput']
assert 'Skill RSI' in updated and len(updated) < len(text)
Path('result.json').write_text(json.dumps({'used_projection':True}))
"""


def configuration(**updates):
    return {
        "kind": "skill_rsi",
        "host": "claude_code",
        "extensions": [
            {
                "source": "builtin:tool-result-view",
                "mode": "apply",
                "options": {"min_lines": 10, "context_lines": 1},
            }
        ],
        "required_capabilities": ["replace_tool_result"],
        **updates,
    }


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()

    def execute(self, config=None, script=CLI):
        config = normalize_intervention(config or configuration())
        prepared = prepare_intervention(config, root=self.root)
        control = Path(prepared["control_dir"])
        cli = control / "synthetic_cli.py"
        cli.write_text(script)
        output = self.root / "intervention.json"
        plan = {
            "argv": [sys.executable, str(cli)],
            "host_command": sys.executable,
            "intervention": prepared["config"],
        }
        env = {key: value for key, value in os.environ.items() if key != "PRIVATE_VERIFIER_KEY"}
        env.update(
            SKILL_RSI_CONTROL_DIR=str(control),
            SKILL_RSI_WORKSPACE=str(self.workspace),
            SKILL_RSI_INTERVENTION_OUTPUT=str(output),
            PYTHONDONTWRITEBYTECODE="1",
        )
        result = subprocess.run(
            [sys.executable, "-m", "skill_rsi.rollout.episode"],
            input=json.dumps(plan),
            text=True,
            capture_output=True,
            env=env,
            timeout=30,
        )
        receipt = json.loads(output.read_text())
        return result, receipt, output, prepared

    def test_normalization_pins_release_without_installing_host_state(self):
        value = configuration()
        normalized = normalize_intervention(value)
        self.assertNotIn("artifact_digest", value["extensions"][0])
        self.assertEqual(len(normalized["extensions"][0]["artifact_digest"]), 64)
        self.assertEqual(normalize_intervention(normalized), normalized)
        self.assertEqual(normalized["train_target"], "task_agent")
        self.assertEqual(list(self.workspace.iterdir()), [])

    def test_invalid_contracts_are_rejected_before_execution(self):
        for updates in (
            {"kind": "unknown"},
            {"host": "hermes"},
            {"extensions": []},
            {"unknown": True},
            {"setup": {"mcp_paths": ["../private"]}},
            {"setup": {"checkpoint_paths": ["/private"]}},
            {"train_target": "both"},
            {"solver": {"base_url": "http://fixed"}},
            {"extensions": [{"source": "builtin:tool-result-view", "options": {"api_key": "secret"}}]},
            {"policy_model": {"base_url": "http://fixed", "model": "policy"}},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                normalize_intervention(configuration(**updates))
        with self.assertRaisesRegex(ValueError, "match"):
            normalize_intervention(configuration(), host="codex")
        with self.assertRaisesRegex(ValueError, "engine=model"):
            normalize_intervention(
                configuration(
                    train_target="memory_policy", solver={"base_url": "http://fixed/v1", "model": "fixed"}
                )
            )

    def test_freeze_checks_digest_and_keeps_paths_out_of_identity(self):
        normalized = normalize_intervention(configuration())
        wrong = deepcopy(normalized)
        wrong["extensions"][0]["artifact_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "pinned digest"):
            prepare_intervention(wrong, root=self.root)
        prepared = prepare_intervention(normalized, root=self.root)
        self.assertEqual(prepared["config"]["extensions"][0]["source"], "extensions/0000")
        self.assertNotIn(str(self.root), json.dumps(prepared["identity"]))
        self.assertTrue((Path(prepared["control_dir"]) / "extensions/0000/manifest.json").is_file())

    def test_real_callback_activates_original_policy_and_restores_user_settings(self):
        settings = self.workspace / ".claude/settings.local.json"
        settings.parent.mkdir()
        original = (
            '{"permissions":{"allow":["Read"]},"hooks":{"PostToolUse":'
            '[{"hooks":[{"type":"command","command":"echo existing"}]}]}}\n'
        )
        settings.write_text(original)
        mcp = self.workspace / ".mcp.json"
        mcp.write_text('{"mcpServers":{"existing":{"command":"ordinary"}}}\n')
        result, receipt, output, prepared = self.execute()
        self.assertEqual(result.returncode, 0, (result.stderr, receipt))
        verified = read_intervention_receipt(output, prepared["identity"])
        self.assertTrue(verified["loaded"])
        self.assertIn("replace_tool_result", verified["observed_capabilities"])
        self.assertTrue(any(decision.get("proposed_action") for decision in verified["decisions"]))
        self.assertEqual(verified["cleanup_status"], "completed")
        self.assertEqual(settings.read_text(), original)
        self.assertEqual(mcp.read_text(), '{"mcpServers":{"existing":{"command":"ordinary"}}}\n')
        self.assertFalse((self.workspace / ".skill-rsi-install.lock").exists())
        self.assertTrue(json.loads((self.workspace / "result.json").read_text())["used_projection"])
        self.assertEqual(
            receipt["extensions"][0]["artifact_digest"],
            prepared["identity"]["extensions"][0]["artifact_digest"],
        )

    def test_missing_hook_is_failed_even_when_cli_exits_zero(self):
        result, receipt, output, prepared = self.execute(script="print('CLI completed without loading hook')")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(receipt["returncode"], 0)
        self.assertIn("no_native_callback", receipt["problems"])
        self.assertEqual(receipt["cleanup_status"], "completed")
        self.assertEqual(list(self.workspace.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "verified"):
            read_intervention_receipt(output, prepared["identity"])

    def test_unsupported_capability_fails_before_cli_and_restores_workspace(self):
        config = configuration(required_capabilities=["arbitrary_missing_capability"])
        result, receipt, _, _ = self.execute(config, script="raise AssertionError('must not run')")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(receipt["error_type"], "ValueError")
        self.assertIn("does not declare", receipt["error"])
        self.assertNotIn("returncode", receipt)
        self.assertEqual(list(self.workspace.iterdir()), [])

    def test_receipt_cannot_be_reused_for_another_policy(self):
        result, _, output, prepared = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.assertRaisesRegex(ValueError, "identity"):
            read_intervention_receipt(output, prepared["identity"] | {"sha256": "0" * 64})

    def test_pending_fixed_policy_invalidates_task_agent_episode(self):
        from types import SimpleNamespace

        from skill_rsi.rollout.episode import _evidence

        configured = normalize_intervention(configuration())
        prepared = prepare_intervention(configured, root=self.root)
        identity = prepared["identity"]["extensions"][0]
        binding = {
            "component_id": identity["component_id"],
            "artifact_digest": identity["artifact_digest"],
            "effective_boundary_ref": {"event_id": "real-hook"},
            "activation_error": None,
        }
        decision = {
            "decision_id": "pending-decision",
            "status": "model_pending",
            "proposed_action": None,
            "reason": "model_policy_pending",
            "costs": {"model_call": {"status": "pending"}},
        }
        runtime = SimpleNamespace(
            bindings=lambda _: [SimpleNamespace(to_dict=lambda: binding)],
            decisions=lambda _: [SimpleNamespace(to_dict=lambda: decision)],
        )
        adapter = SimpleNamespace(
            name="claude_code",
            probe=lambda *_: {
                "loaded": True,
                "capabilities": ["replace_tool_result"],
                "nodes": {"tool_result": []},
            },
        )
        receipt = _evidence(adapter, runtime, self.workspace, self.root / "state", prepared["config"])
        self.assertFalse(receipt["verified"])
        self.assertIn("incomplete_memory_policy_model_call", receipt["problems"])
        self.assertIn("policy_decision_pending:pending-decision", receipt["problems"])

    def test_episode_timeout_configuration_does_not_change_old_registration_defaults(self):
        from skill_rsi.adapters.registry import get_adapter
        from skill_rsi.pipelines.setup import setup

        adapter = get_adapter("claude_code")
        state = self.root / "state"
        setup(adapter, self.workspace, state, options={"command": sys.executable}, base=self.root)
        path = self.workspace / ".claude/settings.local.json"
        self.assertEqual(json.loads(path.read_text())["hooks"]["PostToolUse"][0]["hooks"][0]["timeout"], 15)
        setup(
            adapter,
            self.workspace,
            state,
            options={"command": sys.executable, "hook_timeout_seconds": 45},
            base=self.root,
        )
        self.assertEqual(json.loads(path.read_text())["hooks"]["PostToolUse"][0]["hooks"][0]["timeout"], 45)
        adapter.detach(self.workspace, state)
        self.assertNotIn("hooks", json.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
