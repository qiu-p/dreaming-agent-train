"""Harness runtime configuration, independent of the frozen task environment."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from skill_rsi.rollout.collect import read_config
from skill_rsi.rollout.harness import normalize_harness, version


class HarnessConfigurationTests(unittest.TestCase):
    def test_runtime_uses_declared_release_and_does_not_probe_host_cli(self):
        for name in ("codex", "claude_code"):
            with self.subTest(name=name):
                value = normalize_harness({
                    "name": name, "version": "pinned-tool-release",
                    "runtime": {"image": "test/tool:1", "mount_path": "/opt/tool"},
                })
                with patch("skill_rsi.rollout.harness.subprocess.run") as probe:
                    self.assertEqual(version(value), "pinned-tool-release")
                probe.assert_not_called()
                self.assertEqual(value["runtime"]["source_path"], "/opt/tool")

    def test_runtime_requires_a_version_and_strict_settings(self):
        for value in (
            {"name": "codex", "runtime": {"image": "tool:1"}},
            {"name": "codex", "version": "1", "runtime": {"image": "tool:1", "typo": True}},
            {"name": "codex", "version": "1", "runtime": None},
            {"name": "codex", "version": "1", "runtime_image": "tool:1"},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_harness(value)

    def test_collector_keeps_runtime_commands_in_container_namespace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "public").mkdir()
            (root / "tool.py").write_text("host file with a coinciding name")
            (root / "tasks.json").write_text(json.dumps([
                {"id": "task", "instruction": "synthetic instruction", "public_dir": "public"}
            ]))
            original = {
                "proxy_url": "http://127.0.0.1:8100", "llm_url": "http://127.0.0.1:8200",
                "model": "policy", "policy_version": "one", "tasks": "tasks.json", "output": "batch",
                "verifier": {"argv": [sys.executable, "-c", "print('{}')"]},
                "execution": {"kind": "docker", "image": "task:1"},
                "harnesses": [{"name": "custom", "id": "tool", "version": "one",
                               "command": ["tool.py"], "runtime": {"image": "tool:1"}}],
            }
            (root / "config.json").write_text(json.dumps(original))
            config, _, _ = read_config(root / "config.json")
            self.assertEqual(config["harnesses"][0]["command"], ["tool.py"])
            self.assertEqual(config["harnesses"][0]["runtime"]["image"], "tool:1")
            self.assertNotIn("runtime", config["execution"])
