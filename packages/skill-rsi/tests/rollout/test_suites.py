"""Task freezing, replica isolation, and verifier revision boundaries."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from skill_rsi.benchmarks.files import copy_public
from skill_rsi.benchmarks.local import Task, validate_outcome
from skill_rsi.evidence.io import read_json, write_json
from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite, normalize_outcome


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.public = self.root / "public"
        self.public.mkdir()
        (self.public / "document.txt").write_text("public evidence")
        write_json(self.root / "tasks.json", [
            {"id": "memory", "instruction": "Build a memory workspace.", "public_dir": "public"}
        ])
        self.definition = {"kind": "manifest", "manifest": "tasks.json"}

    def freeze(self, **kwargs):
        return freeze_suite(self.definition, self.root, self.root / "frozen", **kwargs)

    def test_plugin_prepares_once_and_replicas_cannot_mutate_each_other(self):
        outer = self

        class Plugin:
            prepares = 0

            def tasks(self):
                return [Task("memory", "Build a memory workspace.", outer.public)]

            def configuration(self):
                return {"revision": "fixed-source-v1"}

            def prepare(self, task, workspace):
                self.prepares += 1
                copy_public(task.public_dir, workspace)
                (workspace / "generated.txt").write_text(str(self.prepares))
                return {"kind": "local"}

            def evaluate(self, task, workspace, execution):
                return {"reward": 0.375, "metrics": {"builder_calls": 3}}

        plugin = Plugin()
        with patch("skill_rsi.rollout.suites.create_benchmark", return_value=plugin):
            path = self.freeze()
            suite = load_frozen_suite(path)
            task = suite.tasks()[0]
            for name in ("actor-a", "actor-b"):
                suite.prepare(task, self.root / name)
            (self.root / "actor-a/document.txt").write_text("actor mutation")
            self.assertEqual((self.root / "actor-b/document.txt").read_text(), "public evidence")
            self.assertEqual((self.root / "actor-b/generated.txt").read_text(), "1")
            self.assertEqual(plugin.prepares, 1)
            score = suite.evaluate(task, self.root / "actor-a", {}, root=self.root / "grade")
            self.assertEqual(score["reward"], 0.375)

    def test_frozen_input_tampering_is_rejected_before_actor_copy(self):
        suite = load_frozen_suite(self.freeze())
        (self.root / "frozen/public/memory/document.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "public input digest"):
            suite.prepare(suite.tasks()[0], self.root / "actor")
        self.assertFalse((self.root / "actor").exists())

    def test_changed_source_and_manifest_are_rejected(self):
        path = self.freeze()
        (self.public / "document.txt").write_text("revised source")
        with self.assertRaisesRegex(ValueError, "revision changed"):
            load_frozen_suite(path)
        document = read_json(path)
        document["tasks"][0]["instruction"] = "changed prompt"
        write_json(path, document)
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            load_frozen_suite(path)

    def test_legacy_private_evaluator_is_isolated_and_revision_checked(self):
        expected = self.root / "private"
        expected.mkdir()
        write_json(expected / "memory.json", {"answer": "hidden"})
        self.definition["evaluator"] = {"kind": "json_exact", "expected_dir": "private"}
        path = self.freeze()
        suite = load_frozen_suite(path)
        workspace = self.root / "actor"
        task = suite.tasks()[0]
        suite.prepare(task, workspace)
        self.assertEqual(sorted(item.name for item in workspace.iterdir()), ["document.txt"])
        (workspace / "output").mkdir()
        write_json(workspace / "output/result.json", {"answer": "hidden"})
        self.assertEqual(suite.evaluate(task, workspace, {}, root=self.root / "grade")["reward"], 1)
        write_json(expected / "memory.json", {"answer": "changed"})
        with self.assertRaisesRegex(ValueError, "revision changed"):
            suite.evaluate(task, workspace, {}, root=self.root / "regrade")

    def test_unknown_reward_and_bad_plugin_values_are_never_zero(self):
        for value in ({"score": None}, {"reward": float("nan")}, {"reward": True},
                      {"reward": 1, "status": "failed"}, {"reward": 1, "score": 1},
                      {"reward": 1, "metrics": {"nan": float("nan")}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_outcome(value)
        self.assertEqual(normalize_outcome({"score": 0, "details": {}})["reward"], 0)
        # Continuous rewards are an additive rollout contract, not a change to legacy evolution.
        with self.assertRaises(ValueError):
            validate_outcome({"score": 0.375, "details": {}})

    def test_private_command_verifier_runs_and_code_change_invalidates_suite(self):
        verifier = self.root / "verify.py"
        verifier.write_text("import json,sys\nr=json.load(sys.stdin)\n"
                            "print(json.dumps({'reward': .625, 'metrics': {'task': r['task_id']}}))\n")
        suite = load_frozen_suite(self.freeze(verifier={"argv": [sys.executable, str(verifier)]}))
        task = suite.tasks()[0]
        suite.prepare(task, self.root / "actor")
        score = suite.evaluate(task, self.root / "actor", {}, root=self.root / "grade")
        self.assertEqual(score["reward"], 0.625)
        verifier.write_text("raise RuntimeError('changed evaluator')\n")
        with self.assertRaisesRegex(ValueError, "revision changed"):
            suite.evaluate(task, self.root / "actor", {}, root=self.root / "regrade")

    def test_freeze_cli_accepts_legacy_tasks_without_capture_server(self):
        config = self.root / "config.json"
        write_json(config, {"tasks": "tasks.json"})
        result = subprocess.run([sys.executable, "-m", "skill_rsi", "rollout", "freeze",
                                 "--config", str(config), "--output", str(self.root / "frozen")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(len(load_frozen_suite(self.root / "frozen/suite.json").tasks()), 1)
        self.assertNotIn("hidden", json.dumps(read_json(self.root / "frozen/suite.json")))

    def test_legacy_absolute_and_parent_relative_public_paths_remain_compatible(self):
        config_dir = self.root / "config"
        config_dir.mkdir()
        for index, public_path in enumerate((str(self.public), "../public")):
            with self.subTest(public_path=public_path):
                write_json(config_dir / "tasks.json", [
                    {"id": "memory", "instruction": "Build a memory workspace.", "public_dir": public_path}
                ])
                write_json(config_dir / "config.json", {"tasks": "tasks.json"})
                target = self.root / f"frozen-{index}"
                result = subprocess.run([sys.executable, "-m", "skill_rsi", "rollout", "freeze",
                                         "--config", str(config_dir / "config.json"), "--output", str(target)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                suite = load_frozen_suite(target / "suite.json")
                suite.prepare(suite.tasks()[0], self.root / f"actor-{index}")
                self.assertEqual((self.root / f"actor-{index}/document.txt").read_text(), "public evidence")
                # Plugin manifest defaults remain contained; only the legacy caller opts in.
                with self.assertRaises(ValueError):
                    freeze_suite(self.definition, config_dir, self.root / f"strict-{index}")
