"""Real pinned Librarian state/reward checks; skip only when its runtime is absent."""

import asyncio
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RUNTIME = all(
    importlib.util.find_spec(name) is not None
    for name in ("pydantic", "environments", "tinker_cookbook")
)


@unittest.skipUnless(
    RUNTIME, "install the isolated Librarian runtime to run original-library checks"
)
class LibrarianTests(unittest.TestCase):
    def setUp(self):
        from skill_rsi.benchmarks.librarian.prepare import materialize
        from skill_rsi.benchmarks.librarian.suite import LibrarianBenchmark

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = {
            "facts": {
                "corpus_id": "corpus-v1",
                "documents": [
                    {"path": "facts.txt", "content": "Capital: Paris\nRiver: Seine\n"}
                ],
                "questions": [
                    {"question": "Capital", "answer": "Paris"},
                    {"question": "River", "answer": "Seine"},
                ],
                "evaluation": {"mode": "smoke"},
                "executor": {"mode": "builder"},
            }
        }
        materialize(self.source, self.root / "bundle")
        self.config = {
            "kind": "librarian",
            "manifest": "bundle/tasks.json",
            "private_manifest": "bundle/private/tasks.json",
            "grader_python": sys.executable,
        }
        self.suite = LibrarianBenchmark(self.config, self.root)
        self.task = self.suite.tasks()[0]
        self.workspace = self.root / "workspace"
        self.suite.prepare(self.task, self.workspace)

    def create(self, text="Capital: Paris\nRiver: Seine"):
        from skill_rsi.benchmarks.librarian.runtime import operate

        return operate(
            self.workspace,
            "create",
            {"title": "Facts", "sources": ["raw_docs/facts.txt"], "text": text},
        )

    def score(self):
        return self.suite.evaluate(self.task, self.workspace, {})

    def test_continuous_reward_uses_original_synthetic_only_evaluator(self):
        self.assertEqual(self.score()["reward"], 0)
        self.create("Capital: Paris\nRiver: Wrong")
        outcome = self.score()
        self.assertEqual(outcome["reward"], 0.5)
        self.assertEqual(outcome["metrics"]["evaluation_mode"], "smoke")
        self.assertGreater(outcome["metrics"]["synthetic_reads"], 0)

    def test_builder_raw_document_edits_do_not_change_trusted_grading_inputs(self):
        self.create()
        (self.workspace / "raw_docs/facts.txt").write_text(
            "Capital: Wrong\nRiver: Wrong"
        )
        self.assertEqual(self.score()["reward"], 1)

    def test_original_operations_round_trip_and_failed_mutation_is_atomic(self):
        from skill_rsi.benchmarks.librarian.runtime import operate

        one = self.create()["created"]["handle"]
        two = self.create()["created"]["handle"]
        parent = operate(
            self.workspace,
            "merge",
            {"title": "Index", "children": [one, two], "text": "France"},
        )
        snapshot = operate(self.workspace, "snapshot", {})
        self.assertEqual(len(snapshot["files"]), 3)
        self.assertEqual(
            {
                item["parent_id"]
                for item in snapshot["files"]
                if item["kind"] == "cluster"
            },
            {parent["created"]["handle"]},
        )
        before = (self.workspace / "state.json").read_bytes()
        with self.assertRaises(ValueError):
            operate(
                self.workspace,
                "merge",
                {"title": "Bad", "children": ["missing"], "text": "Bad"},
            )
        self.assertEqual(before, (self.workspace / "state.json").read_bytes())
        operate(self.workspace, "delete", {"paths": [one], "reason": "duplicate"})

    def test_prepare_is_copy_only_and_public_inputs_are_deterministic(self):
        from skill_rsi.benchmarks.files import files
        from skill_rsi.benchmarks.librarian.prepare import materialize

        original = files(self.task.public_dir)
        self.assertEqual(original, files(self.workspace))
        materialize(self.source, self.root / "second-bundle")
        self.assertEqual(original, files(self.root / "second-bundle/public/facts"))
        self.assertEqual(
            set(json.loads((self.root / "bundle/tasks.json").read_text())[0]),
            {"id", "instruction", "public_dir"},
        )
        self.assertNotIn("Paris", self.task.instruction)
        self.assertNotIn("private", (self.workspace / "manifest.json").read_text())
        self.assertNotIn("questions", (self.workspace / "manifest.json").read_text())

    def test_private_configuration_exposes_only_hashes(self):
        serialized = json.dumps(self.suite.configuration())
        self.assertNotIn(str(self.suite.private_path), serialized)
        self.assertNotIn("Paris", serialized)
        self.assertNotIn("Capital", serialized)
        self.assertIn(self.suite.private_sha256, serialized)
        self.suite.private_path.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.score()

    def test_rejects_public_extra_files_and_source_escape(self):
        from skill_rsi.benchmarks.librarian.schema import SourceDocument

        for name in ("../secret", "/etc/passwd", "a/../b", ".env"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                SourceDocument(path=name, content="public")
        (self.task.public_dir / "questions.json").write_text("hidden")
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.suite.prepare(self.task, self.root / "another")

    def test_rejects_snapshot_traversal_before_host_materialization(self):
        self.create()
        original = json.loads((self.workspace / "state.json").read_text())
        for key in ("node_id", "slug"):
            snapshot = json.loads(json.dumps(original))
            snapshot["files"][0][key] = "../../outside"
            (self.workspace / "state.json").write_text(json.dumps(snapshot))
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "unsafe snapshot"),
            ):
                self.score()

    def test_private_record_validation_does_not_expose_hidden_contents(self):
        from skill_rsi.benchmarks.librarian.suite import LibrarianBenchmark

        private = json.loads(self.suite.private_path.read_text())
        private["facts"]["questions"][0] = {
            "question": "PRIVATE_QUESTION",
            "answer": "",
        }
        self.suite.private_path.write_text(json.dumps(private))
        with self.assertRaises(ValueError) as error:
            LibrarianBenchmark(self.config, self.root)
        self.assertNotIn("PRIVATE_QUESTION", str(error.exception))

    def test_grader_timeout_is_failure_not_zero_reward(self):
        from skill_rsi.benchmarks.librarian.grading import grade_in_subprocess

        sleeper = self.root / "slow-python"
        sleeper.write_text("#!/bin/sh\nexec sleep 60\n")
        sleeper.chmod(0o700)
        request = {"evaluation": {"mode": "smoke", "python_executable": str(sleeper)}}
        with self.assertRaises(TimeoutError):
            asyncio.run(grade_in_subprocess(request, timeout=0.1))

    def test_verifier_stdin_protocol(self):
        self.create()
        config = self.root / "benchmark.json"
        config.write_text(json.dumps(self.config))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "skill_rsi.benchmarks.librarian.verifier",
                "--config",
                str(config),
            ],
            input=json.dumps({"task_id": "facts", "workspace": str(self.workspace)}),
            text=True,
            capture_output=True,
            check=True,
            timeout=60,
        )
        outcome = json.loads(result.stdout)
        self.assertEqual(set(outcome), {"reward", "metrics"})
        self.assertEqual(outcome["reward"], 1)


if __name__ == "__main__":
    unittest.main()
