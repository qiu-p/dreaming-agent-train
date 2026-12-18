"""The Docker build context must contain only explicit public source files."""

import io
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path


class LibrarianBuildContextTests(unittest.TestCase):
    def test_context_is_public_plaintext_and_deterministic(self):
        project = Path(__file__).resolve().parents[2]
        command = [sys.executable, str(project / "examples/librarian/build_context.py")]
        first = subprocess.run(command, check=True, capture_output=True).stdout
        second = subprocess.run(command, check=True, capture_output=True).stdout
        self.assertEqual(first, second)
        expected = {
            "docker/librarian.Dockerfile",
            "skill_rsi/__init__.py",
            "skill_rsi/benchmarks/librarian/__init__.py",
            "skill_rsi/benchmarks/librarian/schema.py",
            "skill_rsi/benchmarks/librarian/runtime.py",
            "skill_rsi/benchmarks/librarian/cli.py",
            "skill_rsi/rollout/runners/__init__.py",
            "skill_rsi/rollout/runners/mini_swe.py",
        }
        with tarfile.open(fileobj=io.BytesIO(first), mode="r:") as context:
            self.assertEqual(set(context.getnames()), expected)
            for member in context.getmembers():
                self.assertTrue(member.isfile())
                source = (project / member.name).read_bytes()
                self.assertEqual(context.extractfile(member).read(), source)
                if member.name.endswith(".py"):
                    compile(source, member.name, "exec")

    def test_split_contexts_keep_task_and_harness_separate(self):
        project = Path(__file__).resolve().parents[2]
        tools = {"skill_rsi/rollout/__init__.py", "skill_rsi/rollout/tools.py"}
        runner = {*tools, "skill_rsi/__init__.py", "skill_rsi/rollout/compaction.py"}
        expected = {
            "task": {
                *tools, "skill_rsi/benchmarks/librarian/tools.py",
                "docker/librarian-task.Dockerfile",
                "skill_rsi/__init__.py",
                "skill_rsi/benchmarks/librarian/__init__.py",
                "skill_rsi/benchmarks/librarian/schema.py",
                "skill_rsi/benchmarks/librarian/runtime.py",
                "skill_rsi/benchmarks/librarian/cli.py",
            },
            "react": {
                *runner,
                "docker/react-tool.Dockerfile",
                "skill_rsi/rollout/runners/react.py",
            },
            "pi": {
                *runner, "docker/pi-tool.Dockerfile", "skill_rsi/rollout/runners/pi.py",
                "harnesses/pi/runner.ts", "harnesses/pi/package.json", "harnesses/pi/package-lock.json",
            },
            "mini-swe": {
                "docker/mini-swe-tool.Dockerfile",
                "skill_rsi/rollout/runners/mini_swe.py",
            },
        }
        for target, names in expected.items():
            with self.subTest(target=target):
                command = [
                    sys.executable,
                    str(project / "examples/librarian/build_context.py"),
                    "--target",
                    target,
                ]
                first = subprocess.run(command, check=True, capture_output=True).stdout
                second = subprocess.run(command, check=True, capture_output=True).stdout
                self.assertEqual(first, second)
                with tarfile.open(fileobj=io.BytesIO(first), mode="r:") as context:
                    self.assertEqual(set(context.getnames()), names)
                    for member in context.getmembers():
                        self.assertTrue(member.isfile())
                        content = context.extractfile(member).read()
                        base = project.parents[1] if member.name.startswith("harnesses/") else project
                        self.assertEqual(content, (base / member.name).read_bytes())
                        if member.name.endswith(".py"):
                            compile(content, member.name, "exec")
                if target == "task":
                    recipe = (project / "docker/librarian-task.Dockerfile").read_text()
                    self.assertNotIn("mini-swe-agent==", recipe)
                    self.assertNotIn("librarian-harness", recipe)

    def test_unknown_context_fails_without_partial_output(self):
        project = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [sys.executable, str(project / "examples/librarian/build_context.py"),
             "--target", "private"], capture_output=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
