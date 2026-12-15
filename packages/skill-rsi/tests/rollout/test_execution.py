"""Real local process lifecycle and legacy environment conversion."""

import json
import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from skill_rsi.benchmarks.environments import DirectoryEnvironment, DockerEnvironment
from skill_rsi.rollout.execution import (
    ExecutionSpec,
    LaunchSpec,
    builder_environment,
    create_executor,
    normalize_environment,
)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()

    def test_native_environment_freezes_to_serializable_spec_without_starting(self):
        native = DockerEnvironment(self.workspace, "public-image:test", network="bridge")
        spec = normalize_environment(native, {"pass_env": ["PUBLIC_MODE"]})
        restored = ExecutionSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
        self.assertEqual(restored, spec)
        self.assertEqual(spec.image, "public-image:test")
        self.assertIsNone(native.container)
        self.assertEqual(normalize_environment(DirectoryEnvironment(self.workspace)).kind, "local")
        native.skill_mount = self.root / "private-skills"
        with self.assertRaisesRegex(ValueError, "implicit host mounts"):
            normalize_environment(native)
        with self.assertRaisesRegex(ValueError, "unknown execution"):
            normalize_environment({"kind": "local", "unexpected": True})

    def test_builder_env_is_allowlisted_and_local_receipts_capture_real_output(self):
        source = {"PATH": os.environ["PATH"], "HOME": str(self.root), "GRADER_SECRET": "private",
                  "PUBLIC_MODE": "yes", "OPENAI_API_KEY": "session", "OPENAI_BASE_URL": "http://example/v1"}
        self.assertNotIn("GRADER_SECRET", builder_environment(["PUBLIC_MODE"], source))
        with create_executor(ExecutionSpec(pass_env=("PUBLIC_MODE",)), workspace=self.workspace,
                             root=self.root) as executor:
            launch = LaunchSpec(
                argv=[sys.executable, "-c", ("import json,os,sys; print(json.dumps(dict(os.environ))); "
                      "open('answer.txt','w').write(sys.stdin.read())")],
                env=source, cwd=self.workspace, stdin=b"public answer", logroot=self.root)
            result = executor.run(launch)
            self.assertEqual(result["status"], "completed")
            inherited = json.loads((self.root / "stdout.log").read_text())
            self.assertNotIn("GRADER_SECRET", inherited)
            self.assertEqual(inherited["PUBLIC_MODE"], "yes")
            self.assertEqual(inherited["OPENAI_API_KEY"], "session")
            manifest = executor.snapshot(self.root / "artifacts")
            self.assertIn("answer.txt", manifest)
        self.assertEqual((self.root / "artifacts/answer.txt").read_text(), "public answer")

    def test_timeout_kills_descendant_before_snapshot(self):
        script = (
            "import subprocess,sys,time; "
            "subprocess.Popen([sys.executable,'-c',\"import time; time.sleep(.5); open('leak','w').write('late')\"]); "
            "time.sleep(20)"
        )
        with create_executor(workspace=self.workspace, root=self.root) as executor:
            result = executor.run(LaunchSpec([sys.executable, "-c", script], dict(os.environ),
                                            self.workspace, timeout=.15))
            self.assertEqual(result["status"], "timeout")
            time.sleep(.6)
            self.assertFalse((self.workspace / "leak").exists())
            executor.snapshot(self.root / "artifacts")

    def test_cancel_stops_owned_process_and_outside_cwd_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inside its rollout root"):
            create_executor(workspace=self.root, root=self.workspace)
        with create_executor(workspace=self.workspace, root=self.root) as executor:
            with self.assertRaisesRegex(ValueError, "public workspace"):
                executor.run(LaunchSpec([sys.executable, "-c", "pass"], {}, self.root))
            with self.assertRaisesRegex(ValueError, "logs must stay"):
                executor.run(LaunchSpec([sys.executable, "-c", "pass"], {}, self.workspace,
                                        logroot=self.root.parent))
            results = []
            launch = LaunchSpec([sys.executable, "-c", "import time; open('ready','w').close(); time.sleep(20)"],
                                dict(os.environ), self.workspace)
            worker = Thread(target=lambda: results.append(executor.run(launch)))
            worker.start()
            deadline = time.monotonic() + 5
            while not (self.workspace / "ready").exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue((self.workspace / "ready").exists())
            executor.cancel()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(results[0]["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()
