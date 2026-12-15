"""Opt-in real Docker tests, with a host HTTP server and no production model/CLI.

Run: SKILL_RSI_TEST_DOCKER_IMAGE=python:3.11-slim python -m unittest discover
     -s tests/rollout -p 'test_execution*.py'
The named image must already be installed; tests never pull images.
"""

import json
import os
import shutil
import subprocess
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import ClassVar

from skill_rsi.rollout.execution import ExecutionSpec, LaunchSpec, create_executor


class Endpoint(BaseHTTPRequestHandler):
    paths: ClassVar[list] = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        type(self).paths.append(self.path)
        body = b'{"public":"response"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "set SKILL_RSI_TEST_DOCKER_IMAGE for real Docker")
class DockerExecutionTests(unittest.TestCase):
    def setUp(self):
        self.image = os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"]
        subprocess.run(["docker", "image", "inspect", self.image], check=True, capture_output=True)
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.root / "prompt.txt").write_text("public builder instruction")
        (self.root / "verification").mkdir()
        (self.root / "verification/answers.json").write_text('{"private":"oracle"}')

    def executor(self):
        executor = create_executor(ExecutionSpec(kind="docker", image=self.image, network="bridge",
                                                  pass_env=("PUBLIC_MODE",)),
                                   workspace=self.workspace, root=self.root)
        self.addCleanup(executor.close)
        return executor.start()

    def assert_removed(self, container):
        result = subprocess.run(["docker", "inspect", container], capture_output=True, check=False)
        self.assertNotEqual(result.returncode, 0)

    def test_real_container_routes_endpoint_maps_public_files_and_cleans_up(self):
        server = ThreadingHTTPServer(("0.0.0.0", 0), Endpoint)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Endpoint.paths = []
        Thread(target=server.serve_forever, daemon=True).start()
        endpoint = f"http://127.0.0.1:{server.server_port}/sessions/test-session/v1"
        script = self.workspace / "harness.py"
        shutil.copyfile(Path(__file__).parent / "fixtures/execution_harness.py", script)
        executor = self.executor()
        container = executor.environment.container
        mounts = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]["Mounts"]
        self.assertEqual(mounts, [])  # Public files use byte transport, never host bind mounts.
        result = executor.run(LaunchSpec(
            ["python", str(script), "--endpoint=" + endpoint],
            {"OPENAI_BASE_URL": endpoint, "OPENAI_API_KEY": "session-only", "GRADER_SECRET": "private",
             "PUBLIC_MODE": "yes", "SKILL_RSI_WORKSPACE": str(self.workspace),
             "SKILL_RSI_PROMPT_FILE": str(self.root / "prompt.txt"),
             "SKILL_RSI_CALL_AUDIT": str(self.root / "call-audit.json")},
            self.workspace, timeout=20))
        self.assertEqual(result["status"], "completed", (self.root / "stderr.log").read_text())
        self.assertEqual(Endpoint.paths, ["/sessions/test-session/v1/ping"])
        receipt = json.loads((self.workspace / "result.json").read_text())
        self.assertEqual(receipt["prompt"], "public builder instruction")
        self.assertEqual(receipt["cwd"], "/workspace")
        self.assertEqual(receipt["workspace"], "/workspace")
        self.assertFalse(receipt["private_key_present"])
        self.assertFalse(receipt["private_file_present"])
        self.assertEqual(receipt["allowed"], "yes")
        self.assertEqual(receipt["endpoint"], receipt["argument_endpoint"])
        self.assertEqual(json.loads((self.root / "call-audit.json").read_text()), {"calls": 1})
        executor.snapshot(self.root / "artifacts")
        executor.close()
        self.assert_removed(container)

    def test_timeout_stops_container_and_host_file_argument_is_never_copied(self):
        executor = self.executor()
        container = executor.environment.container
        result = executor.run(LaunchSpec(["python", "-c", "import time; time.sleep(60)"], {},
                                        self.workspace, timeout=.5))
        self.assertEqual(result["status"], "timeout")
        info = json.loads(subprocess.check_output(["docker", "inspect", container]))[0]
        self.assertFalse(info["State"]["Running"])
        executor.close()
        self.assert_removed(container)
        other = self.executor()
        container = other.environment.container
        with self.assertRaisesRegex(ValueError, "unmapped host path"):
            other.run(LaunchSpec(["python", str(self.root / "verification/answers.json")], {}, self.workspace))
        other.close()
        self.assert_removed(container)

    def test_untrusted_links_and_oversized_artifacts_never_replace_host_workspace(self):
        (self.workspace / "original.txt").write_text("public input")
        for script in (
            "from pathlib import Path; Path('escape').symlink_to('/etc/passwd')",
            "import os; os.link('original.txt','hardlink')",
        ):
            with self.subTest(script=script):
                executor = self.executor()
                container = executor.environment.container
                with self.assertRaisesRegex(ValueError, "unsafe path or file type"):
                    executor.run(LaunchSpec(["python", "-c", script], {}, self.workspace))
                self.assert_removed(container)
                self.assertEqual((self.workspace / "original.txt").read_text(), "public input")
                self.assertFalse((self.workspace / "escape").exists())
                self.assertFalse((self.workspace / "hardlink").exists())
        executor = create_executor(
            ExecutionSpec(kind="docker", image=self.image, max_artifact_bytes=128),
            workspace=self.workspace, root=self.root).start()
        self.addCleanup(executor.close)
        container = executor.environment.container
        with self.assertRaisesRegex(ValueError, "byte budget"):
            executor.run(LaunchSpec(["python", "-c", "open('too-large','w').write('x'*1024)"], {}, self.workspace))
        self.assert_removed(container)
        self.assertFalse((self.workspace / "too-large").exists())
        self.assertEqual((self.root / "verification/answers.json").read_text(), '{"private":"oracle"}')

    def test_cancellation_stops_container_and_preserves_partial_public_files(self):
        executor = self.executor()
        container = executor.environment.container
        results, errors = [], []

        def run():
            try:
                results.append(executor.run(LaunchSpec(
                    ["python", "-c", "import time; open('partial','w').write('saved'); print('ready',flush=True); time.sleep(60)"],
                    {}, self.workspace)))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                errors.append(error)

        worker = Thread(target=run)
        worker.start()
        deadline = time.monotonic() + 10
        log = self.root / "stdout.log"
        while time.monotonic() < deadline and (not log.exists() or "ready" not in log.read_text()):
            time.sleep(.05)
        self.assertTrue(log.exists() and "ready" in log.read_text())
        executor.cancel()
        worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertFalse(errors, errors)
        self.assertEqual(results[0]["status"], "cancelled")
        self.assertEqual((self.workspace / "partial").read_text(), "saved")
        executor.close()
        self.assert_removed(container)

    def test_failed_initial_transfer_always_removes_owned_container(self):
        (self.workspace / "unsafe").symlink_to(self.root / "verification/answers.json")
        executor = create_executor(ExecutionSpec(kind="docker", image=self.image),
                                   workspace=self.workspace, root=self.root)
        self.addCleanup(executor.close)
        with self.assertRaisesRegex(ValueError, "ordinary files"):
            executor.start()
        container = executor.metadata()["container_id"]
        self.assertIsNotNone(container)
        self.assert_removed(container)
        self.assertEqual((self.root / "verification/answers.json").read_text(), '{"private":"oracle"}')


if __name__ == "__main__":
    unittest.main()
