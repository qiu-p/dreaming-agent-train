"""Real Uni-Agent TaskConfig/runner, HTTP-routed subprocess, and private suite scorer."""

import asyncio
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import unittest
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from uuid import uuid4

AVAILABLE = importlib.util.find_spec("uni_agent") is not None


class Engine(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append({"path": self.path, "authorization": self.headers.get("Authorization"),
                           "body": body})
        payload = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@unittest.skipUnless(AVAILABLE, "install the pinned Uni-Agent/VERL runtime for optional integration tests")
class UniAgentTaskTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from skill_rsi.integrations.uni_agent import export_task_configs
        from skill_rsi.rollout.suites import freeze_suite
        from uni_agent.gateway.session import SessionHandle

        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.engine = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
        Engine.calls = []
        Thread(target=self.engine.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(self.engine.server_close)
        self.addCleanup(self.engine.shutdown)
        public = self.root / "public"
        public.mkdir()
        (public / "input.txt").write_text("synthetic public input")
        private = self.root / "private"
        private.mkdir()
        (private / "example.json").write_text('{"answer":"ok"}')
        tasks = [{"id": "example", "instruction": "Solve the synthetic task", "public_dir": "public"}]
        (self.root / "tasks.json").write_text(json.dumps(tasks))
        self.manifest = freeze_suite(
            {"kind": "manifest", "manifest": "tasks.json", "evaluator": {
                "kind": "json_exact", "expected_dir": "private", "output": "result.json",
            }}, self.root, self.root / "frozen",
        )
        script = self.root / "harness.py"
        script.write_text(
            "import json, os\nfrom pathlib import Path\nfrom urllib.request import Request, urlopen\n"
            "assert 'PRIVATE_VERIFIER_KEY' not in os.environ\n"
            "assert not Path('example.json').exists()\n"
            "prompt = Path(os.environ['SKILL_RSI_PROMPT_FILE']).read_text()\n"
            "body = {'model': os.environ['SKILL_RSI_MODEL'], "
            "'messages': [{'role':'user','content':prompt}]}\n"
            "request = Request(os.environ['OPENAI_BASE_URL'] + '/chat/completions', "
            "data=json.dumps(body).encode(), headers={'Content-Type':'application/json', "
            "'Authorization':'Bearer ' + os.environ['OPENAI_API_KEY']})\n"
            "with urlopen(request, timeout=10) as response: result = json.load(response)\n"
            "Path('result.json').write_text(json.dumps({'answer':"
            "result['choices'][0]['message']['content']}))\n"
        )
        harness = {"name": "custom", "id": "synthetic", "command": [sys.executable, str(script)],
                   "version": "synthetic-1"}
        self.config = export_task_configs(
            self.manifest, harness=harness, output_root=self.root / "episodes",
        )[0]
        self.config["metadata"]["dreaming"] = {"split": "train", "task_id": "example"}
        self.session = SessionHandle(
            "native-session", base_url=f"http://127.0.0.1:{self.engine.server_port}/sessions/native-session/v1",
        )

    async def run_task(self, config=None, **kwargs):
        from skill_rsi.integrations.uni_agent import run_task

        config = self.config if config is None else config
        return await run_task(
            session=self.session, tools_kwargs={"task": config}, raw_prompt=config["prompt"],
            model_name="native-policy", api_key="native-session-key", **kwargs,
        )

    async def test_original_native_runner_executes_suite_without_openenv_session(self):
        from skill_rsi.integrations.uni_agent import SkillRSISuiteTaskConfig
        from uni_agent.tasks import TaskResult

        parsed = SkillRSISuiteTaskConfig.model_validate(self.config)
        self.assertEqual(parsed.agent.name, "skill_rsi_harness")
        with patch.dict(os.environ, {"PRIVATE_VERIFIER_KEY": "test-only-secret"}):
            result = await self.run_task()
        self.assertIsInstance(result, TaskResult)
        self.assertEqual((result.reward, result.finished), (1., True))
        self.assertEqual(result.extra_info["dreaming_split"], "train")
        self.assertEqual(len(Engine.calls), 1)
        self.assertEqual(Engine.calls[0]["path"], "/sessions/native-session/v1/chat/completions")
        self.assertEqual(Engine.calls[0]["authorization"], "Bearer native-session-key")
        self.assertEqual(Engine.calls[0]["body"]["model"], "native-policy")
        receipt_path = Path(result.extra_info["skill_rsi"]["receipt"])
        receipt = json.loads(receipt_path.read_text())
        self.assertEqual(receipt["capture_owner"], "uni_agent_gateway")
        self.assertEqual(receipt["status"], "completed")
        self.assertTrue((receipt_path.parent / "artifacts/result.json").is_file())
        self.assertNotIn("native-session-key", receipt_path.read_text())
        self.assertNotIn("test-only-secret", receipt_path.read_text())
        self.assertFalse((receipt_path.parent / "capture.json").exists())

    async def test_normal_unfinished_attempt_keeps_reward_and_verifier_accuracy(self):
        from skill_rsi.rollout.suites import FrozenSuite

        script = self.root / "harness.py"
        script.write_text(script.read_text() + "\nprint('SKILL_RSI_HARNESS_RESULT ' + "
                          "json.dumps({'schema':'skill-rsi.harness-result.v1',"
                          "'finished':False,'info':{'steps':1}}))\n")
        original = FrozenSuite.evaluate

        def evaluate(suite, *args, **kwargs):
            score = original(suite, *args, **kwargs)
            score["metrics"].update(accuracy=0.75, synthetic_reads=2)
            return score

        with patch.object(FrozenSuite, "evaluate", evaluate):
            result = await self.run_task()
        self.assertEqual((result.reward, result.accuracy, result.finished), (1.0, 0.75, False))
        self.assertEqual(result.extra_info["skill_rsi"]["metrics"]["synthetic_reads"], 2)
        receipt = json.loads(Path(result.extra_info["skill_rsi"]["receipt"]).read_text())
        self.assertEqual(receipt["status"], "completed")
        self.assertFalse(receipt["execution"]["harness_result"]["finished"])

    async def test_harness_failure_retains_evidence_and_has_no_zero_reward(self):
        from skill_rsi.integrations.uni_agent import SuiteExecutionError

        self.config["agent"]["harness"]["command"] = [sys.executable, "-c", "raise SystemExit(7)"]
        with self.assertRaises(SuiteExecutionError):
            await self.run_task()
        [path] = list((self.root / "episodes").glob("*/receipt.json"))
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertIsNone(receipt["reward"])
        self.assertEqual(receipt["execution"]["returncode"], 7)
        self.assertTrue((path.parent / "stderr.log").is_file())

    async def test_prompt_and_manifest_identity_are_checked_before_execution(self):
        altered = deepcopy(self.config)
        altered["suite_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Frozen suite changed"):
            await self.run_task(altered)
        altered = deepcopy(self.config)
        altered["prompt"] = [{"role": "user", "content": "different task"}]
        with self.assertRaisesRegex(ValueError, "authoritative"):
            await self.run_task(altered)
        self.assertEqual(Engine.calls, [])

    async def test_unknown_verifier_reward_is_a_failed_session(self):
        from skill_rsi.integrations.uni_agent import SuiteExecutionError
        from skill_rsi.rollout.suites import FrozenSuite

        outcome = {"reward": None, "status": "unknown", "metrics": {}}
        with patch.object(FrozenSuite, "evaluate", return_value=outcome):
            with self.assertRaises(SuiteExecutionError):
                await self.run_task()
        [path] = list((self.root / "episodes").glob("*/receipt.json"))
        self.assertIsNone(json.loads(path.read_text())["reward"])
        self.assertTrue((path.parent / "score.json").exists())

    async def test_executor_is_closed_before_private_scoring(self):
        from skill_rsi.rollout.execution import LocalExecutor
        from skill_rsi.rollout.suites import FrozenSuite

        closed = []
        original_close, original_evaluate = LocalExecutor.close, FrozenSuite.evaluate

        def close(executor):
            original_close(executor)
            closed.append(executor)

        def evaluate(suite, *args, **kwargs):
            self.assertTrue(closed)
            self.assertTrue(closed[0]._closed)
            return original_evaluate(suite, *args, **kwargs)

        with patch.object(LocalExecutor, "close", close), patch.object(FrozenSuite, "evaluate", evaluate):
            result = await self.run_task()
        self.assertEqual(result.reward, 1.)

    @unittest.skipUnless(
        os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "set SKILL_RSI_TEST_DOCKER_IMAGE for Docker",
    )
    async def test_real_docker_task_through_native_runner_and_private_suite_evaluator(self):
        from skill_rsi.integrations.uni_agent import export_task_configs
        from skill_rsi.rollout.suites import freeze_suite
        from uni_agent.gateway.session import SessionHandle

        image = os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"]
        subprocess.run(["docker", "image", "inspect", image], check=True, capture_output=True)
        server = ThreadingHTTPServer(("0.0.0.0", 0), Engine)
        Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        (self.root / "public/builder.py").write_bytes((self.root / "harness.py").read_bytes())
        manifest = freeze_suite(
            {"kind": "manifest", "manifest": "tasks.json", "evaluator": {
                "kind": "json_exact", "expected_dir": "private", "output": "result.json",
            }}, self.root, self.root / "docker-suite",
            execution={"kind": "docker", "image": image, "network": "bridge"},
        )
        config = export_task_configs(
            manifest, output_root=self.root / "docker-episodes",
            harness={"name": "custom", "id": "synthetic-docker", "version": "fixture-1",
                     "command": ["python", "/workspace/builder.py"]}, timeout_seconds=30,
        )[0]
        self.session = SessionHandle(
            "native-session", base_url=f"http://127.0.0.1:{server.server_port}/sessions/native-session/v1",
        )
        result = await self.run_task(config)
        self.assertEqual(result.reward, 1.)
        self.assertEqual(Engine.calls[-1]["path"], "/sessions/native-session/v1/chat/completions")
        receipt = json.loads(Path(result.extra_info["skill_rsi"]["receipt"]).read_text())
        environment = receipt["execution"]["environment"]
        self.assertEqual(environment["kind"], "docker")
        inspect = subprocess.run(["docker", "inspect", environment["container_id"]], capture_output=True)
        self.assertNotEqual(inspect.returncode, 0, "owned container must be removed before grading completes")

    async def test_runtime_is_rejected_for_local_task_and_preserves_failed_receipt(self):
        from skill_rsi.integrations.uni_agent import SuiteExecutionError

        self.config["agent"]["harness"]["runtime"] = {"image": "tool:fixture"}
        with self.assertRaises(SuiteExecutionError) as failure:
            await self.run_task()
        self.assertIsInstance(failure.exception.__cause__, ValueError)
        self.assertEqual(Engine.calls, [])
        [path] = list((self.root / "episodes").glob("*/receipt.json"))
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertIsNone(receipt["reward"])
        self.assertEqual(receipt["harness"]["runtime"]["image"], "tool:fixture")

    async def test_export_rejects_runtime_on_local_suite_before_training(self):
        from skill_rsi.integrations.uni_agent import export_task_configs

        harness = deepcopy(self.config["agent"]["harness"])
        harness["runtime"] = {"image": "tool:fixture"}
        with self.assertRaisesRegex(ValueError, "Docker task"):
            export_task_configs(self.manifest, harness=harness, output_root=self.root / "invalid-export")

    async def test_native_config_rejects_unknown_runtime_settings(self):
        from skill_rsi.integrations.uni_agent import SkillRSIHarnessConfig

        harness = deepcopy(self.config["agent"]["harness"])
        harness["runtime"] = {"image": "tool:fixture", "unknown_field": True}
        with self.assertRaises(ValueError):
            SkillRSIHarnessConfig(harness=harness)

    async def test_startup_failure_retains_resolved_image_identity(self):
        from skill_rsi.integrations.uni_agent import SuiteExecutionError

        closed = []
        environment = {"kind": "docker", "task_image": {"resolved_image_id": "sha256:task"},
                       "harness_runtime": {"resolved_image_id": "sha256:tool"}}

        class FailedExecutor:
            def start(self):
                raise RuntimeError("synthetic startup failure after image resolution")

            def metadata(self):
                return deepcopy(environment)

            def close(self):
                closed.append(True)

        with patch("skill_rsi.rollout.execution.create_executor", return_value=FailedExecutor()):
            with self.assertRaises(SuiteExecutionError):
                await self.run_task()
        self.assertTrue(closed)
        [path] = list((self.root / "episodes").glob("*/receipt.json"))
        receipt = json.loads(path.read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["environment"], environment)
        self.assertEqual(receipt["execution_images"],
                         {"task_image": "sha256:task", "harness_runtime": "sha256:tool"})

    @unittest.skipUnless(
        os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "set SKILL_RSI_TEST_DOCKER_IMAGE for Docker",
    )
    async def test_two_tool_images_share_one_frozen_task_through_native_runner(self):
        from skill_rsi.integrations.uni_agent import export_task_configs
        from skill_rsi.rollout.suites import freeze_suite, load_frozen_suite
        from uni_agent.gateway.session import SessionHandle

        server = ThreadingHTTPServer(("0.0.0.0", 0), Engine)
        Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        task_image = os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"]
        manifest = freeze_suite(
            {"kind": "manifest", "manifest": "tasks.json", "evaluator": {
                "kind": "json_exact", "expected_dir": "private", "output": "result.json",
            }}, self.root, self.root / "split-suite",
            execution={"kind": "docker", "image": task_image, "network": "bridge"},
        )
        frozen_before = manifest.read_bytes()
        self.session = SessionHandle(
            "native-session", base_url=f"http://127.0.0.1:{server.server_port}/sessions/native-session/v1",
        )
        identities = []
        for label in ("one", "two"):
            tool_image = f"skill-rsi-bridge-test:{uuid4().hex}"
            self.addCleanup(lambda name=tool_image: subprocess.run(
                ["docker", "image", "rm", "-f", name], capture_output=True, check=False,
            ))
            script = (self.root / "harness.py").read_bytes() + (
                f"\nPath('runtime-choice.txt').write_text({label!r})\n"
            ).encode()
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive, mode="w") as tar:
                for name, data in {
                    "Dockerfile": b"FROM scratch\nCOPY harness.py /opt/tool/harness.py\n",
                    "harness.py": script,
                }.items():
                    item = tarfile.TarInfo(name)
                    item.size, item.mode = len(data), 0o644
                    tar.addfile(item, io.BytesIO(data))
            subprocess.run(["docker", "build", "-q", "-t", tool_image, "-"],
                           input=archive.getvalue(), capture_output=True, check=True, timeout=120)
            config = export_task_configs(
                manifest, output_root=self.root / f"split-{label}", timeout_seconds=30,
                harness={"name": "custom", "id": f"tool-{label}", "version": f"fixture-{label}",
                         "command": ["python", "/opt/tool/harness.py"],
                         "runtime": {"image": tool_image, "mount_path": "/opt/tool",
                                     "source_path": "/opt/tool", "mode": "volume", "pull_policy": "never"}},
            )[0]
            self.assertEqual(config["suite_sha256"], load_frozen_suite(manifest).digest)
            result = await self.run_task(config)
            self.assertEqual(result.reward, 1.)
            path = Path(result.extra_info["skill_rsi"]["receipt"])
            receipt = json.loads(path.read_text())
            self.assertEqual((path.parent / "artifacts/runtime-choice.txt").read_text(), label)
            self.assertFalse((path.parent / "artifacts/harness.py").exists())
            self.assertEqual(receipt["execution_images"], result.extra_info["skill_rsi"]["execution_images"])
            identities.append(receipt["execution_images"])
            runtime = receipt["environment"]["harness_runtime"]
            self.assertTrue(runtime["read_only"])
            self.assertNotEqual(subprocess.run(
                ["docker", "volume", "inspect", runtime["volume_name"]], capture_output=True,
            ).returncode, 0)
        self.assertEqual(manifest.read_bytes(), frozen_before)
        self.assertEqual(identities[0]["task_image"], identities[1]["task_image"])
        self.assertNotEqual(identities[0]["harness_runtime"], identities[1]["harness_runtime"])
        self.assertEqual([call["path"] for call in Engine.calls],
                         ["/sessions/native-session/v1/chat/completions"] * 2)

    async def test_cancellation_stops_owned_process_and_writes_failure_receipt(self):
        self.config["agent"]["harness"]["command"] = [
            sys.executable, "-c", "import os,time;from pathlib import Path;"
            "Path('started').write_text(str(os.getpid()));time.sleep(30)",
        ]
        future = asyncio.create_task(self.run_task())
        try:
            for _ in range(250):
                started = list((self.root / "episodes").glob("*/workspace/started"))
                if started:
                    break
                await asyncio.sleep(.02)
            self.assertTrue(started, "synthetic harness did not start")
            pid = int(started[0].read_text())
        finally:
            future.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await future
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        [path] = list((self.root / "episodes").glob("*/receipt.json"))
        self.assertEqual(json.loads(path.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
