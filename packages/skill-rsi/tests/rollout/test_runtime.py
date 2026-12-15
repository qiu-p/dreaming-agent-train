"""Runtime contracts and real Docker composition, without any hosted model."""

import io
import json
import os
import subprocess
import sys
import tarfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch
from uuid import uuid4

from skill_rsi.rollout.execution import ExecutionSpec, LaunchSpec, create_executor
from skill_rsi.rollout.runtime import DockerHarnessRuntime, HarnessRuntimeSpec, normalize_runtime


class RuntimeContractTests(unittest.TestCase):
    def test_runtime_config_round_trip_and_defaults(self):
        spec = HarnessRuntimeSpec(image="tool@sha256:" + "a" * 64, mount_path="/opt/tool")
        self.assertEqual(spec.source_path, "/opt/tool")
        self.assertEqual(spec.mode, "volume")
        self.assertEqual(normalize_runtime(json.loads(json.dumps(spec.to_dict()))), spec)
        self.assertIsNone(normalize_runtime(None))
        native = HarnessRuntimeSpec(image="tool:1", source_path="/", mode="image")
        self.assertEqual(native.source_path, "/")

    def test_rejected_task_create_preserves_original_error_when_nothing_was_created(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            executor = create_executor(
                ExecutionSpec(kind="docker", image="task:test"), workspace=workspace, root=root
            )

            def rejected(args, timeout=30):
                if args[0] == "create":
                    raise RuntimeError("synthetic create rejection")
                if args[0] == "rm":
                    raise RuntimeError("Docker command failed; No such container")
                self.fail(f"unexpected cleanup operation: {args[0]}")

            with patch.object(executor.environment, "command", side_effect=rejected):
                with self.assertRaisesRegex(RuntimeError, "synthetic create rejection"):
                    executor.start()
            self.assertIsNone(executor.environment.container)
            self.assertTrue(executor._closed)

    def test_runtime_rejects_shadowing_and_malformed_configuration(self):
        cases = [
            {"mount_path": "/"},
            {"mount_path": "/workspace"},
            {"mount_path": "/tmp/skill-rsi-home"},
            {"mount_path": "/opt"},
            {"mount_path": "/opt/../workspace"},
            {"mount_path": "/opt/x/"},
            {"mount_path": "/opt/x,readonly=false"},
            {"source_path": "relative"},
            {"source_path": "/x/../secret"},
            {"source_path": "/x\\y"},
            {"image": "-bad"},
            {"image": "tool\nname"},
            {"mode": "bind"},
            {"pull_policy": "maybe"},
            {"setup_timeout": float("nan")},
            {"setup_timeout": True},
            {"max_archive_bytes": 0},
            {"unknown": True},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                HarnessRuntimeSpec.from_dict({"image": "tool:1", **value})
        with self.assertRaisesRegex(ValueError, "object"):
            normalize_runtime("tool:1")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            workspace.mkdir()
            with self.assertRaisesRegex(ValueError, "requires execution.kind=docker"):
                create_executor(workspace=workspace, root=root, runtime={"image": "tool:1"})


class RuntimeStreamTests(unittest.TestCase):
    def runtime(self, **options):
        runtime = DockerHarnessRuntime(HarnessRuntimeSpec(image="tool:test", **options))
        runtime._deadline = time.monotonic() + runtime.spec.setup_timeout
        return runtime

    def assert_stream_failure_reaps_both(self, runtime, source, sink, error, message):
        children = []
        spawn = subprocess.Popen

        def tracked(*args, **kwargs):
            child = spawn(*args, **kwargs)
            children.append(child)
            return child

        with patch("skill_rsi.rollout.runtime.subprocess.Popen", side_effect=tracked):
            with self.assertRaisesRegex(error, message):
                runtime._stream_archive([sys.executable, "-c", source], [sys.executable, "-c", sink])
        self.assertEqual(len(children), 2)
        self.assertTrue(all(child.poll() is not None for child in children))
        self.assertTrue(
            all(
                stream is None or stream.closed
                for child in children
                for stream in (child.stdin, child.stdout, child.stderr)
            )
        )

    def test_two_large_streams_are_exact_without_host_spooling(self):
        import hashlib

        chunk = bytes(range(256)) * 256
        digest = hashlib.sha256()
        for _ in range(512):
            digest.update(chunk)
        source = (
            "import sys\nchunk=bytes(range(256))*256\nfor _ in range(512): sys.stdout.buffer.write(chunk)"
        )
        sink = (
            "import hashlib,sys\nh=hashlib.sha256()\n"
            "while chunk := sys.stdin.buffer.read(65536): h.update(chunk)\n"
            f"assert h.hexdigest() == '{digest.hexdigest()}'"
        )

        def transfer(_):
            return self.runtime(setup_timeout=15)._stream_archive(
                [sys.executable, "-c", source], [sys.executable, "-c", sink]
            )

        with patch(
            "skill_rsi.rollout.runtime.tempfile.TemporaryFile", side_effect=AssertionError("host spool")
        ):
            with ThreadPoolExecutor(max_workers=2) as workers:
                sizes = list(workers.map(transfer, range(2)))
        self.assertEqual(sizes, [len(chunk) * 512] * 2)

    def test_archive_limit_kills_and_reaps_producer_and_consumer(self):
        self.assert_stream_failure_reaps_both(
            self.runtime(max_archive_bytes=128),
            "import sys; sys.stdout.buffer.write(b'x'*1048576)",
            "import sys; sys.stdin.buffer.read()",
            ValueError,
            "max_archive_bytes",
        )

    def test_deadline_remains_effective_while_source_stalls(self):
        self.assert_stream_failure_reaps_both(
            self.runtime(setup_timeout=0.2),
            "import time; time.sleep(60)",
            "import sys; sys.stdin.buffer.read()",
            TimeoutError,
            "setup_timeout",
        )

    def test_cancellation_remains_effective_when_sink_does_not_read(self):
        runtime = self.runtime()
        thread = Thread(target=lambda: (time.sleep(0.2), runtime.cancelled.set()))
        thread.start()
        try:
            self.assert_stream_failure_reaps_both(
                runtime,
                "import sys\nwhile True: sys.stdout.buffer.write(b'x'*65536)",
                "import time; time.sleep(60)",
                RuntimeError,
                "cancelled",
            )
        finally:
            thread.join()

    def test_noisy_failing_sink_does_not_deadlock_or_grow_diagnostics(self):
        self.assert_stream_failure_reaps_both(
            self.runtime(setup_timeout=5),
            "import sys\nwhile True: sys.stdout.buffer.write(b'x'*65536)",
            "import sys; sys.stderr.write('x'*3145728+' SINK_FAILED'); sys.stderr.flush(); sys.exit(7)",
            RuntimeError,
            "SINK_FAILED",
        )

    def test_failed_source_stops_waiting_consumer(self):
        self.assert_stream_failure_reaps_both(
            self.runtime(),
            "import sys; sys.stderr.write('SOURCE_FAILED'); sys.exit(5)",
            "import sys; sys.stdin.buffer.read()",
            RuntimeError,
            "SOURCE_FAILED",
        )


@unittest.skipUnless(
    os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE"), "set SKILL_RSI_TEST_DOCKER_IMAGE for real Docker"
)
class DockerRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task_image = os.environ["SKILL_RSI_TEST_DOCKER_IMAGE"]
        subprocess.run(["docker", "image", "inspect", cls.task_image], check=True, capture_output=True)
        cls.tool_image = "skill-rsi-runtime-test:" + uuid4().hex
        cls.script = b"""import errno, json, os, subprocess
from pathlib import Path
root = Path(__file__).parent
try:
    (root / 'mutation').write_text('must fail')
    readonly = False
except OSError as error:
    readonly = error.errno == errno.EROFS
home = Path(os.environ['HOME'])
assert not (home / 'history').exists()
(home / 'history').write_text('episode only')
native = subprocess.check_output(['python', '-c', "import os; print(os.getcwd())"], text=True).strip()
Path('result.json').write_text(json.dumps({'cwd': os.getcwd(), 'native_cwd': native, 'readonly': readonly,
    'input': Path('input.txt').read_text(), 'home': str(home), 'symlink': (root / 'alias.py').is_symlink()}))
"""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, content in {
                "Dockerfile": b"FROM scratch\nCOPY tool/ /opt/runtime/\n",
                "tool/run.py": cls.script,
            }.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(content), 0o755
                archive.addfile(info, io.BytesIO(content))
            link = tarfile.TarInfo("tool/alias.py")
            link.type, link.linkname, link.mode = tarfile.SYMTYPE, "run.py", 0o777
            archive.addfile(link)
        result = subprocess.run(
            ["docker", "build", "--network=none", "-t", cls.tool_image, "-"],
            input=buffer.getvalue(),
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))

    @classmethod
    def build_entrypoint_task_image(cls):
        cls.entrypoint_image = "skill-rsi-entrypoint-test:" + uuid4().hex
        context = {
            "Dockerfile": (
                f"FROM {cls.task_image}\nCOPY entrypoint.sh /entrypoint.sh\n"
                'ENTRYPOINT ["/bin/sh", "/entrypoint.sh"]\n'
            ).encode(),
            "entrypoint.sh": b'#!/bin/sh\necho initialized > /tmp/entrypoint-ran\nexec "$@"\n',
        }
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, content in context.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(content), 0o755
                archive.addfile(info, io.BytesIO(content))
        result = subprocess.run(
            ["docker", "build", "--network=none", "-t", cls.entrypoint_image, "-"],
            input=buffer.getvalue(),
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))

    @classmethod
    def tearDownClass(cls):
        subprocess.run(["docker", "image", "rm", cls.tool_image], capture_output=True, check=False)
        if hasattr(cls, "entrypoint_image"):
            subprocess.run(["docker", "image", "rm", cls.entrypoint_image], capture_output=True, check=False)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def executor(self, *, name="attempt", **runtime):
        root = self.root / name
        workspace = root / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "input.txt").write_text(name)
        executor = create_executor(
            ExecutionSpec(kind="docker", image=self.task_image),
            workspace=workspace,
            root=root,
            runtime={
                "image": self.tool_image,
                "mount_path": "/opt/runtime",
                "pull_policy": "never",
                **runtime,
            },
        )
        self.addCleanup(executor.close)
        return executor

    def assert_removed(self, metadata):
        if metadata.get("container_id"):
            result = subprocess.run(
                ["docker", "container", "inspect", metadata["container_id"]], capture_output=True
            )
            self.assertNotEqual(result.returncode, 0)
        volume = metadata["harness_runtime"].get("volume_name")
        if volume:
            result = subprocess.run(["docker", "volume", "inspect", volume], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            token = volume.removeprefix("skillrl-runtime-")
            for name in ("skillrl-tool-" + token, "skillrl-runtime-copy-" + token):
                result = subprocess.run(["docker", "container", "inspect", name], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

    def run_attempt(self, mode, name):
        executor = self.executor(name=name, mode=mode).start()
        metadata = executor.metadata()
        info = json.loads(subprocess.check_output(["docker", "inspect", metadata["container_id"]]))[0]
        mounts = info["Mounts"]
        self.assertEqual(len(mounts), 1)
        self.assertEqual(mounts[0]["Type"], mode)
        self.assertFalse(mounts[0]["RW"])
        self.assertEqual(mounts[0]["Destination"], "/opt/runtime")
        self.assertEqual(info["Image"], metadata["task_image"]["resolved_image_id"])
        expected = json.loads(subprocess.check_output(["docker", "image", "inspect", self.tool_image]))[0][
            "Id"
        ]
        self.assertEqual(metadata["harness_runtime"]["resolved_image_id"], expected)
        self.assertEqual(
            json.loads((executor.root / "environment.json").read_text())["harness_runtime"],
            metadata["harness_runtime"],
        )
        result = executor.run(
            LaunchSpec(["python", "/opt/runtime/alias.py"], {}, executor.workspace, timeout=20)
        )
        self.assertEqual(result["status"], "completed", (executor.root / "stderr.log").read_text())
        data = json.loads((executor.workspace / "result.json").read_text())
        self.assertEqual(
            data,
            {
                "cwd": "/workspace",
                "native_cwd": "/workspace",
                "readonly": True,
                "input": name,
                "home": "/tmp/skill-rsi-home",
                "symlink": True,
            },
        )
        self.assertEqual({p.name for p in executor.workspace.iterdir()}, {"input.txt", "result.json"})
        executor.close()
        self.assert_removed(metadata)
        return metadata

    def test_concurrent_volume_attempts_are_readonly_isolated_and_cleaned(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda name: self.run_attempt("volume", name), ("one", "two")))
        self.assertNotEqual(
            results[0]["harness_runtime"]["volume_name"], results[1]["harness_runtime"]["volume_name"]
        )
        self.assertEqual(
            results[0]["harness_runtime"]["resolved_image_id"],
            results[1]["harness_runtime"]["resolved_image_id"],
        )

    @unittest.skipUnless(
        os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE_MOUNTS"),
        "set SKILL_RSI_TEST_DOCKER_IMAGE_MOUNTS for image mounts",
    )
    def test_native_image_subpath_runs_in_task_environment(self):
        self.run_attempt("image", "native")

    @unittest.skipUnless(
        os.environ.get("SKILL_RSI_TEST_DOCKER_IMAGE_MOUNTS"),
        "set SKILL_RSI_TEST_DOCKER_IMAGE_MOUNTS for image mounts",
    )
    def test_native_image_root_mount(self):
        executor = self.executor(mode="image", source_path="/").start()
        metadata = executor.metadata()
        result = executor.run(
            LaunchSpec(
                [
                    "python",
                    "-c",
                    "from pathlib import Path; assert Path('/opt/runtime/opt/runtime/run.py').is_file()",
                ],
                {},
                executor.workspace,
                timeout=20,
            )
        )
        self.assertEqual(result["status"], "completed", (executor.root / "stderr.log").read_text())
        executor.close()
        self.assert_removed(metadata)

    def test_missing_artifact_or_archive_budget_cleans_partial_setup(self):
        for name, runtime in (
            ("missing", {"source_path": "/not-present"}),
            ("budget", {"max_archive_bytes": 128}),
        ):
            executor = self.executor(name=name, **runtime)
            with self.subTest(name=name), self.assertRaises((ValueError, RuntimeError)):
                executor.start()
            metadata = executor.metadata()
            self.assertIn("resolved_image_id", metadata["harness_runtime"])
            self.assert_removed(metadata)

    def test_cancel_during_setup_cleans_resources_created_before_cancellation(self):
        executor = self.executor()
        ready = Event()
        original = executor.runtime._call
        errors = []

        def pause_after_create(args, **kwargs):
            result = original(args, **kwargs)
            if args[:2] == ["volume", "create"]:
                ready.set()
                deadline = time.monotonic() + 10
                while not executor._cancelled.is_set() and time.monotonic() < deadline:
                    time.sleep(0.02)
                executor.runtime._check()
            return result

        def start():
            try:
                executor.start()
            except RuntimeError as error:
                errors.append(str(error))

        with patch.object(executor.runtime, "_call", side_effect=pause_after_create):
            thread = Thread(target=start)
            thread.start()
            self.assertTrue(ready.wait(10))
            executor.close()
            thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertTrue(errors and "cancelled" in errors[0], errors)
        self.assert_removed(executor.metadata())

    def test_task_create_client_timeout_cleans_daemon_created_container_and_volume(self):
        executor = self.executor()
        original = executor.environment.command
        created = []

        def create_then_timeout(args, timeout=30):
            result = original(args, timeout=timeout)
            if args[0] == "create":
                created.append(result.strip())
                raise subprocess.TimeoutExpired(["docker", "create"], timeout=0.1)
            return result

        with patch.object(executor.environment, "command", side_effect=create_then_timeout):
            with self.assertRaises(subprocess.TimeoutExpired):
                executor.start()
        self.assertTrue(created)
        self.assert_removed(executor.metadata())
        inspected = subprocess.run(["docker", "container", "inspect", created[0]], capture_output=True)
        self.assertNotEqual(inspected.returncode, 0)

    def test_task_entrypoint_initialization_preserved_with_and_without_runtime(self):
        self.build_entrypoint_task_image()
        for mode in (None, "volume"):
            root = self.root / str(mode)
            workspace = root / "workspace"
            workspace.mkdir(parents=True)
            runtime = (
                None
                if mode is None
                else {
                    "image": self.tool_image,
                    "mount_path": "/opt/runtime",
                    "pull_policy": "never",
                    "mode": mode,
                }
            )
            executor = create_executor(
                ExecutionSpec(kind="docker", image=self.entrypoint_image),
                workspace=workspace,
                root=root,
                runtime=runtime,
            )
            self.addCleanup(executor.close)
            executor.start()
            script = (
                "from pathlib import Path; "
                "assert Path('/tmp/entrypoint-ran').read_text().strip() == 'initialized'"
            )
            result = executor.run(LaunchSpec(["python", "-c", script], {}, workspace, timeout=20))
            self.assertEqual(result["status"], "completed", (root / "stderr.log").read_text())
            metadata = executor.metadata()
            executor.close()
            if runtime:
                self.assert_removed(metadata)

    def test_builder_timeout_keeps_partial_artifacts_and_cleans_runtime(self):
        executor = self.executor().start()
        metadata = executor.metadata()
        result = executor.run(
            LaunchSpec(
                ["python", "-c", "import time; open('partial','w').write('saved'); time.sleep(30)"],
                {},
                executor.workspace,
                timeout=0.5,
            )
        )
        self.assertEqual(result["status"], "timeout")
        self.assertEqual((executor.workspace / "partial").read_text(), "saved")
        executor.close()
        self.assert_removed(metadata)


if __name__ == "__main__":
    unittest.main()
