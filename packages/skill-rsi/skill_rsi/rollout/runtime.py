"""Independently versioned, read-only harness artifacts for Docker task containers.

The tool image is never started. Volume mode copies its trusted artifact bytes
into an owned, per-attempt Docker volume; image mode mounts the complete image
root or an explicit subdirectory. Neither mode exposes a host directory or changes the task image.
"""

import json
import math
import os
import re
import selectors
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from threading import Event, RLock
from uuid import uuid4


def _image_reference(value):
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("-")
        or any(char.isspace() or char in ",\x00" for char in value)
    ):
        raise ValueError("runtime image must be a nonempty Docker image reference")
    return value


def _absolute_path(value, name):
    if (
        not isinstance(value, str)
        or not value.startswith("/")
        or value.startswith("//")
        or any(char in value for char in (",", "\x00", "\\"))
        or any(char.isspace() for char in value)
        or ".." in PurePosixPath(value).parts
        or str(PurePosixPath(value)) != value
    ):
        raise ValueError(f"runtime.{name} must be a canonical absolute POSIX path")
    return value


@dataclass(frozen=True)
class HarnessRuntimeSpec:
    image: str
    mount_path: str = "/opt/harness"
    source_path: str | None = None
    mode: str = "volume"
    pull_policy: str = "missing"
    setup_timeout: float = 120
    max_archive_bytes: int = 2 * 1024 * 1024 * 1024

    def __post_init__(self):
        _image_reference(self.image)
        mount = _absolute_path(self.mount_path, "mount_path")
        # Do not permit the runtime to shadow /workspace, HOME, control files,
        # /usr, or Docker's mounted /etc files. Runtime entrypoints are explicit.
        if not mount.startswith("/opt/") or mount == "/opt/":
            raise ValueError("runtime.mount_path must be below /opt")
        source = self.source_path if self.source_path is not None else mount
        object.__setattr__(self, "source_path", _absolute_path(source, "source_path"))
        if self.mode not in {"volume", "image"}:
            raise ValueError("runtime.mode must be volume or image")
        if self.pull_policy not in {"missing", "always", "never"}:
            raise ValueError("runtime.pull_policy must be missing, always or never")
        if (
            type(self.setup_timeout) not in (int, float)
            or not math.isfinite(self.setup_timeout)
            or not 0 < self.setup_timeout <= 3600
        ):
            raise ValueError("runtime.setup_timeout must be in (0,3600] seconds")
        if type(self.max_archive_bytes) is not int or self.max_archive_bytes <= 0:
            raise ValueError("runtime.max_archive_bytes must be a positive integer")

    def to_dict(self):
        return asdict(self)

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("harness.runtime must be an object")
        try:
            return cls(**value)
        except TypeError as error:
            raise ValueError("unknown or missing harness.runtime setting") from error


def normalize_runtime(value):
    if value is None or isinstance(value, HarnessRuntimeSpec):
        return value
    return HarnessRuntimeSpec.from_dict(value)


class DockerHarnessRuntime:
    """Own only resources created for one attempt, including interrupted setup."""

    def __init__(self, spec, *, cancelled=None):
        self.spec = normalize_runtime(spec)
        self.cancelled = cancelled if cancelled is not None else Event()
        self._lock = RLock()
        self._closed = False
        self._deadline = None
        self._containers = set()
        self._volume = None
        self.image = {"requested_image": self.spec.image}
        self.task_image = {}
        self.mount_args = []

    def metadata(self):
        return {**self.spec.to_dict(), **self.image, "read_only": True, "volume_name": self._volume}

    def _check(self):
        if self.cancelled.is_set() or self._closed:
            raise RuntimeError("harness runtime setup cancelled")
        if time.monotonic() >= self._deadline:
            raise TimeoutError("harness runtime setup exceeded setup_timeout")

    def _call(self, args, *, allow_failure=False):
        self._check()
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                ["docker", *args],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=errors,
                start_new_session=True,
            )
            try:
                while process.poll() is None:
                    self._check()
                    time.sleep(0.03)
                self._check()
                errors.seek(0, 2)
                size = errors.tell()
                errors.seek(max(0, size - 2000))
                detail = errors.read().decode("utf-8", errors="replace")
                if process.returncode and not allow_failure:
                    raise RuntimeError(f"harness runtime Docker {args[0]} failed: {detail.strip()}")
                output.seek(0)
                return process.returncode, output.read()
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()

    def _stream_archive(self, source_command, sink_command):
        """Pump a trusted tar stream with backpressure; never spool it on the host.

        Only one 64 KiB chunk and each process's last 2 KiB of stderr are retained.
        Nonblocking pipes keep cancellation/deadlines effective when either side
        stalls, including when stderr fills while the archive sink is blocked.
        """
        self._check()
        processes = []
        tails = {"source": bytearray(), "sink": bytearray()}
        errors = {}
        chunk = b""
        offset = 0
        total = 0
        source_eof = False
        sink_closed = False
        with selectors.DefaultSelector() as selector:
            try:
                source = subprocess.Popen(
                    source_command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                processes.append(source)
                sink = subprocess.Popen(
                    sink_command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                processes.append(sink)
                for label, stream in (("source", source.stderr), ("sink", sink.stderr)):
                    os.set_blocking(stream.fileno(), False)
                    errors[label] = stream
                    selector.register(stream, selectors.EVENT_READ, ("error", label))
                os.set_blocking(source.stdout.fileno(), False)
                os.set_blocking(sink.stdin.fileno(), False)
                selector.register(source.stdout, selectors.EVENT_READ, ("archive", None))

                def drain_error(label):
                    stream = errors.get(label)
                    if stream is None:
                        return
                    for _ in range(4):
                        self._check()
                        try:
                            data = os.read(stream.fileno(), 65536)
                        except BlockingIOError:
                            return
                        if not data:
                            selector.unregister(stream)
                            errors.pop(label)
                            return
                        tails[label].extend(data)
                        del tails[label][:-2000]

                while True:
                    self._check()
                    for label, process in (("source", source), ("sink", sink)):
                        if process.poll() not in (None, 0):
                            for name in list(errors):
                                drain_error(name)
                            detail = tails[label].decode("utf-8", errors="replace").strip()
                            raise RuntimeError(f"harness runtime archive {label} failed: {detail}")
                    if sink.poll() == 0 and not sink_closed:
                        raise RuntimeError("harness runtime archive sink exited before input finished")
                    if (
                        source_eof
                        and sink_closed
                        and not errors
                        and source.poll() is not None
                        and sink.poll() is not None
                    ):
                        return total
                    for key, _ in selector.select(
                        timeout=min(0.1, max(0, self._deadline - time.monotonic()))
                    ):
                        self._check()
                        kind, label = key.data
                        if kind == "error":
                            drain_error(label)
                        elif kind == "archive":
                            try:
                                chunk = os.read(source.stdout.fileno(), 65536)
                            except BlockingIOError:
                                continue
                            selector.unregister(source.stdout)
                            if not chunk:
                                source_eof = True
                                sink.stdin.close()
                                sink_closed = True
                            else:
                                total += len(chunk)
                                if total > self.spec.max_archive_bytes:
                                    raise ValueError("harness runtime archive exceeds max_archive_bytes")
                                offset = 0
                                selector.register(sink.stdin, selectors.EVENT_WRITE, ("sink", None))
                        else:
                            try:
                                offset += os.write(sink.stdin.fileno(), memoryview(chunk)[offset:])
                            except BlockingIOError:
                                continue
                            except BrokenPipeError as error:
                                drain_error("sink")
                                detail = tails["sink"].decode("utf-8", errors="replace").strip()
                                raise RuntimeError(
                                    "harness runtime archive sink closed its input: " + detail
                                ) from error
                            if offset == len(chunk):
                                chunk = b""
                                selector.unregister(sink.stdin)
                                selector.register(source.stdout, selectors.EVENT_READ, ("archive", None))
            finally:
                # Launching the second child may fail. Reap every child already
                # started, even when a byte limit, cancellation, or pipe fails.
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                for process in processes:
                    process.wait()
                    for stream in (process.stdin, process.stdout, process.stderr):
                        if stream is not None:
                            stream.close()

    def _resolve(self, reference):
        _image_reference(reference)
        if self.spec.pull_policy == "always":
            self._call(["pull", reference])
        status, output = self._call(["image", "inspect", reference], allow_failure=True)
        if status and self.spec.pull_policy == "missing":
            self._call(["pull", reference])
            status, output = self._call(["image", "inspect", reference], allow_failure=True)
        if status:
            raise RuntimeError(
                f"Docker image is unavailable under pull_policy={self.spec.pull_policy}: {reference}"
            )
        info = json.loads(output)[0]
        image_id = info["Id"]
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise RuntimeError("Docker did not return an immutable image ID")
        return {
            "requested_image": reference,
            "resolved_image_id": image_id,
            "repo_digests": info.get("RepoDigests") or [],
            "os": info.get("Os"),
            "architecture": info.get("Architecture"),
            "variant": info.get("Variant", ""),
        }

    def prepare(self, task_image):
        with self._lock:
            if self._closed or self.mount_args:
                raise RuntimeError("harness runtime can only be prepared once")
            self._deadline = time.monotonic() + self.spec.setup_timeout
            self.task_image = {"requested_image": task_image}
            try:
                self.task_image = self._resolve(task_image)
                self.image = self._resolve(self.spec.image)
                for field in ("os", "architecture"):
                    if self.task_image[field] != self.image[field]:
                        raise ValueError(f"task and harness image {field} differ")
                # Docker scratch/local builds often omit Variant (including
                # arm64/v8); missing metadata is not evidence of incompatibility.
                if (
                    self.task_image["variant"]
                    and self.image["variant"]
                    and self.task_image["variant"] != self.image["variant"]
                ):
                    raise ValueError("task and harness image variant differ")
                if self.spec.mode == "image":
                    mount = (
                        f"type=image,source={self.image['resolved_image_id']},"
                        f"destination={self.spec.mount_path},readonly"
                    )
                    if self.spec.source_path != "/":
                        mount += ",image-subpath=" + self.spec.source_path.lstrip("/")
                else:
                    mount = self._prepare_volume()
                self._check()
                self.mount_args = ["--mount", mount]
                return self.task_image["resolved_image_id"], self.mount_args
            except BaseException:
                self.close()
                raise

    def _prepare_volume(self):
        token = uuid4().hex
        source = "skillrl-tool-" + token
        helper = "skillrl-runtime-copy-" + token
        self._volume = "skillrl-runtime-" + token
        self._call(["volume", "create", "--label", "skillrl.harness-runtime=true", self._volume])
        # Remember names before sending create: interruption can happen after the
        # daemon creates a resource but before its client receives the result.
        self._containers.add(source)
        self._call(
            [
                "create",
                "--name",
                source,
                "--label",
                "skillrl.harness-runtime=true",
                "--network",
                "none",
                "--entrypoint",
                "/__skill_rsi_never_executed__",
                self.image["resolved_image_id"],
            ]
        )
        self._containers.add(helper)
        self._call(
            [
                "create",
                "--name",
                helper,
                "--label",
                "skillrl.harness-runtime=true",
                "--network",
                "none",
                "--user",
                "0:0",
                "--entrypoint",
                "/__skill_rsi_never_executed__",
                "--mount",
                f"type=volume,source={self._volume},destination=/__skill_rsi_runtime,volume-nocopy",
                self.task_image["resolved_image_id"],
            ]
        )
        path = self.spec.source_path.rstrip("/") + "/."
        self._stream_archive(
            ["docker", "cp", f"{source}:{path}", "-"],
            ["docker", "cp", "-a", "-", f"{helper}:/__skill_rsi_runtime/"],
        )
        for container in (helper, source):
            self._call(["rm", "-f", "-v", container])
            self._containers.discard(container)
        return f"type=volume,source={self._volume},destination={self.spec.mount_path},readonly,volume-nocopy"

    def close(self):
        # Lock setup/cleanup, while _call observes the shared cancellation event.
        # A close during setup cannot race with a later volume/container create.
        with self._lock:
            self._closed = True
            errors = []
            for name in list(self._containers):
                try:
                    result = subprocess.run(
                        ["docker", "rm", "-f", "-v", name],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    if result.returncode and "No such container" not in result.stderr:
                        errors.append(result.stderr[-1000:])
                    else:
                        self._containers.discard(name)
                except (OSError, subprocess.SubprocessError) as error:
                    errors.append(str(error))
            if self._volume:
                try:
                    result = subprocess.run(
                        ["docker", "volume", "rm", self._volume],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    if result.returncode and "no such volume" not in result.stderr.lower():
                        errors.append(result.stderr[-1000:])
                except (OSError, subprocess.SubprocessError) as error:
                    errors.append(str(error))
            if errors:
                raise RuntimeError("harness runtime cleanup failed: " + "; ".join(errors))
