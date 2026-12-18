"""Per-replica process execution, independent of task suites and agent loops.

Local execution is for trusted harnesses. Docker uses a container-owned public
workspace, transported as file bytes; prompt and call audit transfer separately.
Private task stores, verifier credentials and the rollout receipt directory are
never implicitly mounted or inherited by a builder.
"""

import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from threading import Event, Lock
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from ..benchmarks.environments import DirectoryEnvironment, DockerEnvironment
from ..benchmarks.files import copy_public, files
from ..evidence.io import write_json
from .runtime import DockerHarnessRuntime, normalize_runtime

SYSTEM_ENV = frozenset({"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR", "TMP", "TEMP",
                        "SYSTEMROOT", "COMSPEC", "PATHEXT"})
ROUTING_ENV = frozenset({"OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY",
                         "ANTHROPIC_AUTH_TOKEN", "SKILL_RSI_CAPTURE_URL", "SKILL_RSI_CAPTURE_SESSION",
                         "SKILL_RSI_MODEL", "SKILL_RSI_WORKSPACE", "SKILL_RSI_PROMPT_FILE",
                         "SKILL_RSI_CALL_AUDIT", "SKILL_RSI_CONTROL_DIR", "SKILL_RSI_INTERVENTION_OUTPUT",
                         "SKILL_RSI_POLICY_BASE_URL", "SKILL_RSI_POLICY_API_KEY", "SKILL_RSI_POLICY_MODEL",
                         "SKILL_RSI_TRAIN_TARGET", "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY",
                         "SKILL_RSI_TASK_TOOLS", "SKILL_RSI_TASK_TOOLS_SHA256", "SKILL_RSI_TOOL_BASE_URL",
                         "SKILL_RSI_COMPACTION", "SKILL_RSI_COMPACTION_BASE_URL", "SKILL_RSI_ROLLOUT_SEED"})


def _env_names(values):
    if not isinstance(values, (list, tuple)) or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in values
    ):
        raise ValueError("pass_env must be an array of environment-variable names")
    return tuple(dict.fromkeys(values))


def builder_environment(pass_env=(), source=None):
    """Inherit basic process settings and explicitly named variables, never all credentials."""
    source = os.environ if source is None else source
    allowed = SYSTEM_ENV | set(_env_names(pass_env))
    return {key: value for key, value in source.items() if key in allowed}


@dataclass(frozen=True)
class ExecutionSpec:
    kind: str = "local"
    image: str | None = None
    network: str = "none"
    user: str | None = None
    security_profile: str = "hardened"
    pass_env: tuple[str, ...] = ()
    max_artifact_bytes: int = 256 * 1024 * 1024
    max_artifact_files: int = 20000

    def __post_init__(self):
        if self.kind not in {"local", "docker"}:
            raise ValueError("execution.kind must be local or docker")
        if self.kind == "docker" and (not isinstance(self.image, str) or not self.image):
            raise ValueError("Docker execution requires an image")
        if not isinstance(self.network, str) or not self.network:
            raise ValueError("execution.network must be a nonempty Docker network name")
        if self.security_profile not in {"hardened", "platform"}:
            raise ValueError("unknown Docker security profile")
        if self.user is not None and not re.fullmatch(r"\d+:\d+", self.user):
            raise ValueError("execution.user must be a numeric uid:gid")
        for name in ("max_artifact_bytes", "max_artifact_files"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        object.__setattr__(self, "pass_env", _env_names(self.pass_env))

    def to_dict(self):
        result = asdict(self)
        result["pass_env"] = list(self.pass_env)
        return result

    as_dict = to_dict

    @classmethod
    def from_dict(cls, value):
        return normalize_environment(value)


def normalize_environment(native_env=None, override_spec=None):
    """Read a prepared suite's environment without starting or retaining its workspace."""
    if isinstance(native_env, ExecutionSpec):
        spec = native_env.to_dict()
    elif isinstance(native_env, dict):
        spec = dict(native_env)
    elif isinstance(native_env, DockerEnvironment):
        if native_env.container or native_env.cli_mount or native_env.skill_mount:
            raise ValueError("suite.prepare must return an unstarted environment without implicit host mounts")
        spec = {"kind": "docker", "image": native_env.image, "network": native_env.network,
                "user": native_env.user, "security_profile": native_env.security_profile}
    elif native_env is None or isinstance(native_env, DirectoryEnvironment):
        spec = {"kind": "local"}
    else:
        raise ValueError("suite.prepare must return DirectoryEnvironment, DockerEnvironment or ExecutionSpec")
    if override_spec is not None:
        if isinstance(override_spec, ExecutionSpec):
            override_spec = override_spec.to_dict()
        if not isinstance(override_spec, dict):
            raise ValueError("execution override must be an object")
        spec.update(override_spec)
    try:
        return ExecutionSpec(**spec)
    except TypeError as exc:
        raise ValueError("unknown execution setting") from exc


@dataclass(frozen=True)
class LaunchSpec:
    argv: list[str]
    env: dict[str, str]
    cwd: Path
    stdin: bytes | None = None
    timeout: float = 900
    logroot: Path | None = None
    control_dir: Path | None = None

    def __post_init__(self):
        if not isinstance(self.argv, (list, tuple)) or not self.argv or not all(
            isinstance(arg, str) and arg and "\x00" not in arg for arg in self.argv
        ):
            raise ValueError("LaunchSpec.argv must be a nonempty string array")
        if (type(self.timeout) not in (int, float) or not math.isfinite(self.timeout)
                or not 0 < self.timeout <= 86400):
            raise ValueError("execution timeout must be in (0,86400] seconds")
        if self.stdin is not None and not isinstance(self.stdin, bytes):
            raise ValueError("LaunchSpec.stdin must be bytes or None")
        if not isinstance(self.env, dict) or not all(
            isinstance(key, str) and isinstance(value, str) and "\x00" not in key + value
            and "=" not in key for key, value in self.env.items()
        ):
            raise ValueError("LaunchSpec.env must contain string keys and values")


def _kill_group(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class LocalExecutor:
    def __init__(self, spec, *, workspace, root):
        self.spec = normalize_environment(spec)
        self.workspace = Path(workspace).resolve(strict=True)
        self.root = Path(root).resolve()
        if (not self.workspace.is_dir() or self.workspace == self.root
                or not self.workspace.is_relative_to(self.root)):
            raise ValueError("executor requires a separate public workspace inside its rollout root")
        self._process = None
        self._lock = Lock()
        self._cancelled = Event()
        self._started = False
        self._closed = False

    def start(self):
        if self._closed:
            raise RuntimeError("executor is closed")
        self.root.mkdir(parents=True, exist_ok=True)
        self._started = True
        return self

    def metadata(self):
        return {"kind": self.spec.kind, "workspace": str(self.workspace)}

    def _environment(self, supplied):
        result = builder_environment(self.spec.pass_env, supplied)
        result.update({key: value for key, value in supplied.items() if key in ROUTING_ENV})
        return result

    def _execute(self, argv, *, cwd, env, launch):
        if self._cancelled.is_set():
            return {"status": "cancelled", "returncode": None, "wall_seconds": 0.0}
        logroot = Path(launch.logroot or self.root).resolve()
        if not logroot.is_relative_to(self.root):
            raise ValueError("builder logs must stay inside their rollout root")
        logroot.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        status = "failed"
        with (logroot / "stdout.log").open("wb") as stdout, (logroot / "stderr.log").open("wb") as stderr:
            with self._lock:
                if self._cancelled.is_set():
                    return {"status": "cancelled", "returncode": None, "wall_seconds": 0.0}
                process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr,
                                           stdin=subprocess.PIPE if launch.stdin is not None else subprocess.DEVNULL,
                                           start_new_session=True)
                self._process = process
            try:
                process.communicate(input=launch.stdin, timeout=launch.timeout)
                status = "completed" if process.returncode == 0 else "failed"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                _kill_group(process)
                process.wait()
                with self._lock:
                    self._process = None
        if self._cancelled.is_set():
            status = "cancelled"
        return {"status": status, "returncode": process.returncode, "wall_seconds": time.monotonic() - started}

    def map_arguments(self, argv):
        return list(argv)

    def run(self, launch):
        if not self._started or self._closed:
            raise RuntimeError("executor must be started and open")
        cwd = Path(launch.cwd).resolve(strict=True)
        if not cwd.is_relative_to(self.workspace):
            raise ValueError("builder cwd must stay inside its public workspace")
        return self._execute(launch.argv, cwd=cwd, env=self._environment(launch.env), launch=launch)

    def snapshot(self, destination):
        with self._lock:
            if self._process is not None:
                raise RuntimeError("cannot snapshot a running builder")
        copy_public(self.workspace, destination)
        return files(destination)

    def cancel(self):
        self._cancelled.set()
        with self._lock:
            _kill_group(self._process)

    def close(self):
        self.cancel()
        self._closed = True

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


class _ReplicaDockerEnvironment(DockerEnvironment):
    """Reuse benchmark command/resource/cleanup defaults without its host bind mount."""
    def command(self, args, timeout=30):
        if args and args[0] == "create" and sys.platform.startswith("linux") and self.network != "none":
            args = [args[0], "--add-host", "host.docker.internal:host-gateway", *args[1:]]
        return super().command(args, timeout)

    def start(self):
        security = ["--cap-drop", "ALL", "--security-opt", "no-new-privileges"] if self.security_profile == "hardened" else []
        # Own the name before sending create: a client timeout does not prove
        # the daemon failed to create the container. Cleanup can use this name.
        self.container = "skillrl-" + uuid4().hex[:16]
        self._created = False
        self.container = self.command([
            "create", "--name", self.container,
            "--label", "skillrl.workspace=" + str(self.workspace.resolve()),
            "--network", self.network, "--cpus", "2", "--memory", "4g", "--pids-limit", "256",
            *security, "--user", self.user, "--workdir", "/workspace",
            *getattr(self, "runtime_mount_args", ()), self.image, "sleep", "infinity",
        ]).strip()
        self._created = True
        write_json(self.workspace.parent / "environment.json", self.metadata())
        self.command(["start", self.container])
        return self

    def close(self):
        if self.container and self._created:
            super().close()


class DockerExecutor(LocalExecutor):
    def __init__(self, spec, *, workspace, root, runtime=None):
        super().__init__(spec, workspace=workspace, root=root)
        self.environment = _ReplicaDockerEnvironment(
            self.workspace, self.spec.image, network=self.spec.network,
            user=self.spec.user, security_profile=self.spec.security_profile)
        self._stopped = False
        self._container_id = None
        runtime = normalize_runtime(runtime)
        self.runtime = DockerHarnessRuntime(runtime, cancelled=self._cancelled) if runtime else None

    def start(self):
        super().start()
        try:
            if self.runtime:
                resolved_image, mounts = self.runtime.prepare(self.spec.image)
                self.environment.image, self.environment.runtime_mount_args = resolved_image, mounts
            if self._cancelled.is_set():
                raise RuntimeError("Docker executor setup cancelled")
            try:
                self.environment.start()
            except RuntimeError as error:
                if self.runtime and self.runtime.spec.mode == "image":
                    raise RuntimeError(
                        "Docker image mounts failed; check daemon support or use runtime.mode=volume "
                        "with the artifact source_path: " + str(error)) from error
                raise
            self._container_id = self.environment.container
            write_json(self.root / "environment.json", self.metadata())
            if self._cancelled.is_set():
                raise RuntimeError("Docker executor setup cancelled")
            self._upload_workspace()
            self.environment.command(["exec", self.environment.container, "mkdir", "-p",
                                      "/tmp/skill-rsi-input", "/tmp/skill-rsi-output", "/tmp/skill-rsi-home"])
        except BaseException:
            self._container_id = self.environment.container or self._container_id
            try:
                write_json(self.root / "environment.json", self.metadata())
            finally:
                self.close()
            raise
        return self

    def metadata(self):
        result = {"kind": "docker", "workspace_transport": "tar-bytes", **self.environment.metadata(),
                  "container_id": self.environment.container or self._container_id}
        if self.runtime:
            result.update(harness_runtime=self.runtime.metadata(),
                          task_image=self.runtime.task_image or {"requested_image": self.spec.image})
        return result

    def _upload(self, archive, destination):
        archive.seek(0)
        result = subprocess.run(["docker", "cp", "-a", "-", f"{self.environment.container}:{destination}"],
                                stdin=archive, capture_output=True, timeout=60, check=False)
        if result.returncode:
            raise RuntimeError(f"public file transfer into Docker failed; exit={result.returncode}")

    def _add_public_file(self, archive, source, name, budget, *, max_bytes=None):
        maximum = self.spec.max_artifact_bytes if max_bytes is None else max_bytes
        if source.is_symlink() or not (source.is_file() or source.is_dir()):
            raise ValueError("public input must contain only ordinary files and directories")
        info = tarfile.TarInfo(name)
        info.uid, info.gid = map(int, self.environment.user.split(":"))
        if source.is_dir():
            info.type, info.mode = tarfile.DIRTYPE, 0o700
            archive.addfile(info)
        else:
            with source.open("rb") as stream:
                data = stream.read(maximum + 1)
            budget[0] += len(data)
            if budget[0] > maximum:
                raise ValueError("public workspace exceeds execution byte budget")
            info.size, info.mode = len(data), (source.stat().st_mode & 0o777) | 0o600
            archive.addfile(info, io.BytesIO(data))

    def _upload_workspace(self):
        members = [self.workspace, *sorted(self.workspace.rglob("*"))]
        if len(members) > self.spec.max_artifact_files:
            raise ValueError("public workspace exceeds execution file budget")
        with tempfile.TemporaryFile() as payload:
            with tarfile.open(fileobj=payload, mode="w") as archive:
                budget = [0]
                for member in members:
                    suffix = member.relative_to(self.workspace).as_posix()
                    name = "workspace" if suffix == "." else "workspace/" + suffix
                    self._add_public_file(archive, member, name, budget)
            self._upload(payload, "/")

    def _download_workspace(self):
        # Validate the complete archive before creating any extracted file. Never
        # use extractall: task-created links/devices/traversals are untrusted.
        with tempfile.TemporaryFile() as payload:
            result = subprocess.run(["docker", "cp", f"{self.environment.container}:/workspace/.", "-"],
                                    stdout=payload, stderr=subprocess.PIPE, timeout=60, check=False)
            if result.returncode:
                raise RuntimeError(f"public artifact transfer from Docker failed; exit={result.returncode}")
            if payload.tell() > self.spec.max_artifact_bytes + self.spec.max_artifact_files * 4096:
                raise ValueError("Docker artifact archive exceeds execution byte budget")
            payload.seek(0)
            with tarfile.open(fileobj=payload, mode="r:") as archive:
                members = archive.getmembers()
                if len(members) > self.spec.max_artifact_files:
                    raise ValueError("Docker artifacts exceed execution file budget")
                seen, total, validated = set(), 0, []
                for member in members:
                    name = PurePosixPath(member.name)
                    if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                            or not (member.isfile() or member.isdir()) or member.size < 0):
                        raise ValueError("unsafe path or file type in Docker artifacts")
                    relative = str(name)
                    if relative == ".":
                        if not member.isdir():
                            raise ValueError("Docker artifact root must be a directory")
                        continue
                    if relative in seen:
                        raise ValueError("duplicate path in Docker artifacts")
                    seen.add(relative)
                    total += member.size
                    if total > self.spec.max_artifact_bytes:
                        raise ValueError("Docker artifacts exceed execution byte budget")
                    validated.append((member, relative))
                temporary = Path(tempfile.mkdtemp(prefix=".public-export-", dir=self.root))
                previous = self.workspace.with_name(self.workspace.name + ".previous-" + uuid4().hex)
                try:
                    for member, relative in validated:
                        target = temporary / relative
                        if member.isdir():
                            target.mkdir(parents=True, exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with archive.extractfile(member) as source, target.open("xb") as output:
                                shutil.copyfileobj(source, output)
                    os.replace(self.workspace, previous)
                    try:
                        os.replace(temporary, self.workspace)
                    except BaseException:
                        os.replace(previous, self.workspace)
                        raise
                    shutil.rmtree(previous)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)

    def _url(self, value):
        parsed = urlsplit(value)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            if self.spec.network == "none":
                raise ValueError("Docker model access requires an explicit network, such as bridge")
            if self.spec.network != "host" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
                netloc = "host.docker.internal" + (f":{parsed.port}" if parsed.port else "")
                return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
        return value

    def _path(self, value, *, reject_host=False):
        original = value
        if value.startswith("/"):
            value = str(Path(value).resolve())
        prefix = str(self.workspace)
        if value == prefix or value.startswith(prefix + os.sep):
            return "/workspace" + value[len(prefix):]
        if value == str(self.root / "prompt.txt"):
            return "/tmp/skill-rsi-input/prompt.txt"
        if value == str(self.root / "call-audit.json"):
            return "/tmp/skill-rsi-output/call-audit.json"
        if value == str(self.root / "intervention.json"):
            return "/tmp/skill-rsi-output/intervention.json"
        control = str(self.root / "intervention-control")
        if value == control or value.startswith(control + os.sep):
            return "/tmp/skill-rsi-control" + value[len(control):]
        if reject_host and value.startswith("/"):
            image_path = value.startswith(("/usr/", "/bin/", "/sbin/", "/opt/"))
            if (value == str(self.root) or value.startswith(str(self.root) + os.sep)
                    or (Path(value).exists() and not image_path)):
                raise ValueError("Docker argv contains an unmapped host path; use an in-image command or public workspace file")
        return original

    def _argument(self, value):
        # Rewrite structured argv values, never interpolate shell text or user prompts.
        if "=" in value:
            key, raw = value.split("=", 1)
            try:
                decoded = json.loads(raw)
            except ValueError:
                decoded = None
            if isinstance(decoded, str) and decoded.startswith(("http://", "https://")):
                return key + "=" + json.dumps(self._url(decoded))
            return key + "=" + self._path(self._url(raw), reject_host=True)
        return self._path(self._url(value), reject_host=True)

    def _stage_prompt(self):
        source = self.root / "prompt.txt"
        if source.exists():
            if source.is_symlink() or not source.is_file():
                raise ValueError("prompt must be an ordinary public file")
            with tempfile.TemporaryFile() as payload:
                with tarfile.open(fileobj=payload, mode="w") as archive:
                    self._add_public_file(archive, source, "prompt.txt", [0])
                self._upload(payload, "/tmp/skill-rsi-input")

    def _stage_control(self, directory):
        if directory is None:
            return
        source = Path(directory).resolve(strict=True)
        if source != self.root / "intervention-control" or source.is_relative_to(self.workspace):
            raise ValueError(
                "control directory must be this episode's private intervention-control directory"
            )
        members = [source, *sorted(source.rglob("*"))]
        if len(members) > 10000:
            raise ValueError("control bundle exceeds file budget")
        with tempfile.TemporaryFile() as payload:
            with tarfile.open(fileobj=payload, mode="w") as archive:
                budget = [0]
                for member in members:
                    suffix = member.relative_to(source).as_posix()
                    name = "skill-rsi-control" if suffix == "." else "skill-rsi-control/" + suffix
                    self._add_public_file(archive, member, name, budget, max_bytes=64 * 1024 * 1024)
                    if budget[0] > 64 * 1024 * 1024:
                        raise ValueError("control bundle exceeds 64 MiB byte budget")
            self._upload(payload, "/tmp")

    def _collect_audit(self):
        # Retrieve only explicit evidence files, validate archives before writing;
        # never expose the private grader or host receipt tree to the container.
        names = [("call-audit.json", 2 * 1024 * 1024)]
        if getattr(self, "_expects_intervention", False):
            names.append(("intervention.json", 8 * 1024 * 1024))
        for name, maximum in names:
            with tempfile.TemporaryFile() as payload:
                result = subprocess.run(
                    ["docker", "cp", f"{self.environment.container}:/tmp/skill-rsi-output/{name}", "-"],
                    stdout=payload, stderr=subprocess.PIPE, timeout=30, check=False,
                )
                if result.returncode:
                    if b"Could not find" in result.stderr or b"No such file" in result.stderr:
                        continue
                    raise RuntimeError(f"Docker evidence transfer failed for {name}")
                if payload.tell() > maximum + 1024 * 1024:
                    raise ValueError(f"{name} exceeds receipt budget")
                payload.seek(0)
                with tarfile.open(fileobj=payload, mode="r:") as archive:
                    members = archive.getmembers()
                    if (len(members) != 1 or not members[0].isfile()
                            or members[0].name != name or members[0].size > maximum):
                        raise ValueError(f"{name} must be one ordinary bounded evidence file")
                    data = archive.extractfile(members[0]).read(maximum + 1)
                    if len(data) > maximum:
                        raise ValueError(f"{name} exceeds receipt budget")
                (self.root / name).write_bytes(data)

    def map_arguments(self, argv):
        return [self._argument(arg) for arg in argv]

    def run(self, launch):
        if not self._started or self._closed or self._stopped:
            raise RuntimeError("Docker executor runs exactly one builder episode")
        cwd = Path(launch.cwd).resolve(strict=True)
        if not cwd.is_relative_to(self.workspace):
            raise ValueError("builder cwd must stay inside its public workspace")
        try:
            self._stage_prompt()
            self._stage_control(launch.control_dir)
            self._expects_intervention = "SKILL_RSI_INTERVENTION_OUTPUT" in launch.env
            env = self._environment(launch.env)
            # Host PATH/HOME/temp locations are not meaningful inside the image.
            for key in ("PATH", "HOME", "TMPDIR", "TMP", "TEMP", "SYSTEMROOT", "COMSPEC", "PATHEXT"):
                env.pop(key, None)
            env.update(HOME="/tmp/skill-rsi-home", TMPDIR="/tmp")
            env = {key: self._path(self._url(value)) for key, value in env.items()}
            argv = ["docker", "exec", "-i", "--workdir", self._path(str(cwd))]
            for key, value in env.items():
                argv += ["--env", f"{key}={value}"]
            argv += [self.environment.container, *(self._argument(arg) for arg in launch.argv)]
            result = self._execute(argv, cwd=self.workspace, env=dict(os.environ), launch=launch)
        except BaseException:
            try:
                self.environment.close()
                self._stopped = True
                self._download_workspace()
                self._collect_audit()
            finally:
                self.close()
            raise
        try:
            # docker-exec's client process group does not own processes inside the
            # container. Stop the owned container before auditing/snapshotting.
            self.environment.close()
            self._stopped = True
            self._download_workspace()
            self._collect_audit()
        except BaseException:
            self.close()
            raise
        return result

    def cancel(self):
        super().cancel()
        if self.environment.container and not self._stopped:
            self.environment.close()
            self._stopped = True

    def close(self):
        try:
            self.cancel()
        finally:
            try:
                if self.environment.container:
                    try:
                        self.environment.command(["rm", "-f", "-v", self.environment.container])
                    except RuntimeError as error:
                        if "No such container" not in str(error):
                            raise
                    self.environment.container = None
            finally:
                try:
                    if self.runtime:
                        self.runtime.close()
                finally:
                    self._closed = True


def create_executor(spec=None, *, workspace, root, runtime=None):
    spec = normalize_environment(spec)
    runtime = normalize_runtime(runtime)
    if runtime is not None and spec.kind != "docker":
        raise ValueError("harness.runtime requires execution.kind=docker")
    if spec.kind == "docker":
        return DockerExecutor(spec, workspace=workspace, root=root, runtime=runtime)
    return LocalExecutor(spec, workspace=workspace, root=root)
