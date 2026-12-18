"""Stream an explicit public-file Docker context, never a private workspace."""

import argparse
import io
import sys
import tarfile
from pathlib import Path

LIBRARIAN_FILES = (
    "skill_rsi/__init__.py",
    "skill_rsi/benchmarks/librarian/__init__.py",
    "skill_rsi/benchmarks/librarian/schema.py",
    "skill_rsi/benchmarks/librarian/runtime.py",
    "skill_rsi/benchmarks/librarian/cli.py",
)
PUBLIC_FILES = (
    "docker/librarian.Dockerfile",
    *LIBRARIAN_FILES,
    "skill_rsi/rollout/runners/__init__.py",
    "skill_rsi/rollout/runners/mini_swe.py",
)
TOOL_FILES = ("skill_rsi/rollout/__init__.py", "skill_rsi/rollout/tools.py")
RUNNER_FILES = ("skill_rsi/__init__.py", *TOOL_FILES, "skill_rsi/rollout/compaction.py")
CONTEXTS = {
    "bundled": PUBLIC_FILES,
    "task": ("docker/librarian-task.Dockerfile", *LIBRARIAN_FILES, *TOOL_FILES,
             "skill_rsi/benchmarks/librarian/tools.py"),
    "react": (
        "docker/react-tool.Dockerfile",
        *RUNNER_FILES,
        "skill_rsi/rollout/runners/react.py",
    ),
    "pi": (
        "docker/pi-tool.Dockerfile", *RUNNER_FILES, "skill_rsi/rollout/runners/pi.py",
        "harnesses/pi/runner.ts", "harnesses/pi/package.json", "harnesses/pi/package-lock.json",
    ),
    "mini-swe": (
        "docker/mini-swe-tool.Dockerfile",
        "skill_rsi/rollout/runners/mini_swe.py",
    ),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=tuple(CONTEXTS), default="bundled")
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parents[2]
    # Python reads plaintext on TSD-protected hosts. Read all before streaming.
    contents = []
    for name in CONTEXTS[args.target]:
        base = project.parents[1] if name.startswith("harnesses/pi/") else project
        path = base / name
        if path.resolve(strict=True) != path:
            raise ValueError("Build context must not contain symlinks")
        contents.append((name, path.read_bytes()))
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as context:
        for name, content in contents:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            member.mode = 0o644
            context.addfile(member, io.BytesIO(content))


if __name__ == "__main__":
    main()
