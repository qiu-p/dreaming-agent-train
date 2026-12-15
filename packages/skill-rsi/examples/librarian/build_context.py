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
CONTEXTS = {
    "bundled": PUBLIC_FILES,
    "task": ("docker/librarian-task.Dockerfile", *LIBRARIAN_FILES),
    "react": (
        "docker/react-tool.Dockerfile",
        "skill_rsi/rollout/runners/react.py",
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
    contents = [(name, (project / name).read_bytes()) for name in CONTEXTS[args.target]]
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as context:
        for name, content in contents:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            member.mode = 0o644
            context.addfile(member, io.BytesIO(content))


if __name__ == "__main__":
    main()
