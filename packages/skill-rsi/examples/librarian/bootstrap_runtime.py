"""Install an isolated original Librarian runtime without changing Skill_RSI's environment."""

import argparse
import hashlib
import subprocess
import tempfile
import urllib.request
import venv
from pathlib import Path

REVISION = "27c9d86391b5da9c04e88b920076fa3867782bb9"
SHA256 = "d6a3c4baad16d90ba45bbbe9974df837f0dbaef46c697506eb90a934a94ca59f"
URL = f"https://codeload.github.com/teresaz05/librarian-agents/tar.gz/{REVISION}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=Path(".venv-librarian"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    target = args.venv.absolute()
    if not (target / "pyvenv.cfg").exists():
        if target.exists():
            raise ValueError("runtime target exists and is not a virtual environment")
        venv.EnvBuilder(with_pip=True).create(target)
    python = target / "bin/python"
    with tempfile.TemporaryDirectory(prefix="librarian-bootstrap-") as temporary:
        archive = Path(temporary) / "librarian.tar.gz"
        with urllib.request.urlopen(URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("pinned Librarian source archive checksum mismatch")
        archive.write_bytes(content)
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "torch==2.8.0",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
            ],
            check=True,
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "-e",
                str(project) + "[librarian]",
                f"librarian-agents[builder] @ {archive.as_uri()}",
            ],
            check=True,
        )
    print(f"Runtime ready: {python}")


if __name__ == "__main__":
    main()
