"""Copy a verified checkpoint to a private local or mounted persistent disk."""

import argparse
import shutil
import tempfile
from pathlib import Path

from dreaming_agent_train.observers.checkpoint import verify_snapshot


def archive(source, destination):
    source = Path(source).resolve(strict=True)
    report = verify_snapshot(source)
    destination = Path(destination).resolve()
    target = destination / source.name
    if target.exists() or destination.is_relative_to(source):
        raise ValueError("Choose a new archive outside the source checkpoint")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination, prefix=".copy-") as staging:
        folder = Path(staging) / source.name
        for name in [*report["files"], "dreaming.json"]:
            path = folder / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(source / name, path)
            path.chmod(0o600)
        if verify_snapshot(folder) != report:
            raise RuntimeError("Archive verification failed")
        folder.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(archive(args.checkpoint, args.destination))
