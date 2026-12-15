"""Fetch immutable upstream sources without modifying an existing checkout."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


def read_lock(path: Path) -> list[dict[str, str]]:
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported upstream lock schema")
    sources = payload["sources"]
    if {s["name"] for s in sources} != {"uni-agent", "verl", "librarian-agents"}:
        raise ValueError("Lock must contain uni-agent, verl and librarian-agents")
    for source in sources:
        destination = Path(source["destination"])
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError("Upstream destination must stay inside vendor directory")
        if not source["archive_url"].startswith("https://codeload.github.com/"):
            raise ValueError("Only the pinned GitHub source archives are supported")
        if len(source["sha256"]) != 64 or len(source["commit"]) != 40:
            raise ValueError("Lock needs complete SHA256 and Git commit hashes")
    return sources


def source_status(root: Path, source: dict[str, str]) -> dict[str, Any]:
    destination = root / source["destination"]
    marker = destination / ".dreaming-source.json"
    if marker.is_file():
        actual = json.loads(marker.read_text())
        valid = all(actual.get(k) == source[k] for k in ("commit", "sha256", "repository"))
        return {
            "name": source["name"],
            "path": str(destination),
            "valid": valid,
            "commit": actual.get("commit"),
        }
    if (destination / ".git").exists():
        result = subprocess.run(
            ["git", "-C", str(destination), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        commit = result.stdout.strip()
        return {
            "name": source["name"],
            "path": str(destination),
            "valid": commit == source["commit"],
            "commit": commit,
        }
    return {"name": source["name"], "path": str(destination), "valid": False, "commit": None}


def verify_sources(lock: Path, vendor: Path) -> list[dict[str, Any]]:
    return [source_status(vendor, source) for source in read_lock(lock)]


def _download(url: str, destination: Path) -> None:
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "dreaming-agent-train/0.1"})
            with urllib.request.urlopen(request, timeout=30) as response, destination.open("wb") as output:
                shutil.copyfileobj(response, output)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def bootstrap(lock: Path, vendor: Path) -> list[dict[str, Any]]:
    vendor.mkdir(parents=True, exist_ok=True)
    for source in read_lock(lock):
        if source_status(vendor, source)["valid"]:
            continue
        destination = vendor / source["destination"]
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f"Refusing to replace unrecognized upstream directory: {destination}")
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=vendor) as temporary:
            temporary_path = Path(temporary)
            archive = temporary_path / "source.tar.gz"
            _download(source["archive_url"], archive)
            actual_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
            if actual_hash != source["sha256"]:
                raise ValueError(f"Archive checksum mismatch for {source['name']}")
            extraction = temporary_path / "extract"
            extraction.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(extraction, filter="data")
            roots = list(extraction.iterdir())
            if len(roots) != 1 or not roots[0].is_dir():
                raise ValueError(f"Unexpected archive layout for {source['name']}")
            (roots[0] / ".dreaming-source.json").write_text(json.dumps(source, indent=2) + "\n")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                destination.rmdir()  # Only the verified empty submodule directory.
            roots[0].rename(destination)
    return verify_sources(lock, vendor)
