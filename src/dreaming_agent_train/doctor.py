"""Read-only diagnostics for a development or cluster deployment."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .bootstrap import verify_sources
from .integrations.verl import patch_status


def diagnose(project: Path) -> dict:
    versions = {}
    for package in (
        "dreaming-agent-train", "skill-rsi", "uni-agent", "verl", "torch", "vllm", "tinker-cookbook"
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {
        "python": sys.version.split()[0],
        "interpreter": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
        "sources": verify_sources(project / "upstream.lock.json", project / "vendor"),
        "docker": None,
        "gpus": None,
    }
    try:
        result["verl_integration"] = patch_status(project / "vendor/uni-agent")
    except (OSError, ValueError) as exc:
        result["verl_integration"] = {"status": "unavailable", "reason": str(exc)}
    for key, command in (
        ("docker", ["docker", "info", "--format", "{{.ServerVersion}}"]),
        ("gpus", ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
    ):
        if shutil.which(command[0]):
            try:
                process = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
                result[key] = process.stdout.strip() if process.returncode == 0 else "unavailable"
            except subprocess.TimeoutExpired:
                result[key] = "probe timed out"
    return result
