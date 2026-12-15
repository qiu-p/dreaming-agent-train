import hashlib
import io
import json
import tarfile

import pytest

from dreaming_agent_train.bootstrap import bootstrap


def test_bootstrap_checks_bytes_and_never_replaces_existing_code(tmp_path, monkeypatch):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        entry = tarfile.TarInfo("repo-commit/README.md")
        entry.size = 5
        bundle.addfile(entry, io.BytesIO(b"hello"))
    sources = [
        {
            "name": name,
            "repository": f"https://github.com/org/{name}",
            "commit": "a" * 40,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "archive_url": f"https://codeload.github.com/org/{name}/tar.gz/{'a' * 40}",
            "destination": name,
        }
        for name in ("uni-agent", "verl", "librarian-agents")
    ]
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"schema_version": 1, "sources": sources}))
    monkeypatch.setattr(
        "dreaming_agent_train.bootstrap._download", lambda url, path: path.write_bytes(archive.read_bytes())
    )
    vendor = tmp_path / "vendor"
    assert all(item["valid"] for item in bootstrap(lock, vendor))
    assert all(item["valid"] for item in bootstrap(lock, vendor))
    (vendor / "uni-agent" / ".dreaming-source.json").unlink()
    with pytest.raises(FileExistsError):
        bootstrap(lock, vendor)
    assert (vendor / "uni-agent" / "README.md").read_text() == "hello"


def test_checksum_failure_leaves_no_source_tree(tmp_path, monkeypatch):
    sources = [
        {
            "name": name,
            "repository": "https://github.com/org/repo",
            "commit": "a" * 40,
            "sha256": "0" * 64,
            "archive_url": "https://codeload.github.com/org/repo/tar.gz/hash",
            "destination": name,
        }
        for name in ("uni-agent", "verl", "librarian-agents")
    ]
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"schema_version": 1, "sources": sources}))
    monkeypatch.setattr(
        "dreaming_agent_train.bootstrap._download", lambda url, path: path.write_bytes(b"wrong")
    )
    with pytest.raises(ValueError, match="checksum"):
        bootstrap(lock, tmp_path / "vendor")
    assert not (tmp_path / "vendor" / "uni-agent").exists()
