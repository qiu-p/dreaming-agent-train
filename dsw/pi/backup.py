"""Publish only verified checkpoints, write completion manifest last."""

import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

from dreaming_agent_train.observers.checkpoint import verify_snapshot

root = Path("runs/librarian")
dest = Path(os.environ["PI_ARCHIVE"]) if os.environ.get("PI_ARCHIVE") else None


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy(p, t, h):
    t.parent.mkdir(parents=True, exist_ok=True)
    if not t.exists():
        with p.open("rb") as src, t.open("xb") as out:
            shutil.copyfileobj(src, out, 8 << 20)
    if sha(t) != h:
        raise ValueError(f"checksum failure: {t}")


def publish(s):
    name = "pi-30" if s <= 30 else "pi-60"
    p = root / name / f"global_step_{s}"
    t = dest / name / p.name
    before = verify_snapshot(p)
    assert before["step"] == s and before["journal"]["next_slot"] == 8 * s and before["nonzero_lora_b"]
    for filename, h in before["files"].items():
        copy(p / filename, t / filename, h)
    copy(p / "dreaming.json", t / "dreaming.json", sha(p / "dreaming.json"))
    assert verify_snapshot(t) == before
    print("verified", s, flush=True)


if __name__ == "__main__":
    for s in range(5, 61, 5):
        name = "pi-30" if s <= 30 else "pi-60"
        while not (root / name / f"global_step_{s}/dreaming.json").is_file():
            if Path("formal.exit").exists():
                sys.exit(1)
            time.sleep(12)
        for i in range(4):
            try:
                publish(s)
                break
            except Exception:
                if i == 3:
                    raise
                time.sleep(12)
        Path("archived").write_text(str(s))
