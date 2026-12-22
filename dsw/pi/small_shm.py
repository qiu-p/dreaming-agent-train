"""Isolated vLLM overlay for DSW containers with 63 MiB shm."""

from importlib.util import find_spec
from pathlib import Path

src = Path(find_spec("vllm").origin).parent
dest = Path.cwd() / "small-shm" / "vllm"
for node in ("distributed", "device_communicators", "shm_broadcast.py"):
    dest.mkdir(parents=True, exist_ok=False)
    for f in src.iterdir():
        if f.name not in (node, "__pycache__"):
            (dest / f.name).symlink_to(f)
    src, dest = src / node, dest / node
code = src.read_text()
line = "        self.n_local_reader = n_local_reader"
assert code.count(line) == 1 and ">= self.buffer.max_chunk_bytes" in code
# Keep the built-in socket fallback for oversized messages.
dest.write_text(
    code.replace(
        line,
        "        max_chunk_bytes = min(max_chunk_bytes, 1024 * 1024)\n"
        "        max_chunks = min(max_chunks, 5)\n" + line,
    )
)
print(dest)
