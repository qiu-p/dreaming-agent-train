"""Shared host-side scoring event loop, concurrency limits and private I/O."""

import asyncio
import atexit
import contextlib
import json
import os
import threading
import time
from pathlib import Path

# The synchronous suite can be called by several probe threads at once.
# uvloop serializes process creation per process, not per event loop.
# Use a single loop for all grader subprocesses in this worker. Their work
# and communicate() calls overlap, while process creation uses one thread.
_loop_lock = threading.Lock()
_grader = None


def _close_grader():
    global _grader
    with _loop_lock:
        current, _grader = _grader, None
    if current and current[0] == os.getpid():
        _, loop, thread = current
        if thread.is_alive():
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
        if not thread.is_alive() and not loop.is_closed():
            loop.close()


atexit.register(_close_grader)


def run_grade(coro):
    global _grader
    try:
        with _loop_lock:
            if _grader is None or _grader[0] != os.getpid():
                loop = asyncio.new_event_loop()
                thread = threading.Thread(target=loop.run_forever, name="ca-grader", daemon=True)
                thread.start()
                _grader = (os.getpid(), loop, thread)
            _, loop, thread = _grader
            if threading.current_thread() is thread or not thread.is_alive():
                raise RuntimeError("Invalid CA grading loop thread")
            future = asyncio.run_coroutine_threadsafe(coro, loop)
    except BaseException:
        coro.close()
        raise
    return future.result()


def read(path):
    return Path(path).read_text(encoding="utf8")


def load(path):
    return json.loads(read(path))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def require(ok, msg):
    if not ok:
        raise ValueError("Pi CA: " + msg)


@contextlib.contextmanager
def permit(root, n):
    import fcntl

    while True:
        for i in range(n):
            with (root / f"probe{i}.lock").open("a") as fp:
                try:
                    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(0.2)
