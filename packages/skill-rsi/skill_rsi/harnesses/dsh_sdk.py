"""DSH JSON-RPC framing and session lifecycle, without extension registration.

Extracted from the existing Skill_RSI DSH adapter (MIT).
"""

import json
import os
import signal
import subprocess
import time


def mapping(value):
    return value if isinstance(value, dict) else {}


def stop_process_group(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=4)
            return
        except subprocess.TimeoutExpired:
            continue


class SDKError(RuntimeError):
    pass


class SDK:
    def __init__(self, process, selector, stdout, session_id, *, stop=stop_process_group):
        self.process = process
        self.stop = stop
        self.selector = selector
        self.stdout = stdout
        self.session_id = session_id
        self.identity = 0
        self.buffer = bytearray()
        self.last_turn = None
        self.final_response = None

    def send(self, row):
        self.process.stdin.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        self.process.stdin.flush()

    def receive(self, deadline):
        while b"\n" not in self.buffer:
            seconds = deadline - time.monotonic()
            if seconds <= 0 or not self.selector.select(seconds):
                raise TimeoutError("DSH SDK deadline elapsed")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise SDKError("DSH subprocess closed its RPC output")
            self.stdout.write(chunk)
            self.stdout.flush()
            self.buffer.extend(chunk)
        end = self.buffer.index(b"\n")
        line = self.buffer[:end]
        del self.buffer[: end + 1]
        try:
            return mapping(json.loads(line))
        except (ValueError, UnicodeError):
            return {}

    def request(self, method, params, deadline):
        self.identity += 1
        identity = self.identity
        self.send({"jsonrpc": "2.0", "id": identity, "method": method, "params": params})
        while time.monotonic() < deadline:
            row = self.receive(deadline)
            if "method" not in row and row.get("id") == identity:
                if row.get("error"):
                    raise SDKError(f"DSH SDK rejected {method}")
                return row.get("result")
            if "method" in row and "id" in row:
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": row["id"],
                        "error": {
                            "code": -32601,
                            "message": "Interactive requests are unavailable in headless mode",
                        },
                    }
                )
            if row.get("method") == "session.event":
                self.event(mapping(row.get("params")))
        raise TimeoutError("DSH SDK deadline elapsed")

    def event(self, params):
        if params.get("sessionId") != self.session_id:
            return
        row = mapping(params.get("event"))
        data = mapping(row.get("data"))
        if row.get("type") == "turn/end":
            self.last_turn = mapping(data.get("reason")).get("kind")
        elif row.get("type") == "assistant/message":
            message = mapping(data.get("message"))
            blocks = message.get("content") or data.get("content") or []
            if isinstance(blocks, list):
                texts = [
                    item["text"]
                    for item in blocks
                    if isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ]
                if texts:
                    self.final_response = "\n".join(texts)

    def close(self):
        process = self.process
        if process.poll() is None:
            try:
                self.request("shutdown", {}, time.monotonic() + 4)
                process.wait(timeout=4)
            except (OSError, SDKError, TimeoutError, subprocess.TimeoutExpired):
                self.stop(process)
        while self.selector.select(0):
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                break
            self.stdout.write(chunk)


def stop_process(process):
    """Stop a child in its controller's group; the outer executor owns the group."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
