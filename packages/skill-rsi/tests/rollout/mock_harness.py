"""Synthetic loop-owning harness; no external API or credentials."""

import json
import os
from pathlib import Path
import sys
from urllib.request import Request, urlopen

dialect = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "ok"
base = os.environ["SKILL_RSI_CAPTURE_URL"]
key = os.environ["SKILL_RSI_CAPTURE_SESSION"]
model = os.environ["SKILL_RSI_MODEL"]
tool = {"name": "write_file", "description": "write a file", "parameters": {"type": "object", "properties": {}}}
messages = [{"role": "user", "content": "synthetic task"}]
audit = []
for step in range(2):
    if dialect == "messages":
        path = "/v1/messages"
        body = {"model": model, "max_tokens": 32, "messages": messages,
                "tools": [{"name": tool["name"], "description": tool["description"], "input_schema": tool["parameters"]}]}
    elif dialect == "responses":
        path = "/v1/responses"
        body = {"model": model, "input": messages, "tools": [{"type": "function", **tool}]}
    elif dialect == "google":
        path = "/v1beta/models/" + model + ":generateContent"
        body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user",
                              "parts": [{"text": m["content"]}]} for m in messages],
                "tools": [{"functionDeclarations": [tool]}]}
    else:
        path = "/v1/chat/completions"
        body = {"model": model, "messages": messages, "tools": [{"type": "function", "function": tool}]}
    req = Request(base + path, data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urlopen(req, timeout=15) as response:
        json.load(response)
    audit.append({"prompt_tokens": 3 if step == 0 else 6, "completion_tokens": 2})
    if mode == "fail":
        sys.exit(7)
    history_text = "a b\n" if mode == "rewrite" else "a  b\n"
    messages += [{"role": "assistant", "content": history_text}, {"role": "user", "content": "continue"}]
Path("result.txt").write_text("synthetic result\n")
if mode == "bad-audit":
    audit.pop()
Path(os.environ["SKILL_RSI_CALL_AUDIT"]).write_text(json.dumps(audit))
