"""Synthetic container harness: HTTP connectivity and public-path receipt only."""
import json
import os
import sys
from pathlib import Path
from urllib.request import Request, urlopen

endpoint = os.environ["OPENAI_BASE_URL"]
request = Request(endpoint + "/ping", data=b'{}', headers={"Content-Type": "application/json"})
with urlopen(request, timeout=10) as response:
    payload = json.load(response)
receipt = {
    "endpoint": endpoint,
    "argument_endpoint": sys.argv[1].split("=", 1)[1],
    "cwd": str(Path.cwd()),
    "workspace": os.environ["SKILL_RSI_WORKSPACE"],
    "prompt": Path(os.environ["SKILL_RSI_PROMPT_FILE"]).read_text(),
    "private_key_present": "GRADER_SECRET" in os.environ,
    "allowed": os.environ.get("PUBLIC_MODE"),
    "private_file_present": Path("/verification/answers.json").exists(),
    "response": payload,
}
Path("result.json").write_text(json.dumps(receipt))
Path(os.environ["SKILL_RSI_CALL_AUDIT"]).write_text(json.dumps({"calls": 1}))
print("synthetic harness completed")
