import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch as mock

from skill_rsi.rollout.compaction import summarize
from skill_rsi.rollout.tools import _provider

order = json.loads(Path("state/librarian/inputs/order.json").read_text())
os.environ["SKILL_RSI_TOOL_BASE_URL"] = "http://127.0.0.1:8101/v1"
answer = {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
with tempfile.TemporaryDirectory() as t:
    w = Path(t) / "w"
    shutil.copytree(Path("state/librarian/train-suite/public") / order[0], w)
    provider = _provider("librarian", w)
    snap = (w / "state.json").read_bytes()
    source = json.loads((w / "manifest.json").read_text())["paths"][0]
    from environments.synthetic_fs import clients

    with mock.object(clients, "urlopen_json_with_retry", return_value=answer) as request:
        x = provider.call("create", dict(label="test", sources=[source]))
        print(x.status, x.text[:120], request.call_count)
        assert x.status == "error" and "Provider filtered" in x.text and request.call_count == 1
        assert (w / "state.json").read_bytes() == snap
        assert provider.call("list", {}).status == "ok"
    assert clients._openai_compatible_response_text({"choices": [{"message": {"content": "ok"}}]}) == "ok"
    with mock("skill_rsi.rollout.compaction.urlopen", return_value=io.BytesIO(json.dumps(answer).encode())):
        assert "filtering" in summarize(
            dict(
                base_url=os.environ["SKILL_RSI_TOOL_BASE_URL"],
                model="fixed-writer",
                max_tokens=1024,
                timeout_seconds=30,
            ),
            [],
        )
print("FILTER_TEST_PASS")
