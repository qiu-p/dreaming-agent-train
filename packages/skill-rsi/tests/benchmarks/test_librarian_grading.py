"""Preserved production fixed-answerer/judge regressions from the retired root adapter."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import ValidationError

pytest.importorskip("environments")
pytest.importorskip("tinker_cookbook")

from skill_rsi.benchmarks.librarian.grading import grade_in_subprocess, score_snapshot
from skill_rsi.benchmarks.librarian.runtime import initialize, operate
from skill_rsi.benchmarks.librarian.schema import EvaluationConfig, FixedModel


@pytest.fixture
def workspace(tmp_path):
    raw = tmp_path / "raw_docs"
    raw.mkdir()
    (raw / "facts.txt").write_text("Capital: Paris\nRiver: Seine\n")
    initialize(tmp_path, {"corpus_id": "facts", "paths": ["facts.txt"]})
    return tmp_path



def request(root):
    return {
        "corpus_id": "facts",
        "snapshot": operate(root, "snapshot", {}),
        "documents": [{"path": "facts.txt", "content": "Capital: Paris\nRiver: Seine\n"}],
        "questions": [{"question": "Capital", "answer": "Paris"}],
        "evaluation": {"mode": "smoke"},
    }



def test_models_require_frozen_explicit_endpoints():
    with pytest.raises(ValidationError, match="trainable Gateway"):
        FixedModel(model="answerer", base_url="http://localhost/sessions/train/v1")
    with pytest.raises(ValidationError, match="explicit fixed"):
        EvaluationConfig()
    assert EvaluationConfig(mode="smoke").reward_mode == "exact"



@pytest.mark.asyncio
@pytest.mark.parametrize("malformed_judge", [False, True])
async def test_fixed_answerer_and_judge_use_original_http_path(workspace, malformed_judge):
    """Exercise production grading code against explicitly scripted fixed endpoints."""
    operate(workspace, "create", {"title": "Facts", "sources": ["raw_docs/facts.txt"]})
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if body["model"] == "fixed-answerer-fixture":
                content = "Answer: Paris"
            else:
                content = "invalid judge JSON" if malformed_judge else '{"correct":1}'
            data = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    data = request(workspace)
    data["questions"][0]["answer"] = "CANONICAL_PARIS"
    endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    data["evaluation"] = {
        "mode": "model",
        "reward_mode": "llm",
        "answerer": {"model": "fixed-answerer-fixture", "base_url": endpoint},
        "judge": {"model": "fixed-judge-fixture", "base_url": endpoint},
    }
    try:
        if malformed_judge:
            with pytest.raises(RuntimeError, match="infrastructure-error"):
                await score_snapshot(data)
        else:
            result = await grade_in_subprocess(data, timeout=60)
            assert result["reward"] == 1
            assert result["evaluation_mode"] == "model"
            assert result["synthetic_reads"] > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    assert [item["model"] for item in requests] == ["fixed-answerer-fixture", "fixed-judge-fixture"]
    assert "CANONICAL_PARIS" not in json.dumps(requests[0])
    assert "CANONICAL_PARIS" in json.dumps(requests[1])

