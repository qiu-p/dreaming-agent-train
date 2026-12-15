"""Bounded model proposals over the policy's public event and state only.

The caller owns reservations and runs this function outside database transactions.
A Gateway session is supplied by the episode runner; no capture proxy or tokenizer
is created here and failed requests are never retried implicitly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..components.manifest import canonical, sha256


class ModelPolicyError(RuntimeError):
    """A model call failed or did not return a bounded valid proposal."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def propose_model(context):
    """Return the existing reason/action/state contract, with invocation evidence."""
    call = {"operation_key": context.operation_key, "status": "pending"}
    context.model_call = call
    try:
        base = os.environ.get("SKILL_RSI_POLICY_BASE_URL", "").rstrip("/")
        key = os.environ.get("SKILL_RSI_POLICY_API_KEY", "")
        model = os.environ.get("SKILL_RSI_POLICY_MODEL", "")
        parsed = urlsplit(base)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or not key
            or not model
        ):
            raise ValueError("An episode-bound policy endpoint, model and API key are required")
        call["model"] = model
        budget = context.release.manifest["budget"]
        # Model policies must choose an explicit budget. The legacy 250 ms
        # synchronous component default is deliberately not used for HTTP.
        timeout = budget["max_decision_ms"] / 1000
        instructions = context.artifact_file(context.release.manifest["entrypoint"]).decode("utf-8")
        public = {
            "event": {
                "host": context.event.host,
                "boundary": context.event.boundary,
                "input_version": context.event.input_version,
                "payload": context.event.payload,
            },
            "state": context.state,
            "options": context.options,
            "allowed_action": context.release.manifest["action"],
        }
        system = (
            "Decide a memory/context intervention for the current public event. "
            "Return one JSON object with only reason (string), action (object or null), "
            "and optional state (object). The action must match allowed_action.kind "
            "and its fixed target when present; action requires target and payload. "
            "Use action=null when no intervention is useful. Do not emit tool calls.\n\n" + instructions
        )
        body = canonical(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": canonical(public).decode("utf-8")},
                ],
                "max_tokens": budget.get("max_model_tokens", 1024),
                "temperature": 1.0,
            }
        )
        if len(body) > min(context.budget["max_input_bytes"], 8 * 1024 * 1024):
            raise ValueError("Policy model request exceeds max_input_bytes")
        # The HTTP envelope may include token IDs/logprobs/top-k candidates.
        # Those are capture metadata, independent of the much smaller action and
        # policy-state budgets enforced by the runtime after parsing the proposal.
        maximum = budget.get("max_model_response_bytes", 16 * 1024 * 1024)
        # A short-lived transport process enforces a wall-clock deadline even
        # during DNS or a server dribbling headers/body. Secrets travel on stdin,
        # never command arguments. subprocess.run kills/reaps the child on timeout.
        transport = subprocess.run(
            [sys.executable, "-m", "skill_rsi.runtime.model_policy", "--request"],
            input=canonical(
                {
                    "url": base + "/chat/completions",
                    "key": key,
                    "operation_key": context.operation_key,
                    "body": body.decode("utf-8"),
                    "timeout": timeout,
                    "max_response": maximum,
                }
            ),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if transport.returncode:
            raise ModelPolicyError("Policy model transport failed")
        document = json.loads(transport.stdout)
        if not isinstance(document, dict):
            raise ValueError("Policy model response must be an object")
        choices = document.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("Policy model must return exactly one choice")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise ValueError("Policy model choice must contain a message")
        message = choice["message"]
        if choice.get("finish_reason") != "stop" or message.get("tool_calls"):
            raise ValueError("Policy model response is incomplete or contains tool calls")
        content = message.get("content")
        if not isinstance(content, str):
            raise ValueError("Policy model content must be a JSON string")
        result = json.loads(content)
        if (
            not isinstance(result, dict)
            or set(result) - {"reason", "action", "state"}
            or not isinstance(result.get("reason"), str)
            or "action" not in result
            or result["action"] is not None
            and not isinstance(result["action"], dict)
        ):
            raise ValueError("Policy model returned an invalid proposal object")
        canonical(result)  # Reject NaN/Infinity before any state or action is used.
        action = result.get("action")
        if action is not None and action.get("kind") == "replace_tool_result":
            payload = action.get("payload")
            original = context.event.payload.get("text")
            if not isinstance(payload, dict) or not isinstance(original, str):
                raise ValueError("Tool replacement requires a visible original text")
            handle = context.store_original(original, context.event.payload.get("source_ref"))
            # Retrieval identity is owned by the runtime, never by model text.
            payload.update(
                handle=handle,
                original_digest=sha256(original.encode("utf-8")),
                total_lines=len(original.split("\n")),
            )
        if isinstance(document.get("id"), str):
            call["response_id"] = document["id"][:256]
        call["status"] = "completed"
        return result
    except (
        ModelPolicyError,
        subprocess.SubprocessError,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        call.update(status="failed", error_type=type(error).__name__)
        # Do not expose credentials, endpoint URLs, response bodies or HTTP error
        # pages through durable receipts or CLI logs.
        raise ModelPolicyError("Policy model request or proposal validation failed") from error


def _transport_main():
    """Private stdin/stdout HTTP transport; no artifact or environment discovery."""
    try:
        raw = sys.stdin.buffer.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Request too large")
        settings = json.loads(raw)
        request = Request(
            settings["url"],
            data=settings["body"].encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + settings["key"],
                "X-Skill-RSI-Operation-Key": settings["operation_key"],
            },
        )
        maximum = settings["max_response"]
        with build_opener(_NoRedirect()).open(request, timeout=settings["timeout"]) as response:
            payload = response.read(maximum + 1)
        if len(payload) > maximum:
            raise ValueError("Response too large")
        document = json.loads(payload)
        sys.stdout.buffer.write(canonical(document))
        return 0
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, TypeError):
        return 1  # Never print upstream error pages, endpoint URLs or credentials.


if __name__ == "__main__":
    raise SystemExit(_transport_main() if sys.argv[1:] == ["--request"] else 2)
