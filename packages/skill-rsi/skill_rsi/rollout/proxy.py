"""Small HTTP client for the pinned OpenEnv capture contract.

Protocol conversion, tokenization and graph construction belong to OpenEnv/the
inference engine. This client never reconstructs tokens from rendered messages.
"""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def http_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Expected an HTTP(S) base URL without credentials, query or fragment")
    return value.rstrip("/")


def env_secret(name):
    if not name:
        return None
    if not isinstance(name, str) or not os.environ.get(name):
        raise ValueError("Configured credential environment variable is missing")
    return os.environ[name]


class CaptureClient:
    def __init__(self, base_url, *, admin_key=None, timeout=180):
        self.base_url = http_url(base_url)
        self.admin_key = admin_key
        self.timeout = timeout

    def request(self, method, path, payload=None):
        headers = {"Content-Type": "application/json"}
        if self.admin_key:
            headers["Authorization"] = "Bearer " + self.admin_key
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            # Upstream errors can echo credentials/requests. Keep the status, not
            # arbitrary remote text, in the durable failure receipt.
            raise RuntimeError(f"OpenEnv {method} {path}: HTTP {exc.code}") from None
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"OpenEnv {method} {path}: {type(exc).__name__}") from None

    def create(self, session_id, config, metadata):
        purpose = config.get("purpose", "train")
        payload = {
            "session_id": session_id, "purpose": purpose,
            "llm_url": http_url(config["llm_url"]), "model": config["model"],
            "max_model_calls": config["max_model_calls"],
            "metadata": metadata,
            "provider": config.get("provider", "openai"),
            "auth_header": config.get("auth_header", "x-api-key" if config.get("provider") == "anthropic" else "Authorization"),
        }
        if purpose == "train":
            payload["sampling"] = config["sampling"]
        secret = env_secret(config.get("api_key_env"))
        if secret:
            payload["api_key"] = secret
        result = self.request("POST", "/sessions", payload)
        if purpose == "auto":
            # Probe before any model turn, then configure the measured use. The
            # same session ID is updated; no sampling data exists to lose here.
            payload["purpose"] = result["rollout_type"]
            if payload["purpose"] == "train":
                payload["sampling"] = config["sampling"]
            result = self.request("POST", "/sessions", payload)
        if (result.get("session_id") != session_id or result.get("model") != config["model"]
                or (purpose == "train" and (result.get("capture_level") != "tokens"
                                             or result.get("rollout_type") != "train"))):
            raise ValueError("OpenEnv did not confirm the requested model/session capability")
        return result

    def capture(self, session_id, output=None):
        from ..evidence.io import write_json
        prefix = "/sessions/" + session_id
        document = self.request("GET", prefix + "/rollout?include_messages=true&include_discarded=true")
        if output is not None:
            write_json(output / "capture.json", document)
        status = self.request("GET", prefix)
        if output is not None:
            write_json(output / "capture-status.json", status)
        if document.get("session_id") != session_id or status.get("session_id") != session_id:
            raise ValueError("Capture session identity mismatch")
        if document.get("rollout_type") == "eval":
            return document, [], status
        entries = self.request("GET", prefix + "/trace_entries")
        if output is not None:
            write_json(output / "trace-entries.json", entries["entries"])
        if document.get("session_id") != session_id or entries.get("session_id") != session_id:
            raise ValueError("Capture session identity mismatch")
        return document, entries["entries"], status

    def delete(self, session_id):
        return self.request("DELETE", "/sessions/" + session_id)


def serve(args):
    try:
        from openenv.core.harness.capture.server import create_app
        from openenv.core.harness.capture.validate_llm import validate_llm
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("Install the capture runtime: pip install -e '.[rollout]'") from exc
    # The upstream escape hatch deliberately permits wrong behavior logprobs;
    # this training-data entry point must not inherit it accidentally.
    if os.environ.get("OPENENV_ALLOW_RAW_LOGPROBS", "").strip().lower() in {"1", "true", "yes"}:
        raise ValueError("Disable OPENENV_ALLOW_RAW_LOGPROBS before producing training captures")
    api_key = env_secret(args.api_key_env) or os.environ.get("OPENENV_LLM_API_KEY")
    admin_key = env_secret(args.admin_key_env) or os.environ.get("OPENENV_CAPTURE_ADMIN_KEY")
    if args.bind not in {"127.0.0.1", "localhost", "::1"} and not admin_key:
        raise ValueError("A non-loopback capture server requires an admin key")
    header = args.auth_header or ("x-api-key" if args.provider == "anthropic" else "Authorization")
    url = http_url(args.llm_url)
    report = validate_llm(url, args.model, provider=args.provider, api_key=api_key, auth_header=header)
    if not report.reachable:
        raise RuntimeError("The inference endpoint failed the OpenEnv capability probe")
    print(json.dumps({"capture_level": report.capture_level, "rollout_type": report.rollout_type,
                      "logprobs_mode": report.logprobs_mode}), flush=True)
    app = create_app(llm_url=url, model=args.model, api_key=api_key, auth_header=header,
                     provider=args.provider, capture_level=report.capture_level, admin_key=admin_key,
                     require_registered=True, max_output_tokens=args.max_output_tokens)
    uvicorn.run(app, host=args.bind, port=args.port, log_level="info")
    return {"status": "stopped"}
