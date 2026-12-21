"""Bounded Chat Completions requests for the local harness."""

import json
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class APIError(Exception):
    """Sanitized failure for a single model request."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, settings, api_key=None):
        base_url = settings["base_url"].rstrip("/")
        url = urlsplit(base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid Chat Completions base URL")
        self.url = base_url
        if not url.path.endswith("/chat/completions"):
            prefix = "" if url.path.endswith("/v1") else "/v1"
            self.url += prefix + "/chat/completions"
        self.timeout = settings["timeout"]
        self.parameters = {
            field: settings[field] for field in ("model", "temperature", "reasoning_effort")
        }
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.opener = build_opener(NoRedirect)

    def __call__(self, messages, tools, max_tokens):
        payload = dict(self.parameters, messages=messages, max_tokens=max_tokens)
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        request = Request(self.url, json.dumps(payload).encode(), self.headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            with exc:
                if exc.code in (400, 413):
                    try:
                        body = exc.read(8192).lower()
                    except (OSError, HTTPException):
                        raise APIError("api_error") from None
                    if b"context" in body and any(
                        term in body for term in (b"length", b"size", b"window", b"exceed")
                    ):
                        raise APIError("context_budget_exceeded") from None
            raise APIError("api_error") from None
        except (URLError, OSError, HTTPException, ValueError):
            raise APIError("api_error") from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise APIError("invalid_response")
        try:
            return json.loads(raw)
        except (ValueError, RecursionError):
            raise APIError("invalid_response") from None
