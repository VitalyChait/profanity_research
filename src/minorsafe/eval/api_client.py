"""Chat-completion client for judges served by an API (Mistral), shared by ``LLMJudge`` and ``scripts/api_judge.py``.

Settings match the local gpt-oss judge: temperature 0, ``reasoning_effort=low`` and up to 2,048 output tokens. At
the default effort Mistral Large 4 can reason past 4,096 tokens without writing a verdict (IMPROVEMENTS 67). Only
the reply's text parts are returned, never its thinking. Calls from all threads are spaced to ``rps`` per second;
HTTP 429 and 5xx answers are retried after the server's ``Retry-After``. The key comes from ``MISTRAL_KEY`` and is
never logged; an error names only the HTTP status, because the body may echo the request.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

API_URLS = {"mistral": "https://api.mistral.ai/v1/chat/completions"}
API_REASONING_EFFORT = "low"
API_MIN_OUTPUT_TOKENS = 2048
RETRY_WAITS = (2, 5, 10, 20, 40, 60, 60, 60)
Caller = Callable[[str], tuple[str, int, int]]


class RateLimiter:
    """Spaces calls from all threads at least ``1 / rps`` seconds apart."""

    def __init__(self, rps: float) -> None:
        self.interval = 1.0 / rps if rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next)
            self._next = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


def content_text(content) -> str:
    """The answer of a chat reply: a string, or the ``text`` parts of a list that may also hold ``thinking``."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def _retry_after(resp) -> float:
    try:
        return float(resp.headers.get("Retry-After", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def api_key(env_file: Path | None = None) -> str:
    """``MISTRAL_KEY`` from the environment, else from ``env_file``; never printed."""
    if os.environ.get("MISTRAL_KEY"):
        return os.environ["MISTRAL_KEY"]
    if env_file is not None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "MISTRAL_KEY" and value.strip():
                return value.strip().strip("'\"")
    raise SystemExit("MISTRAL_KEY is not set (environment or --env-file)")


def mistral_caller(
    model: str,
    api_key: str,
    max_tokens: int = API_MIN_OUTPUT_TOKENS,
    timeout: float = 300.0,
    rps: float = 4.0,
    reasoning_effort: str | None = API_REASONING_EFFORT,
) -> Caller:
    """A function from one user message to ``(answer text, prompt tokens, completion tokens)``."""
    import requests

    session = requests.Session()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    limiter = RateLimiter(rps)

    def call(body: str) -> tuple[str, int, int]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": body}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "random_seed": 0,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        for wait in (*RETRY_WAITS, None):
            limiter.wait()
            try:
                resp = session.post(API_URLS["mistral"], headers=headers, json=payload, timeout=timeout)
            except requests.RequestException:
                if wait is None:
                    raise
                time.sleep(wait)
                continue
            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage") or {}
                text = content_text(data["choices"][0]["message"]["content"])
                return (
                    str(text or ""),
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            if resp.status_code in (429, 500, 502, 503, 504) and wait is not None:
                time.sleep(max(wait, _retry_after(resp)))
                continue
            raise RuntimeError(
                f"Mistral API returned HTTP {resp.status_code}"
            )  # the body may echo the request
        raise RuntimeError("unreachable")

    return call


def api_engine_settings(spec) -> dict | None:
    """What an API judge changes about scoring, for the evaluator identity; None for local judges."""
    provider = getattr(spec, "api", None)
    if not provider:
        return None
    return {
        "provider": provider,
        "model": spec.hf_id,
        "temperature": 0.0,
        "reasoning_effort": API_REASONING_EFFORT,
        "min_output_tokens": API_MIN_OUTPUT_TOKENS,
    }
