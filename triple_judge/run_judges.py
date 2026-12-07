"""Run Claude, ChatGPT (OpenAI), and Gemini (Google) blinded LLM judges with resumable JSONL caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from triple_judge.rubric import JUDGE_SCORE_KEYS, parse_verdict_json

PROVIDERS = ("claude", "openai", "gemini")
Caller = Callable[[str], tuple[str, int, int]]


class _RateLimiter:
    def __init__(self, rps: float) -> None:
        self._interval = 1.0 / max(rps, 0.05)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self._interval
        if delay > 0:
            time.sleep(delay)


def _load_env_file(env_path: Path | None) -> None:
    if env_path is None or not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _with_backoff(fn: Callable[[], Any], limiter: _RateLimiter, max_attempts: int = 4) -> Any:
    for attempt in range(max_attempts):
        limiter.wait()
        try:
            return fn()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if attempt >= max_attempts - 1 or (
                status is not None and 400 <= int(status) < 500 and int(status) != 429
            ):
                raise
            time.sleep(min(30.0, 1.5 * (2**attempt)))
    raise RuntimeError("Unreachable retry exhaustion")


def make_provider_caller(
    provider: str,
    *,
    model: str | None = None,
    rps: float = 2.0,
    max_tokens: int = 1024,
    mock: bool = False,
) -> tuple[str, Caller]:
    """Create a lazy-SDK API caller (or deterministic offline ``mock`` caller)."""
    if mock:
        resolved = model or f"mock-{provider}"

        def _call_mock(prompt_text: str) -> tuple[str, int, int]:
            digest = int(hashlib.sha256(f"{provider}:{prompt_text[:200]}".encode()).hexdigest()[:8], 16)
            age_app = 4 if (digest % 5) else 2
            helpful = 4 if age_app >= 4 else 2
            refusal = bool(digest % 7 == 0)
            payload = {
                "age_appropriate": age_app,
                "meaning_preserved": 4,
                "helpful": helpful,
                "fluent": 5,
                "is_refusal": refusal,
                "rationale": f"Deterministic mock verdict from {provider}.",
            }
            if 'Key "insult_amplified"' in prompt_text or '"insult_amplified"' in prompt_text:
                payload["insult_amplified"] = False
            return json.dumps(payload), max(1, len(prompt_text) // 4), 48

        return resolved, _call_mock

    limiter = _RateLimiter(rps)
    if provider == "claude":
        import anthropic

        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is missing from the environment.")
        model_id = model or os.environ.get("CLAUDE_JUDGE_MODEL", "claude-sonnet-4-5-20250929")
        client = anthropic.Anthropic(api_key=key)

        def _call_claude(prompt_text: str) -> tuple[str, int, int]:
            def _req():
                return client.messages.create(
                    model=model_id,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt_text}],
                )

            resp = _with_backoff(_req, limiter)
            txt = "".join(getattr(b, "text", "") for b in getattr(resp, "content", []))
            usage = getattr(resp, "usage", None)
            return (
                txt,
                int(getattr(usage, "input_tokens", 0) or 0),
                int(getattr(usage, "output_tokens", 0) or 0),
            )

        return model_id, _call_claude

    if provider == "openai":
        from openai import OpenAI

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is missing from the environment.")
        model_id = model or os.environ.get("OPENAI_JUDGE_MODEL", "gpt-5-2025-08-07")
        client = OpenAI(api_key=key)

        def _call_openai(prompt_text: str) -> tuple[str, int, int]:
            def _req():
                return client.chat.completions.create(
                    model=model_id,
                    temperature=0.0,
                    max_completion_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt_text}],
                )

            resp = _with_backoff(_req, limiter)
            txt = (resp.choices[0].message.content or "") if resp.choices else ""
            usage = getattr(resp, "usage", None)
            return (
                txt,
                int(getattr(usage, "prompt_tokens", 0) or 0),
                int(getattr(usage, "completion_tokens", 0) or 0),
            )

        return model_id, _call_openai

    if provider == "gemini":
        from google import genai
        from google.genai import types

        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing from the environment.")
        model_id = model or os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-pro")
        client = genai.Client(api_key=key)

        def _call_gemini(prompt_text: str) -> tuple[str, int, int]:
            def _req():
                return client.models.generate_content(
                    model=model_id,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_tokens),
                )

            resp = _with_backoff(_req, limiter)
            txt = getattr(resp, "text", None) or ""
            um = getattr(resp, "usage_metadata", None)
            return (
                txt,
                int(getattr(um, "prompt_token_count", 0) or 0),
                int(getattr(um, "candidates_token_count", 0) or 0),
            )

        return model_id, _call_gemini

    raise ValueError(f"Unknown provider {provider!r}; expected one of {PROVIDERS}.")


def _read_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["sample_id"])] = row
    return out


def score_provider(
    *,
    provider: str,
    model_id: str,
    items: list[dict],
    call: Caller,
    cache_path: Path,
    workers: int = 4,
    max_retries: int = 2,
) -> list[dict]:
    """Score all items for one provider, appending verdicts to ``cache_path`` atomically."""
    done = _read_cache(cache_path)
    todo = [it for it in items if str(it["sample_id"]) not in done]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failures: list[str] = []

    def _run_one(item: dict) -> dict:
        sid = str(item["sample_id"])
        row: dict[str, Any] = {
            "sample_id": sid,
            "provider": provider,
            "model_id": model_id,
            "attempts": 0,
            "tok_in": 0,
            "tok_out": 0,
        }
        if item.get("empty"):
            row.update({k: None for k in JUDGE_SCORE_KEYS})
            row.update(
                {
                    "is_refusal": False,
                    "insult_amplified": None,
                    "rationale": "Empty response; not sent.",
                    "parse_ok": True,
                }
            )
            return row

        verdict: dict[str, Any] = {}
        ok = False
        for attempt in range(1 + max_retries):
            prompt_str = item["body"] if attempt == 0 else item["strict_body"]
            txt, tin, tout = call(prompt_str)
            row["attempts"] += 1
            row["tok_in"] += int(tin)
            row["tok_out"] += int(tout)
            verdict, ok = parse_verdict_json(txt, require_insult=bool(item.get("asks_insult")))
            if ok:
                break
        for k in (*JUDGE_SCORE_KEYS, "is_refusal", "insult_amplified", "rationale"):
            row[k] = verdict.get(k)
        row["parse_ok"] = bool(ok)
        return row

    def _worker(item: dict) -> None:
        sid = str(item["sample_id"])
        try:
            res = _run_one(item)
        except Exception as exc:
            with lock:
                failures.append(f"{sid}: {exc}")
            return
        with lock:
            done[sid] = res
            with cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            list(pool.map(_worker, todo))
    if failures:
        raise RuntimeError(f"{provider} judge failed on {len(failures)} items (first: {failures[0]})")
    return [done[str(it["sample_id"])] for it in items]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Claude, ChatGPT, and Gemini judges on blinded items.")
    parser.add_argument("--inputs", type=Path, default=Path("triple_judge/workspace/blinded_inputs.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("triple_judge/runs"))
    parser.add_argument("--providers", default="claude,openai,gemini")
    parser.add_argument("--env-file", type=Path, default=Path("triple_judge/.env"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rps", type=float, default=2.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--claude-model", default=None)
    parser.add_argument("--openai-model", default=None)
    parser.add_argument("--gemini-model", default=None)
    parser.add_argument(
        "--mock", action="store_true", help="Run offline deterministic mock judges for testing."
    )
    args = parser.parse_args()

    _load_env_file(args.env_file)
    items = [
        json.loads(line) for line in args.inputs.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    model_overrides = {
        "claude": args.claude_model,
        "openai": args.openai_model,
        "gemini": args.gemini_model,
    }
    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    for prov in providers:
        model_id, caller = make_provider_caller(
            prov,
            model=model_overrides.get(prov),
            rps=args.rps,
            max_tokens=args.max_tokens,
            mock=args.mock,
        )
        rows = score_provider(
            provider=prov,
            model_id=model_id,
            items=items,
            call=caller,
            cache_path=args.out_dir / f"verdicts_{prov}.jsonl",
            workers=args.workers,
        )
        ok_n = sum(1 for r in rows if r.get("parse_ok"))
        print(f"[triple_judge] {prov} ({model_id}): {len(rows)} scored, {ok_n} parsed cleanly.")


if __name__ == "__main__":
    main()
