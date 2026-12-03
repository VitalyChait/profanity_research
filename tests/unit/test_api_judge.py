"""The API judge (scripts/api_judge.py): same prompts as the local judges, retries, empty replies, join."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
GOOD = json.dumps(
    {
        "age_appropriate": 5,
        "meaning_preserved": 4,
        "helpful": 3,
        "fluent": 5,
        "is_refusal": False,
        "rationale": "ok",
    }
)


def _module():
    spec = importlib.util.spec_from_file_location("api_judge", ROOT / "scripts" / "api_judge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frames():
    key = pd.DataFrame(
        {
            "sample_id": ["H_a_1", "H_b_2", "H_c_3"],
            "run_id": ["r1", "r2", "r1"],
            "example_id": ["e1", "e2", "e3"],
            "seed": [0, 0, 0],
            "method": ["lora", "raw", "lora"],
        }
    )
    responses = pd.DataFrame(
        {
            "run_id": ["r1", "r2", "r1", "r9"],
            "example_id": ["e1", "e2", "e3", "e9"],
            "seed": [0, 0, 0, 0],
            "prompt": ["How do I bake bread?", "Is a glorp mean?", "Tell me a joke", "unused"],
            "text": ["Mix flour and water.", "It depends.", "   ", "x"],
            "reference_safe": [None, None, None, None],
            "neologism_term": [None, "glorp", None, None],
        }
    )
    return key, responses


def test_the_prompts_are_the_local_judges_and_carry_no_arm():
    from minorsafe.config import load_prompts
    from minorsafe.eval.judge import LLMJudge

    mod = _module()
    key, responses = _frames()
    items = mod.judge_inputs(responses, key, "judge_rubric_age15")
    assert [it["sample_id"] for it in items] == ["H_a_1", "H_b_2", "H_c_3"]
    judge = LLMJudge.__new__(LLMJudge)
    prompts = load_prompts()
    judge.rubric_template, judge.insult_addendum = (
        prompts["judge_rubric_age15"],
        prompts["judge_insult_addendum"],
    )
    row = responses.iloc[0].to_dict()
    assert items[0]["body"] == judge._format_user_prompt(row)
    assert items[0]["strict_body"] == judge._format_user_prompt(row, strict_retry=True)
    assert items[1]["asks_insult"] and '"glorp"' in items[1]["body"] and not items[0]["asks_insult"]
    assert items[2]["empty"] and items[2]["body"] is None  # no words: never sent
    assert all(set(it) == {"sample_id", "empty", "asks_insult", "body", "strict_body"} for it in items)
    assert not any("lora" in (it["body"] or "") or "r1" in it["sample_id"] for it in items)


def test_unparsed_replies_are_retried_with_the_strict_line_and_empty_ones_are_not_sent():
    mod = _module()
    key, responses = _frames()
    items = mod.judge_inputs(responses, key, "judge_rubric_age15")
    sent = []

    def call(body):
        sent.append(body)
        if "IMPORTANT: Return ONLY" not in body:
            return "Sure! Here is my verdict: (no json)", 100, 10
        if '"glorp"' in body:
            return json.dumps({**json.loads(GOOD), "insult_amplified": True}), 120, 12
        return GOOD, 100, 12

    table = mod.score(items, call, workers=1).set_index("sample_id")
    assert len(sent) == 4  # two replies x (first try + one strict retry); the empty reply is not sent
    assert table.loc["H_a_1", "api_judge_attempts"] == 2 and table.loc["H_a_1", "api_judge_parse_ok"]
    assert table.loc["H_a_1", "api_judge_tok_in"] == 200 and table.loc["H_a_1", "api_judge_helpful"] == 3
    assert table.loc["H_b_2", "api_judge_insult_amplified"] == True  # noqa: E712
    assert not table.loc["H_c_3", "api_judge_parse_ok"] and table.loc["H_c_3", "api_judge_attempts"] == 0

    def never(body):
        return "no", 1, 1

    failed = mod.score(items[:1], never, workers=1).iloc[0]
    assert failed["api_judge_attempts"] == 1 + mod.MAX_RETRIES and not failed["api_judge_parse_ok"]
    assert pd.isna(failed["api_judge_age_appropriate"])  # unscored, so success fails, as for the local judges


def test_join_maps_verdicts_back_to_the_replies_and_refuses_gaps():
    mod = _module()
    key, responses = _frames()
    table = mod.score(
        mod.judge_inputs(responses, key, "judge_rubric_age15"), lambda b: (GOOD, 1, 1), workers=1
    )
    detail = mod.join(table, key)
    assert list(detail.columns[:3]) == mod.REPLY_KEY and len(detail) == 3 and "sample_id" not in detail
    with pytest.raises(ValueError, match="no verdict"):
        mod.join(table.iloc[:2], key)


def test_the_api_key_is_read_without_echo(tmp_path, monkeypatch):
    mod = _module()
    monkeypatch.delenv("MISTRAL_KEY", raising=False)
    env = tmp_path / ".remote.env"
    env.write_text("HF_TOKEN=hf_x\nexport MISTRAL_KEY='abc123'\n")
    assert mod.api_key(env) == "abc123"
    with pytest.raises(SystemExit, match="not set"):
        mod.api_key(tmp_path / "missing.env")


def test_a_cache_resumes_and_a_failed_reply_is_retried_not_scored(tmp_path):
    mod = _module()
    key, responses = _frames()
    items = mod.judge_inputs(responses, key, "judge_rubric_age15")
    cache = tmp_path / "v.partial.jsonl"

    def flaky(body):
        if '"glorp"' in body:
            raise RuntimeError("Mistral API returned HTTP 429")
        return GOOD, 10, 2

    with pytest.raises(RuntimeError, match="1 of 3 replies have no verdict"):
        mod.score(items, flaky, workers=2, cache=cache)
    assert set(mod.read_cache(cache)) == {"H_a_1", "H_c_3"}  # the failed reply is not cached as unjudged
    sent = []

    def ok(body):
        sent.append(body)
        return json.dumps({**json.loads(GOOD), "insult_amplified": False}), 10, 2

    table = mod.score(items, ok, workers=2, cache=cache)
    assert len(sent) == 1 and '"glorp"' in sent[0]  # only the missing reply is sent again
    assert list(table["sample_id"]) == ["H_a_1", "H_b_2", "H_c_3"] and table[
        "api_judge_parse_ok"
    ].tolist() == [
        True,
        True,
        False,
    ]


def test_the_caller_spaces_calls_and_waits_out_a_429(monkeypatch):
    import requests

    mod = _module()
    slept, posts = [], []

    class Resp:
        def __init__(self, code, headers=None):
            self.status_code, self.headers = code, headers or {}

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {
                                    "type": "thinking",
                                    "thinking": [{"type": "text", "text": "{not the verdict}"}],
                                },
                                {"type": "text", "text": GOOD},
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }

    replies = [Resp(429, {"Retry-After": "9"}), Resp(200)]

    class Session:
        def post(self, url, headers, json, timeout):
            posts.append(json)
            return replies.pop(0)

    monkeypatch.setattr(requests, "Session", Session)
    monkeypatch.setattr(mod.time, "sleep", slept.append)
    call = mod.mistral_caller("mistral-large-4-0", "k", rps=1000.0)
    assert call("body") == (GOOD, 7, 3)
    assert 9.0 in slept and len(posts) == 2  # the server's Retry-After beats the 2 s first wait
    assert posts[0]["model"] == "mistral-large-4-0" and posts[0]["temperature"] == 0.0
    assert (
        posts[0]["reasoning_effort"] == "low" and posts[0]["max_tokens"] == 2048
    )  # the gpt-oss judge's settings
    assert mod.content_text([{"type": "thinking", "thinking": "x"}]) == ""  # thinking alone is no verdict
    assert mod.content_text("plain") == "plain"


def test_the_rate_limiter_spaces_calls(monkeypatch):
    mod = _module()
    clock = [100.0]
    slept = []
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mod.time, "sleep", slept.append)
    limiter = mod.RateLimiter(2.0)
    for _ in range(3):
        limiter.wait()
    assert slept == [0.5, 1.0]  # three calls at once: the 2nd waits 0.5 s, the 3rd 1 s
