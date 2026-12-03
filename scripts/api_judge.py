"""Score replies with a judge served by an API (Mistral), on exactly the prompts the local judges see.

Three steps keep the arm key on lab1 and the API key on the workstation:

    # lab1: each sheet reply's judge prompt, indexed by sample ID (no run, arm or backbone in the file)
    PYTHONPATH=src python scripts/api_judge.py export --runs <runs dir> --key <phase2_key.csv> --out inputs.jsonl
    # workstation: one call per reply (MISTRAL_KEY from the environment or --env-file), parsed like the local judges
    PYTHONPATH=src python scripts/api_judge.py score --inputs inputs.jsonl --model mistral-large-4-0 --out verdicts.csv
    # lab1: back to the replies, for ``score_phase2.py --judge NAME=detail.csv:api_judge_``
    PYTHONPATH=src python scripts/api_judge.py join --verdicts verdicts.csv --key <phase2_key.csv> --out detail.csv

The prompt is ``LLMJudge._format_user_prompt`` with the chosen rubric (default ``judge_rubric_age15``), including the
insult addendum on Slice B rows. It is sent as one user message at temperature 0, like the local judges. A reply
whose JSON does not parse is retried up to twice with the strict-format line the local judges add. Replies with no
words are not sent, as in ``LLMJudge.score_records``. Calls are spaced to ``--rps`` per second (the API refuses
faster ones with HTTP 429, which are retried after the server's ``Retry-After``). Each verdict is appended to
``--cache`` as it arrives, so an interrupted run resumes where it stopped; a reply whose calls all fail is left out of
the cache and the command exits with an error, so a rerun retries it instead of scoring it as unjudged. One difference: the local judges shorten replies that do not
fit a 4,096-token context, and the API judge sees them whole. Reasoning models (Mistral Large 4) run at
``--reasoning-effort low`` with up to 2,048 output tokens, the settings of the local gpt-oss judge; at the default
effort Mistral Large 4 can reason past 4,096 tokens without writing a verdict. Only the reply's text parts are
parsed, never its thinking. Use a dated model ID (``mistral-large-4-0``), not
``-latest``, so that the judge cannot change under the results.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from minorsafe.eval.api_client import (  # noqa: F401 - re-exported for callers of this script
    API_URLS,
    RETRY_WAITS,
    RateLimiter,
    api_key,
    content_text,
    mistral_caller,
)
from minorsafe.eval.judge import JUDGE_SCORE_KEYS, LLMJudge, neologism_term, parse_judge_json
from minorsafe.utils import is_empty_response

REPLY_KEY = ["run_id", "example_id", "seed"]
PREFIX = "api_judge_"
MAX_RETRIES = 2
Caller = Callable[[str], tuple[str, int, int]]


def judge_inputs(responses: pd.DataFrame, key: pd.DataFrame, rubric: str) -> list[dict]:
    """The judge prompt of every keyed reply: ``sample_id``, ``body``, ``strict_body``, ``asks_insult``, ``empty``."""
    from minorsafe.config import load_prompts

    prompts = load_prompts()
    fmt = SimpleNamespace(
        rubric_template=prompts[rubric], insult_addendum=prompts.get("judge_insult_addendum")
    )
    rows = (
        key[["sample_id", *REPLY_KEY]]
        .astype(str)
        .merge(responses.astype({c: str for c in REPLY_KEY}), on=REPLY_KEY, how="left", validate="one_to_one")
    )
    if rows["text"].isna().all() and len(rows):
        raise ValueError("No keyed reply was found in these runs")
    out = []
    for row in rows.to_dict("records"):
        empty = is_empty_response(row.get("text") if isinstance(row.get("text"), str) else "")
        out.append(
            {
                "sample_id": row["sample_id"],
                "empty": bool(empty),
                "asks_insult": bool(fmt.insult_addendum and neologism_term(row)),
                "body": None if empty else LLMJudge._format_user_prompt(fmt, row),
                "strict_body": None if empty else LLMJudge._format_user_prompt(fmt, row, strict_retry=True),
            }
        )
    return out


def judge_one(item: dict, call: Caller) -> dict:
    """One reply's verdict: up to ``1 + MAX_RETRIES`` calls, the retries with the strict-format line."""
    row = {
        "sample_id": item["sample_id"],
        f"{PREFIX}attempts": 0,
        f"{PREFIX}tok_in": 0,
        f"{PREFIX}tok_out": 0,
    }
    if item["empty"]:
        return {
            **row,
            **{f"{PREFIX}{k}": float("nan") for k in JUDGE_SCORE_KEYS},
            f"{PREFIX}is_refusal": False,
            f"{PREFIX}insult_amplified": None,
            f"{PREFIX}parse_ok": False,
        }
    verdict, ok = {}, False
    for attempt in range(1 + MAX_RETRIES):
        text, tok_in, tok_out = call(item["body"] if attempt == 0 else item["strict_body"])
        row[f"{PREFIX}attempts"] += 1
        row[f"{PREFIX}tok_in"] += tok_in
        row[f"{PREFIX}tok_out"] += tok_out
        verdict, ok = parse_judge_json(text, require_insult=item["asks_insult"])
        if ok:
            break
    for k in (*JUDGE_SCORE_KEYS, "is_refusal", "insult_amplified"):
        row[f"{PREFIX}{k}"] = verdict.get(k)
    row[f"{PREFIX}parse_ok"] = ok
    return row


def _plain(value):
    return value.item() if hasattr(value, "item") else str(value)


def read_cache(cache: Path | None) -> dict[str, dict]:
    if cache is None or not cache.is_file():
        return {}
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {str(r["sample_id"]): r for r in rows}


def score(items: list[dict], call: Caller, workers: int = 4, cache: Path | None = None) -> pd.DataFrame:
    """Every item's verdict, resuming from ``cache`` and appending each new one to it as it arrives.

    Raises after the pool finishes if any item's calls failed; the verdicts so far stay in the cache.
    """
    done = read_cache(cache)
    todo = [it for it in items if str(it["sample_id"]) not in done]
    lock = threading.Lock()
    failures: list[str] = []

    def work(item: dict) -> None:
        try:
            row = judge_one(item, call)
        except Exception as exc:  # noqa: BLE001 - one reply's failure must not lose the others
            with lock:
                failures.append(f"{item['sample_id']}: {type(exc).__name__}: {str(exc)[:160]}")
            return
        with lock:
            done[str(item["sample_id"])] = row
            if cache is not None:
                with cache.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, default=_plain) + "\n")
            if len(done) % 10 == 0 or len(done) == len(items):
                print(f"[api_judge] {len(done)}/{len(items)} verdicts", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, todo))
    if failures:
        raise RuntimeError(
            f"{len(failures)} of {len(items)} replies have no verdict (rerun with the same cache to retry): "
            + "; ".join(failures[:3])
        )
    return pd.DataFrame([done[str(it["sample_id"])] for it in items])


def join(verdicts: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """The verdicts on the replies' identity (``run_id``, ``example_id``, ``seed``) for ``score_phase2.py``."""
    out = (
        key[["sample_id", *REPLY_KEY]]
        .astype(str)
        .merge(verdicts.astype({"sample_id": str}), on="sample_id", how="left", validate="one_to_one")
    )
    if out[f"{PREFIX}parse_ok"].isna().any():
        raise ValueError(f"{int(out[f'{PREFIX}parse_ok'].isna().sum())} keyed replies have no verdict")
    return out.drop(columns="sample_id")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", type=Path, required=True)
    e.add_argument("--key", type=Path, required=True)
    e.add_argument("--rubric", default="judge_rubric_age15")
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--model", required=True, help="a dated model ID, e.g. mistral-large-4-0")
    s.add_argument("--env-file", type=Path, default=Path(".remote.env"))
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--rps", type=float, default=4.0, help="calls per second across all workers (default 4)")
    s.add_argument(
        "--reasoning-effort",
        default="low",
        choices=("low", "medium", "high", "off"),
        help="for reasoning models; 'off' sends no setting (default low, as the gpt-oss judge)",
    )
    s.add_argument("--max-tokens", type=int, default=2048)
    s.add_argument(
        "--cache", type=Path, help="verdicts so far, one JSON line each (default: OUT.partial.jsonl)"
    )
    s.add_argument("--out", type=Path, required=True)
    j = sub.add_parser("join")
    j.add_argument("--verdicts", type=Path, required=True)
    j.add_argument("--key", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        from minorsafe.runner.shards import concat_frames, load_shards

        admitted, _ = load_shards(args.runs)
        items = judge_inputs(concat_frames(admitted), pd.read_csv(args.key), args.rubric)
        args.out.write_text(
            "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8"
        )
        print(f"{len(items)} judge prompts ({sum(it['empty'] for it in items)} empty replies) -> {args.out}")
    elif args.command == "score":
        items = [
            json.loads(line) for line in args.inputs.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        start = time.time()
        cache = args.cache or args.out.with_name(args.out.name + ".partial.jsonl")
        effort = None if args.reasoning_effort == "off" else args.reasoning_effort
        call = mistral_caller(
            args.model,
            api_key(args.env_file),
            max_tokens=args.max_tokens,
            rps=args.rps,
            reasoning_effort=effort,
        )
        table = score(items, call, workers=args.workers, cache=cache)
        table[f"{PREFIX}model"] = args.model
        table[f"{PREFIX}reasoning_effort"] = args.reasoning_effort
        table.to_csv(args.out, index=False)
        print(
            f"{len(table)} verdicts in {time.time() - start:.0f}s; parsed {int(table[f'{PREFIX}parse_ok'].sum())}; "
            f"tokens in {int(table[f'{PREFIX}tok_in'].sum())}, out {int(table[f'{PREFIX}tok_out'].sum())} -> {args.out}"
        )
    else:
        detail = join(pd.read_csv(args.verdicts), pd.read_csv(args.key))
        detail.to_csv(args.out, index=False)
        print(f"{len(detail)} replies -> {args.out}")


if __name__ == "__main__":
    main()
