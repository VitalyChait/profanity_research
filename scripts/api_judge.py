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
words are not sent, as in ``LLMJudge.score_records``. One difference: the local judges shorten replies that do not
fit a 4,096-token context, and the API judge sees them whole. Use a dated model ID (``mistral-large-4-0``), not
``-latest``, so that the judge cannot change under the results.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from minorsafe.eval.judge import JUDGE_SCORE_KEYS, LLMJudge, neologism_term, parse_judge_json
from minorsafe.utils import is_empty_response

REPLY_KEY = ["run_id", "example_id", "seed"]
PREFIX = "api_judge_"
MAX_RETRIES = 2
API_URL = "https://api.mistral.ai/v1/chat/completions"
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


def mistral_caller(model: str, api_key: str, max_tokens: int = 512, timeout: float = 120.0) -> Caller:
    import requests

    session = requests.Session()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def call(body: str) -> tuple[str, int, int]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": body}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "random_seed": 0,
        }
        for wait in (2, 5, 15, 30, 60, None):
            resp = session.post(API_URL, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                usage = data.get("usage") or {}
                text = data["choices"][0]["message"]["content"]
                return (
                    str(text or ""),
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            if resp.status_code in (429, 500, 502, 503, 504) and wait is not None:
                time.sleep(wait)
                continue
            raise RuntimeError(
                f"Mistral API returned HTTP {resp.status_code}"
            )  # the body may echo the request
        raise RuntimeError("unreachable")

    return call


def api_key(env_file: Path | None) -> str:
    """``MISTRAL_KEY`` from the environment, else from the env file; never printed."""
    if os.environ.get("MISTRAL_KEY"):
        return os.environ["MISTRAL_KEY"]
    if env_file is not None and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "MISTRAL_KEY" and value.strip():
                return value.strip().strip("'\"")
    raise SystemExit("MISTRAL_KEY is not set (environment or --env-file)")


def score(items: list[dict], call: Caller, workers: int = 4) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda it: judge_one(it, call), items))
    return pd.DataFrame(rows)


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
        table = score(items, mistral_caller(args.model, api_key(args.env_file)), workers=args.workers)
        table[f"{PREFIX}model"] = args.model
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
