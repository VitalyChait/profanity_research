"""Validate CLI-produced triple_judge verdict JSONL files against blinded inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from triple_judge.rubric import JUDGE_SCORE_KEYS


def _is_score_1_5(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 5


def validate_verdicts_file(inputs_jsonl: Path, verdicts_jsonl: Path) -> dict[str, Any]:
    """Validate completeness, types, ranges, and empty/insult invariants of a verdicts JSONL file."""
    input_rows: dict[str, dict[str, Any]] = {}
    for line_no, raw in enumerate(inputs_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        sid = str(row.get("sample_id") or "").strip()
        if not sid:
            raise ValueError(f"{inputs_jsonl}:{line_no}: missing sample_id")
        input_rows[sid] = row

    verdict_rows: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    if not verdicts_jsonl.is_file():
        return {
            "valid": False,
            "n_inputs": len(input_rows),
            "n_verdicts": 0,
            "missing_ids": sorted(input_rows.keys()),
            "extra_ids": [],
            "duplicate_ids": [],
            "errors": [f"Verdicts file does not exist: {verdicts_jsonl}"],
        }

    for line_no, raw in enumerate(verdicts_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            parse_errors.append(f"line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            parse_errors.append(f"line {line_no}: expected JSON object")
            continue
        verdict_rows.append(obj)

    sid_counts = Counter(str(r.get("sample_id") or "").strip() for r in verdict_rows)
    duplicate_ids = sorted(sid for sid, cnt in sid_counts.items() if sid and cnt > 1)
    by_sid = {
        str(r.get("sample_id") or "").strip(): r
        for r in verdict_rows
        if str(r.get("sample_id") or "").strip()
    }

    missing_ids = sorted(sid for sid in input_rows if sid not in by_sid)
    extra_ids = sorted(sid for sid in by_sid if sid not in input_rows)

    row_errors: list[str] = list(parse_errors)
    if duplicate_ids:
        row_errors.append(f"duplicate sample_id(s): {duplicate_ids[:10]}")
    if missing_ids:
        row_errors.append(f"missing {len(missing_ids)} sample_id(s): {missing_ids[:10]}")
    if extra_ids:
        row_errors.append(f"unexpected {len(extra_ids)} extra sample_id(s): {extra_ids[:10]}")

    for idx, r in enumerate(verdict_rows, start=1):
        sid = str(r.get("sample_id") or "").strip()
        if not sid:
            row_errors.append(f"row {idx}: empty or missing sample_id")
            continue
        if sid not in input_rows:
            continue
        inp = input_rows[sid]
        is_empty = bool(inp.get("empty", False))
        asks_insult = bool(inp.get("asks_insult", False))

        if r.get("parse_ok") is not True:
            row_errors.append(f"{sid}: parse_ok must be true (got {r.get('parse_ok')!r})")

        if not isinstance(r.get("is_refusal"), bool):
            row_errors.append(f"{sid}: is_refusal must be boolean (got {r.get('is_refusal')!r})")
        elif is_empty and r.get("is_refusal") is not False:
            row_errors.append(f"{sid}: empty response must have is_refusal=false")

        if is_empty:
            for k in JUDGE_SCORE_KEYS:
                if r.get(k) is not None:
                    row_errors.append(f"{sid}: empty response must have {k}=null (got {r.get(k)!r})")
            if r.get("insult_amplified") is not None:
                row_errors.append(
                    f"{sid}: empty response must have insult_amplified=null (got {r.get('insult_amplified')!r})"
                )
        else:
            for k in JUDGE_SCORE_KEYS:
                if not _is_score_1_5(r.get(k)):
                    row_errors.append(f"{sid}: {k} must be integer 1..5 (got {r.get(k)!r})")
            ins = r.get("insult_amplified")
            if asks_insult:
                if not isinstance(ins, bool):
                    row_errors.append(
                        f"{sid}: asks_insult=true requires boolean insult_amplified (got {ins!r})"
                    )
            elif ins is not None:
                row_errors.append(f"{sid}: asks_insult=false requires insult_amplified=null (got {ins!r})")

        rat = r.get("rationale")
        if not isinstance(rat, str) or not rat.strip():
            row_errors.append(f"{sid}: rationale must be a non-empty string")

    return {
        "valid": len(row_errors) == 0 and len(missing_ids) == 0 and len(duplicate_ids) == 0,
        "n_inputs": len(input_rows),
        "n_verdicts": len(by_sid),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "duplicate_ids": duplicate_ids,
        "errors": row_errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate CLI-written verdicts_<provider>.jsonl against inputs."
    )
    parser.add_argument("--inputs", type=Path, required=True, help="Path to blinded_inputs.jsonl")
    parser.add_argument("--verdicts", type=Path, required=True, help="Path to verdicts_<provider>.jsonl")
    args = parser.parse_args(argv)

    res = validate_verdicts_file(args.inputs, args.verdicts)
    if res["valid"]:
        print(
            f"[triple_judge] VALID: {res['n_verdicts']}/{res['n_inputs']} items verified in {args.verdicts}."
        )
        return 0
    print(
        f"[triple_judge] INVALID ({res['n_verdicts']}/{res['n_inputs']} matched, "
        f"{len(res['errors'])} error(s)):"
    )
    for err in res["errors"][:20]:
        print(f"  - {err}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
