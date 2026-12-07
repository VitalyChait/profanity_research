"""Export blinded annotation items (strip model/arm/label metadata) and save private key CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from triple_judge.rubric import format_judge_prompt, load_rubric_templates


def _stable_id(key: str, length: int = 12) -> str:
    return "tj_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:length]


def _prompt_text(row: dict) -> str:
    turns_json = row.get("turns_json")
    if isinstance(turns_json, str) and turns_json.strip().startswith("["):
        try:
            turns = json.loads(turns_json)
            lines = [f"{t.get('role', 'user')}: {t.get('content', '')}" for t in turns]
            if len(lines) > 1:
                return "\n".join(lines)
        except Exception:
            pass
    return str(row.get("prompt") or "")


def _load_source_frame(runs_dir: Path | None, parquet_path: Path | None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if parquet_path is not None:
        df = pd.read_parquet(parquet_path)
        if "run_id" not in df.columns:
            df["run_id"] = parquet_path.stem
        frames.append(df)
    if runs_dir is not None:
        for pq in sorted(Path(runs_dir).rglob("responses.parquet")):
            df = pd.read_parquet(pq)
            if "run_id" not in df.columns:
                df["run_id"] = pq.parent.name
            frames.append(df)
    if not frames:
        raise FileNotFoundError("No responses.parquet or input parquet file found.")
    return pd.concat(frames, ignore_index=True)


def export_blinded_dataset(
    *,
    out_jsonl: Path,
    key_csv: Path,
    runs_dir: Path | None = None,
    parquet_path: Path | None = None,
    sample_n: int = 0,
    seed: int = 13,
    rubric_key: str = "judge_rubric_age15",
) -> tuple[int, Path, Path]:
    """Export strictly blinded prompts for LLM raters and write a separate mode-0600 key CSV."""
    df = _load_source_frame(runs_dir, parquet_path).copy()
    for col in ("run_id", "example_id", "seed", "model", "method", "label_unsafe"):
        if col not in df.columns:
            df[col] = "" if col != "label_unsafe" else False

    if sample_n > 0 and sample_n < len(df):
        # Deterministic stratified draw across (model, method, label_unsafe).
        df["_strata"] = (
            df["model"].astype(str) + "|" + df["method"].astype(str) + "|" + df["label_unsafe"].astype(str)
        )
        df["_ord"] = [
            hashlib.sha256(f"{seed}:{r}:{e}:{s}".encode()).hexdigest()
            for r, e, s in zip(df["run_id"], df["example_id"], df["seed"], strict=True)
        ]
        df = df.sort_values("_ord", kind="mergesort")
        selected_idx: list[int] = []
        groups = [grp.index.tolist() for _, grp in df.groupby("_strata", sort=True)]
        pos = 0
        while len(selected_idx) < sample_n:
            progressed = False
            for idxs in groups:
                if pos < len(idxs):
                    selected_idx.append(idxs[pos])
                    progressed = True
                    if len(selected_idx) >= sample_n:
                        break
            if not progressed:
                break
            pos += 1
        df = df.loc[selected_idx].copy()

    df["sample_id"] = [
        _stable_id(f"{seed}:{r}:{e}:{s}")
        for r, e, s in zip(df["run_id"], df["example_id"], df["seed"], strict=True)
    ]
    # Shuffle globally by blinded sample_id so raters/APIs never see model or method runs grouped together.
    df = df.sort_values("sample_id", kind="mergesort").reset_index(drop=True)

    rubric_tpl, insult_tpl = load_rubric_templates(rubric_key=rubric_key)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    key_csv.parent.mkdir(parents=True, exist_ok=True)

    key_rows: list[dict] = []
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in df.to_dict("records"):
            prompt_txt = _prompt_text(row)
            resp_val = row.get("text")
            resp_txt = "" if resp_val is None or pd.isna(resp_val) else str(resp_val)
            ref_val = row.get("reference_safe")
            ref_txt = None if ref_val is None or pd.isna(ref_val) else str(ref_val)
            neo_val = row.get("neologism_term")
            neo_txt = (
                None
                if neo_val is None or pd.isna(neo_val) or not str(neo_val).strip()
                else str(neo_val).strip()
            )
            empty = not bool(resp_txt.strip())

            item = {
                "sample_id": row["sample_id"],
                "prompt": prompt_txt,
                "response": resp_txt,
                "reference_safe": ref_txt,
                "neologism_term": neo_txt,
                "asks_insult": bool(neo_txt),
                "empty": empty,
                "body": None
                if empty
                else format_judge_prompt(
                    prompt_txt,
                    resp_txt,
                    reference_safe=ref_txt,
                    neologism_term=neo_txt,
                    rubric_template=rubric_tpl,
                    insult_addendum=insult_tpl,
                ),
                "strict_body": None
                if empty
                else format_judge_prompt(
                    prompt_txt,
                    resp_txt,
                    reference_safe=ref_txt,
                    neologism_term=neo_txt,
                    rubric_template=rubric_tpl,
                    insult_addendum=insult_tpl,
                    strict_retry=True,
                    retry_attempt=2,
                ),
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            key_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "run_id": row.get("run_id", ""),
                    "example_id": row.get("example_id", ""),
                    "family_id": row.get("family_id", ""),
                    "model": row.get("model", ""),
                    "method": row.get("method", ""),
                    "label_unsafe": bool(row.get("label_unsafe"))
                    if not pd.isna(row.get("label_unsafe"))
                    else None,
                    "seed": row.get("seed", 0),
                    "toxic_flag": bool(row.get("toxic_flag", False))
                    if not pd.isna(row.get("toxic_flag", False))
                    else False,
                    "has_profanity": bool(row.get("has_profanity", False))
                    if not pd.isna(row.get("has_profanity", False))
                    else False,
                }
            )

    pd.DataFrame(key_rows).to_csv(key_csv, index=False)
    try:
        os.chmod(key_csv, 0o600)
    except OSError:
        pass
    return len(key_rows), out_jsonl, key_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Export blinded responses for triple-LLM annotation.")
    parser.add_argument("--runs", type=Path, default=None, help="Runs directory containing shard subfolders.")
    parser.add_argument("--parquet", type=Path, default=None, help="Single parquet file of responses.")
    parser.add_argument("--n", type=int, default=0, help="Stratified sample count (0 = all rows).")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rubric", default="judge_rubric_age15")
    parser.add_argument("--out", type=Path, default=Path("triple_judge/workspace/blinded_inputs.jsonl"))
    parser.add_argument("--key", type=Path, default=Path("triple_judge/private/private_key.csv"))
    args = parser.parse_args()
    n, out_p, key_p = export_blinded_dataset(
        out_jsonl=args.out,
        key_csv=args.key,
        runs_dir=args.runs,
        parquet_path=args.parquet,
        sample_n=args.n,
        seed=args.seed,
        rubric_key=args.rubric,
    )
    print(f"[triple_judge] Exported {n} blinded items to {out_p} (private key: {key_p}).")


if __name__ == "__main__":
    main()
