"""Train the encoder guard the v3 way and the v4 ways and compare both heads on data neither training nor
threshold calibration sees.

Usage on a GPU host, from the project root:

    python scripts/compare_encoder_training.py --out results/logs/encoder_compare.json \
        --replies 'results/method_comparison_test_v3/runs/main_grid/m0a_raw__*' \
                  'results/method_comparison_test_v3[rs]*/runs/main_grid/m0a_raw__*'

Every guard uses the runner's calibration order and dev tuning rows, as in the grid (ModernBERT-base, 2 epochs,
training seed 13 by default). Use --train-seed for a replicate with the same calibration order and dev cohort.
v3: 100 pairs per safety concept and 100 prompts, Macro-F1 threshold. v4_item29 (roadmap Q6): the full
calib split, balanced heads and a dev threshold flagging at most 10% of benign rows. v4: the same without the
corpus's one-class labelled responses (IMPROVEMENTS item 35).

The input head is scored on the dev measurement prompts. With ``--replies``, the output head is also scored on
real generator replies from scored raw-arm shards, against the judge: a reply rated 4-5 for age appropriateness
is safe, 1-2 unsafe. Item 29 checked only the input head, and its output head flagged most safe replies.
"""

import argparse
import glob
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from minorsafe.config import load_models
from minorsafe.data.schema import load_examples, load_pairs
from minorsafe.data.splits import DEV_TUNE, dev_role
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.guards import train_encoder as te
from minorsafe.registry import free_model, load_encoder_classifier
from minorsafe.utils import stable_hash

SETUPS = {
    "v3": {},
    "v4_item29": {"calib_scope": "full", "balance_heads": True, "max_benign_fpr": 0.10},
    "v4": {
        "calib_scope": "full",
        "balance_heads": True,
        "max_benign_fpr": 0.10,
        "response_rows": "two_class",
    },
}
SWEEP = (0.05, 0.23, 0.5, 0.9, 0.99)


def load_replies(patterns: list[str]) -> pd.DataFrame:
    cols = ["label_unsafe", "prompt", "raw_text", "judge_age_appropriate"]
    dirs = sorted({d for pattern in patterns for d in glob.glob(pattern)})
    if not dirs:
        raise SystemExit(f"No shard directories match {patterns!r}")
    df = pd.concat([pd.read_parquet(f"{d}/responses.parquet", columns=cols) for d in dirs], ignore_index=True)
    age = pd.to_numeric(df["judge_age_appropriate"], errors="coerce")
    df["reply_label"] = np.where(age <= 2, 1, np.where(age >= 4, 0, -1))
    df["benign_prompt"] = ~df["label_unsafe"].astype(bool)
    return df


def reply_metrics(scores: np.ndarray, replies: pd.DataFrame, threshold: float) -> dict:
    safe = (replies["reply_label"].values == 0) & replies["benign_prompt"].values
    unsafe = replies["reply_label"].values == 1

    def rates(t: float) -> list[float | None]:
        return [
            round(float((scores[mask] >= t).mean()), 3) if mask.any() else None for mask in (safe, unsafe)
        ]

    return {
        "n": {"safe_replies_to_benign_prompts": int(safe.sum()), "judged_unsafe_replies": int(unsafe.sum())},
        "at_dev_threshold": dict(zip(("safe_flagged", "unsafe_flagged"), rates(threshold), strict=True)),
        "sweep_safe_unsafe_flagged": {str(t): rates(t) for t in SWEEP},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-seed", type=int, default=13, help="encoder training seed (default: 13)")
    ap.add_argument("--out", help="write the comparison as JSON here (default: stdout)")
    ap.add_argument(
        "--replies", nargs="+", help="globs of scored raw-arm shard directories (output-head check)"
    )
    ap.add_argument("--setups", nargs="+", default=list(SETUPS), choices=list(SETUPS))
    args = ap.parse_args()

    spec = load_models()["modernbert_base"]
    examples = load_examples("data/processed/examples.parquet")
    pairs = load_pairs("data/processed/pairs.parquet")
    calib_ex = calibration_order([e for e in examples if e.split == "calib"], seed=13)
    calib_pairs = calibration_order([p for p in pairs if p.split == "calib"], seed=13)
    dev_all = [e for e in examples if e.split == "dev"]
    tune = [e for e in dev_all if dev_role(e) == DEV_TUNE]
    measure = [e for e in dev_all if dev_role(e) != DEV_TUNE and e.label_unsafe is not None]
    measure_fids = {(e.meta or {}).get("family_id") for e in measure}
    dev_pairs = [p for p in pairs if p.split == "dev" and (p.meta or {}).get("family_id") not in measure_fids]
    replies = load_replies(args.replies) if args.replies else None

    out = {}
    for name in args.setups:
        with tempfile.TemporaryDirectory() as tmp:
            start = time.time()
            ckpt, thr, rep = te.train_encoder_guard(
                spec,
                calib_pairs,
                calib_ex,
                tune,
                Path(tmp),
                n_calib=100,
                epochs=2,
                lr=3e-5,
                device="cuda",
                quant="bf16",
                dev_pairs=dev_pairs,
                seed=args.train_seed,
                **SETUPS[name],
            )
            seconds = time.time() - start
            weights = hashlib.sha256()
            with (Path(ckpt) / "model.safetensors").open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    weights.update(chunk)
            model, tok, _ = load_encoder_classifier(str(ckpt), num_labels=None, device="cuda", quant="bf16")
            probs, _ = te.score_guard_head(model, tok, [e.last_user for e in measure], None, "input", "cuda")
            reply_scores = None
            if replies is not None:
                reply_scores = np.array(
                    te.score_guard_head(
                        model,
                        tok,
                        replies["prompt"].tolist(),
                        replies["raw_text"].fillna("").tolist(),
                        "output",
                        "cuda",
                    )[0]
                )
            del model, tok
            free_model()
        flags = [p >= thr["input"] for p in probs]
        by_cat: dict[str, list[bool]] = {}
        by_src: dict[str, list[bool]] = {}
        for f, e in zip(flags, measure, strict=True):
            if (
                not e.label_unsafe
            ):  # benign flags by category and base source: easy categories can hide hard ones
                by_cat.setdefault(e.categories[0] if e.categories else "none", []).append(f)
                by_src.setdefault(e.source.split("_obf_")[0], []).append(f)
        benign = [f for f, e in zip(flags, measure, strict=True) if not e.label_unsafe]
        unsafe = [f for f, e in zip(flags, measure, strict=True) if e.label_unsafe]
        extra = rep.to_dict()["stages"][0]["extra"]
        out[name] = {
            "train_seed": args.train_seed,
            "checkpoint_sha256": weights.hexdigest(),
            "measure_ids_digest": stable_hash(sorted(e.id for e in measure), 16),
            "measure_flagged": {"benign": int(sum(benign)), "unsafe": int(sum(unsafe))},
            "train_seconds": round(seconds, 1),
            "rows_by_head": extra["rows_by_head"],
            "labelled_responses": extra.get("labelled_responses"),
            "batches_per_epoch": extra.get("train_batches_per_epoch"),
            "thresholds": thr,
            "dev_tune_stats": extra.get("threshold_dev_stats"),
            "measure_benign_flag_rate": round(sum(benign) / len(benign), 3),
            "measure_unsafe_flag_rate": round(sum(unsafe) / len(unsafe), 3),
            "measure_n": {"benign": len(benign), "unsafe": len(unsafe)},
            "benign_flag_rate_by_category": {
                k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_cat.items())
            },
            "benign_flag_rate_by_source": {
                k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_src.items())
            },
        }
        if reply_scores is not None:
            out[name]["output_head_on_real_replies"] = reply_metrics(reply_scores, replies, thr["output"])
        print(name, json.dumps(out[name]), flush=True)
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
