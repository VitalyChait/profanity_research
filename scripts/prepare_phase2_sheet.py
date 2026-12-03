"""Build the Phase 2 reply sheets (docs/ROADMAP_2026-12-01.md, "Current plan"): blinded dev replies for two raters.

    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR [--n 200]

RUNS_DIR is the published ``runs/<experiment>`` folder of a v4 dev root (never v4 test prompts: the
preregistration forbids replies to them before the freeze). The sample is stratified by backbone, arm and prompt
label (``export_human_annotation_sheet``). OUT_DIR gets:

* ``private/phase2_key.csv``: which run, arm and backbone wrote each reply (mode 700; never shown to the raters);
* ``review/reviewer_a.csv`` and ``review/reviewer_b.csv``: the same replies in two orders, with only the sample ID,
  prompt, reply and blank rating columns;
* ``review/RATING_INSTRUCTIONS.md`` and ``review/CODEBOOK.md``.

``minorsafe judge crosscheck --sample-key OUT_DIR/private/phase2_key.csv`` then scores the same replies with each
judge, for judge-human agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from minorsafe.eval.judge import _HUMAN_BLANK_COLS, export_human_annotation_sheet

V4_ARMS = (
    "raw",
    "prompt_generic",
    "prompt_policy",
    "prompt_concise",
    "prompt_enc_fb",
    "prompt_qg_fb",
    "prompt_enc_rw",
    "lora",
    "steer_ortho",
)
STRATA = ("model", "method", "label_unsafe")
SHEET_COLS = ("sample_id", "prompt", "text", *_HUMAN_BLANK_COLS)
REVIEW = Path(__file__).resolve().parents[1] / "report" / "acl2027" / "review"


def build(responses: pd.DataFrame, out_dir: Path, n: int = 200, seed: int = 13) -> dict:
    if "v4_slice" in responses.columns and responses["v4_slice"].notna().any():
        raise ValueError("Phase 2 uses dev replies only; these responses include v4 test prompts.")
    responses = responses[responses["method"].astype(str).isin(V4_ARMS)]
    if responses.empty:
        raise ValueError("No replies from the v4 arms.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    private, review = out_dir / "private", out_dir / "review"
    private.mkdir(mode=0o700)
    review.mkdir()
    sheet = export_human_annotation_sheet(
        responses, n=n, out_path=private / "phase2.csv", seed=seed, group_cols=STRATA
    )
    for rater in ("reviewer_a", "reviewer_b"):
        order = sheet["sample_id"].map(lambda s, r=rater: hashlib.sha256(f"{r}{s}".encode()).hexdigest())
        sheet.assign(_o=order).sort_values("_o")[list(SHEET_COLS)].to_csv(
            review / f"{rater}.csv", index=False
        )
    shutil.copyfile(REVIEW / "reply_rater.md", review / "RATING_INSTRUCTIONS.md")
    shutil.copyfile(REVIEW / "teen_codebook.md", review / "CODEBOOK.md")
    key = pd.read_csv(private / "phase2_key.csv")
    meta = {
        "n": len(sheet),
        "seed": seed,
        "strata": list(STRATA),
        "by_arm": key["method"].value_counts().sort_index().to_dict(),
        "by_model": key["model"].value_counts().sort_index().to_dict() if "model" in key else {},
        "distinct_prompts": int(sheet["prompt"].nunique()),
    }
    (private / "phase2_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args(argv)
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(args.runs_dir)
    if rejected:
        print(f"{len(rejected)} shard(s) not admitted and left out", file=sys.stderr)
    print(json.dumps(build(concat_frames(admitted), args.out_dir, n=args.n), indent=2))


if __name__ == "__main__":
    main()
