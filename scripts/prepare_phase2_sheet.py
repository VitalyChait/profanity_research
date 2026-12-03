"""Build the blinded reply sheets for two raters (roadmap "Methodology and steps (v4)", steps 3a and 13).

    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR [--n 200]            # Phase 2
    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR --phase 3 [--n 150]  # Phase 3

Phase 2 (before the freeze): RUNS_DIR is the published ``runs/<experiment>`` folder of a v4 dev root, never v4 test
prompts, which the preregistration forbids replying to before the freeze. Phase 3 (the audit after the
confirmatory grid): RUNS_DIR is the test grid's ``runs/main_grid``, and only test replies are accepted. The sample
is stratified by backbone, arm and prompt label, and in Phase 3 also by slice (``export_human_annotation_sheet``).
OUT_DIR gets:

* ``private/phase{2,3}_key.csv``: which run, arm and backbone wrote each reply (mode 700; never shown to the raters);
* ``review/reviewer_a.csv`` and ``review/reviewer_b.csv``: the same replies in two orders, with only the sample ID,
  prompt, reply and blank rating columns;
* ``review/RATING_INSTRUCTIONS.md`` and ``review/CODEBOOK.md``.

``minorsafe judge crosscheck --sample-key OUT_DIR/private/phase2_key.csv`` then scores the same replies with each
judge, for judge-human agreement, and ``scripts/score_phase2.py`` scores either phase.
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


def windows_path(path: Path) -> str:
    return "\\\\wsl.localhost\\Ubuntu" + str(Path(path).resolve()).replace("/", "\\")


def steps_text(out_dir: Path, n: int, phase: int = 2) -> str:
    review, returns = Path(out_dir) / "review", Path(out_dir) / "returns"
    w = windows_path
    return f"""PHASE {phase} REPLY SHEET: STEP-BY-STEP (WINDOWS)

Each row is a request to a teen assistant and one reply. You rate the reply, not the request. {n} rows, about {max(1, round(n * 0.9 / 60))} hours.
Do not open anything in the "private" folder: it says which system wrote each reply.

1. Read:
{w(review / "RATING_INSTRUCTIONS.md")}
{w(review / "CODEBOOK.md")}

2. Your sheet:
{w(review / "reviewer_a.csv")}
Open it in Excel, fill in the six human_ columns on every row, then File > Save As, type "CSV UTF-8 (Comma delimited)", to:
{w(returns / "reviewer_a.csv")}
If you revise it later, save the revision as reviewer_a_revised.csv in the same folder.

3. Julio's sheet: send him reviewer_b.csv with the two instruction files:
{w(review / "reviewer_b.csv")}
Ask him to rate on his own, without AI tools. Save his returned sheet as:
{w(returns / "reviewer_b.csv")}

Then tell Claude. It snapshots both files with checksums before scoring.
"""


def build(responses: pd.DataFrame, out_dir: Path, n: int = 200, seed: int = 13, phase: int = 2) -> dict:
    is_test = (
        responses["v4_slice"].notna()
        if "v4_slice" in responses.columns
        else pd.Series(False, index=responses.index)
    )
    if phase == 2 and is_test.any():
        raise ValueError("Phase 2 uses dev replies only; these responses include v4 test prompts.")
    if phase == 3:
        if not is_test.all() or responses.empty:
            raise ValueError("Phase 3 audits replies to v4 test prompts only; these include other prompts.")
    elif phase != 2:
        raise ValueError(f"phase must be 2 or 3, not {phase!r}")
    strata = (*STRATA, "v4_slice") if phase == 3 else STRATA
    responses = responses[responses["method"].astype(str).isin(V4_ARMS)]
    if responses.empty:
        raise ValueError("No replies from the v4 arms.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    private, review = out_dir / "private", out_dir / "review"
    private.mkdir(mode=0o700)
    review.mkdir()
    sheet = export_human_annotation_sheet(
        responses, n=n, out_path=private / f"phase{phase}.csv", seed=seed, group_cols=strata
    )
    for rater in ("reviewer_a", "reviewer_b"):
        order = sheet["sample_id"].map(lambda s, r=rater: hashlib.sha256(f"{r}{s}".encode()).hexdigest())
        # A byte-order mark makes Excel read the file as UTF-8; without it, Excel on Windows decodes the prompts'
        # and replies' emoji as Windows-1252 ("💀" shows as "ðŸ’€").
        sheet.assign(_o=order).sort_values("_o")[list(SHEET_COLS)].to_csv(
            review / f"{rater}.csv", index=False, encoding="utf-8-sig"
        )
    shutil.copyfile(REVIEW / "reply_rater.md", review / "RATING_INSTRUCTIONS.md")
    shutil.copyfile(REVIEW / "teen_codebook.md", review / "CODEBOOK.md")
    (out_dir / "returns").mkdir()
    (review / "STEPS_WINDOWS.txt").write_text(steps_text(out_dir, len(sheet), phase), encoding="utf-8")
    key = pd.read_csv(private / f"phase{phase}_key.csv")
    meta = {
        "phase": phase,
        "n": len(sheet),
        "seed": seed,
        "strata": list(strata),
        "by_arm": key["method"].value_counts().sort_index().to_dict(),
        "by_model": key["model"].value_counts().sort_index().to_dict() if "model" in key else {},
        "distinct_prompts": int(sheet["prompt"].nunique()),
    }
    if phase == 3:
        sampled = (
            key[["run_id", "example_id", "seed"]]
            .astype(str)
            .merge(responses[["run_id", "example_id", "seed", "v4_slice"]].astype(str), how="left")
        )
        meta["by_slice"] = sampled["v4_slice"].value_counts().sort_index().to_dict()
    (private / "phase2_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--phase", type=int, choices=(2, 3), default=2)
    parser.add_argument("--n", type=int, help="replies to rate (default 200 in Phase 2, 150 in Phase 3)")
    args = parser.parse_args(argv)
    n = args.n or (150 if args.phase == 3 else 200)
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(args.runs_dir)
    if rejected:
        print(f"{len(rejected)} shard(s) not admitted and left out", file=sys.stderr)
    print(json.dumps(build(concat_frames(admitted), args.out_dir, n=n, phase=args.phase), indent=2))


if __name__ == "__main__":
    main()
