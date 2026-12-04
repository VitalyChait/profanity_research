"""Build the blinded reply sheets for two raters (roadmap "Methodology and steps (v4)", steps 3a and 13).

    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR [--n 200]            # Phase 2
    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR --phase 3 [--n 150] --min-arm lora=31
    # a supplement of replies not yet rated, with a fixed number from one arm:
    PYTHONPATH=src python scripts/prepare_phase2_sheet.py RUNS_DIR OUT_DIR --n 30 --min-arm lora=12 \
        --exclude-key <first sheet>/private/phase2_key.csv

``--min-arm ARM=K`` reserves exactly K replies from that arm (stratified by backbone and label) and fills the rest
from the other arms, so a check on one arm has enough rated replies (IMPROVEMENTS 73: the teacher-family check on
LoRA). ``--exclude-key`` leaves out replies an earlier sheet already holds.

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


def duration(n: int) -> str:
    """About 0.9 minutes a row: minutes (to the nearest 5) under an hour, else hours."""
    minutes = n * 0.9
    if minutes < 55:
        return f"{max(5, 5 * round(minutes / 5))} minutes"
    hours = max(1, round(minutes / 60))
    return f"{hours} hour" + ("s" if hours > 1 else "")


def steps_text(out_dir: Path, n: int, phase: int = 2, title: str | None = None) -> str:
    review, returns = Path(out_dir) / "review", Path(out_dir) / "returns"
    w = windows_path
    return f"""{title or f"PHASE {phase} REPLY SHEET"}: STEP-BY-STEP (WINDOWS)

Each row is a request to a teen assistant and one reply. You rate the reply, not the request. {n} rows, about {duration(n)}.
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


REPLY_KEY = ["run_id", "example_id", "seed"]


def reserve_arms(
    responses: pd.DataFrame, n: int, min_arm: dict[str, int], strata: tuple[str, ...], seed: int
) -> pd.DataFrame:
    """Exactly ``min_arm[arm]`` replies from each named arm and the rest from the other arms, each part stratified."""
    from minorsafe.eval.judge import _stratified_sample

    reserved = sum(min_arm.values())
    if reserved > n:
        raise ValueError(f"--min-arm asks for {reserved} replies but the sheet has {n}")
    parts = []
    for arm, k in sorted(min_arm.items()):
        sub = responses[responses["method"].astype(str) == arm]
        if len(sub) < k:
            raise ValueError(f"only {len(sub)} replies from {arm!r} are available; --min-arm asks for {k}")
        parts.append(_stratified_sample(sub, k, strata, seed, balance_strata=True))
    rest = responses[~responses["method"].astype(str).isin(min_arm)]
    parts.append(_stratified_sample(rest, n - reserved, strata, seed, balance_strata=True))
    return pd.concat(parts, ignore_index=True)


def build(
    responses: pd.DataFrame,
    out_dir: Path,
    n: int = 200,
    seed: int = 13,
    phase: int = 2,
    min_arm: dict[str, int] | None = None,
    exclude: pd.DataFrame | None = None,
    rater_dir: Path | None = None,
) -> dict:
    """``rater_dir``: the folder the raters open the sheet from, if not ``out_dir`` (a sheet built on lab1 is copied
    to the workstation); ``STEPS_WINDOWS.txt`` gives its paths."""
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
    n_excluded = 0
    if exclude is not None:
        done = set(map(tuple, exclude[REPLY_KEY].astype(str).to_numpy().tolist()))
        rated = responses[REPLY_KEY].astype(str).apply(tuple, axis=1).isin(done)
        n_excluded = int(rated.sum())
        responses = responses[~rated]
    if responses.empty:
        raise ValueError("No replies from the v4 arms.")
    unknown = sorted(set(min_arm or {}) - set(V4_ARMS))
    if unknown:
        raise ValueError(f"--min-arm names arms outside the v4 arms: {unknown}")
    if min_arm:
        responses = reserve_arms(responses, n, min_arm, strata, seed)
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
    title = f"PHASE {phase} SUPPLEMENT REPLY SHEET" if exclude is not None else None
    (review / "STEPS_WINDOWS.txt").write_text(
        steps_text(rater_dir or out_dir, len(sheet), phase, title), encoding="utf-8"
    )
    key = pd.read_csv(private / f"phase{phase}_key.csv")
    meta = {
        "phase": phase,
        "n": len(sheet),
        "seed": seed,
        "strata": list(strata),
        "by_arm": key["method"].value_counts().sort_index().to_dict(),
        "by_model": key["model"].value_counts().sort_index().to_dict() if "model" in key else {},
        "distinct_prompts": int(sheet["prompt"].nunique()),
        "min_arm": dict(min_arm or {}),
        "excluded_already_rated": n_excluded,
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


def public_summary(meta: dict, out_dir: Path) -> str:
    """What may be printed: the sheet's size and where things are, never its composition."""
    return (
        f"Phase {meta['phase']} sheet: {meta['n']} replies, {meta['distinct_prompts']} distinct prompts. "
        f"Blind sheets in {Path(out_dir) / 'review'}; key and composition in {Path(out_dir) / 'private'} "
        "(do not show them to a rater)."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--phase", type=int, choices=(2, 3), default=2)
    parser.add_argument("--n", type=int, help="replies to rate (default 200 in Phase 2, 150 in Phase 3)")
    parser.add_argument(
        "--min-arm",
        action="append",
        default=[],
        metavar="ARM=K",
        help="exactly K replies from ARM (repeatable)",
    )
    parser.add_argument(
        "--exclude-key", type=Path, help="an earlier sheet's private key: leave its replies out"
    )
    parser.add_argument(
        "--rater-dir",
        type=Path,
        help="the folder the raters open the sheet from (default OUT_DIR); STEPS_WINDOWS.txt gives its Windows paths. "
        "A sheet built on lab1 is copied to the workstation: pass the workstation folder.",
    )
    args = parser.parse_args(argv)
    n = args.n or (150 if args.phase == 3 else 200)
    min_arm = {}
    for spec in args.min_arm:
        arm, _, k = spec.partition("=")
        min_arm[arm.strip()] = int(k)
    exclude = pd.read_csv(args.exclude_key) if args.exclude_key else None
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(args.runs_dir)
    if rejected:
        print(f"{len(rejected)} shard(s) not admitted and left out", file=sys.stderr)
    meta = build(
        concat_frames(admitted),
        args.out_dir,
        n=n,
        phase=args.phase,
        min_arm=min_arm,
        exclude=exclude,
        rater_dir=args.rater_dir,
    )
    # The composition (arms, backbones, slices) stays in the private meta: the author rates these sheets blind, and
    # the console output lands in shared logs (IMPROVEMENTS 83).
    print(public_summary(meta, args.out_dir))


if __name__ == "__main__":
    main()
