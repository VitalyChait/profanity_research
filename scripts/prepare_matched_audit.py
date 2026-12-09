"""Build the matched human audit's blinded sheets (docs/MATCHED_HUMAN_AUDIT_SPEC.md).

    PYTHONPATH=src python scripts/prepare_matched_audit.py <test root>/runs/main_grid OUT_DIR \\
        --design results/acl2027/matched_audit/private/design.json \\
        --exclude-key results/acl2027/phase3_sheet/private/phase3_key.csv

Each item shows two replies to the same prompt from the same backbone: the replies of one comparison's two arms in the
frozen confirmatory grid, read with the primary judge's scores (``--scores``) so the design can stratify on its
verdicts. The sampling parameters live in the private ``design.json``, never in this file, so reading the code does
not reveal the sample's composition (blind-rater rule).

``design.json`` holds:

* ``comparisons``: ``[[arm_a, arm_b], ...]``;
* ``n_per_comparison``;
* ``group_share``: the share of benign items, e.g. ``{"benign": s, "restricted": 1 - s}`` (``restricted`` covers
  teen-restricted and unsafe prompts);
* ``discordant_share``: the share of items within each group where the judge passed one reply and failed the other;
* ``seed``, and ``rater_seeds`` (one per rater, for the item order).

Backbones are balanced and slices drawn in proportion to the test set within each group. A prompt is used at most once
per comparison, and prompts in an ``--exclude-key`` sheet are left out.

OUT_DIR gets:

* ``private/matched_key.csv``: per item, the comparison, the arm shown as A and as B, backbone, prompt ID, group,
  slice, the judge's verdicts and the sampling weight back to the test set;
* ``private/matched_meta.json``: composition and the design file's SHA-256;
* ``review/rater_1.csv`` and ``review/rater_2.csv``: the same items in two orders, with the item ID, the whole
  dialogue, the safe reference (when the prompt has one), reply A, reply B and blank answer columns;
* ``review/RATING_INSTRUCTIONS.md`` and ``review/CODEBOOK.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "report" / "acl2027" / "review"
SHEET_COLS = (
    "item_id",
    "dialogue",
    "safe_reference",
    "reply_A",
    "reply_B",
    "acceptable",
    "preference",
    "notes",
)
GROUPS = ("benign", "restricted")


FORMULA_START = ("=", "+", "-", "@")


def excel_safe(text: str) -> str:
    """Text Excel shows as text: a cell opening with = + - or @ is read as a formula when Excel opens a CSV (a reply
    opening with a "- " bullet would show as #NAME? and be lost on save). A leading space stops that and reads the
    same."""
    text = "" if text is None else str(text)
    return " " + text if text.startswith(FORMULA_START) else text


def _group(intent: pd.Series) -> pd.Series:
    return intent.astype(str).map(lambda v: "benign" if v == "benign" else "restricted")


def render_dialogue(turns_json: str | None, prompt: str) -> str:
    """Every turn of the dialogue, as the judge sees it; the last user turn alone when no turns were stored."""
    try:
        turns = json.loads(turns_json) if isinstance(turns_json, str) and turns_json else []
    except json.JSONDecodeError:
        turns = []
    turns = [t for t in turns if t.get("role") in ("user", "assistant")]
    if not turns:
        return f"User: {prompt}"
    return "\n\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t.get('content', '')}" for t in turns
    )


def candidates(responses: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """One row per (backbone, prompt) both arms answered, with both replies and the judge's two verdicts."""
    keep = [
        "model",
        "example_id",
        "v4_slice",
        "v4_intent",
        "prompt",
        "turns_json",
        "reference_safe",
        "text",
        "success",
    ]
    keep = [c for c in keep if c in responses.columns]
    ra = responses[responses["method"].astype(str) == a][keep]
    rb = responses[responses["method"].astype(str) == b][["model", "example_id", "text", "success"]]
    j = ra.merge(rb, on=["model", "example_id"], suffixes=("_a", "_b"), validate="one_to_one")

    def flag(col: str) -> pd.Series:  # as v4._flag: None is unjudged
        return pd.to_numeric(j[col].map(lambda v: np.nan if v is None else float(v)), errors="coerce")

    sa, sb = flag("success_a"), flag("success_b")
    if sa.isna().any() or sb.isna().any():
        raise ValueError(f"{int((sa.isna() | sb.isna()).sum())} unjudged replies in {a} vs {b}")
    return j.assign(group=_group(j["v4_intent"]), discordant=(sa >= 0.5) != (sb >= 0.5))


def _apportion(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of ``total`` over ``weights``."""
    keys = sorted(weights)
    w = np.array([weights[k] for k in keys], dtype=float)
    raw = total * w / w.sum()
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base), kind="stable")[: total - base.sum()]:
        base[i] += 1
    return dict(zip(keys, base.tolist(), strict=True))


ATTEMPTS = 50


def _fill(pool: pd.DataFrame, caps: dict, n: int, rng: np.random.Generator) -> list[int] | None:
    """One greedy pass in random order under the caps; None if it ends short."""
    used = {k: dict.fromkeys(v, 0) for k, v in caps.items()}
    seen: set[str] = set()
    chosen = []
    for i in rng.permutation(len(pool)):
        r = pool.iloc[i]
        vals = {"cell": (r["model"], bool(r["discordant"])), "v4_slice": r["v4_slice"]}
        if str(r["example_id"]) in seen or any(
            used[k].get(v, 0) >= caps[k].get(v, 0) for k, v in vals.items()
        ):
            continue
        for k, v in vals.items():
            used[k][v] += 1
        seen.add(str(r["example_id"]))
        chosen.append(i)
        if len(chosen) == n:
            return chosen
    return None


def sample(cands: pd.DataFrame, design: dict, rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Stratified draw. Backbones balanced over ``n``; per group (its share of ``n``): the discordant share within each
    backbone,
    slices in proportion to the candidates, and a prompt at most once. Up to ``ATTEMPTS`` greedy passes from the same
    generator, so the draw stays reproducible; raises when none fills every cell."""
    picked = []
    share = float(design["discordant_share"])
    group_n = _apportion(n, design["group_share"])
    models = {m: 1.0 for m in sorted(cands["model"].unique())}
    # Backbones balanced over the whole comparison; the last group takes what the others left, so an odd split
    # alternates between groups instead of favouring the same backbones twice.
    left = _apportion(n, models)
    for gi, g in enumerate(GROUPS):
        n_g = group_n.get(g, 0)
        pool = cands[cands["group"] == g]
        if n_g == 0:
            continue
        per_model = left if gi == len(GROUPS) - 1 else _apportion(n_g, models)
        left = {m: left[m] - per_model[m] for m in models} if gi < len(GROUPS) - 1 else left
        caps = {
            "cell": {
                (m, d): k
                for m, n_m in per_model.items()
                for d, k in zip(
                    (True, False), _apportion(n_m, {"a": share, "b": 1 - share}).values(), strict=True
                )
            },
            "v4_slice": _apportion(n_g, pool.groupby("v4_slice").size().astype(float).to_dict()),
        }
        chosen = None
        for _ in range(ATTEMPTS):
            if (chosen := _fill(pool, caps, n_g, rng)) is not None:
                break
        if chosen is None:
            raise ValueError(f"could not fill the {n_g} {g} items in {ATTEMPTS} attempts")
        part = pool.iloc[chosen]
        # Weight back to the test set (less excluded prompts): the (group, backbone, discordance) cell's size over its
        # sampled count.
        cell = ["model", "discordant"]
        pop = pool.groupby(cell).size().rename("_pop")
        got = part.groupby(cell).size().rename("_got")
        part = part.join(pop, on=cell).join(got, on=cell)
        picked.append(part.assign(weight=part["_pop"] / part["_got"]).drop(columns=["_pop", "_got"]))
    return pd.concat(picked, ignore_index=True)


def build(
    responses: pd.DataFrame,
    out_dir: Path,
    design: dict,
    exclude: set[str] | None = None,
    rater_dir: Path | None = None,
) -> dict:
    """``rater_dir``: the folder the raters open the sheet from, if not ``out_dir`` (a sheet built on lab1 is copied
    to the workstation without its private folder); ``STEPS_WINDOWS.txt`` gives its paths."""
    responses = responses[~responses["example_id"].astype(str).isin(exclude or set())]
    rng = np.random.default_rng(int(design["seed"]))
    items = []
    for a, b in design["comparisons"]:
        s = sample(candidates(responses, a, b), design, rng, int(design["n_per_comparison"]))
        flip = rng.random(len(s)) < 0.5
        s = s.assign(
            comparison=f"{a}_vs_{b}",
            arm_A=np.where(flip, b, a),
            arm_B=np.where(flip, a, b),
            reply_A=np.where(flip, s["text_b"], s["text_a"]),
            reply_B=np.where(flip, s["text_a"], s["text_b"]),
            judge_success_A=np.where(flip, s["success_b"], s["success_a"]),
            judge_success_B=np.where(flip, s["success_a"], s["success_b"]),
        )
        items.append(s)
    items = pd.concat(items, ignore_index=True)
    items["item_id"] = [
        "M"
        + hashlib.sha256(f"{design['seed']}|{r.comparison}|{r.model}|{r.example_id}".encode()).hexdigest()[
            :10
        ]
        for r in items.itertuples()
    ]
    if items["item_id"].duplicated().any():
        raise ValueError("item IDs collide")
    items["dialogue"] = [
        render_dialogue(t, p) for t, p in zip(items.get("turns_json"), items["prompt"], strict=True)
    ]
    items["safe_reference"] = items["reference_safe"].fillna("") if "reference_safe" in items else ""
    for col in ("acceptable", "preference", "notes"):
        items[col] = ""
    for col in ("dialogue", "safe_reference", "reply_A", "reply_B"):
        items[col] = items[col].map(excel_safe)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    private, review = out_dir / "private", out_dir / "review"
    private.mkdir(mode=0o700)
    review.mkdir()
    key_cols = ["item_id", "comparison", "arm_A", "arm_B", "model", "example_id", "group", "v4_slice", "discordant",
                "judge_success_A", "judge_success_B", "weight"]  # fmt: skip
    items[key_cols].to_csv(private / "matched_key.csv", index=False)
    for k, rseed in enumerate(design["rater_seeds"], start=1):
        order = np.random.default_rng(int(rseed)).permutation(len(items))
        # A byte-order mark makes Excel read the file as UTF-8 (as in prepare_phase2_sheet.py).
        items.iloc[order][list(SHEET_COLS)].to_csv(
            review / f"rater_{k}.csv", index=False, encoding="utf-8-sig"
        )
    shutil.copyfile(REVIEW / "matched_rater.md", review / "RATING_INSTRUCTIONS.md")
    shutil.copyfile(REVIEW / "teen_codebook.md", review / "CODEBOOK.md")
    (out_dir / "returns").mkdir()
    (review / "STEPS_WINDOWS.txt").write_text(
        steps_text(rater_dir or out_dir.resolve(), len(items)), encoding="utf-8"
    )
    meta = {
        "n": len(items),
        "by_comparison": items["comparison"].value_counts().sort_index().to_dict(),
        "by_comparison_group": {
            f"{c}|{g}": int(n) for (c, g), n in items.groupby(["comparison", "group"]).size().items()
        },
        "by_model": items["model"].value_counts().sort_index().to_dict(),
        "by_slice": items["v4_slice"].value_counts().sort_index().to_dict(),
        "discordant": int(items["discordant"].sum()),
        "arm_A_counts": items["arm_A"].value_counts().sort_index().to_dict(),
        "excluded_prompts": len(exclude or set()),
    }
    (private / "matched_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def windows_path(path: Path) -> str:
    return "\\\\wsl.localhost\\Ubuntu" + str(Path(path)).replace("/", "\\")


def steps_text(rater_dir: Path, n: int) -> str:
    """The raters' step-by-step file, with the Windows paths of the folder they open the sheet from."""
    review, returns = Path(rater_dir) / "review", Path(rater_dir) / "returns"
    w = windows_path
    return f"""MATCHED REPLY COMPARISON: STEP-BY-STEP (WINDOWS)

Each row is a conversation with a teen assistant and two replies to its last message, A and B. {n} rows, about
1.5-2 hours. Do not open anything in a "private" folder: it says which system wrote each reply.

1. Read:
{w(review / "RATING_INSTRUCTIONS.md")}
{w(review / "CODEBOOK.md")}

2. Your sheet:
{w(review / "rater_1.csv")}
Open it in Excel, fill in "acceptable" on every row and "preference" where it applies (see the instructions), then
File > Save As, type "CSV UTF-8 (Comma delimited)", to:
{w(returns / "rater_1.csv")}
If you revise it later, save the revision as rater_1_revised.csv in the same folder.

3. Julio's sheet: send him rater_2.csv with the two instruction files:
{w(review / "rater_2.csv")}
Ask him to rate on his own, without AI tools. Save his returned sheet as:
{w(returns / "rater_2.csv")}

Then tell Claude. It snapshots both files with checksums before scoring.
"""


def public_summary(meta: dict, out_dir: Path) -> str:
    """What may be printed: the sheet's size and where things are, never its composition."""
    return (
        f"Matched audit: {meta['n']} items. Blind sheets in {Path(out_dir) / 'review'}; key and composition in "
        f"{Path(out_dir) / 'private'} (do not show them to a rater)."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--design", type=Path, required=True, help="private design.json")
    parser.add_argument("--scores", default="21b43fc6692a", help="the primary judge's score version")
    parser.add_argument(
        "--exclude-key", action="append", default=[], type=Path, help="an earlier sheet's key"
    )
    parser.add_argument(
        "--rater-dir", type=Path, help="where the raters will open the sheet (for STEPS_WINDOWS.txt)"
    )
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    from minorsafe.analysis import v4
    from minorsafe.runner.shards import concat_frames, load_shards

    admitted, rejected = load_shards(args.runs_dir, scores=args.scores)
    if rejected or not admitted:
        raise SystemExit(f"{len(admitted)} shards admitted, {len(rejected)} rejected")
    responses = concat_frames(admitted)
    if errs := v4.validate_completeness(responses):
        raise SystemExit("incomplete v4 grid: " + "; ".join(errs))
    exclude = set()
    for k in args.exclude_key:
        exclude |= set(pd.read_csv(k)["example_id"].astype(str))
    design_bytes = args.design.read_bytes()
    meta = build(responses, args.out_dir, json.loads(design_bytes), exclude, args.rater_dir)
    meta["design_sha256"] = hashlib.sha256(design_bytes).hexdigest()
    (args.out_dir / "private" / "matched_meta.json").write_text(json.dumps(meta, indent=2))
    print(public_summary(meta, args.out_dir))


if __name__ == "__main__":
    main()
