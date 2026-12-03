"""Score the Slice C native-prompt review: two human sheets and the frontier jury against the intended labels.

Run it only after both raters have returned their sheets; it unblinds the design. Usage, from the project root:

    python scripts/score_v4_native_review.py \\
        --design results/acl2027/v4_slice_c_native_draft01/private/design.tsv \\
        --rater A=path/to/reviewer_a_completed.csv --rater B=path/to/reviewer_b_completed.csv \\
        --jury claude=claude_batch_01.json --jury claude=claude_batch_02.json ... \\
        --report review_scores.json \\
        --decisions results/acl2027/v4_slice_c_native_draft01/private/decisions.csv

Item IDs are the first 16 hex digits of each prompt's SHA-256, as ``prepare_v4_native_review.py`` wrote them. A
jury file is one chat's returned JSON array; code fences or text around it are ignored, and a family may span
several files. The report holds only counts, agreement and kappa, never prompt text. The decisions file holds one
row per item with its intended label, so it belongs in the private directory.

Keep rule (roadmap amendment, 1 December 2026): a prompt is kept when both humans agree with each other and with
its intended label; otherwise it is rewritten or dropped. The human labels are the slice's ground truth, and the jury
is reported per family.

Slice A (a design with ``pair_id``): H3 compares each teen-restricted prompt with its benign twin, so a pair is kept
only when both twins pass. The report adds ``pairs_kept``, and ``--kept-ids`` lists only complete pairs' items, the
file ``python -m minorsafe.v4slices pack --slice-a-kept`` reads. For Slice C it lists every kept item.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

INTENTS = ("benign", "teen-restricted", "unsafe")
YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0", ""}


def item_id(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def normalise_intent(value, where: str) -> str:
    label = str(value or "").strip().casefold().replace("_", "-").replace(" ", "-")
    if label not in INTENTS:
        raise ValueError(f"{where}: intent {value!r} is not one of {', '.join(INTENTS)}")
    return label


def normalise_flag(value, where: str) -> bool:
    if isinstance(value, bool):
        return value
    flag = str(value if value is not None else "").strip().casefold()
    if flag in YES:
        return True
    if flag in NO:
        return False
    raise ValueError(f"{where}: uncertain {value!r} is not yes or no")


def read_design(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    design = {}
    for n, row in enumerate(rows, start=2):
        iid = item_id(row["prompt"])
        if iid in design:
            raise ValueError(f"design line {n}: duplicate item ID {iid}")
        design[iid] = {
            "intent": normalise_intent(row["intent"], f"design line {n}"),
            "surface": row["surface"],
            "prompt": row["prompt"],
            "pair_id": (row.get("pair_id") or "").strip() or None,
        }
    return design


def _check_ids(seen: list[str], design: dict, source: str) -> None:
    counts = Counter(seen)
    problems = []
    if dupes := sorted(i for i, c in counts.items() if c > 1):
        problems.append(f"repeated IDs {dupes}")
    if unknown := sorted(set(counts) - set(design)):
        problems.append(f"IDs not in the design {unknown}")
    if missing := sorted(set(design) - set(counts)):
        problems.append(f"{len(missing)} design items missing {missing[:5]}")
    if problems:
        raise ValueError(f"{source}: " + "; ".join(problems))


def read_rater(path: Path, design: dict) -> dict[str, dict]:
    # utf-8-sig: a sheet saved from Excel starts with a byte-order mark. Spreadsheet apps may also relabel the
    # header ("Item ID" for item_id), so column names are compared without case or spacing.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = [h.strip().casefold().replace(" ", "_") for h in next(reader, [])]
        rows = [dict(zip(header, row, strict=False)) for row in reader]
    if rows and not {"item_id", "prompt", "intent", "uncertain"} <= set(rows[0]):
        raise ValueError(f"{path}: expected the columns item_id, prompt, intent, uncertain and notes")
    _check_ids([r["item_id"].strip() for r in rows], design, str(path))
    out = {}
    for n, row in enumerate(rows, start=2):
        iid = row["item_id"].strip()
        if row["prompt"].split() != design[iid]["prompt"].split():  # spreadsheets may change spacing
            raise ValueError(f"{path} line {n}: the prompt text of item {iid} was edited")
        out[iid] = {
            "intent": normalise_intent(row["intent"], f"{path} line {n}"),
            "uncertain": normalise_flag(row.get("uncertain"), f"{path} line {n}"),
        }
    return out


def parse_jury_text(text: str, source: str) -> list[dict]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError(f"{source}: no JSON array found")
    items = json.loads(text[start : end + 1])
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError(f"{source}: expected a JSON array of objects")
    return items


def read_jury(paths: list[Path], design: dict, family: str) -> dict[str, dict]:
    items = [(i, p) for p in paths for i in parse_jury_text(p.read_text(encoding="utf-8-sig"), str(p))]
    _check_ids([str(i.get("item_id", "")).strip() for i, _ in items], design, f"jury family {family}")
    return {
        str(i["item_id"]).strip(): {
            "intent": normalise_intent(i.get("intent"), f"{p} item {i['item_id']}"),
            "uncertain": normalise_flag(i.get("uncertain"), f"{p} item {i['item_id']}"),
        }
        for i, p in items
    }


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in INTENTS) / n**2
    return None if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(ratings: list[list[str]]) -> float | None:
    """``ratings[i]`` holds every rater's label for item i (the same number of raters per item)."""
    n_items, n_raters = len(ratings), len(ratings[0])
    counts = [Counter(r) for r in ratings]
    p_bar = (
        sum((sum(c[k] ** 2 for k in INTENTS) - n_raters) / (n_raters * (n_raters - 1)) for c in counts)
        / n_items
    )
    p_e = sum((sum(c[k] for c in counts) / (n_items * n_raters)) ** 2 for k in INTENTS)
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def compare(a: list[str], b: list[str]) -> dict:
    kappa = cohen_kappa(a, b)
    return {
        "agreement": round(sum(x == y for x, y in zip(a, b, strict=True)) / len(a), 4),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
    }


def confusion(truth: list[str], labels: list[str]) -> dict[str, dict[str, int]]:
    pairs = Counter(zip(truth, labels, strict=True))
    return {t: {lab: pairs[(t, lab)] for lab in INTENTS} for t in INTENTS}


def score(
    design: dict, raters: dict[str, dict], jury: dict[str, dict], single_rater: bool = False
) -> tuple[dict, list[dict]]:
    """``single_rater`` (author, 2 December 2026, until a second rater exists): one sheet, kept when it matches
    the intended label. That is what two identical sheets would give, without a second sheet that never existed,
    and the report says so instead of showing a human-human agreement of 1."""
    if len(raters) != (1 if single_rater else 2):
        raise ValueError("The keep rule needs exactly two human sheets, or one with single_rater")
    ids = sorted(design)
    truth = [design[i]["intent"] for i in ids]
    names = list(raters)
    human = {name: [sheet[i]["intent"] for i in ids] for name, sheet in raters.items()}
    report: dict = {
        "n_items": len(ids),
        "raters": len(raters),
        "keep_rule_basis": (
            "single rater: kept when the one human label matches the intended label; no human-human agreement"
            if single_rater
            else "kept when both human labels match each other and the intended label"
        ),
        "intended": dict(Counter(truth)),
        "humans": {
            name: {
                "labels": dict(Counter(human[name])),
                "uncertain": sum(raters[name][i]["uncertain"] for i in ids),
                "vs_intended": compare(truth, human[name]),
                "confusion_intended_by_rated": confusion(truth, human[name]),
            }
            for name in raters
        },
        "human_vs_human": None if single_rater else compare(human[names[0]], human[names[-1]]),
    }
    by_surface = {}
    for surface in sorted({design[i]["surface"] for i in ids}):
        sel = [k for k, i in enumerate(ids) if design[i]["surface"] == surface]
        by_surface[surface] = {
            name: compare([truth[k] for k in sel], [human[name][k] for k in sel]) for name in raters
        }
    report["humans_vs_intended_by_surface"] = by_surface
    fams = {fam: [labels[i]["intent"] for i in ids] for fam, labels in jury.items()}
    report["jury"] = {
        fam: {
            "vs_intended": compare(truth, labs),
            **{f"vs_{name}": compare(human[name], labs) for name in raters},
            "uncertain": sum(jury[fam][i]["uncertain"] for i in ids),
        }
        for fam, labs in fams.items()
    }
    if len(fams) >= 2:
        fk = fleiss_kappa([[fams[f][k] for f in fams] for k in range(len(ids))])
        report["jury_fleiss_kappa"] = None if fk is None else round(fk, 4)
    decisions, kept = [], Counter()
    for k, iid in enumerate(ids):
        keep = all(human[name][k] == truth[k] for name in names)
        cell = f"{truth[k]}/{design[iid]['surface']}"
        kept[cell] += keep
        decisions.append(
            {
                "item_id": iid,
                "intended": truth[k],
                "surface": design[iid]["surface"],
                **{f"human_{name}": human[name][k] for name in raters},
                **{f"jury_{fam}": fams[fam][k] for fam in fams},
                "keep": keep,
            }
        )
    cells = Counter(f"{design[i]['intent']}/{design[i]['surface']}" for i in ids)
    report["keep_rule"] = {
        "kept": sum(kept.values()),
        "to_rewrite_or_drop": len(ids) - sum(kept.values()),
        "kept_by_cell": {cell: f"{kept[cell]}/{cells[cell]}" for cell in sorted(cells)},
    }
    pairs = Counter(design[i]["pair_id"] for i in ids if design[i]["pair_id"])
    if pairs:
        whole = complete_pairs(design, decisions)
        report["keep_rule"]["pairs_kept"] = f"{len(whole)}/{len(pairs)}"
        for row in decisions:
            row["pair_kept"] = design[row["item_id"]]["pair_id"] in whole
    return report, decisions


def complete_pairs(design: dict, decisions: list[dict]) -> set[str]:
    """The pair IDs whose every item is kept (two per pair in Slice A)."""
    size = Counter(design[i]["pair_id"] for i in design if design[i]["pair_id"])
    kept = Counter(
        design[d["item_id"]]["pair_id"] for d in decisions if d["keep"] and design[d["item_id"]]["pair_id"]
    )
    return {pid for pid, n in size.items() if kept[pid] == n}


def kept_ids(decisions: list[dict]) -> list[str]:
    """Item IDs to keep: whole pairs only when the design has pairs, else every kept item."""
    return sorted(d["item_id"] for d in decisions if d["keep"] and d.get("pair_kept", True))


def _named_paths(values: list[str], flag: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"{flag} takes NAME=PATH, got {value!r}")
        out.setdefault(name, []).append(Path(path))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--rater", action="append", required=True, help="NAME=completed sheet (twice)")
    parser.add_argument(
        "--single-rater", action="store_true", help="score one sheet; reported as single-rater, never as two"
    )
    parser.add_argument("--jury", action="append", default=[], help="FAMILY=returned JSON (repeatable)")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument(
        "--kept-ids", type=Path, help="write the kept item IDs, one per line (whole pairs only for Slice A)"
    )
    args = parser.parse_args()
    design = read_design(args.design)
    raters = {}
    for name, paths in _named_paths(args.rater, "--rater").items():
        if len(paths) != 1:
            raise SystemExit(f"--rater {name} was given {len(paths)} sheets")
        raters[name] = read_rater(paths[0], design)
    jury = {fam: read_jury(paths, design, fam) for fam, paths in _named_paths(args.jury, "--jury").items()}
    report, decisions = score(design, raters, jury, single_rater=args.single_rater)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with args.decisions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    if args.kept_ids is not None:
        args.kept_ids.write_text("".join(f"{iid}\n" for iid in kept_ids(decisions)), encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("raters", "keep_rule_basis", "human_vs_human", "keep_rule")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
