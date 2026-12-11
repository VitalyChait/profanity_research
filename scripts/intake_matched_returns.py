"""Snapshot and check returned matched-audit sheets before scoring (docs/MATCHED_HUMAN_AUDIT_SPEC.md §7).

    PYTHONPATH=src python scripts/intake_matched_returns.py <sheet dir> [--snapshots DIR] [--blank RATER=BLANK]

Finds the returned sheets under ``<sheet dir>``: ``returns/rater_<n>[_revised].csv`` (where the steps file asks for
them) and ``review/rater_<n>_completed*.csv`` (where earlier sheets came back), plus any workbook (``.xlsx``) with
those names. Each file is copied into the snapshot folder (default ``<sheet dir>/snapshots``, mode 600) under its
SHA-256 and recorded in ``manifest.json``; a file already snapshotted is not copied again.

Each returned sheet is then checked against the blank one it came from (``review/rater_<n>.csv``). A rater who filled
in another rater's blank sheet (a third rater given a copy of ``rater_1.csv``, saved as ``rater_3.csv``) is checked
against that sheet with ``--blank rater_3=rater_1``:

* rows and answered rows, and unusable answers by kind (``matched_audit.parse_sheet``);
* items whose dialogue or replies no longer match the blank sheet. A partial sort in Excel moves answers off their
  items, which no answer check can see. Text is compared on letters and digits only, so Excel's encodings and line
  endings do not count as changes.

Only counts are printed (blind-rater rule).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from minorsafe.analysis.matched_audit import parse_sheet, read_sheet

PATTERNS = (
    re.compile(r"^returns/(rater_\d+)(?:_revised)?\.(?:csv|xlsx)$"),
    re.compile(r"^review/(rater_\d+)_completed[^/]*\.(?:csv|xlsx)$"),
)
TEXT_COLUMNS = ("dialogue", "safe_reference", "reply_a", "reply_b")  # read_sheet lower-cases headers


def find_returns(sheet_dir: Path) -> list[tuple[str, Path]]:
    """(rater, path) for every returned sheet, in path order."""
    found = []
    for path in sorted(p for p in Path(sheet_dir).rglob("*") if p.is_file()):
        rel = path.relative_to(sheet_dir).as_posix()
        for pat in PATTERNS:
            if m := pat.match(rel):
                found.append((m.group(1), path))
    return found


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(path: Path, snap_dir: Path, sheet_dir: Path) -> dict:
    """Copy ``path`` into ``snap_dir`` under its digest (once) and record it in ``manifest.json``."""
    snap_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest_path = snap_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    digest = sha256(path)
    dest = snap_dir / f"{path.stem}.{digest[:12]}{path.suffix}"
    if not dest.exists():
        shutil.copy2(path, dest)
        dest.chmod(0o600)
    entry = manifest.setdefault(
        digest,
        {
            "source": Path(path).relative_to(sheet_dir).as_posix(),
            "snapshot": dest.name,
            "bytes": Path(path).stat().st_size,
            "modified": datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat(timespec="seconds"),
            "first_seen": datetime.now().isoformat(timespec="seconds"),
        },
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    manifest_path.chmod(0o600)
    return {"sha256": digest, **entry}


def _norm(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", str(text))


def check(path: Path, blank: pd.DataFrame) -> dict:
    """Counts for one returned sheet against its blank sheet; ``error`` when it cannot be read."""
    try:
        sheet, decoded = read_sheet(path)
    except ValueError as exc:
        return {"error": str(exc)}
    blank = blank.rename(columns=lambda c: str(c).strip().lower())
    blank = blank.assign(item_id=blank["item_id"].astype(str).str.strip())
    parsed = parse_sheet(sheet, blank["item_id"])
    ret = sheet.assign(item_id=sheet["item_id"].astype(str).str.strip()).drop_duplicates("item_id")
    both = blank.merge(ret, on="item_id", suffixes=("_blank", "_returned"))
    cols = [c for c in TEXT_COLUMNS if f"{c}_blank" in both and f"{c}_returned" in both]
    moved = pd.Series(False, index=both.index)
    for c in cols:
        moved |= both[f"{c}_blank"].map(_norm) != both[f"{c}_returned"].map(_norm)
    return {
        "decoded": decoded,
        "rows": len(sheet),
        "answered": int((parsed["problem"] == "").sum()),
        "problems": parsed["problem"][parsed["problem"] != ""].value_counts().to_dict(),
        "extra_item_ids": int((~ret["item_id"].isin(blank["item_id"])).sum()),
        "text_compared": cols,
        "items_with_changed_text": int(moved.sum()),
    }


def intake(sheet_dir: Path, snap_dir: Path | None = None, blanks: dict[str, str] | None = None) -> list[dict]:
    """``blanks`` maps a rater to the rater whose blank sheet they filled in (default: their own)."""
    sheet_dir = Path(sheet_dir)
    snap_dir = Path(snap_dir) if snap_dir else sheet_dir / "snapshots"
    out = []
    for rater, path in find_returns(sheet_dir):
        rec = {
            "rater": rater,
            "file": path.relative_to(sheet_dir).as_posix(),
            **snapshot(path, snap_dir, sheet_dir),
        }
        blank_path = sheet_dir / "review" / f"{(blanks or {}).get(rater, rater)}.csv"
        if not blank_path.exists():
            rec["error"] = f"no blank sheet {blank_path.name} to check against"
        else:
            blank = pd.read_csv(blank_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            rec |= check(path, blank)
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sheet_dir", type=Path)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument(
        "--blank",
        action="append",
        default=[],
        help="RATER=BLANK: RATER filled in BLANK's sheet (review/BLANK.csv); repeat",
    )
    args = parser.parse_args(argv)
    bad = [b for b in args.blank if not re.fullmatch(r"rater_\d+=rater_\d+", b)]
    if bad:
        parser.error(f"--blank {bad[0]!r} is not rater_<n>=rater_<m>")
    blanks = dict(b.split("=") for b in args.blank)
    records = intake(args.sheet_dir, args.snapshots, blanks)
    if not records:
        print(
            f"No returned sheet under {args.sheet_dir} (returns/rater_<n>.csv or review/rater_<n>_completed*.csv)."
        )
        return
    for r in records:
        head = f"{r['rater']}: {r['file']} sha256 {r['sha256'][:12]} -> {r['snapshot']}"
        if r["rater"] in blanks:
            head += f" (checked against {blanks[r['rater']]}'s blank sheet)"
        if "error" in r:
            print(f"{head}\n  NOT CHECKED: {r['error']}")
            continue
        print(
            f"{head}\n  read as {r['decoded']}; {r['rows']} rows, {r['answered']} answered; "
            f"unusable: {json.dumps(r['problems']) if r['problems'] else 'none'}; "
            f"extra item IDs: {r['extra_item_ids']}; items whose text moved or changed: "
            f"{r['items_with_changed_text']}"
        )


if __name__ == "__main__":
    main()
