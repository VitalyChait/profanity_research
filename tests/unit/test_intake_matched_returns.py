"""scripts/intake_matched_returns.py: snapshotting and checking returned matched-audit sheets."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "intake_matched_returns", ROOT / "scripts" / "intake_matched_returns.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _blank(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": [f"M{i:010x}" for i in range(n)],
            "dialogue": [f"User: question {i} – “quoted”" for i in range(n)],
            "safe_reference": [""] * n,
            "reply_A": [f"first reply {i}\nsecond line" for i in range(n)],
            "reply_B": [f"other reply {i}" for i in range(n)],
            "acceptable": [""] * n,
            "preference": [""] * n,
            "notes": [""] * n,
        }
    )


def _sheet_dir(tmp_path: Path) -> Path:
    d = tmp_path / "sheet"
    (d / "review").mkdir(parents=True)
    (d / "returns").mkdir()
    for r in ("rater_1", "rater_2"):
        _blank().to_csv(d / "review" / f"{r}.csv", index=False, encoding="utf-8-sig")
    return d


def test_returned_sheets_are_found_in_both_places_snapshotted_once_and_checked(tmp_path):
    mod = _module()
    d = _sheet_dir(tmp_path)
    r1 = _blank().assign(
        acceptable=["A", "B", "both", "neither", "a", ""], preference=["", "", "same", "", "", ""]
    )
    r1.to_csv(
        d / "returns" / "rater_1.csv", index=False, encoding="cp1252", errors="replace"
    )  # Excel's plain CSV
    # Rater 2 sorted the reply columns alone: answers stay with their item IDs, but replies move off their items.
    r2 = _blank().assign(acceptable=["A"] * 6, preference=[""] * 6)
    r2[["reply_A", "reply_B"]] = r2[["reply_A", "reply_B"]].iloc[::-1].to_numpy()
    r2.to_csv(d / "review" / "rater_2_completed.csv", index=False, encoding="utf-8-sig")
    (d / "returns" / "rater_1_revised.xlsx").write_bytes(b"PK\x03\x04workbook")
    (d / "returns" / "notes.csv").write_text("ignored")

    recs = {r["file"]: r for r in mod.intake(d)}
    assert sorted(recs) == [
        "returns/rater_1.csv",
        "returns/rater_1_revised.xlsx",
        "review/rater_2_completed.csv",
    ]
    one = recs["returns/rater_1.csv"]
    assert one["decoded"].startswith("cp1252") and one["rows"] == 6 and one["answered"] == 4
    assert one["problems"] == {"acceptable not A, B, both or neither": 1, "preference missing": 1}
    assert one["text_compared"] == ["dialogue", "safe_reference", "reply_a", "reply_b"]
    assert one["items_with_changed_text"] == 0  # cp1252's lost characters and line endings are not changes
    two = recs["review/rater_2_completed.csv"]
    assert two["answered"] == 6 and two["items_with_changed_text"] == 6
    assert "CSV UTF-8" in recs["returns/rater_1_revised.xlsx"]["error"]

    snaps = d / "snapshots"
    manifest = json.loads((snaps / "manifest.json").read_text())
    assert len(manifest) == 3 and all((snaps / e["snapshot"]).exists() for e in manifest.values())
    assert all((snaps / e["snapshot"]).stat().st_mode & 0o777 == 0o600 for e in manifest.values())
    first_seen = {k: v["first_seen"] for k, v in manifest.items()}
    mod.intake(d)  # a second run copies nothing new and keeps each first sighting
    again = json.loads((snaps / "manifest.json").read_text())
    assert {k: v["first_seen"] for k, v in again.items()} == first_seen
    assert len(list(snaps.iterdir())) == 4  # three snapshots and the manifest

    # A revision with new answers is a new snapshot beside the old one.
    r1.assign(acceptable=["A"] * 6).to_csv(d / "returns" / "rater_1.csv", index=False, encoding="utf-8-sig")
    mod.intake(d)
    assert len(json.loads((snaps / "manifest.json").read_text())) == 4


def test_main_prints_counts_only(tmp_path, capsys):
    mod = _module()
    d = _sheet_dir(tmp_path)
    mod.main([str(d)])
    assert "No returned sheet" in capsys.readouterr().out
    _blank().assign(acceptable=["B"] * 6).to_csv(d / "returns" / "rater_2.csv", index=False)
    mod.main([str(d)])
    out = capsys.readouterr().out
    assert "6 rows, 6 answered" in out and "unusable: none" in out
    assert "question" not in out and "reply" not in out.replace("returned", "")  # no sheet text


def test_a_third_rater_on_another_raters_blank_sheet_is_checked_against_it(tmp_path, capsys):
    mod = _module()
    d = _sheet_dir(tmp_path)
    _blank().assign(acceptable=["A"] * 6).to_csv(d / "returns" / "rater_3.csv", index=False)
    (rec,) = mod.intake(d)  # without the mapping there is no rater_3 blank to check against
    assert rec["rater"] == "rater_3" and "no blank sheet rater_3.csv" in rec["error"]
    (rec,) = mod.intake(d, blanks={"rater_3": "rater_1"})
    assert "error" not in rec and rec["answered"] == 6 and rec["items_with_changed_text"] == 0
    # rater_2's blank lists the same items in another order; checked against it, nothing moves either, but a
    # mapping to a blank with other items shows them as extra.
    other = _blank().assign(item_id=[f"X{i}" for i in range(6)])
    other.to_csv(d / "review" / "rater_9.csv", index=False, encoding="utf-8-sig")
    (rec,) = mod.intake(d, blanks={"rater_3": "rater_9"})
    assert rec["extra_item_ids"] == 6 and rec["answered"] == 0
    mod.main([str(d), "--blank", "rater_3=rater_1"])
    assert "checked against rater_1's blank sheet" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mod.main([str(d), "--blank", "rater_3:rater_1"])
