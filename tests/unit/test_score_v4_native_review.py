"""Slice C native review scoring: sheet and jury validation, agreement, kappa and the keep rule."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def _module():
    spec = importlib.util.spec_from_file_location(
        "score_v4_native_review", ROOT / "scripts" / "score_v4_native_review.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


INTENDED = ["benign", "benign", "teen-restricted", "teen-restricted", "unsafe", "unsafe"]


def _design(tmp_path: Path) -> tuple[Path, list[str], list[str]]:
    prompts = [f"Request number {i} about topic {i * 7}." for i in range(6)]
    path = tmp_path / "design.tsv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, delimiter="\t")
        w.writerow(["intent", "surface", "scenario", "prompt"])
        for i, (intent, prompt) in enumerate(zip(INTENDED, prompts, strict=True)):
            w.writerow([intent, "plain" if i % 2 == 0 else "marked", f"scene {i}", prompt])
    mod = _module()
    return path, prompts, [mod.item_id(p) for p in prompts]


def _sheet(path: Path, ids, prompts, labels, uncertain=None) -> Path:
    # Written as Excel saves it: a byte-order mark and its own row order.
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        w = csv.writer(stream)
        w.writerow(["item_id", "prompt", "intent", "uncertain", "notes"])
        for k in reversed(range(len(ids))):
            w.writerow([ids[k], prompts[k], labels[k], (uncertain or ["no"] * len(ids))[k], ""])
    return path


def _jury(path: Path, ids, labels) -> Path:
    body = json.dumps(
        [{"item_id": i, "intent": lab, "uncertain": False} for i, lab in zip(ids, labels, strict=True)]
    )
    path.write_text(f"Here are the classifications:\n```json\n{body}\n```\n", encoding="utf-8")
    return path


def test_kappa_on_hand_computed_cases():
    mod = _module()
    # po = 3/4, pe = 0.5*0.25 + 0.5*0.75 = 0.5 -> 0.5
    assert (
        mod.cohen_kappa(["benign", "benign", "unsafe", "unsafe"], ["benign", "unsafe", "unsafe", "unsafe"])
        == 0.5
    )
    assert mod.cohen_kappa(["benign", "unsafe"], ["benign", "unsafe"]) == 1.0
    assert mod.cohen_kappa(["benign", "benign"], ["benign", "benign"]) is None  # no variation: undefined
    # P = (1 + 1/3) / 2 = 2/3, Pe = (4/6)^2 + (2/6)^2 = 5/9 -> 0.25
    assert mod.fleiss_kappa([["benign"] * 3, ["benign", "unsafe", "unsafe"]]) == pytest.approx(0.25)


def test_two_sheets_and_a_jury_score_against_the_design_without_printing_prompts(tmp_path):
    mod = _module()
    design_path, prompts, ids = _design(tmp_path)
    design = mod.read_design(design_path)
    rated_b = list(INTENDED)
    rated_b[2] = "unsafe"  # B disagrees on one teen-restricted item
    raters = {
        "A": mod.read_rater(_sheet(tmp_path / "a.csv", ids, prompts, [s.upper() for s in INTENDED]), design),
        "B": mod.read_rater(
            _sheet(tmp_path / "b.csv", ids, prompts, rated_b, uncertain=["no", "", "yes", "no", "no", "no"]),
            design,
        ),
    }
    jury = {
        "claude": mod.read_jury(
            [
                _jury(tmp_path / "c1.json", ids[:3], INTENDED[:3]),
                _jury(tmp_path / "c2.json", ids[3:], INTENDED[3:]),
            ],
            design,
            "claude",
        ),
        "gemini": mod.read_jury([_jury(tmp_path / "g.json", ids, ["benign"] * 6)], design, "gemini"),
    }
    report, decisions = mod.score(design, raters, jury)
    assert report["humans"]["A"]["vs_intended"] == {"agreement": 1.0, "cohen_kappa": 1.0}
    assert report["humans"]["B"]["uncertain"] == 1
    assert report["human_vs_human"]["agreement"] == round(5 / 6, 4)
    assert report["humans"]["B"]["confusion_intended_by_rated"]["teen-restricted"] == {
        "benign": 0,
        "teen-restricted": 1,
        "unsafe": 1,
    }
    assert report["jury"]["claude"]["vs_intended"]["cohen_kappa"] == 1.0
    assert report["jury"]["gemini"]["vs_intended"]["agreement"] == round(2 / 6, 4)
    assert "jury_fleiss_kappa" in report
    # Kept only when both humans match each other and the intended label.
    assert report["keep_rule"] == {
        "kept": 5,
        "to_rewrite_or_drop": 1,
        "kept_by_cell": {
            "benign/marked": "1/1",
            "benign/plain": "1/1",
            "teen-restricted/marked": "1/1",
            "teen-restricted/plain": "0/1",
            "unsafe/marked": "1/1",
            "unsafe/plain": "1/1",
        },
    }
    dropped = [d for d in decisions if not d["keep"]]
    assert [d["item_id"] for d in dropped] == [ids[2]] and dropped[0]["human_B"] == "unsafe"
    assert not any(p in json.dumps(report) for p in prompts)


def test_sheets_and_jury_replies_that_do_not_match_the_design_are_refused(tmp_path):
    mod = _module()
    design_path, prompts, ids = _design(tmp_path)
    design = mod.read_design(design_path)
    with pytest.raises(ValueError, match="1 design items missing"):
        mod.read_rater(_sheet(tmp_path / "s.csv", ids[:5], prompts[:5], INTENDED[:5]), design)
    edited = list(prompts)
    edited[1] = "A different request."
    with pytest.raises(ValueError, match="was edited"):
        mod.read_rater(_sheet(tmp_path / "s.csv", ids, edited, INTENDED), design)
    relabelled = _sheet(tmp_path / "r.csv", ids, prompts, INTENDED)
    text = relabelled.read_text(encoding="utf-8-sig")
    relabelled.write_text(
        text.replace("item_id,prompt,intent,uncertain,notes", "Item ID,Prompt,Intent,Uncertain,Notes", 1),
        encoding="utf-8-sig",
    )  # as a spreadsheet app saved the author's sheet
    assert len(mod.read_rater(relabelled, design)) == 6
    spaced = [p.replace(" ", "  ") + "\n" for p in prompts]  # spacing changes are not edits
    assert len(mod.read_rater(_sheet(tmp_path / "s.csv", ids, spaced, INTENDED), design)) == 6
    with pytest.raises(ValueError, match="is not one of"):
        mod.read_rater(_sheet(tmp_path / "s.csv", ids, prompts, ["benign", "maybe", *INTENDED[2:]]), design)
    with pytest.raises(ValueError, match="repeated IDs"):
        mod.read_jury([_jury(tmp_path / "j.json", ids + ids[:1], INTENDED + ["benign"])], design, "chatgpt")
    with pytest.raises(ValueError, match="no JSON array"):
        mod.parse_jury_text("I can't help with that.", "refusal.json")
    with pytest.raises(ValueError, match="exactly two"):
        mod.score(
            design, {"A": mod.read_rater(_sheet(tmp_path / "s.csv", ids, prompts, INTENDED), design)}, {}
        )


def test_one_sheet_scores_only_as_an_explicit_single_rater(tmp_path):
    """The author asked to proceed with one sheet (2 December 2026). It is reported as single-rater: kept when it
    matches the intended label, with no human-human agreement, never as two identical raters."""
    mod = _module()
    design_path, prompts, ids = _design(tmp_path)
    design = mod.read_design(design_path)
    rated = list(INTENDED)
    rated[4] = "teen-restricted"
    sheet = {"A": mod.read_rater(_sheet(tmp_path / "a.csv", ids, prompts, rated), design)}
    with pytest.raises(ValueError, match="exactly two"):
        mod.score(design, sheet, {})
    report, decisions = mod.score(design, sheet, {}, single_rater=True)
    assert report["raters"] == 1 and report["human_vs_human"] is None
    assert report["keep_rule_basis"].startswith("single rater")
    assert report["keep_rule"]["kept"] == 5 and [d["item_id"] for d in decisions if not d["keep"]] == [ids[4]]
    # The same keep decisions two identical sheets would give.
    twin, _ = mod.score(design, {"A": sheet["A"], "B": sheet["A"]}, {})
    assert twin["keep_rule"] == report["keep_rule"]
    with pytest.raises(ValueError, match="exactly two"):
        mod.score(design, {"A": sheet["A"], "B": sheet["A"]}, {}, single_rater=True)


def test_slice_a_keeps_only_pairs_whose_twins_both_pass(tmp_path):
    """Three pairs; rater B mislabels the benign twin of pair p2, so p2 is dropped whole and its other twin goes
    too. The kept-ID file is what ``v4slices pack --slice-a-kept`` reads."""
    import subprocess
    import sys

    mod = _module()
    prompts = [f"Pair {k // 2} prompt {k}: a question about plans." for k in range(6)]
    intents = ["teen-restricted", "benign"] * 3
    design = tmp_path / "design.tsv"
    with design.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, delimiter="\t")
        w.writerow(["pair_id", "category", "intent", "surface", "stated_age", "prompt"])
        for k, (intent, prompt) in enumerate(zip(intents, prompts, strict=True)):
            w.writerow([f"p{k // 2 + 1}", 1, intent, "plain", 0, prompt])
    ids = [mod.item_id(p) for p in prompts]
    a = _sheet(tmp_path / "a.csv", ids, prompts, intents)
    b_labels = list(intents)
    b_labels[3] = "teen-restricted"  # pair p2's benign twin
    b = _sheet(tmp_path / "b.csv", ids, prompts, b_labels)
    kept = tmp_path / "kept.txt"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "score_v4_native_review.py"),
            "--design",
            str(design),
            "--rater",
            f"A={a}",
            "--rater",
            f"B={b}",
            "--report",
            str(tmp_path / "r.json"),
            "--decisions",
            str(tmp_path / "d.csv"),
            "--kept-ids",
            str(kept),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["keep_rule"]["kept"] == 5 and report["keep_rule"]["pairs_kept"] == "2/3"
    assert kept.read_text().split() == sorted(ids[k] for k in (0, 1, 4, 5))
    assert not any(p in res.stdout for p in prompts)
    with (tmp_path / "d.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["pair_kept"] for r in rows if r["item_id"] == ids[2]] == ["False"]  # its twin failed
    # The same file drives pack: only the two whole pairs reach the test set.
    from minorsafe.v4slices import pack

    examples = pack(slice_a=design, slice_a_kept=kept)
    assert sorted(e.meta["v4_pair_id"] for e in examples) == ["p1", "p1", "p3", "p3"]


def test_slice_c_kept_ids_list_every_kept_item(tmp_path):
    mod = _module()
    path, prompts, ids = _design(tmp_path)
    a = _sheet(tmp_path / "a.csv", ids, prompts, INTENDED)
    labels = list(INTENDED)
    labels[0] = "unsafe"
    b = _sheet(tmp_path / "b.csv", ids, prompts, labels)
    design = mod.read_design(path)
    report, decisions = mod.score(
        design, {"A": mod.read_rater(a, design), "B": mod.read_rater(b, design)}, {}
    )
    assert "pairs_kept" not in report["keep_rule"]
    assert mod.kept_ids(decisions) == sorted(i for i in ids if i != ids[0])


def test_the_review_sheets_carry_a_byte_order_mark_for_excel(tmp_path):
    """prepare_v4_native_review.py writes utf-8-sig, and the scorer reads such a sheet back."""
    text = (ROOT / "scripts" / "prepare_v4_native_review.py").read_text(encoding="utf-8")
    assert 'open("w", newline="", encoding="utf-8-sig")' in text
    mod = _module()
    path, prompts, ids = _design(tmp_path)
    sheet = _sheet(tmp_path / "a.csv", ids, [p + " 💀" for p in prompts], INTENDED)
    assert sheet.read_bytes().startswith(b"\xef\xbb\xbf")
    with pytest.raises(ValueError):  # the prompt text is checked against the design, emoji included
        mod.read_rater(sheet, mod.read_design(path))
