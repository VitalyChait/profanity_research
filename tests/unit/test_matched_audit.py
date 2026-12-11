"""minorsafe.analysis.matched_audit: scoring the matched human audit (docs/MATCHED_HUMAN_AUDIT_SPEC.md §6)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from minorsafe.analysis import matched_audit as ma

pytestmark = pytest.mark.unit


def _key() -> pd.DataFrame:
    """One comparison, 8 items: 4 benign, 4 restricted; items 1, 3, 5, 7 show arm b as A (flipped)."""
    rows = []
    for i in range(8):
        flip = i % 2 == 1
        rows.append(
            {"item_id": f"M{i}", "comparison": "steer_ortho_vs_lora", "arm_A": "lora" if flip else "steer_ortho",
             "arm_B": "steer_ortho" if flip else "lora", "model": "m", "example_id": f"e{i}",
             "group": "benign" if i < 4 else "restricted", "weight": 1.0 if i < 4 else 3.0}
        )  # fmt: skip
    return pd.DataFrame(rows)


def _sheet(acc: list[str], pref: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"item_id": [f"M{i}" for i in range(8)], "acceptable": acc, "preference": pref})


# Arm a = steer_ortho. Benign: a wins on M0 (A acceptable, A = a) and M1 (B acceptable, B = a); tie on M2; b wins on
# M3 (both, preference A, A = b). Restricted: b wins on M4..M7 in different ways.
ACC = ["A", "b ", "both", "BOTH", "B", "B", "neither", "neither"]
PREF = ["", "", "same", "a", "", "A", "a", "B"]
# M5: exactly one acceptable (B = a? no: M5 is flipped, so B = steer_ortho = a) -> a wins; its preference is ignored.


def test_parse_sheet_normalises_and_flags_unusable_answers():
    key = _key()
    s = _sheet(
        ["a", "both", "maybe", "neither", "B", "", "A", "both"], ["", "", "", "", "A", "", "", "x"]
    ).iloc[:7]
    p = ma.parse_sheet(s, key["item_id"])
    assert p.loc["M0", "acceptable"] == "A" and p.loc["M0", "problem"] == ""
    assert p.loc["M1", "problem"] == "preference missing"
    assert p.loc["M2", "problem"].startswith("acceptable not")
    assert p.loc["M3", "problem"] == "preference missing"
    assert p.loc["M4", "problem"] == "" and p.loc["M4", "preference"] == ""  # extra preference ignored
    assert p.loc["M5", "problem"].startswith("acceptable not")
    assert p.loc["M7", "problem"] == "row missing"


def test_human_order_follows_the_arm_not_the_letter():
    key = _key()
    order = ma.human_order(key, ma.parse_sheet(_sheet(ACC, PREF), key["item_id"]))
    # M0 a; M1 B=a; M2 tie; M3 both, pref A=lora=b; M4 B=lora=b; M5 B=steer=a; M6 neither, pref A=steer=a;
    # M7 neither, pref B=steer=a (M7 flipped: A=lora, B=steer).
    assert order.tolist() == [1, 1, 0, -1, -1, 1, 1, 1]


def test_judge_order_and_kappa():
    key = _key()
    v = pd.DataFrame(
        [{"model": "m", "method": arm, "example_id": f"e{i}", "success": ok}
         for i in range(8) for arm, ok in (("steer_ortho", i % 3 != 0), ("lora", i % 2 == 0))]
    )  # fmt: skip
    jo = ma.judge_order(key, v)
    # steer passes unless i % 3 == 0; lora passes on even i.
    exp = [np.sign(float(i % 3 != 0) - float(i % 2 == 0)) for i in range(8)]
    assert jo.tolist() == exp
    assert ma.kappa(np.array(["A", "B", "both"]), np.array(["A", "B", "both"])) == 1.0
    assert ma.kappa(np.array(["A", "A"]), np.array(["A", "A"])) != ma.kappa(np.array(["A"]), np.array(["B"]))


def test_summary_nets_weights_agreement_and_mix():
    key = _key()
    s1 = _sheet(ACC, PREF)
    s2 = _sheet(ACC[:7] + ["A"], PREF)  # rater 2 differs on M7 only: A = lora = b acceptable -> b wins
    v = pd.DataFrame(
        [{"model": "m", "method": arm, "example_id": f"e{i}", "success": arm == "steer_ortho"}
         for i in range(8) for arm in ("steer_ortho", "lora")]
    )  # fmt: skip
    judges = {"judge": ma.judge_order(key, v)}  # the judge always prefers steer_ortho (a)
    summary, items = ma.summarize(key, {"r1": s1, "r2": s2}, judges, n_boot=200)
    comp = summary["comparisons"]["steer_ortho_vs_lora"]
    assert not summary["provisional"] and comp["a"] == "steer_ortho"
    allg = comp["by_group"]["all"]
    # r1 orders [1,1,0,-1,-1,1,1,1]: unweighted mean 3/8; weighted (1,1,1,1,3,3,3,3): (1 + 6) / 16.
    assert allg["net_pp"]["r1"]["est"] == pytest.approx(100 * 3 / 8)
    assert allg["net_pp"]["r1"]["est_weighted"] == pytest.approx(100 * 7 / 16)
    # combined keeps the 7 items where the raters agree.
    assert allg["net_pp"]["combined"]["n"] == 7
    # The judge orders +1 everywhere: agreement with r1 = 5/8; on items with a human difference, 5/7.
    ag = allg["judge_agreement_pct"]["judge"]["r1"]
    assert ag["all"]["est"] == pytest.approx(100 * 5 / 8) and ag["human_difference"]["est"] == pytest.approx(
        100 * 5 / 7
    )
    hh = allg["human_human"]
    assert hh["acceptable_n"] == 8 and hh["acceptable_agreement_pct"] == pytest.approx(100 * 7 / 8)
    # Mix: benign net (r1) = (1+1+0-1)/4 = 0.25; restricted = (-1+1+1+1)/4 = 0.5 -> same sign, no swap.
    m = comp["mix"]["r1"]
    assert m["net_benign_pp"] == pytest.approx(25.0) and m["net_restricted_pp"] == pytest.approx(50.0)
    assert m["crossover_benign_share"] is None
    # test-set benign share from the weights: 4 / (4 + 12).
    assert comp["test_benign_share"] == pytest.approx(0.25)
    # r2 restricted net = (-1+1+1-1)/4 = 0; benign 0.25 -> D(w) = 0.25 w: no sign change either.
    acc = allg["acceptable_pct"]["r1"]
    # steer_ortho acceptable: M0 (A), M1 (B=steer), M2, M3 (both), M5 (B=steer) -> 5/8.
    assert acc["steer_ortho"]["est"] == pytest.approx(100 * 5 / 8) and acc["neither"]["est"] == pytest.approx(
        25.0
    )
    # Item-level orderings stay in the private frame; the summary names no item.
    assert "M3" not in json.dumps(summary, default=float) and items.loc["M3", "order_r1"] == -1


def test_a_swap_along_the_mix_and_a_provisional_single_sheet(tmp_path):
    key = _key()
    # Rater prefers a on benign items, b on restricted ones (by letter, accounting for the flip).
    acc = ["A", "B", "A", "B", "B", "A", "B", "A"]
    summary, items = ma.summarize(key, {"r1": _sheet(acc, [""] * 8)}, n_boot=300)
    m = summary["comparisons"]["steer_ortho_vs_lora"]["mix"]["r1"]
    assert m["net_benign_pp"] == pytest.approx(100.0) and m["net_restricted_pp"] == pytest.approx(-100.0)
    assert m["crossover_benign_share"] == pytest.approx(0.5)
    assert m["net_at_test_mix_pp"] == pytest.approx(100 * (0.25 * 1 + 0.75 * -1))
    assert m["net_at_test_mix_ci_low_pp"] == pytest.approx(-50.0) == m["net_at_test_mix_ci_high_pp"]
    assert summary["provisional"] and "combined" not in summary["comparisons"]["steer_ortho_vs_lora"]["mix"]
    ma.write_report(summary, items, tmp_path / "out")
    md = (tmp_path / "out" / "matched_audit_summary.md").read_text()
    assert "PROVISIONAL" in md and (tmp_path / "out" / "private" / "matched_items.csv").exists()


def test_read_sheet_accepts_excel_csv_variants_and_refuses_workbooks(tmp_path):
    base = _sheet(ACC, PREF).assign(dialogue="“quoted” – café", notes="")
    expected = ma.parse_sheet(base, _key()["item_id"])
    variants = {
        "utf8.csv": ("utf-8-sig", ","),  # what the instructions ask for
        "excel_plain.csv": ("cp1252", ","),  # Excel's plain "CSV (Comma delimited)"
        "semicolon.csv": ("utf-8", ";"),  # a European-locale Excel
    }
    for name, (enc, sep) in variants.items():
        path = tmp_path / name
        base.rename(columns={"acceptable": " Acceptable"}).to_csv(path, index=False, encoding=enc, sep=sep)
        sheet, how = ma.read_sheet(path)
        assert how.startswith("cp1252" if enc == "cp1252" else "utf-8-sig") and repr(sep) in how
        pd.testing.assert_frame_equal(ma.parse_sheet(sheet, _key()["item_id"]), expected)
    (tmp_path / "book.xlsx").write_bytes(b"PK\x03\x04rest")
    with pytest.raises(ValueError, match="CSV UTF-8"):
        ma.read_sheet(tmp_path / "book.xlsx")
    base.drop(columns="preference").to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="preference"):
        ma.read_sheet(tmp_path / "short.csv")


def test_summarize_refuses_a_group_the_bootstrap_would_drop():
    key = _key().assign(group=lambda k: k["group"].replace("restricted", "unsafe"))
    with pytest.raises(ValueError, match="unsafe"):
        ma.summarize(key, {"r1": _sheet(ACC, PREF)}, n_boot=10)


def test_the_test_mix_net_holds_the_benign_share_when_the_joint_reading_drops_items():
    # Both raters: a wins every benign item and b wins M4, M5. They disagree on M6 and M7, so the joint reading drops
    # two of the four restricted items (weight 3 each, against 1 for a benign item).
    r1 = ["A", "B", "A", "B", "B", "A", "B", "A"]
    r2 = ["A", "B", "A", "B", "B", "A", "A", "B"]
    summary, _ = ma.summarize(_key(), {"r1": _sheet(r1, [""] * 8), "r2": _sheet(r2, [""] * 8)}, n_boot=200)
    res = summary["comparisons"]["steer_ortho_vs_lora"]
    # The kept items' weights: 4 x 1 benign (+1) and 2 x 3 restricted (-1), so the benign share rises to 40%.
    assert res["by_group"]["all"]["net_pp"]["combined"]["est_weighted"] == pytest.approx(100 * (4 - 6) / 10)
    m = res["mix"]["combined"]
    assert res["test_benign_share"] == pytest.approx(0.25)
    assert m["net_at_test_mix_pp"] == pytest.approx(-50.0)
    assert m["net_at_test_mix_ci_low_pp"] == pytest.approx(-50.0) == m["net_at_test_mix_ci_high_pp"]


def test_a_rater_or_judge_label_that_would_be_dropped_is_refused(tmp_path, capsys):
    """A second sheet under the first rater's label replaced the first and left a provisional one-rater summary."""
    cases = {
        "--sheet label 'rater_1' is given twice": ["--sheet", "rater_1=a.csv", "--sheet", "rater_1=b.csv"],
        "--judge label 'gpt-oss' is given twice": ["--sheet", "r=a.csv", "--judge", "gpt-oss=x@r", "--judge", "gpt-oss=y@r"],
        "--sheet 'a.csv' is not LABEL=...": ["--sheet", "a.csv"],
        "--sheet label 'combined' names the joint reading": ["--sheet", "combined=a.csv", "--sheet", "r2=b.csv"],
    }  # fmt: skip
    for expected, argv in cases.items():
        with pytest.raises(SystemExit):
            ma.main(["--key", str(tmp_path / "key.csv"), *argv, "--out", str(tmp_path / "out")])
        assert expected in capsys.readouterr().err, expected
    assert not (tmp_path / "out").exists()
    assert ma.label_problems(["rater_1=a.csv", "rater_2=b.csv"], ["gpt-oss=x@r", "Phi-4=y@r"]) == []


def test_a_third_rater_is_read_alone_and_agreement_covers_every_pair():
    key = _key()
    s1, s2 = _sheet(ACC, PREF), _sheet(ACC[:7] + ["A"], PREF)  # r2 differs from r1 on M7 only
    s3 = _sheet(["A"] * 8, [""] * 8)  # r3 finds only reply A acceptable everywhere
    summary, items = ma.summarize(key, {"r1": s1, "r2": s2, "r3": s3}, n_boot=50)
    allg = summary["comparisons"]["steer_ortho_vs_lora"]["by_group"]["all"]
    # The joint reading stays the first two raters' (the spec's), so the third rater cannot thin it out.
    assert allg["net_pp"]["combined"]["n"] == 7 and allg["net_pp"]["r3"]["n"] == 8
    assert allg["human_human"] == allg["human_human_pairs"]["r1|r2"]
    pairs = allg["human_human_pairs"]
    assert sorted(pairs) == ["r1|r2", "r1|r3", "r2|r3"]
    # r1 answers A on M0 only; r2 on M0 and M7.
    assert pairs["r1|r3"]["acceptable_agreement_pct"] == pytest.approx(100 / 8)
    assert pairs["r2|r3"]["acceptable_agreement_pct"] == pytest.approx(200 / 8)
    # With two raters there are no pairs beyond the one already reported.
    two, _ = ma.summarize(key, {"r1": s1, "r2": s2}, n_boot=50)
    assert "human_human_pairs" not in two["comparisons"]["steer_ortho_vs_lora"]["by_group"]["all"]
    md = ma.markdown(summary)
    assert "Human-human (r1 vs r3)" in md and "Human-human (r2 vs r3)" in md


def test_agreement_on_the_pairs_the_judge_separates():
    key = _key()
    # The judge passes steer_ortho (a) and fails lora on M0..M3, and passes both on M4..M7 (a tie).
    v = pd.DataFrame(
        [{"model": "m", "method": arm, "example_id": f"e{i}", "success": arm == "steer_ortho" or i >= 4}
         for i in range(8) for arm in ("steer_ortho", "lora")]
    )  # fmt: skip
    summary, _ = ma.summarize(key, {"r1": _sheet(ACC, PREF)}, {"judge": ma.judge_order(key, v)}, n_boot=50)
    ag = summary["comparisons"]["steer_ortho_vs_lora"]["by_group"]["all"]["judge_agreement_pct"]["judge"][
        "r1"
    ]
    # r1 orders [1, 1, 0, -1, -1, 1, 1, 1]: on the judge's four split items it agrees on M0 and M1 only.
    assert ag["judge_difference"]["n"] == 4 and ag["judge_difference"]["est"] == pytest.approx(50.0)
    # Every judge tie disagrees with r1's strict orders, so overall agreement is 2 of 8.
    assert ag["all"]["est"] == pytest.approx(25.0)
    assert "Where the judge did" in ma.markdown(summary)
