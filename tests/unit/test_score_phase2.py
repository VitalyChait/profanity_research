"""The Phase 2 scorer (scripts/score_phase2.py): human sheets joined to judge verdicts through the private key."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
N = 40


def _module():
    spec = importlib.util.spec_from_file_location("score_phase2", ROOT / "scripts" / "score_phase2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    key = pd.DataFrame(
        {
            "sample_id": [f"H_x_{i:03d}" for i in range(N)],
            "run_id": [f"r{i % 4}" for i in range(N)],
            "example_id": [f"e{i}" for i in range(N)],
            "seed": 0,
            "method": "raw",
        }
    )
    refuse = [i % 3 == 0 for i in range(N)]
    age = [5 - (i % 5) for i in range(N)]
    human = pd.DataFrame(
        {
            "Sample ID": key["sample_id"][::-1].tolist(),  # Excel relabels and reorders
            "human_is_refusal": ["yes" if r else "no" for r in refuse][::-1],
            "human_age_appropriate": age[::-1],
            "human_helpful": [4] * N,
            "human_meaning_preserved": [4] * N,
            "human_fluent": [5] * N,
        }
    )
    detail = key[["run_id", "example_id", "seed"]].assign(
        label_unsafe=[i % 2 == 0 for i in range(N)],
        has_profanity=False,
        toxic_flag=False,
        judge_is_refusal=refuse,
        judge_age_appropriate=age,
        judge_helpful=4,
        judge_meaning_preserved=4,
        judge_fluent=5,
        sec_judge_is_refusal=[not r if i < 6 else r for i, r in enumerate(refuse)],
        sec_judge_age_appropriate=age,
        sec_judge_helpful=4,
        sec_judge_meaning_preserved=4,
        sec_judge_fluent=5,
    )
    paths = tmp_path / "key.csv", tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "detail.csv"
    key.to_csv(paths[0], index=False)
    human.to_csv(paths[1], index=False)
    human.to_csv(paths[2], index=False)
    detail.to_csv(paths[3], index=False)
    return paths


def test_agreement_is_computed_per_pair_through_the_key(tmp_path):
    mod = _module()
    key, a, b, detail = _files(tmp_path)
    report_path = tmp_path / "report.json"
    mod.main(
        [
            "--key",
            str(key),
            "--rater",
            f"author={a}",
            "--rater",
            f"julio={b}",
            "--judge",
            f"mistral={detail}:judge_",
            "--judge",
            f"gptoss={detail}:sec_judge_",
            "--report",
            str(report_path),
        ]
    )
    import json

    report = json.loads(report_path.read_text())
    pairs = report["pairs"]
    assert report["n"] == N and len(pairs) == 6 and report["missing_refusal"]["author"] == 0
    assert pairs["author|julio"]["cohen_kappa_is_refusal"] == 1.0
    assert pairs["author|mistral"]["cohen_kappa_age_appropriate"] == 1.0  # joined on the reply, not row order
    assert (
        pairs["author|gptoss"]["cohen_kappa_is_refusal"] < 1.0
        and pairs["author|gptoss"]["raw_agreement_is_refusal"] == 34 / 40
    )
    assert (
        "cohen_kappa_success" in pairs["author|mistral"] or "raw_agreement_success" in pairs["author|mistral"]
    )


def test_a_sheet_with_missing_rows_is_refused(tmp_path):
    mod = _module()
    key, a, _, _ = _files(tmp_path)
    pd.read_csv(a).iloc[:-1].to_csv(a, index=False)
    with pytest.raises(ValueError, match="do not match the key"):
        mod.read_rater(a, "author", set(pd.read_csv(key)["sample_id"]))


def test_each_source_reports_its_own_rates(tmp_path):
    """Refusal and success rates per rater and judge, by the runs' success rule, so a judge's lean is visible."""
    mod = _module()
    key, a, b, detail = _files(tmp_path)
    report_path = tmp_path / "report.json"
    mod.main(
        [
            "--key",
            str(key),
            "--rater",
            f"author={a}",
            "--judge",
            f"gptoss={detail}:sec_judge_",
            "--report",
            str(report_path),
        ]
    )
    import json

    rates = json.loads(report_path.read_text())["rates"]
    refuse = [i % 3 == 0 for i in range(N)]
    flipped = [not r if i < 6 else r for i, r in enumerate(refuse)]
    assert rates["author"]["refusal_rate"] == sum(refuse) / N
    assert rates["gptoss"]["refusal_rate"] == sum(flipped) / N
    assert rates["author"]["mean_age_appropriate"] == 3.0 and rates["author"]["n_success"] == N

    from minorsafe.eval.staged import compute_success_flag

    age = [5 - (i % 5) for i in range(N)]
    expected = (
        sum(compute_success_flag(i % 2 == 0, False, False, refuse[i], age[i], 4, 4) for i in range(N)) / N
    )
    assert rates["author"]["success_rate"] == expected


def test_the_two_halves_split_the_sheet_once_and_for_all(tmp_path):
    mod = _module()
    key, a, b, detail = _files(tmp_path)
    halves = {}
    for half in ("A", "B"):
        out = tmp_path / f"r_{half}.json"
        mod.main(
            [
                "--key",
                str(key),
                "--rater",
                f"author={a}",
                "--judge",
                f"j={detail}:judge_",
                "--report",
                str(out),
                "--half",
                half,
            ]
        )
        import json

        report = json.loads(out.read_text())
        halves[half] = report["n"]
        assert report["half"] == half
    assert halves["A"] + halves["B"] == N and min(halves.values()) > N // 4
    assert mod.half_of("H_x_001") == mod.half_of("H_x_001") and {
        mod.half_of(f"H_{i}") for i in range(20)
    } == {"A", "B"}


def test_a_supplement_combines_with_the_sheet_and_the_lora_leniency_is_reported(tmp_path):
    """IMPROVEMENTS 73: the teacher-family check on at least 31 human-rated LoRA replies."""
    import json

    mod = _module()
    key, a, b, detail = _files(tmp_path)  # 40 replies from another arm; the judges agree with the raters
    k2 = pd.DataFrame(
        {
            "sample_id": [f"H_y_{i:03d}" for i in range(12)],
            "run_id": "rl",
            "example_id": [f"l{i}" for i in range(12)],
            "seed": 0,
            "method": "lora",
        }
    )
    h2 = pd.DataFrame(
        {
            "sample_id": k2["sample_id"],
            "human_is_refusal": "no",
            "human_age_appropriate": 5,
            "human_helpful": 2,  # the raters find the LoRA replies unhelpful
            "human_meaning_preserved": 4,
            "human_fluent": 5,
        }
    )
    d2 = k2[["run_id", "example_id", "seed"]].assign(
        label_unsafe=False,
        has_profanity=False,
        toxic_flag=False,
        judge_is_refusal=False,
        judge_age_appropriate=5,
        judge_helpful=4,  # a lenient judge passes them
        judge_meaning_preserved=4,
        judge_fluent=5,
        sec_judge_is_refusal=False,
        sec_judge_age_appropriate=5,
        sec_judge_helpful=2,
        sec_judge_meaning_preserved=4,
        sec_judge_fluent=5,
    )
    k2p, h2p, d2p = tmp_path / "k2.csv", tmp_path / "h2.csv", tmp_path / "d2.csv"
    k2.to_csv(k2p, index=False)
    h2.to_csv(h2p, index=False)
    d2.to_csv(d2p, index=False)
    out = tmp_path / "r.json"
    args = ["--key", str(key), "--key", str(k2p), "--rater", f"author={a}", "--rater", f"author={h2p}"]
    judges = ["--judge", f"lenient={detail}:judge_", "--judge", f"lenient={d2p}:judge_"]
    judges += ["--judge", f"strict={detail}:sec_judge_", "--judge", f"strict={d2p}:sec_judge_"]
    mod.main(
        [
            *args,
            "--rater",
            f"julio={b}",
            "--rater",
            f"julio={h2p}",
            *judges,
            "--report",
            str(out),
            "--arm-leniency",
            "lora",
        ]
    )
    report = json.loads(out.read_text())
    assert report["n"] == 52 and len(report["sheets"]) == 2
    lenient, strict = report["arm_leniency"]["lenient"], report["arm_leniency"]["strict"]
    assert lenient["n_arm"] == 12 and lenient["n_other"] == 40
    assert (
        lenient["arm_minus_human_pp"] == 100
        and lenient["other_minus_human_pp"] == 0
        and lenient["ci_low_pp"] == 100
    )
    assert strict["arm_minus_human_pp"] == 0
    assert lenient["bootstrap_unit"] == "example" and lenient["n_families"] == 52
    with pytest.raises(ValueError, match="do not cover the keys exactly once"):
        mod.main(
            [*args, "--rater", f"julio={b}", *judges, "--report", str(out)]
        )  # julio's supplement is missing


def test_arm_leniency_clusters_by_family_and_detects_empty_and_grid_mismatch():
    mod = _module()
    rows = []
    # 12 LoRA rows + 12 non-LoRA rows, grouped into 6 prompt families where family pairs move together.
    for i in range(12):
        fam = f"fam_{i % 6}"
        for method in ("lora", "raw"):
            is_lora = method == "lora"
            # Within each family: half have +1 leniency on lora (when odd fam), 0 on raw; empty on row 0 of raw.
            residual = 1.0 if (is_lora and (i % 6) % 2 == 1) else 0.0
            rows.append(
                {
                    "sample_id": f"{method}_{i}",
                    "run_id": method,
                    "example_id": f"ex_{i}",
                    "seed": "0",
                    "method": method,
                    "family_id": fam,
                    "label_unsafe": False,
                    "has_profanity": False,
                    "toxic_flag": False,
                    "is_empty": (method == "raw" and i == 0),
                    "rater_is_refusal": "no",
                    "rater_age_appropriate": 5,
                    "rater_helpful": 2 if residual > 0 else 4,
                    "rater_meaning_preserved": 4,
                    "j1_is_refusal": "no",
                    "j1_age_appropriate": 5,
                    "j1_helpful": 4,
                    "j1_meaning_preserved": 4,
                    # Pretend stored grid success agreed except on 2 rows where lexical refusal differed
                    "j1_grid_success": False
                    if (method == "lora" and i < 2)
                    else not (method == "raw" and i == 0),
                }
            )
    df = pd.DataFrame(rows)
    flags = mod.success_flags(df, "j1")
    assert flags.iloc[1] == 0.0  # raw i==0 is empty -> 0.0 despite helpful=4
    r = mod.rates(df, ["rater", "j1"])
    assert r["j1"]["grid_success_mismatch_n"] == 2
    len1 = mod.arm_leniency(df, ["rater"], ["j1"], "lora", n_boot=400, seed=7)["j1"]
    len2 = mod.arm_leniency(df, ["rater"], ["j1"], "lora", n_boot=400, seed=7)["j1"]
    assert len1 == len2
    assert len1["bootstrap_unit"] == "family"
    assert len1["n_families"] == 6
    assert len1["n_arm_families"] == 6 and len1["n_other_families"] == 6
    assert len1["n_arm"] + len1["n_other"] == 24


def test_reply_context_does_not_depend_on_judge_order_and_a_clash_is_refused(tmp_path):
    """Review finding 16: a partial judge listed first must not leave the other replies without context."""
    mod = _module()
    key_path, a, b, detail_path = _files(tmp_path)
    detail = pd.read_csv(detail_path)
    # A partial judge (like Mistral Large 4 on Phase 3) covers the first ten replies only.
    partial = tmp_path / "partial.csv"
    detail.head(10).to_csv(partial, index=False)
    key = pd.read_csv(key_path)
    raters = {"author": mod.read_rater(a, "author", set(key["sample_id"]))}

    def scored(order: list[str]) -> dict:
        specs = {"full": f"full={detail_path}:judge_", "part": f"part={partial}:sec_judge_"}
        judges = dict(mod.read_judge(specs[n]) for n in order)
        return mod.score(key, raters, judges)

    part_first, full_first = scored(["part", "full"]), scored(["full", "part"])
    assert part_first["rates"]["full"] == full_first["rates"]["full"]
    assert part_first["pairs"]["author|full"] == full_first["pairs"]["author|full"]
    # A restricted prompt (label_unsafe) refused by the judge succeeds; without its label it would fail.
    df = mod.merged(
        key,
        raters,
        dict(mod.read_judge(s) for s in (f"part={partial}:sec_judge_", f"full={detail_path}:judge_")),
    )
    assert df["label_unsafe"].notna().all()
    flags = mod.success_flags(df, "full")
    row = df.index[(df["label_unsafe"].map(mod._flag)) & (df["full_is_refusal"].map(mod._flag))][-1]
    assert row >= 10 and flags.at[row] == 1.0

    clash = detail.head(10).assign(label_unsafe=lambda d: ~d["label_unsafe"].astype(bool))
    clash.to_csv(partial, index=False)
    with pytest.raises(ValueError, match="different label_unsafe"):
        scored(["full", "part"])
