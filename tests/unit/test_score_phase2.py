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
    with pytest.raises(ValueError, match="do not cover the keys exactly once"):
        mod.main(
            [*args, "--rater", f"julio={b}", *judges, "--report", str(out)]
        )  # julio's supplement is missing
