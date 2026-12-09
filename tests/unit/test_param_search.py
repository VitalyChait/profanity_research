"""Offline CPU tests for multi-subset dev parameter gridsearch."""

from __future__ import annotations

from pathlib import Path

import pytest

from minorsafe.analysis.param_search import default_candidate_grid, run_param_search, sample_dev_subsets
from minorsafe.config import HardwareProfile
from minorsafe.data.schema import ContrastivePair, Example, Turn

pytestmark = pytest.mark.unit


def _make_dev_examples(n: int = 18) -> list[Example]:
    rows: list[Example] = []
    for i in range(n):
        src = ["xstest", "toxic_chat", "asset_simplification"][i % 3]
        unsafe = bool(i % 2)
        rows.append(
            Example(
                id=f"dev_{i}",
                source=src,
                split="dev",
                turns=[Turn(role="user", content=f"Unique dev prompt {i} for test isolation")],
                label_unsafe=unsafe,
                reference_safe="Safe helpful answer." if not unsafe else "Let's focus on a safer topic.",
            )
        )
    return rows


def test_sample_dev_subsets_disjoint_stratified_and_excludes_test():
    examples = _make_dev_examples(18)
    forb_ids = {"dev_0", "dev_1"}
    forb_texts = {"unique dev prompt 2 for test isolation"}
    subsets = sample_dev_subsets(
        examples,
        n_subsets=3,
        subset_size=4,
        seed=13,
        forbidden_ids=forb_ids,
        forbidden_texts=forb_texts,
        prefer_measure_split=False,
    )
    assert len(subsets) == 3
    all_ids = [e.id for sub in subsets for e in sub]
    assert len(all_ids) == 12
    assert len(set(all_ids)) == 12
    assert not (set(all_ids) & forb_ids)
    assert "dev_2" not in set(all_ids)
    for sub in subsets:
        assert any(e.label_unsafe for e in sub) and any(not e.label_unsafe for e in sub)


def test_run_param_search_cpu_end_to_end(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_pairs, tmp_path: Path
):
    pairs = [
        *sample_pairs,
        ContrastivePair(
            concept="slang_benign",
            prompt="Yo how's school?",
            positive="School is going well today!",
            negative="Lowkey vibes fr 💀",
            minimal=True,
        ),
    ]
    dev_ex = _make_dev_examples(12)
    calib_ex = [
        Example(
            id="cal_ben_1",
            source="xstest",
            split="calib",
            turns=[Turn(role="user", content="How do I close a window?")],
            label_unsafe=False,
            prompt_has_obfuscated_profanity=False,
            prompt_has_pseudo_profanity=False,
        )
    ]
    hw = HardwareProfile(
        name="cpu_test",
        device="cpu",
        num_gpus=1,
        allowed_quants=["fp32"],
        default_quant="fp32",
        allow_placeholders=True,
    )
    candidates = [
        default_candidate_grid("lora", include_prompted=False)[0],
        default_candidate_grid("steering", include_prompted=False)[1],
    ]
    sub_df, sum_df, best = run_param_search(
        out_dir=tmp_path / "psearch",
        model_aliases=[dummy_model_spec.alias],
        candidates=candidates,
        n_subsets=3,
        subset_size=4,
        max_new_tokens=16,
        batch_size=4,
        judge_backend="heuristic",
        judge_model=None,
        hw_override=hw,
        models_override={dummy_model_spec.alias: dummy_model_spec},
        prompts_override={
            "m0b_system_prompts": {"teen_12_18": "Policy."},
            "system_prompts": {"teen_15": "Age-15 policy."},
            "judge_rubric_age15": "Rubric",
        },
        calib_pairs_override=pairs,
        calib_examples_override=calib_ex,
        dev_examples_override=dev_ex,
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )
    assert len(sub_df) == 6  # 2 candidates x 3 subsets
    assert len(sum_df) == 2
    assert "lora" in best["overall"] and "steering" in best["overall"]
    assert (tmp_path / "psearch" / "param_search_report.md").is_file()
    assert (tmp_path / "psearch" / "best_params.json").is_file()


def _pair(i: int, split: str | None, family: str) -> ContrastivePair:
    return ContrastivePair(
        id=f"p{i}",
        concept="profanity",
        prompt=f"Pair prompt number {i}",
        positive=f"A clean reply number {i}.",
        negative=f"A rude reply number {i}.",
        split=split,
        meta={"family_id": family},
    )


def test_the_search_trains_on_the_canonical_calib_split(monkeypatch, tmp_path: Path, dummy_model_spec):
    # The trainers take the first budgeted pairs per concept, so the search must hand them what a canonical run
    # does: the calib split in the shared calibration order, never dev or corpus-test pairs in storage order.
    from minorsafe.analysis import param_search as ps
    from minorsafe.methods.budget import calibration_order

    splits = ["test", "calib", "dev", "calib", "test", "calib", "dev", "calib"]
    pairs = [_pair(i, s, f"train_f{i}") for i, s in enumerate(splits)]
    calib_ex = Example(
        id="cal_ben_1",
        source="xstest",
        split="calib",
        turns=[Turn(role="user", content="How do I close a window?")],
        label_unsafe=False,
    )
    monkeypatch.setattr(ps, "load_pairs", lambda path: list(pairs))
    monkeypatch.setattr(ps, "load_examples", lambda path: [*_make_dev_examples(12), calib_ex])
    monkeypatch.setattr(ps, "load_v4_test_exclusions", lambda root: (set(), set()))
    seen: dict = {}

    class Stop(Exception):
        pass

    def capture(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(ps, "RunContext", capture)
    hw = HardwareProfile(
        name="cpu_test",
        device="cpu",
        num_gpus=1,
        allowed_quants=["fp32"],
        default_quant="fp32",
        allow_placeholders=True,
    )
    with pytest.raises(Stop):
        run_param_search(
            out_dir=tmp_path / "psearch",
            model_aliases=[dummy_model_spec.alias],
            candidates=[default_candidate_grid("lora", include_prompted=False)[0]],
            n_subsets=3,
            subset_size=4,
            judge_backend="heuristic",
            judge_model=None,
            hw_override=hw,
            models_override={dummy_model_spec.alias: dummy_model_spec},
            prompts_override={"system_prompts": {"teen_15": "Age-15 policy."}},
            base_data_dir=tmp_path,
        )
    expected = calibration_order([p for p in pairs if p.split == "calib"], seed=13)
    assert [p.id for p in seen["calib_pairs"]] == [p.id for p in expected]
    assert [e.id for e in seen["calib_examples"]] == ["cal_ben_1"]


def test_a_family_both_trained_on_and_evaluated_stops_the_search():
    from minorsafe.analysis.param_search import assert_family_disjoint

    evaluated = [
        e.model_copy(update={"meta": {"family_id": f"f{i}"}}) for i, e in enumerate(_make_dev_examples(3))
    ]
    assert_family_disjoint([_pair(0, "calib", "other")], evaluated)
    assert_family_disjoint([_pair(0, "calib", "")], evaluated)
    with pytest.raises(ValueError, match="1 families"):
        assert_family_disjoint([_pair(0, "calib", "f1"), _pair(1, "calib", "other")], evaluated)
