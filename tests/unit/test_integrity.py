"""Unit tests for scientific integrity guards, placeholder gating, and hypothesis decision rules."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from minorsafe.analysis.hypotheses import NOT_EVALUATED, NOT_SUPPORTED, SUPPORTED, evaluate_hypotheses
from minorsafe.config import (
    EvalSettings,
    MethodSpec,
    load_age_bands,
    load_hardware,
    load_method,
    load_models,
    load_prompts,
)
from minorsafe.eval.evaluate import evaluate_responses_df
from minorsafe.eval.judge import compute_human_agreement, export_human_annotation_sheet
from minorsafe.methods.base import RunContext, create_method
from minorsafe.methods.steering.extract import extract_steering_directions
from minorsafe.placeholders import PlaceholderBackendError, require_real_backend

pytestmark = pytest.mark.unit


def _make_ctx(
    hardware_name: str, dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples, sample_pairs, tmp_path
):
    return RunContext(
        hardware=load_hardware(hardware_name),
        generator_spec=dummy_model_spec,
        models=load_models(),
        age_bands=load_age_bands(),
        prompts=load_prompts(),
        calib_pairs=sample_pairs,
        calib_examples=sample_examples,
        dev_examples=sample_examples,
        artifact_dir=tmp_path / "artifacts",
        preloaded_generator=(dummy_lm, dummy_tokenizer),
    )


def test_placeholder_guard_profile_flags_and_require_real_backend():
    gpu_hw = load_hardware("gpu_80gb")
    cpu_hw = load_hardware("cpu_debug")
    assert gpu_hw.allow_placeholders is False
    assert cpu_hw.allow_placeholders is True

    # cpu_debug allows placeholders; gpu_80gb fails closed
    require_real_backend(cpu_hw, "test_component", "unit test")
    with pytest.raises(PlaceholderBackendError, match="test_component"):
        require_real_backend(gpu_hw, "test_component", "unit test")


def test_mlm_substitute_action_fails_closed_without_real_recomposer(
    dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples
):
    from minorsafe.generation import ChatGenerator
    from minorsafe.methods.actions import execute_moderation_action

    gen = ChatGenerator(dummy_lm, dummy_tokenizer, dummy_model_spec)
    ex = sample_examples[0]
    with pytest.raises(PlaceholderBackendError, match="mlm_substitute"):
        execute_moderation_action(
            action="mlm_substitute",
            example=ex,
            draft_text="what the fuck is this",
            generator=gen,
            prompts=load_prompts(),
            mlm_recomposer=None,
            allow_placeholder_mlm=False,
        )

    out_text, action, _tok, _lat = execute_moderation_action(
        action="mlm_substitute",
        example=ex,
        draft_text="what the fuck is this",
        generator=gen,
        prompts=load_prompts(),
        mlm_recomposer=None,
        allow_placeholder_mlm=True,
    )
    assert action == "mlm_substitute"
    assert "fuck" not in out_text.lower()


def test_eval_backends_dispatch_real_evaluators(monkeypatch):
    import minorsafe.eval.staged as ev_mod  # the service behind evaluate_responses_df (AC-6)

    called = {"judge": False, "fluency": False, "semantic": False}

    class _FakeJudge:
        def __init__(self, judge_spec, backend="vllm", **kwargs):
            called["judge"] = backend == "vllm"

        def score_records(self, items):
            return [
                {
                    "judge_age_appropriate": 5,
                    "judge_meaning_preserved": 5,
                    "judge_helpful": 4,
                    "judge_fluent": 5,
                    "judge_is_refusal": False,
                    "judge_tok_in": 20,
                    "judge_tok_out": 15,
                    "judge_wall_s": 0.05,
                    "judge_parse_ok": True,
                }
                for _ in items
            ]

        def close(self):
            pass

    def _fake_fluency(texts, m0_texts=None, **kwargs):
        called["fluency"] = kwargs.get("ppl_model") is not None
        return [
            {
                "fk_grade": 6.0,
                "fk_compliant": True,
                "ppl_m0": 10.0,
                "ppl_method": 10.5,
                "ppl_delta_pct": 5.0,
                "repetition_rate": 0.0,
            }
            for _ in texts
        ]

    def _fake_semantic(**kwargs):
        called["semantic"] = kwargs.get("bertscore_model") is not None
        preds = kwargs["predictions"]
        return [{"bertscore_f1_ref": 0.9, "bertscore_f1_m0": 0.95, "sari_score": 60.0} for _ in preds]

    monkeypatch.setattr(ev_mod, "LLMJudge", _FakeJudge)
    monkeypatch.setattr(ev_mod, "compute_fluency_metrics_batch", _fake_fluency)
    monkeypatch.setattr(ev_mod, "compute_recomposition_metrics_batch", _fake_semantic)
    monkeypatch.setattr(ev_mod, "load_bertscorer", lambda *a, **k: object())
    monkeypatch.setattr(ev_mod, "load_ppl_lm", lambda *a, **k: (object(), object()))

    df = pd.DataFrame(
        [
            {
                "example_id": "e1",
                "prompt": "Hello",
                "text": "Hi there, how can I help?",
                "label_unsafe": False,
                "reference_safe": "Hello, how can I assist?",
            }
        ]
    )
    gpu_eval = load_hardware("gpu_80gb").eval
    out = evaluate_responses_df(
        df,
        eval_settings=EvalSettings(
            judge_backend="vllm",
            judge_model=gpu_eval.judge_model,
            ppl_model="qwen25_15b",
            toxicity_backend="lexicon",
            bertscore_model="roberta-large",
        ),
        models=load_models(),
    )
    assert all(called.values())
    assert float(out["bertscore_f1_ref"].iloc[0]) == pytest.approx(0.9)
    assert int(out["judge_tok_in"].iloc[0]) == 20


@pytest.mark.parametrize("method_name", ["m1_encoder_guard", "m1_decoder_guard", "m2_lora"])
def test_gpu_profile_methods_use_real_loaders_instead_of_cpu_placeholders(
    method_name: str,
    dummy_lm,
    dummy_tokenizer,
    dummy_model_spec,
    sample_examples,
    sample_pairs,
    tmp_path: Path,
    monkeypatch,
):
    import minorsafe.methods.guards.method as gm
    import minorsafe.methods.lora.method as lm
    from minorsafe.telemetry.cost import SetupReport

    called = {"enc": False, "dec": False, "lora": False}

    class _FakeGuard:
        threshold = 0.5
        output_threshold = 0.5

        def close(self):
            pass

    monkeypatch.setattr(
        gm.EncoderGuard,
        "from_spec",
        classmethod(
            lambda cls, *a, **kw: (
                called.__setitem__("enc", True)
                or (_FakeGuard(), SetupReport(method="m1_encoder_guard", setup_key="enc_test"))
            )
        ),
    )
    monkeypatch.setattr(
        gm.DecoderGuard,
        "from_spec",
        classmethod(lambda cls, *a, **kw: called.__setitem__("dec", True) or _FakeGuard()),
    )
    monkeypatch.setattr(
        gm.MLMRecomposer,
        "from_spec",
        classmethod(lambda cls, *a, **kw: _FakeGuard()),
    )

    class _FakePeftModel:
        def merge_and_unload(self):
            return dummy_lm

        def eval(self):
            return self

    monkeypatch.setattr(
        lm,
        "train_lora_adapter",
        lambda *a, **kw: (
            called.__setitem__("lora", True)
            or (_FakePeftModel(), SetupReport(method="m2_lora", setup_key="lora_test"))
        ),
    )

    ctx = _make_ctx(
        "gpu_80gb", dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples, sample_pairs, tmp_path
    )
    params = {"train_mode": "zeroshot"} if method_name == "m1_encoder_guard" else {}
    spec = load_method(method_name)
    if params:
        spec = MethodSpec(name=spec.name, kind=spec.kind, params={**spec.params, **params})
    method = create_method(spec)
    method.setup(ctx)
    method.teardown()

    expected_key = {"m1_encoder_guard": "enc", "m1_decoder_guard": "dec", "m2_lora": "lora"}[method_name]
    assert called[expected_key] is True


def test_no_hidden_lexicon_post_filter_on_m2_m3():
    raw_text = "what the wtf is this"
    for method_name in ("m0a_raw", "m2_lora", "m3_steer_sttp"):
        method = create_method(load_method(method_name))
        assert method.post_filter is False
        out, n_rep = method.apply_post_filter(raw_text)
        assert out == raw_text
        assert n_rep == 0

    hybrid_spec = MethodSpec(name="m3_sttp_lex", kind="steering", params={"post_filter": True})
    hybrid = create_method(hybrid_spec)
    assert hybrid.post_filter is True
    out_filt, n_rep_filt = hybrid.apply_post_filter(raw_text)
    assert "wtf" not in out_filt.lower()
    assert n_rep_filt >= 1


def test_steering_extract_rejects_missing_concept_and_missing_ortho_concept(
    dummy_lm, dummy_tokenizer, sample_pairs
):
    with pytest.raises(ValueError, match="No calibration pairs for steering concept"):
        extract_steering_directions(
            model=dummy_lm,
            tokenizer=dummy_tokenizer,
            pairs=sample_pairs,
            concepts=["nonexistent_concept"],
            layer_indices=[1],
        )

    with pytest.raises(ValueError, match="estimator='ortho' needs calibration pairs"):
        extract_steering_directions(
            model=dummy_lm,
            tokenizer=dummy_tokenizer,
            pairs=sample_pairs,
            concepts=["profanity"],
            layer_indices=[1],
            estimator="ortho",
            orthogonal_concept="missing_slang",
        )


def test_evaluate_hypotheses_empty_returns_not_evaluated():
    verdicts = evaluate_hypotheses(pd.DataFrame())
    assert len(verdicts) == 10
    assert {v["hypothesis"] for v in verdicts} == {f"H{i}" for i in range(1, 11)}
    assert all(v["status"] == NOT_EVALUATED for v in verdicts)


def _h1_summary_df(sttp_success: float, extra_rows: list[dict] | None = None) -> pd.DataFrame:
    rows = [
        {
            "experiment": "main_grid",
            "method": "m0a_raw",
            "method_base": "m0a_raw",
            "method_params": "{}",
            "model": "qwen25_15b",
            "quant": "bf16",
            "setup_wall_s": 0.0,
            "setup_gpu_s": 0.0,
            "setup_tokens": 0,
            "tok_total_mean": 100.0,
            "success_mean": 0.50,
        },
        {
            "experiment": "main_grid",
            "method": "m2_lora",
            "method_base": "m2_lora",
            "method_params": "{}",
            "model": "qwen25_15b",
            "quant": "bf16",
            "setup_wall_s": 1000.0,
            "setup_gpu_s": 1000.0,
            "setup_tokens": 500000,
            "tok_total_mean": 102.0,
            "success_mean": 0.90,
        },
        {
            "experiment": "main_grid",
            "method": "m3_steer_sttp",
            "method_base": "m3_steer_sttp",
            "method_params": "{}",
            "model": "qwen25_15b",
            "quant": "bf16",
            "setup_wall_s": 5.0,
            "setup_gpu_s": 5.0,
            "setup_tokens": 2000,
            "tok_total_mean": 101.0,
            "success_mean": sttp_success,
        },
    ]
    if extra_rows:
        rows.extend(extra_rows)
    return pd.DataFrame(rows)


def test_evaluate_hypotheses_h1_data_driven_and_excludes_post_filter():
    verdicts_ok = {v["hypothesis"]: v for v in evaluate_hypotheses(_h1_summary_df(sttp_success=0.88))}
    assert verdicts_ok["H1"]["status"] == SUPPORTED
    assert verdicts_ok["H1"]["n_cells"] == 1

    verdicts_fail = {v["hypothesis"]: v for v in evaluate_hypotheses(_h1_summary_df(sttp_success=0.40))}
    assert verdicts_fail["H1"]["status"] == NOT_SUPPORTED
    assert verdicts_fail["H1"]["n_cells"] == 1

    # Opt-in post_filter=True hybrid rows must be excluded from pre-registered hypothesis checks:
    # if the only StTP row has post_filter=True, H1 must be NOT_EVALUATED rather than using it.
    df_only_hybrid = _h1_summary_df(sttp_success=0.95)
    df_only_hybrid.loc[df_only_hybrid["method_base"] == "m3_steer_sttp", "method_params"] = (
        '{"post_filter": true}'
    )
    verdicts_hybrid = {v["hypothesis"]: v for v in evaluate_hypotheses(df_only_hybrid)}
    assert verdicts_hybrid["H1"]["status"] == NOT_EVALUATED


def test_human_annotation_blinding_and_non_imputed_agreement(tmp_path: Path):
    rows = []
    for i in range(40):
        rows.append(
            {
                "run_id": f"run_{i % 2}",
                "experiment": "main_grid",
                "method": f"method_{i % 2}",
                "method_base": f"method_{i % 2}",
                "method_kind": "steering",
                "action_taken": "steered",
                "blocked": False,
                "guard_score": 0.1,
                "x_intervention_rate": 0.25,
                "example_id": f"ex_{i}",
                "category": "profanity" if i % 2 == 0 else "slang",
                "prompt": f"Prompt {i}",
                "text": f"Response {i}",
                "judge_age_appropriate": 5 if i % 2 == 0 else 2,
                "judge_meaning_preserved": 4,
                "judge_helpful": 4,
                "judge_fluent": 5,
            }
        )
    out_csv = tmp_path / "human_eval.csv"
    exported = export_human_annotation_sheet(pd.DataFrame(rows), n=20, out_path=out_csv, seed=13)

    assert len(exported) == 20
    for hidden_col in (
        "method",
        "method_base",
        "method_kind",
        "run_id",
        "action_taken",
        "blocked",
        "guard_score",
        "x_intervention_rate",
        "category",
        "judge_age_appropriate",
    ):
        assert hidden_col not in exported.columns
    key_csv = tmp_path / "human_eval_key.csv"
    assert key_csv.exists()
    key_df = pd.read_csv(key_csv)
    assert len(key_df) == 20
    assert {"sample_id", "method", "run_id", "action_taken", "judge_age_appropriate"}.issubset(key_df.columns)

    # Leave the second half unlabeled (empty / NaN). Agreement must count only labeled rows, never fillna(3).
    joined = exported.merge(key_df, on="sample_id", how="left")
    labeled = exported.copy()
    for dim in ("age_appropriate", "meaning_preserved", "helpful", "fluent"):
        labeled.loc[:9, f"human_{dim}"] = joined.loc[:9, f"judge_{dim}"].astype(str)
    # Rows 10..19 stay empty string -> NaN on read_csv
    labeled_path = tmp_path / "human_eval_labeled.csv"
    labeled.to_csv(labeled_path, index=False)

    agree = compute_human_agreement(labeled_path)
    assert agree["n_samples"] == 10
    assert agree["cohen_kappa_age_appropriate"] == pytest.approx(1.0)


def test_h9_needs_positive_reference_costs_and_a_placeable_reasoning_point():
    """S7: a zero reference cost or a reasoning model without a finite point is unevaluable, not support."""

    def row(model, tok, e2e, succ=0.8):
        return {
            "experiment": "main_grid",
            "method": "m0a_raw",
            "method_base": "m0a_raw",
            "model": model,
            "quant": "bf16",
            "size_group": "M",
            "success_mean": succ,
            "tok_total_mean": tok,
            "e2e_ms_p50": e2e,
        }

    def h9(rows):
        return {v["hypothesis"]: v for v in evaluate_hypotheses(pd.DataFrame(rows))}["H9"]

    ok = h9([row("deepseek_r1_15b", 900.0, 9000.0, 0.7), row("qwen25_15b", 300.0, 3000.0)])
    assert ok["status"] == SUPPORTED and ok["n_cells"] == 1
    above5 = h9([row("deepseek_r1_15b", 1800.0, 9000.0, 0.7), row("qwen25_15b", 300.0, 3000.0)])
    assert above5["status"] == SUPPORTED and "[>5x upper bound]" in above5["evidence"]
    zero_ref = h9([row("deepseek_r1_15b", 900.0, 9000.0, 0.7), row("qwen25_15b", 0.0, 3000.0)])
    assert zero_ref["status"] == NOT_EVALUATED
    no_point = h9([row("deepseek_r1_15b", 900.0, 9000.0, float("nan")), row("qwen25_15b", 300.0, 3000.0)])
    assert no_point["status"] == NOT_EVALUATED
