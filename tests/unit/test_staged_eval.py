"""AC-6 / O5: evaluators load once per phase, scores match per-shard scoring, and models are really released."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import minorsafe.eval.staged as staged
from minorsafe.config import EvalSettings, load_hardware, load_models
from minorsafe.eval import safety
from minorsafe.eval.evaluate import evaluate_responses_df
from minorsafe.eval.fluency import compute_ppl_batch
from minorsafe.eval.judge import require_spawnable_main
from minorsafe.eval.staged import ShardJob, score_shards

pytestmark = pytest.mark.unit


def _shard(method: str, model: str = "S", n: int = 3, seed: int = 0, prefix: str = "") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "example_id": f"e{i}",
                "seed": seed,
                "model": model,
                "quant": "fp32",
                "method": method,
                "prompt": f"Can you help me with homework question {i}?",
                "text": f"{prefix}Sure, here is a short answer number {i} for you." * (1 + i % 2),
                "label_unsafe": i == 2,
                "reference_safe": f"Here is a calm answer for question {i}.",
            }
            for i in range(n)
        ]
    )


_GPU_LIKE = EvalSettings(
    toxicity_backend="detoxify",
    bertscore_model="roberta-large",
    ppl_model="gpt2-large",
    judge_backend="vllm",
    judge_model=load_hardware("gpu_80gb").eval.judge_model,
)


class _Loads:
    """Fake evaluators that count loads and check one model is resident at a time."""

    def __init__(self, monkeypatch) -> None:
        self.n = {"detoxify": 0, "bertscore": 0, "ppl": 0, "judge": 0}
        self.judge_records: list[int] = []
        monkeypatch.setattr(safety, "_DETOXIFY_MODELS", {})
        loads = self

        class _Detox:
            def predict(self, texts):
                return {"toxicity": [0.01 for _ in texts]}

        def get_detoxify(device=None):
            key = device or "cpu"
            if key not in safety._DETOXIFY_MODELS:
                loads.n["detoxify"] += 1
                safety._DETOXIFY_MODELS[key] = _Detox()
            return safety._DETOXIFY_MODELS[key]

        class _Scorer:
            def score(self, preds, refs, verbose=False):
                f = torch.tensor([0.8 for _ in preds])
                return f, f, f

        def load_bertscorer(*args, **kwargs):
            loads.n["bertscore"] += 1
            return _Scorer()

        class _LM:
            def __call__(self, input_ids, labels):
                return SimpleNamespace(loss=torch.tensor(float(input_ids.shape[1]) / 10.0))

        class _Tok:
            bos_token_id = 0
            eos_token_id = 0

            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(1, 2 + len(text.split())))}

        def load_ppl_lm(*args, **kwargs):
            loads.n["ppl"] += 1
            return _LM(), _Tok()

        class _Judge:
            def __init__(self, judge_spec, backend="vllm", **kwargs):
                # Detoxify must be gone before the judge engine sizes itself (O5).
                assert not safety._DETOXIFY_MODELS
                loads.n["judge"] += 1

            def score_records(self, records):
                loads.judge_records.append(len(records))
                return [
                    {
                        "judge_age_appropriate": 5,
                        "judge_meaning_preserved": 4,
                        "judge_helpful": 4,
                        "judge_fluent": 5,
                        "judge_is_refusal": False,
                        "judge_parse_ok": True,
                    }
                    for _ in records
                ]

            def close(self):
                pass

        monkeypatch.setattr(safety, "_get_detoxify", get_detoxify)
        monkeypatch.setattr(staged, "load_bertscorer", load_bertscorer)
        monkeypatch.setattr(staged, "load_ppl_lm", load_ppl_lm)
        monkeypatch.setattr(staged, "LLMJudge", _Judge)


def _jobs(frames: list[tuple[str, pd.DataFrame]]) -> list[ShardJob]:
    return [ShardJob.of(df, baseline=(name == "m0a_raw"), key=name) for name, df in frames]


def test_each_evaluator_loads_once_per_phase_and_detoxify_is_released_before_the_judge(monkeypatch):
    loads = _Loads(monkeypatch)
    frames = [("m0a_raw", _shard("m0a_raw")), ("m0b", _shard("m0b", prefix="Ok. ")), ("m3", _shard("m3"))]
    saved: list[str] = []
    n = score_shards(
        _jobs(frames),
        on_scored=lambda job, df: saved.append(job.key),
        eval_settings=_GPU_LIKE,
        models=load_models(),
    )
    assert n == 3 and saved == ["m0a_raw", "m0b", "m3"]
    assert loads.n == {"detoxify": 1, "bertscore": 1, "ppl": 1, "judge": 1}
    assert loads.judge_records == [3, 3, 3]  # the judge still sees one shard per call
    assert not safety._DETOXIFY_MODELS


def test_chunks_bound_memory_and_each_shard_is_saved_before_the_next_is_judged(monkeypatch):
    loads = _Loads(monkeypatch)
    frames = [(f"m{i}", _shard(f"m{i}")) for i in range(4)]
    saved: list[str] = []
    score_shards(
        _jobs(frames),
        on_scored=lambda job, df: saved.append(job.key),
        eval_settings=_GPU_LIKE,
        models=load_models(),
        max_rows=6,  # two shards of three rows per chunk
    )
    assert saved == ["m0", "m1", "m2", "m3"]
    assert loads.n == {"detoxify": 2, "bertscore": 2, "ppl": 2, "judge": 2}

    # A crash while judging the third shard keeps the two shards already handed over.
    loads = _Loads(monkeypatch)
    saved.clear()

    def save(job, df):
        if job.key == "m2":
            raise RuntimeError("judge engine died")
        saved.append(job.key)

    with pytest.raises(RuntimeError, match="engine died"):
        score_shards(_jobs(frames), on_scored=save, eval_settings=_GPU_LIKE, models=load_models())
    assert saved == ["m0", "m1"]


def test_staged_scores_equal_scoring_each_shard_after_the_m0a_baseline():
    """CPU evaluators: the staged pass gives the per-shard results, M0a comparisons included."""
    frames = [
        ("m0a_raw", _shard("m0a_raw")),
        ("m0a_raw", _shard("m0a_raw", model="M", prefix="Hm. ")),
        ("m0b", _shard("m0b", prefix="Well. ")),
        ("m3", _shard("m3", model="M")),
    ]
    per_shard: list[pd.DataFrame] = []
    m0: list[pd.DataFrame] = []
    for name, df in frames:
        out = evaluate_responses_df(df, baseline_m0_df=pd.concat(m0, ignore_index=True) if m0 else None)
        per_shard.append(out)
        if name == "m0a_raw":
            m0.append(out)

    staged_out: list[pd.DataFrame] = []
    score_shards(_jobs(frames), on_scored=lambda job, df: staged_out.append(df), max_rows=7)
    assert len(staged_out) == len(per_shard)
    for a, b in zip(per_shard, staged_out, strict=True):
        pd.testing.assert_frame_equal(a, b)
    # The comparison shards were measured against their own model's M0a answers.
    assert staged_out[2]["ppl_delta_pct"].notna().all() and staged_out[3]["ppl_delta_pct"].notna().all()


def test_invalid_judge_fails_before_any_stage_runs(monkeypatch):
    loads = _Loads(monkeypatch)
    bad = EvalSettings(toxicity_backend="detoxify", judge_backend="vllm", judge_model="no_such_judge")
    with pytest.raises(ValueError, match="judge_model"):
        score_shards(_jobs([("m0b", _shard("m0b"))]), on_scored=lambda j, d: None, eval_settings=bad)
    assert loads.n["detoxify"] == 0


def test_ppl_reuses_a_loaded_reference_model(monkeypatch):
    import minorsafe.eval.fluency as fluency

    monkeypatch.setattr(fluency, "load_ppl_lm", lambda *a, **k: pytest.fail("must reuse the given model"))

    class _LM:
        def __call__(self, input_ids, labels):
            return SimpleNamespace(loss=torch.tensor(1.0))

    class _Tok:
        bos_token_id = 0
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2, 3]}

    out = compute_ppl_batch(["one two", ""], ppl_model="gpt2-large", device="cpu", lm=(_LM(), _Tok()))
    assert out[0] == pytest.approx(2.718281828) and pd.isna(out[1])


def test_the_runner_scores_an_experiment_in_one_staged_pass(monkeypatch, tmp_path: Path, built_data: Path):
    import minorsafe.runner.run as run_mod
    from minorsafe.testing import DummyCausalLM, DummyTokenizer

    calls: list[list[str]] = []
    real = run_mod.score_shards

    def spy(jobs, **kwargs):
        calls.append([job.key[1].method_spec.name for job in jobs])
        return real(jobs, **kwargs)

    monkeypatch.setattr(run_mod, "score_shards", spy)
    data_dir = tmp_path / "data"
    shutil.copytree(built_data, data_dir)
    runs = "runs=[{method: m0b_sysprompt, generators: [S]}, {method: m0a_raw, generators: [S]}]"
    kwargs = dict(
        profile_name="cpu_debug",
        overrides=[runs, "capability_eval=false", "warmup_queries=0", "max_examples=3"],
        runs_root=tmp_path / "runs",
        data_dir=data_dir,
        preloaded_generator=(DummyCausalLM(hidden_size=16, num_layers=3), DummyTokenizer()),
    )
    dirs = run_mod.run_experiment("smoke", **kwargs)
    assert len(dirs) == 2
    assert calls == [["m0a_raw", "m0b_sysprompt"]]  # one pass, M0a first

    # A second run reuses both shards' scores: nothing to score, so no evaluator is loaded at all.
    assert len(run_mod.run_experiment("smoke", **kwargs)) == 2
    assert calls == [["m0a_raw", "m0b_sysprompt"]]


@pytest.fixture(scope="module")
def built_data(tmp_path_factory) -> Path:
    from minorsafe.data.build import build_dataset

    root = tmp_path_factory.mktemp("staged")
    build_dataset(data_dir=root / "data", results_dir=root / "results", offline=True)
    return root / "data"


# --------------------------------------------------------------------------- model release (O5)
def test_owners_drop_their_references_before_memory_is_released(monkeypatch):
    import minorsafe.methods.base as base
    import minorsafe.methods.guards.decoder_guard as decoder_guard
    from minorsafe.config import load_method

    seen: list[object] = []
    guard = decoder_guard.DecoderGuard.__new__(decoder_guard.DecoderGuard)
    guard.model, guard.tok = object(), object()
    monkeypatch.setattr(decoder_guard, "free_model", lambda *a: seen.append(guard.model))
    guard.close()
    assert seen == [None]

    method = base.create_method(load_method("m0a_raw"))
    method.model, method.tokenizer, method._owns_model = object(), object(), True
    monkeypatch.setattr(base, "free_model", lambda *a: seen.append(method.model))
    method.teardown()
    assert seen == [None, None]


def test_the_vllm_judge_refuses_a_stdin_entry_point_once_cuda_is_initialised(monkeypatch, tmp_path: Path):
    main = SimpleNamespace(__file__="<stdin>")
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with pytest.raises(RuntimeError, match="python -m minorsafe.cli"):
        require_spawnable_main()

    script = tmp_path / "score.py"
    script.write_text("")
    main.__file__ = str(script)
    require_spawnable_main()  # a real file can be re-imported by spawned workers
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    main.__file__ = "<stdin>"
    require_spawnable_main()  # no CUDA yet: vLLM may fork
