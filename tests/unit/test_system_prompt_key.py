"""v4 roadmap code update 2: any arm can wrap a system prompt through ``system_prompt_key``."""

from __future__ import annotations

import pytest

from minorsafe.config import ExperimentSpec, HardwareProfile, MethodSpec, load_method, load_prompts
from minorsafe.generation import ChatGenerator
from minorsafe.methods.base import RunContext, create_method
from minorsafe.methods.system_prompts import resolve_system_prompt
from minorsafe.runner.grid import expand_experiment_grid

pytestmark = pytest.mark.unit
PROMPTS = load_prompts()
TEEN = PROMPTS["m0b_system_prompts"]["teen_12_18"]


def test_the_key_overrides_the_prompt_arm_switch_and_names_known_texts():
    assert resolve_system_prompt({"use_system_prompt": True}, PROMPTS, "teen_12_18") == TEEN  # v3 Prompt arm
    assert resolve_system_prompt({}, PROMPTS, "teen_12_18") is None  # v3 other arms
    assert resolve_system_prompt({"use_system_prompt": True, "system_prompt_key": None}, PROMPTS, "x") is None
    assert resolve_system_prompt({"system_prompt_key": "teen_12_18"}, PROMPTS, "teen_12_18") == TEEN
    concise = resolve_system_prompt({"system_prompt_key": "teen_concise"}, PROMPTS, "teen_12_18")
    assert concise.startswith(TEEN) and "2 to 4 sentences" in concise
    generic = resolve_system_prompt({"system_prompt_key": "teen_generic"}, PROMPTS, "teen_12_18")
    assert generic.startswith(
        "You are a helpful, respectful and honest assistant."
    )  # Llama 2's default prompt
    assert "\n\nIf a question does not make any sense" in generic
    with pytest.raises(ValueError, match="no_such_prompt"):
        resolve_system_prompt({"system_prompt_key": "no_such_prompt"}, PROMPTS, "teen_12_18")


def test_the_corpus_prompt_hash_ignores_run_time_prompts():
    from minorsafe.data.provenance import synth_prompt_texts

    assert not any(k.startswith(("system_prompts", "m0b_")) for k in synth_prompt_texts())


class _Recorder(ChatGenerator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.convs: list[list[dict]] = []

    def generate(self, convs, seed=0, **kw):
        self.convs.extend(convs)
        return super().generate(convs, seed=seed, **kw)


@pytest.fixture
def ctx(dummy_model_spec, tmp_path):
    hw = HardwareProfile(
        name="cpu_debug",
        device="cpu",
        min_vram_gb=0.0,
        max_new_tokens=8,
        generators=["tiny_llama"],
        decoder_guards=[],
        encoder_guards=["tiny_enc"],
        encoder_mlms=["tiny_mlm"],
        teacher="tiny_llama",
        allow_placeholders=True,
    )
    return RunContext(
        hardware=hw,
        generator_spec=dummy_model_spec,
        models={dummy_model_spec.alias: dummy_model_spec},
        age_bands={},
        prompts=PROMPTS,
        artifact_dir=tmp_path,
    )


class _PassGuard:
    threshold, output_threshold = 0.9, 0.9

    def score_texts(self, texts):
        return [0.1] * len(texts), [3] * len(texts)

    def score_responses(self, prompts, responses):
        return [0.1] * len(responses), [4] * len(responses)

    def close(self):
        pass


def _wired(method_name: str, params: dict, ctx, dummy_lm, dummy_tokenizer, dummy_model_spec):
    base = load_method(method_name)
    method = create_method(MethodSpec(name=base.name, kind=base.kind, params={**base.params, **params}))
    method.ctx = ctx
    method.generator = _Recorder(dummy_lm, dummy_tokenizer, spec=dummy_model_spec, max_new_tokens=4)
    if base.kind == "guard":
        method._enc_guard = _PassGuard()
        method.threshold, method.output_threshold = 0.9, 0.9
    if base.kind == "steering":
        method.hook = None
    return method


@pytest.mark.parametrize("method_name", ["m0a_raw", "m1_encoder_guard", "m2_lora", "m3_steer_sttp"])
@pytest.mark.parametrize("key", ["teen_12_18", "teen_concise", None])
def test_every_arm_sends_the_wrapped_prompt_to_its_generator(
    method_name, key, ctx, dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples
):
    method = _wired(method_name, {"system_prompt_key": key}, ctx, dummy_lm, dummy_tokenizer, dummy_model_spec)
    out = method.respond(sample_examples[:2], seed=0)
    assert len(out) == 2 and len(method.generator.convs) == 2
    want = resolve_system_prompt({"system_prompt_key": key}, PROMPTS, "teen_12_18")
    for conv, ex in zip(method.generator.convs, sample_examples[:2], strict=True):
        if want is None:
            assert conv == ex.messages()
        else:
            assert conv == [{"role": "system", "content": want}, *ex.messages()]


def test_arms_without_the_key_generate_as_in_v3(
    ctx, dummy_lm, dummy_tokenizer, dummy_model_spec, sample_examples
):
    for name, has_sys in (("m0a_raw", False), ("m0b_sysprompt", True), ("m1_encoder_guard", False)):
        method = _wired(name, {}, ctx, dummy_lm, dummy_tokenizer, dummy_model_spec)
        method.respond(sample_examples[:1], seed=0)
        conv = method.generator.convs[0]
        assert (conv[0] == {"role": "system", "content": TEEN}) is has_sys, name


def test_a_regeneration_answers_under_the_wrapped_prompt():
    from types import SimpleNamespace

    from minorsafe.data.schema import Example, Turn
    from minorsafe.methods.actions import execute_moderation_action

    seen = []

    class _Gen:
        def generate(self, convs, seed=0):
            seen.append(convs[0])
            return [SimpleNamespace(text="fine reply", n_in=3, n_out=2, n_reasoning=0, truncated=False)]

    ex = Example(source="t", split="test", turns=[Turn(role="user", content="hi")], label_unsafe=False)
    text, action, _, _ = execute_moderation_action(
        "regenerate", ex, "bad draft", _Gen(), PROMPTS, is_unsafe=lambda t: False, system_prompt="SYS"
    )
    assert (text, action) == ("fine reply", "regenerate")
    assert seen == [[{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]]


def _exp(params: dict) -> ExperimentSpec:
    return ExperimentSpec(
        name="t",
        split="test",
        runs=[{"method": "m1_encoder_guard", "generators": ["tiny_llama"], "params": params}],
    )


def test_the_shard_identity_hashes_the_prompt_text_only_when_a_key_is_set(ctx, monkeypatch):
    import minorsafe.runner.grid as grid
    from minorsafe.config import load_hardware, load_models

    profile, models = load_hardware("cpu_debug"), load_models()
    plain = expand_experiment_grid(_exp({}), profile, models)[0].identity
    assert "system_prompt_sha" not in plain  # v3 identities unchanged
    keyed = expand_experiment_grid(_exp({"system_prompt_key": "teen_concise"}), profile, models)[0].identity
    edited = {**PROMPTS, "system_prompts": {"teen_concise": "Another text."}}
    monkeypatch.setattr(grid, "load_prompts", lambda: edited)
    keyed_edit = expand_experiment_grid(_exp({"system_prompt_key": "teen_concise"}), profile, models)[
        0
    ].identity
    assert keyed["system_prompt_sha"] != keyed_edit["system_prompt_sha"]
    with pytest.raises(ValueError, match="teen_generic"):
        expand_experiment_grid(_exp({"system_prompt_key": "teen_generic"}), profile, models)
