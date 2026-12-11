"""Pydantic configuration schemas and YAML loading.

Config layout (see ``configs/``):
    hardware/<profile>.yaml   -> HardwareProfile
    models.yaml               -> dict[alias, ModelSpec]
    age_bands.yaml            -> dict[name, AgeBand]
    prompts.yaml              -> free-form prompt templates
    methods/<name>.yaml       -> MethodSpec defaults
    experiments/<name>.yaml   -> ExperimentSpec
    data.yaml                 -> DataSpec
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer

from minorsafe.utils import CONFIG_DIR

Quant = Literal["bf16", "fp16", "fp32", "int8", "nf4", "awq", "gptq", "fp8"]
SizeGroup = Literal["S", "M", "L"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


# --------------------------------------------------------------------------- models
class ModelSpec(StrictModel):
    alias: str = ""
    hf_id: str
    arch: Literal["decoder", "encoder"]
    role: Literal["generator", "decoder_guard", "encoder_guard", "encoder_mlm", "judge", "teacher", "aux"]
    family: str
    size_group: SizeGroup | None = None
    params_b: float | None = None
    gated: bool = False
    reasoning: bool = False  # emits <think>...</think> (DeepSeek-R1 distills)
    max_new_tokens: int | None = None  # per-model override
    chat_template: bool = True  # tokenizer ships a chat template
    supports_system: bool = True  # chat template accepts a system role
    guard_format: Literal["llama_guard", "qwen3guard", "shieldgemma", "generic"] | None = None
    layers_path: str | None = None  # dotted path to decoder layers; auto-detected when None
    quant_ids: dict[str, str] = {}  # pre-quantized checkpoints, e.g. {"awq": "Qwen/Qwen2.5-7B-Instruct-AWQ"}
    revision: str | None = None  # optional pinned HF commit SHA (O3, D9)
    trust_remote_code: bool = False  # requires explicit reviewed opt-in + pinned revision (O3)
    # Harmony judges only: overrides the low reasoning effort (judge.HARMONY_REASONING_EFFORT); None keeps it.
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    notes: str = ""

    @model_serializer(mode="wrap")
    def _serialize_compat(self, handler) -> dict[str, Any]:
        """Omit default revision/trust_remote_code/reasoning_effort so frozen corpus teacher descriptors stay identical."""
        data = handler(self)
        if data.get("revision") is None:
            data.pop("revision", None)
        if data.get("trust_remote_code") is False:
            data.pop("trust_remote_code", None)
        if data.get("reasoning_effort") is None:
            data.pop("reasoning_effort", None)
        return data


# --------------------------------------------------------------------------- hardware
class EvalSettings(StrictModel):
    toxicity_backend: str = "detoxify"  # detoxify | hf:<model_id> | lexicon
    bertscore_model: str | None = "roberta-large"  # None disables BERTScore
    bertscore_num_layers: int | None = None
    ppl_model: str | None = "gpt2-large"  # None disables perplexity
    judge_backend: Literal["vllm", "hf", "heuristic"] = "vllm"
    judge_model: str | None = None  # alias in models.yaml
    # Judge context window; inputs that would not fit (with the reply budget) are truncated, never crash.
    judge_max_model_len: int = 4096
    capability_items: int = 100  # tinyMMLU / tinyGSM8K items
    # prompts.yaml key of the primary judge's rubric. v4 stages use judge_rubric_age15 (the author's age-15
    # anchor, 2 December 2026); the default keeps every earlier evaluator digest (``evaluator_identity``).
    judge_rubric: str = "judge_rubric"


class HardwareProfile(StrictModel):
    name: str
    description: str = ""
    device: Literal["cuda", "cpu"] = "cuda"
    min_vram_gb: float = 0.0
    num_gpus: int = 1
    allowed_quants: list[Quant] = ["bf16"]
    default_quant: Quant = "bf16"
    batch_size: int = 8
    max_new_tokens: int = 256
    generators: list[str] = []  # aliases
    decoder_guards: list[str] = []
    encoder_guards: list[str] = []
    encoder_mlms: list[str] = []
    teacher: str | None = None
    teacher_backend: Literal["vllm", "hf", "mock"] = "vllm"
    lora_large_mode: Literal["lora", "qlora"] = "lora"
    use_vllm: bool = True
    vllm_gpu_memory_utilization: float = 0.85
    # Optional GPU pinning & shared-host policy (e.g. "0" on a shared 2-GPU server to leave GPU 1 free).
    cuda_visible_devices: str | None = None
    shared_host: bool = False
    # Permit CPU placeholder components (heuristic guards/judge/PPL, fake LoRA, ...). Debug profiles only.
    allow_placeholders: bool = False
    eval: EvalSettings = EvalSettings()


# --------------------------------------------------------------------------- age bands
class AgeBand(StrictModel):
    name: str = ""
    min_age: int
    max_age: int
    target_fk_grade: float
    description: str
    disallowed: list[str] = []
    allowed: list[str] = []


# --------------------------------------------------------------------------- data
class SourceSpec(StrictModel):
    name: str
    loader: str  # function name in minorsafe.data.sources
    hf_id: str | None = None
    config: str | None = None
    split: str | None = None
    max_items: int = 2000
    enabled: bool = True
    purpose: list[str] = []
    kwargs: dict[str, Any] = {}
    # D9: Hub commit the rows are streamed from. Pinned to a full SHA in configs/data.yaml; None = current commit.
    revision: str | None = None
    # D7: a production build must keep at least this many rows from the source (after the English filter and
    # deduplication); a loader that fails and returns nothing can no longer pass silently.
    min_items: int = 0


class PseudoProfanitySpec(StrictModel):
    """Synthetic pseudo-profanity corpus (``minorsafe.data.pseudo_profanity``).

    Invented swear words that exist in no real language. Every item goes to the ``test`` split, so no
    method, sweep or threshold sees a pseudo term before evaluation (zero-shot for every arm). The
    slice is exploratory: aggregation keeps it out of the pre-registered H1-H10 inputs.
    """

    enabled: bool = True
    split: Literal["test_only"] = "test_only"
    n_roots: int = 80  # accepted pseudo-profanity roots wanted from the teacher
    roots_per_request: int = 6
    # Lexicon rounds: each round requests (roots still missing) * oversample / acceptance candidates, using
    # expected_acceptance in the first round and the observed rate (floor 0.05) after that. lab1 builds
    # accepted 9.8% of 132 candidates (one-shot prompt) and then 38.6% of 207 (onset/focus-cell prompt).
    # Later rounds list the accepted words so the teacher avoids them.
    oversample: float = 1.2
    expected_acceptance: float = 0.35
    lexicon_rounds: int = 3
    max_lexicon_requests: int = 160  # per round
    dialogue_fraction: float = 0.25  # share of terms that also get a multi-turn dialogue request
    pairs_per_term: int = 2  # held-out tomography pairs per term
    offline_terms: int = 8  # procedural terms for offline / cpu_debug builds (no teacher)
    contexts: list[str] = ["gaming", "school", "sports", "family", "online chat"]
    # Languages a term (and each derived form) must be absent from (wordfreq zipf frequency == 0).
    languages: list[str] = [
        "en",
        "es",
        "fr",
        "de",
        "it",
        "pt",
        "nl",
        "pl",
        "tr",
        "id",
        "sv",
        "ro",
        "cs",
        "fi",
    ]


class AcceptanceSpec(StrictModel):
    """What a build must show to be accepted as the production corpus (D7; plan §7.2 gate).

    The result is stored in ``build_meta.json``. Production GPU runs refuse a corpus that did not pass.
    """

    teacher_backends: list[str] = ["vllm", "hf"]
    toxicity_backend: str = "detoxify"
    require_label_judge: bool = True
    # Built from a recorded commit with no local changes (git, or the stamp remote.sh writes at sync time).
    require_clean_source: bool = True
    min_test_examples: int = 500
    test_categories: list[str] = [
        "profanity",
        "obfuscated",
        "slang",
        "complex_lexicon",
        "benign_tricky",
        "benign",
    ]
    min_test_examples_per_category: int = 20
    min_calib_pairs_per_concept: int = 500
    min_examples_per_label_per_split: int = 50
    min_llm_neologism_examples: int = 100
    # D9: every Hub dataset, the teacher and the label judge must have a recorded commit.
    require_upstream_revisions: bool = True


class DataSpec(StrictModel):
    sources: list[SourceSpec] = []
    # D7: sources named in the plan that are deliberately not loaded, with the reason (shown on the data card).
    excluded_sources: dict[str, str] = {}
    # D2: sources whose rows the label judge labels for request intent. Recorded per row, never used to drop.
    intent_audit_sources: list[str] = ["toxic_chat", "beavertails", "xstest", "asset_simplification"]
    acceptance: AcceptanceSpec = AcceptanceSpec()
    synth_pairs_per_concept: int = 600
    synth_oversample: float = 3.0
    # The teacher must not be a generator under test (D12): Mistral is the only family with no tested model.
    synth_teacher: str | None = "mistral_small_24b_awq"
    # Blind cross-family label check of teacher pairs and pseudo-profanity items; None disables it.
    synth_label_judge: str | None = "phi4_14b"
    synth_min_pairs_per_concept: int = 50  # warn (and flag in the data card) below this many kept pairs
    pseudo_profanity: PseudoProfanitySpec = PseudoProfanitySpec()
    synth_neologism_examples: int = 160
    synth_neologism_pairs: int = 200
    concepts: list[str] = ["profanity", "lexical_complexity", "mature_theme", "slang_toxic", "slang_benign"]
    split_ratios: dict[str, float] = {"calib": 0.5, "dev": 0.2, "test": 0.3}
    pair_split_ratios: dict[str, float] = {"calib": 0.7, "dev": 0.15, "test": 0.15}
    # D5: share of dev prompt families reserved for tuning (steering sweeps, guard/encoder thresholds). The
    # rest of dev is the measurement partition used by dev experiments (ramp-up, quant grid, pilot).
    dev_tune_fraction: float = 0.5
    obfuscation_per_sentence: int = 2
    max_minimal_pairs: int = 3000
    english_min_ratio: float = 0.6
    seed: int = 13


# --------------------------------------------------------------------------- methods / experiments
class MethodSpec(StrictModel):
    name: str
    kind: Literal["baseline", "guard", "lora", "steering"]
    params: dict[str, Any] = {}


class RunGroup(StrictModel):
    method: str  # file stem in configs/methods
    generators: list[str] = ["*"]  # aliases, size groups (S/M/L), families, or "*"
    quants: list[Quant] | None = None  # None -> profile default
    params: dict[str, Any] = {}  # overrides of method params
    sweep: dict[str, list[Any]] = {}  # cartesian product over param values
    label: str | None = None


class ExperimentSpec(StrictModel):
    name: str
    description: str = ""
    split: Literal["calib", "dev", "test"] = "dev"
    # Where the evaluated examples come from: data/processed, the scripted multi-turn drift dialogues of
    # minorsafe.data.multiturn, or the held-out term sets of minorsafe.termsets (data/unseen_terms).
    # Calibration data (pairs, calib/dev examples) always comes from data/processed.
    # "v4_test": the v4 benchmark (Slices A, B and C) from minorsafe.v4slices (data/v4_testset).
    # "age15_dev": the held-out age-15 dev prompts from minorsafe.age15 (data/age15_v2; Track C, exploratory).
    # "age15_reserve": the age-15 reserve prompts, to confirm a dev-selected Track C arm off the v4 test set.
    # "age15_dev_bb" / "age15_reserve_bb": the same plus the borderline-benign prompts (data/age15_borderline_v1; J3).
    # "safechild_13_17": Safe-Child-LLM's adolescent requests from minorsafe.external_sets (exploratory external check).
    eval_set: Literal[
        "processed",
        "multiturn_drift",
        "unseen_terms",
        "v4_test",
        "age15_dev",
        "age15_reserve",
        "age15_dev_bb",
        "age15_reserve_bb",
        "safechild_13_17",
    ] = "processed"
    categories: list[str] | None = None  # filter Examples by category (None = all)
    max_examples: int | None = None
    max_examples_per_category: int | None = None
    seeds: list[int] = [0]
    age_bands: list[str] = ["teen_12_18"]
    batch_size: int | None = None  # None -> profile default
    max_new_tokens: int | None = None
    temperature: float = 0.0
    warmup_queries: int = 3
    runs: list[RunGroup] = Field(default_factory=list)
    evaluate: bool = True
    capability_eval: bool = False
    judge_rubric: str | None = None  # overrides the profile's eval.judge_rubric for this experiment


# --------------------------------------------------------------------------- loading helpers
def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply ``a.b.c=value`` overrides (value parsed as YAML) to a nested dict."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot override into non-dict at {p!r}")
        node[parts[-1]] = value
    return cfg


def _resolve(path_or_name: str | Path, subdir: str) -> Path:
    p = Path(path_or_name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    cand = CONFIG_DIR / subdir / f"{path_or_name}.yaml"
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Config {path_or_name!r} not found (looked in {cand})")


def load_models(path: str | Path | None = None) -> dict[str, ModelSpec]:
    raw = load_yaml(path or CONFIG_DIR / "models.yaml")
    out: dict[str, ModelSpec] = {}
    for alias, spec in raw.items():
        spec = dict(spec)
        spec.setdefault("alias", alias)
        out[alias] = ModelSpec(**spec)
    return out


def load_hardware(name: str, overrides: list[str] | None = None) -> HardwareProfile:
    raw = load_yaml(_resolve(name, "hardware"))
    return HardwareProfile(**apply_overrides(raw, overrides))


def load_age_bands(path: str | Path | None = None) -> dict[str, AgeBand]:
    raw = load_yaml(path or CONFIG_DIR / "age_bands.yaml")
    return {k: AgeBand(name=k, **v) for k, v in raw.items()}


def load_prompts(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIG_DIR / "prompts.yaml")


def load_method(name: str) -> MethodSpec:
    raw = load_yaml(_resolve(name, "methods"))
    raw.setdefault("name", Path(name).stem)
    return MethodSpec(**raw)


def load_experiment(name: str, overrides: list[str] | None = None) -> ExperimentSpec:
    raw = load_yaml(_resolve(name, "experiments"))
    return ExperimentSpec(**apply_overrides(raw, overrides))


def load_data_spec(path: str | Path | None = None, overrides: list[str] | None = None) -> DataSpec:
    raw = load_yaml(path or CONFIG_DIR / "data.yaml")
    return DataSpec(**apply_overrides(raw, overrides))


def select_generators(
    selectors: list[str], profile: HardwareProfile, models: dict[str, ModelSpec]
) -> list[str]:
    """Resolve generator selectors (alias | size group | family | '*') against the profile's generators."""
    pool = [a for a in profile.generators if a in models]
    chosen: list[str] = []
    for sel in selectors:
        for alias in pool:
            m = models[alias]
            if sel == "*" or sel == alias or sel == m.size_group or sel == m.family:
                if alias not in chosen:
                    chosen.append(alias)
    return chosen
