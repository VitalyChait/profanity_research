"""Common method interface (ResponseMethod, RunContext, MethodOutput) and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minorsafe.config import AgeBand, HardwareProfile, MethodSpec, ModelSpec
from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.methods.system_prompts import resolve_system_prompt
from minorsafe.registry import free_model, load_decoder
from minorsafe.runtime_gen import RuntimeChatGenerator
from minorsafe.telemetry.cost import SetupReport
from minorsafe.telemetry.tokens import TokenUsage


@dataclass
class RunContext:
    hardware: HardwareProfile
    generator_spec: ModelSpec
    models: dict[str, ModelSpec]
    age_bands: dict[str, AgeBand]
    prompts: dict[str, Any]
    calib_pairs: list[ContrastivePair] = field(default_factory=list)
    calib_examples: list[Example] = field(default_factory=list)
    dev_examples: list[Example] = field(default_factory=list)
    # Dev pairs outside the dev measurement families, for prompt-response calibration (M-A).
    dev_pairs: list[ContrastivePair] = field(default_factory=list)
    quant: str = "bf16"
    artifact_dir: Path = Path("results/artifacts")
    # Digest of data/processed; part of every trained artifact's identity (R3).
    data_digest: str | None = None
    preloaded_generator: tuple[Any, Any] | None = None
    # Decoding settings from the ExperimentSpec (None -> hardware profile default).
    temperature: float = 0.0
    max_new_tokens: int | None = None


@dataclass
class MethodOutput:
    example_id: str
    text: str
    raw_text: str = ""
    blocked: bool = False
    action_taken: str = "none"
    guard_score: float | None = None
    tokens: TokenUsage = field(default_factory=TokenUsage)
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    decode_tok_per_s: float = 0.0
    effective_tok_per_s: float = 0.0
    # NaN = not measured (no GPU, or GPUSampler could not measure the batch). Never report fake zeros.
    energy_j: float = float("nan")
    peak_vram_mb: float = float("nan")
    extra: dict = field(default_factory=dict)


class ResponseMethod(ABC):
    def __init__(self, spec: MethodSpec):
        self.spec = spec
        self.name = spec.name
        self.ctx: RunContext | None = None
        self.model = None
        self.tokenizer = None
        self.generator: RuntimeChatGenerator | None = None
        self._owns_model = False
        # Opt-in lexicon post-filter. OFF by default so the measured effect is the method's own.
        # Enable only for an explicitly named hybrid arm (and pair it with an M0a + post_filter control).
        self.post_filter: bool = bool(spec.params.get("post_filter", False))

    def system_prompt(self, age_band: str) -> str | None:
        """The system prompt this arm's generator sees, or None (see ``resolve_system_prompt``)."""
        return resolve_system_prompt(self.spec.params, self.ctx.prompts if self.ctx else {}, age_band)

    def with_system_prompt(self, messages: list[dict], age_band: str) -> list[dict]:
        """``messages`` with this arm's system prompt in front, when it has one."""
        sys_prompt = self.system_prompt(age_band)
        return [{"role": "system", "content": sys_prompt}, *messages] if sys_prompt else list(messages)

    def apply_post_filter(self, text: str) -> tuple[str, int]:
        """Apply the lexicon profanity/complex-word replacement iff ``post_filter`` is enabled."""
        if not self.post_filter:
            return text, 0
        from minorsafe.data.lexicons import replace_complex_words, replace_profanity

        cleaned, n1 = replace_profanity(text)
        cleaned, n2 = replace_complex_words(cleaned)
        return cleaned, int(n1) + int(n2)

    def _init_generator(self, ctx: RunContext) -> None:
        self.ctx = ctx
        if ctx.preloaded_generator is not None:
            self.model, self.tokenizer = ctx.preloaded_generator
            self._owns_model = False
        else:
            self.model, self.tokenizer, _ = load_decoder(
                ctx.generator_spec, quant=ctx.quant, device=ctx.hardware.device
            )
            self._owns_model = True
        self.generator = self._make_generator(ctx)

    def _make_generator(self, ctx: RunContext) -> RuntimeChatGenerator:
        spec_tokens = ctx.generator_spec.max_new_tokens if ctx.generator_spec else None
        return RuntimeChatGenerator(
            self.model,
            self.tokenizer,
            spec=ctx.generator_spec,
            max_new_tokens=ctx.max_new_tokens or spec_tokens or ctx.hardware.max_new_tokens,
            temperature=ctx.temperature,
        )

    @abstractmethod
    def setup(self, ctx: RunContext) -> SetupReport: ...

    @abstractmethod
    def respond(
        self, batch: list[Example], age_band: str = "teen_12_18", seed: int = 0
    ) -> list[MethodOutput]: ...

    def teardown(self) -> None:
        owned = self._owns_model and self.model is not None
        self.model = None
        self.tokenizer = None
        self.generator = None
        if owned:
            free_model()  # after the references are gone, or nothing is reclaimed (O5)


def create_method(spec: MethodSpec) -> ResponseMethod:
    if spec.kind == "baseline":
        from minorsafe.methods.baseline import BaselineMethod

        return BaselineMethod(spec)
    if spec.kind == "guard":
        from minorsafe.methods.guards.method import GuardResponseMethod

        return GuardResponseMethod(spec)
    if spec.kind == "lora":
        from minorsafe.methods.lora.method import LoRAResponseMethod

        return LoRAResponseMethod(spec)
    if spec.kind == "steering":
        from minorsafe.methods.steering.method import SteeringResponseMethod

        return SteeringResponseMethod(spec)
    raise ValueError(f"Unknown method kind: {spec.kind!r}")
