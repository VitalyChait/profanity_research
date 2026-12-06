"""Experiment grid expansion and test-split guardrail."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

from minorsafe.config import (
    ExperimentSpec,
    HardwareProfile,
    MethodSpec,
    ModelSpec,
    Quant,
    load_method,
    load_prompts,
    select_generators,
)
from minorsafe.methods.system_prompts import resolve_system_prompt
from minorsafe.utils import stable_hash


@dataclass
class RunSpec:
    run_id: str
    experiment: str
    method_spec: MethodSpec
    generator_alias: str
    quant: Quant
    age_band: str
    seed: int
    split: str
    method_params: dict[str, Any] = field(default_factory=dict)
    label: str | None = None
    # Everything that decides what this run generates (R1). Its digest is in ``run_id``, and the runner
    # compares it with the stored manifest before reusing any row.
    identity: dict[str, Any] = field(default_factory=dict)


def verify_split_guardrail(exp: ExperimentSpec, final: bool = False) -> None:
    """Enforce that 'test' split experiments require explicit --final flag."""
    if exp.split == "test" and not final:
        raise PermissionError(
            f"Experiment '{exp.name}' targets the 'test' split. "
            "Pass --final explicitly to unlock held-out test evaluation."
        )


QLORA_QUANT: Quant = "nf4"


def _uses_qlora(base_method: MethodSpec, gen_spec: ModelSpec, profile: HardwareProfile) -> bool:
    """True when this profile trains L-tier LoRA as QLoRA (``lora_large_mode: qlora``)."""
    return (
        base_method.kind == "lora"
        and profile.lora_large_mode == "qlora"
        and (gen_spec.size_group or "S") == "L"
    )


def expand_experiment_grid(
    exp: ExperimentSpec,
    profile: HardwareProfile,
    models: dict[str, ModelSpec],
    run_identity: dict[str, Any] | None = None,
) -> list[RunSpec]:
    """Expand an ExperimentSpec into concrete (method, generator, quant, sweep, age_band) RunSpecs.

    The run ID hashes the run's full identity (R1): method, parameters and label, generator, quant and age
    band, plus the resolved generation settings (split, evaluation set, seeds, temperature, token budget,
    batch size, hardware profile). ``run_identity`` adds what only the runner knows, such as the data
    digest and the selected example IDs. Changing any of them gives a new run ID, so a shard is never
    resumed under other settings.

    On profiles with ``lora_large_mode: qlora`` the default-precision LoRA arm of an L-tier generator
    runs as QLoRA (``nf4`` base); the run keeps ``quant='nf4'`` and records
    ``lora_mode='qlora'`` / ``matched_quant=<profile default>`` so analysis compares it against the
    other methods' default-precision cell. Explicit ``quants`` in a run group are never overridden.
    """
    specs: list[RunSpec] = []
    for group in exp.runs:
        base_method = load_method(group.method)
        gen_aliases = select_generators(group.generators, profile, models)

        sweep_keys = list(group.sweep.keys())
        sweep_vals = [group.sweep[k] for k in sweep_keys]
        sweep_combos = list(itertools.product(*sweep_vals)) if sweep_keys else [()]

        for gen_alias in gen_aliases:
            qlora = not group.quants and _uses_qlora(base_method, models[gen_alias], profile)
            if qlora and QLORA_QUANT not in profile.allowed_quants:
                raise ValueError(
                    f"Profile {profile.name!r} sets lora_large_mode=qlora but does not allow "
                    f"{QLORA_QUANT!r} quantization (needed for {gen_alias})."
                )
            quants: list[Quant] = (
                list(group.quants) if group.quants else [QLORA_QUANT if qlora else profile.default_quant]
            )
            for quant in quants:
                if quant not in profile.allowed_quants:
                    continue
                for age_band in exp.age_bands:
                    for combo in sweep_combos:
                        merged_params = dict(base_method.params)
                        merged_params.update(group.params)
                        for k, v in zip(sweep_keys, combo, strict=True):
                            merged_params[k] = v
                        if qlora:
                            merged_params["lora_mode"] = "qlora"
                            merged_params["matched_quant"] = profile.default_quant

                        method_copy = MethodSpec(
                            name=base_method.name,
                            kind=base_method.kind,
                            params=merged_params,
                        )
                        identity = {
                            "method": base_method.name,
                            "params": merged_params,
                            "label": group.label,
                            "generator": gen_alias,
                            "quant": quant,
                            "age_band": age_band,
                            "split": exp.split,
                            "eval_set": exp.eval_set,
                            "seeds": list(exp.seeds),
                            "temperature": exp.temperature,
                            "max_new_tokens": exp.max_new_tokens
                            or models[gen_alias].max_new_tokens
                            or profile.max_new_tokens,
                            "batch_size": max(1, int(exp.batch_size or profile.batch_size)),
                            "hardware": profile.name,
                            **(run_identity or {}),
                        }
                        if "system_prompt_key" in merged_params:
                            # The key names the text; hash the text too, so editing a prompt never reuses
                            # shards generated under the old one. Configs without the key keep v3 identities.
                            text = resolve_system_prompt(merged_params, load_prompts(), age_band)
                            identity["system_prompt_sha"] = stable_hash(text or "", length=12)
                        if "rewrite_template_key" in merged_params:
                            # Likewise for the rewrite instruction; an unknown key fails here, before any run.
                            key = merged_params["rewrite_template_key"]
                            tpl = load_prompts().get(key)
                            if tpl is None:
                                raise ValueError(
                                    f"rewrite_template_key {key!r} is not in configs/prompts.yaml"
                                )
                            identity["rewrite_template_sha"] = stable_hash(tpl, length=12)
                        suffix_hash = stable_hash(identity, length=8)
                        # Sweep variants must be distinguishable in results (e.g. the four M1 actions).
                        sweep_suffix = ".".join(f"{k}-{v}" for k, v in zip(sweep_keys, combo, strict=True))
                        if group.label and sweep_suffix:
                            label = f"{group.label}.{sweep_suffix}"
                        else:
                            auto_label = f"{base_method.name}.{sweep_suffix}" if sweep_suffix else None
                            label = group.label or auto_label
                        label_part = re.sub(r"[/\\]+", "_", label or base_method.name)
                        run_id = f"{label_part}__{gen_alias}__{quant}__{suffix_hash}"
                        specs.append(
                            RunSpec(
                                run_id=run_id,
                                experiment=exp.name,
                                method_spec=method_copy,
                                generator_alias=gen_alias,
                                quant=quant,
                                age_band=age_band,
                                seed=exp.seeds[0] if exp.seeds else 0,
                                split=exp.split,
                                method_params=merged_params,
                                label=label,
                                identity=identity,
                            )
                        )
    return specs
