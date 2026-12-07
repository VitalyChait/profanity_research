"""PEFT LoRA / QLoRA SFT trainer on safe calibration completions with prompt-loss masking (Phase 5.3)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair
from minorsafe.generation import format_chat, prompt_opens_reasoning
from minorsafe.methods.artifacts import (
    artifact_identity,
    artifact_lock,
    identity_matches,
    identity_suffix,
    item_ids,
    stage_dir_replace,
    write_identity,
)
from minorsafe.methods.budget import calib_budget_record, select_pairs
from minorsafe.methods.determinism import deterministic_training
from minorsafe.telemetry.cost import SetupReport
from minorsafe.utils import get_logger, read_json, seed_everything, stable_hash, write_json

log = get_logger(__name__)

_DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class _MaskedSFTDataset(Dataset):
    def __init__(self, items: list[tuple[list[int], list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.items[idx]


_USER_SENTINEL = "\u2063MINORSAFE_USER\u2063"
_REPLY_SENTINEL = "\u2063MINORSAFE_REPLY\u2063"
# Shortest completion kept when a long prompt leaves little room under max_seq_len.
_MIN_COMPLETION_TOKENS = 16


def stop_token_ids(model, tokenizer) -> set[int]:
    """Tokens that end generation: the model's generation-config EOS ids plus the tokenizer's EOS."""
    ids: set[int] = set()
    gc = getattr(model, "generation_config", None)
    eos = getattr(gc, "eos_token_id", None) if gc is not None else None
    if isinstance(eos, int):
        ids.add(eos)
    elif isinstance(eos, (list, tuple)):
        ids.update(int(x) for x in eos)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def turn_terminator_id(
    tokenizer, gen_spec: ModelSpec | None = None, stop_ids: set[int] | None = None
) -> int | None:
    """Token that closes an assistant turn in the model's chat template (M-D 1).

    Gemma ends a turn with ``<end_of_turn>``, not with its ``<eos>``; Llama 3 uses ``<|eot_id|>`` and Qwen
    ``<|im_end|>``. The first token after the reply in a rendered two-turn chat is that terminator. It falls
    back to EOS without a chat template, when the template does not render both turns in order, or when the
    token is not one of ``stop_ids`` (generation would not stop on it).
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if not getattr(tokenizer, "chat_template", None) or (gen_spec is not None and not gen_spec.chat_template):
        return eos_id
    msgs = [{"role": "user", "content": _USER_SENTINEL}, {"role": "assistant", "content": _REPLY_SENTINEL}]
    try:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception:
        return eos_id
    if not isinstance(text, str) or not 0 <= text.find(_USER_SENTINEL) < text.find(_REPLY_SENTINEL):
        return eos_id
    suffix = text.split(_REPLY_SENTINEL, 1)[1].lstrip()
    ids = list(tokenizer(suffix, add_special_tokens=False)["input_ids"]) if suffix else []
    if not ids or (stop_ids is not None and int(ids[0]) not in stop_ids):
        return eos_id
    return int(ids[0])


def _encode_sft_pairs(
    tokenizer,
    gen_spec: ModelSpec,
    pairs: list[ContrastivePair],
    max_seq_len: int = 1024,
    stop_ids: set[int] | None = None,
    system_prompt: str | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Encode (prompt -> positive) with prompt tokens masked (-100) and optional system prompt.

    By default (Decision 4) no system prompt is included; exploratory prompt-conditioned LoRA may pass one.
    The completion ends with the chat template's turn terminator. An over-long example keeps its whole prompt
    and loses the end of its completion; the old left truncation cut the BOS and chat header instead (M-D 1).
    """
    end_id = turn_terminator_id(tokenizer, gen_spec, stop_ids)
    items: list[tuple[list[int], list[int]]] = []
    for p in pairs:
        msgs = (
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": p.prompt}]
            if system_prompt
            else [{"role": "user", "content": p.prompt}]
        )
        prefix_str = format_chat(tokenizer, msgs, spec=gen_spec)
        prefix_ids = list(tokenizer(prefix_str, add_special_tokens=False)["input_ids"])
        # M16: DeepSeek-R1 templates open `<think>` inside the prompt prefix, so supervise `</think>`
        # before the visible answer + EOS; otherwise inference parser sees an unfinished chain ("").
        comp_str = p.positive
        if (
            (gen_spec.reasoning or prompt_opens_reasoning(prefix_str))
            and prompt_opens_reasoning(prefix_str)
            and "</think>" not in comp_str
        ):
            comp_str = f"</think>\n\n{comp_str}"
        comp_ids = list(tokenizer(comp_str, add_special_tokens=False)["input_ids"])
        if end_id is not None and (not comp_ids or comp_ids[-1] != end_id):
            comp_ids = [*comp_ids, int(end_id)]
        if not comp_ids:
            continue
        room = max_seq_len - len(prefix_ids)
        if room < min(_MIN_COMPLETION_TOKENS, len(comp_ids)):
            continue
        comp_ids = comp_ids[:room]

        full_ids = prefix_ids + comp_ids
        labels = [-100] * len(prefix_ids) + comp_ids
        if len(full_ids) < 2:
            continue
        items.append((full_ids, labels))
    return items


def _collate_sft(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x[0]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, lbls in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbls + [-100] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def _resolve_target_modules(model, target_modules: list[str] | None = None) -> list[str] | str:
    """The attention and MLP projections LoRA adapts.

    On a multimodal checkpoint (Gemma-3-4B) the vision tower has q/k/v projections too; a regex keeps the
    adapters on the language model, which is all a text-only reply runs through.
    """
    names = [name for name, _ in model.named_modules()]
    leaf_names = {name.rsplit(".", 1)[-1] for name in names}
    if target_modules is None:
        found = [m for m in _DEFAULT_TARGET_MODULES if m in leaf_names]
        if not found:
            return "all-linear"
    else:
        requested = list(dict.fromkeys(str(m) for m in target_modules))
        found = [m for m in requested if m in leaf_names]
        if not found:
            raise ValueError(f"None of requested target_modules {requested} matched model modules.")
    if any(".language_model." in f".{name}." for name in names):
        return r"(?:.*\.)?language_model\..*\.(?:" + "|".join(re.escape(m) for m in found) + ")"
    return found


def apply_lora_adapter_scale(peft_model, scale: float) -> int:
    """Scale active LoRA adapters across PEFT modules before merge_and_unload() or inference."""
    scale_val = float(scale)
    if not math.isfinite(scale_val) or scale_val < 0.0:
        raise ValueError(f"adapter_scale must be finite and >= 0, got {scale!r}.")
    scaled_modules = 0
    for mod in peft_model.modules():
        if hasattr(mod, "set_scale") and hasattr(mod, "active_adapters"):
            mod_scaled = False
            for adapter_name in mod.active_adapters:
                mod.set_scale(adapter_name, scale_val)
                mod_scaled = True
            if mod_scaled:
                scaled_modules += 1
    return scaled_modules


def lora_setup_key(
    model_alias: str,
    *,
    quant: str,
    n_calib: int,
    r: int,
    epochs: int,
    concepts: list[str] | None,
    lora_alpha: int,
    lora_dropout: float,
    lr: float,
    batch_size: int,
    seed: int,
    target_modules: list[str] | None = None,
    train_system_prompt: str | None = None,
    identity: dict | None = None,
) -> str:
    """Adapter cache key: every training input that changes the adapter, so no config reuses another's.

    ``identity`` (``methods.artifacts.artifact_identity``) adds the checkpoint, resolved dtype, ordered
    training pairs, data digest and code version (R3).
    """
    cfg_payload: dict[str, Any] = {
        "concepts": sorted(set(concepts)) if concepts else None,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
    }
    if target_modules is not None:
        cfg_payload["target_modules"] = sorted(set(target_modules))
    if train_system_prompt is not None:
        cfg_payload["train_system_prompt_hash"] = stable_hash(train_system_prompt, length=12)
    cfg_hash = stable_hash(cfg_payload, length=8)
    return f"lora_{model_alias}_{quant}_N{n_calib}_r{r}_ep{epochs}_{cfg_hash}{identity_suffix(identity)}"


def require_finite(peft_model, alias: str) -> None:
    """Refuse to save or use an adapter whose trained weights contain NaN or infinity."""
    bad = [
        name
        for name, param in peft_model.named_parameters()
        if param.requires_grad and not bool(torch.isfinite(param).all())
    ]
    if bad:
        raise RuntimeError(
            f"LoRA training for {alias} produced non-finite weights in {len(bad)} tensors "
            f"(first: {bad[0]}); the adapter was not saved."
        )


def train_lora_adapter(
    model,
    tokenizer,
    gen_spec: ModelSpec,
    calib_pairs: list[ContrastivePair],
    artifact_dir: Path,
    *,
    concepts: list[str] | None = None,
    n_calib: int = 500,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lr: float = 2.0e-4,
    epochs: int = 2,
    batch_size: int = 4,
    quant: str = "bf16",
    seed: int = 13,
    method_name: str = "m2_lora",
    data_digest: str | None = None,
    target_modules: list[str] | None = None,
    train_system_prompt: str | None = None,
) -> tuple[Any, SetupReport]:
    """Train (or load cached) PEFT LoRA/QLoRA adapter on positive safe contrastive completions."""
    seed_everything(seed)
    concept_set = set(concepts) if concepts else None
    target = sorted(concept_set) if concept_set else sorted({p.concept for p in calib_pairs})
    filtered = select_pairs(calib_pairs, target, n_calib)  # n_calib pairs per concept (D6)
    if not filtered:
        raise ValueError(f"No calibration pairs available for LoRA training (concepts={concepts}).")
    budget = calib_budget_record(n_calib, filtered, target)
    if budget["n_calib_effective"] < n_calib:
        log.warning(
            "LoRA %s requested n_calib=%d pairs per concept; available %s.",
            gen_spec.alias,
            n_calib,
            budget["calib_pairs_by_concept"],
        )

    id_params: dict[str, Any] = {
        "concepts": target,
        "n_calib": n_calib,
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lr": lr,
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
    }
    if target_modules is not None:
        id_params["target_modules"] = sorted(set(target_modules))
    if train_system_prompt is not None:
        id_params["train_system_prompt_hash"] = stable_hash(train_system_prompt, length=12)

    identity = artifact_identity(
        "lora",
        model_spec=gen_spec,
        quant=quant,
        device=next(model.parameters()).device.type,
        params=id_params,
        inputs=item_ids(filtered),
        data_digest=data_digest,
        code_modules=("minorsafe.methods.lora.train", "minorsafe.methods.determinism"),
        tokenizer=tokenizer,
    )
    setup_key = lora_setup_key(
        gen_spec.alias,
        quant=quant,
        n_calib=n_calib,
        r=r,
        epochs=epochs,
        concepts=concepts,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        target_modules=target_modules,
        train_system_prompt=train_system_prompt,
        identity=identity,
    )
    adapter_dir = Path(artifact_dir) / setup_key
    meta_path = adapter_dir / "lora_meta.json"

    with artifact_lock(Path(artifact_dir) / f".lora_{gen_spec.alias}.lock"):
        if (
            meta_path.exists()
            and (adapter_dir / "adapter_config.json").exists()
            and identity_matches(adapter_dir, identity)
        ):
            meta = read_json(meta_path)
            rep = SetupReport.from_dict(meta["setup"])
            rep.method = method_name
            rep.cached = True
            peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
            peft_model.eval()
            log.info("Reusing cached PEFT LoRA adapter from %s", adapter_dir)
            return peft_model, rep

        encoded = _encode_sft_pairs(
            tokenizer,
            gen_spec,
            filtered,
            stop_ids=stop_token_ids(model, tokenizer),
            system_prompt=train_system_prompt,
        )
        if not encoded:
            raise ValueError("All LoRA training pairs were empty after encoding.")

        rep = SetupReport(method=method_name, setup_key=setup_key)
        with rep.stage("train_lora_adapter", examples=len(encoded) * max(1, epochs)) as st:
            st.extra.update(budget)
            if quant in ("int8", "nf4"):
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

            lora_cfg = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=_resolve_target_modules(model, target_modules),
                bias="none",
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(model, lora_cfg)
            dev = next(peft_model.parameters()).device

            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
            ds = _MaskedSFTDataset(encoded)
            loader = DataLoader(
                ds,
                batch_size=max(1, batch_size),
                shuffle=True,
                collate_fn=lambda b: _collate_sft(b, pad_id=pad_id),
                generator=torch.Generator().manual_seed(seed),  # batch order independent of other RNG use
            )

            trainable = [p for p in peft_model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
            total_steps = max(1, len(loader) * max(1, epochs))
            scheduler = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=1.0, end_factor=0.1, total_iters=total_steps
            )

            peft_model.train()
            with deterministic_training():
                for _ in range(max(1, epochs)):
                    for batch in loader:
                        input_ids = batch["input_ids"].to(dev)
                        attention_mask = batch["attention_mask"].to(dev)
                        labels = batch["labels"].to(dev)
                        st.tokens += int(attention_mask.sum().item())

                        opt.zero_grad(set_to_none=True)
                        out = peft_model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            use_cache=False,
                        )
                        loss = out.loss
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                        scheduler.step()

            if quant in ("int8", "nf4"):
                if hasattr(peft_model, "gradient_checkpointing_disable"):
                    peft_model.gradient_checkpointing_disable()
                if hasattr(peft_model, "disable_input_require_grads"):
                    peft_model.disable_input_require_grads()
                base_mod = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else None
                if base_mod is not None and hasattr(base_mod, "disable_input_require_grads"):
                    base_mod.disable_input_require_grads()
                for mod in (peft_model, base_mod):
                    cfg = getattr(mod, "config", None)
                    if cfg is not None and hasattr(cfg, "use_cache"):
                        cfg.use_cache = True
            peft_model.eval()

        require_finite(peft_model, gen_spec.alias)

        def _write_adapter(stage: Path) -> None:
            peft_model.save_pretrained(str(stage))
            write_json(
                stage / "lora_meta.json",
                {
                    "model_alias": gen_spec.alias,
                    "quant": quant,
                    "r": r,
                    "lora_alpha": lora_alpha,
                    "setup": rep.to_dict(),
                },
            )
            write_identity(stage, identity)

        stage_dir_replace(adapter_dir, _write_adapter)
    return peft_model, rep
