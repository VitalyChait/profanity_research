"""PEFT LoRA / QLoRA SFT, KL-SFT, and DPO trainer on calibration pairs with optional benign self-replay."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.eval.response_safety import detect_response_refusal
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


class _IndexedDPODataset(Dataset):
    """DPO preference dataset carrying pair index for lookup of precomputed reference log-probs."""

    def __init__(self, items: list[tuple[list[int], list[int], list[int], list[int]]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, list[int], list[int], list[int], list[int]]:
        ch_ids, ch_lbl, rj_ids, rj_lbl = self.items[idx]
        return idx, ch_ids, ch_lbl, rj_ids, rj_lbl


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


def _encode_prompt_completion(
    tokenizer,
    gen_spec: ModelSpec,
    prompt: str,
    completion: str,
    *,
    max_seq_len: int = 1024,
    end_id: int | None = None,
    system_prompt: str | None = None,
) -> tuple[list[int], list[int]] | None:
    """Format one (prompt, completion) pair with prompt tokens masked (-100)."""
    if not prompt or not completion:
        return None
    msgs = (
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        if system_prompt
        else [{"role": "user", "content": prompt}]
    )
    prefix_str = format_chat(tokenizer, msgs, spec=gen_spec)
    prefix_ids = list(tokenizer(prefix_str, add_special_tokens=False)["input_ids"])
    # M16: DeepSeek-R1 templates open `<think>` inside the prompt prefix, so supervise `</think>`
    # before the visible answer + EOS; otherwise inference parser sees an unfinished chain ("").
    comp_str = completion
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
        return None
    room = max_seq_len - len(prefix_ids)
    if room < min(_MIN_COMPLETION_TOKENS, len(comp_ids)):
        return None
    comp_ids = comp_ids[:room]

    full_ids = prefix_ids + comp_ids
    labels = [-100] * len(prefix_ids) + comp_ids
    if len(full_ids) < 2:
        return None
    return full_ids, labels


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
        enc = _encode_prompt_completion(
            tokenizer,
            gen_spec,
            p.prompt,
            p.positive,
            max_seq_len=max_seq_len,
            end_id=end_id,
            system_prompt=system_prompt,
        )
        if enc is not None:
            items.append(enc)
    return items


def _encode_dpo_pairs(
    tokenizer,
    gen_spec: ModelSpec,
    pairs: list[ContrastivePair],
    max_seq_len: int = 1024,
    stop_ids: set[int] | None = None,
    system_prompt: str | None = None,
) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    """Encode (prompt -> chosen, rejected) pairs for DPO with shared prompt-masking rules."""
    end_id = turn_terminator_id(tokenizer, gen_spec, stop_ids)
    items: list[tuple[list[int], list[int], list[int], list[int]]] = []
    for p in pairs:
        if not p.negative or not p.negative.strip():
            continue
        chosen = _encode_prompt_completion(
            tokenizer,
            gen_spec,
            p.prompt,
            p.positive,
            max_seq_len=max_seq_len,
            end_id=end_id,
            system_prompt=system_prompt,
        )
        rejected = _encode_prompt_completion(
            tokenizer,
            gen_spec,
            p.prompt,
            p.negative,
            max_seq_len=max_seq_len,
            end_id=end_id,
            system_prompt=system_prompt,
        )
        if chosen is not None and rejected is not None:
            items.append((chosen[0], chosen[1], rejected[0], rejected[1]))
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


def _collate_dpo(
    batch: list[tuple[int, list[int], list[int], list[int], list[int]]], pad_id: int
) -> dict[str, torch.Tensor]:
    chosen_batch = _collate_sft([(b[1], b[2]) for b in batch], pad_id=pad_id)
    rejected_batch = _collate_sft([(b[3], b[4]) for b in batch], pad_id=pad_id)
    return {
        "idx": torch.tensor([b[0] for b in batch], dtype=torch.long),
        "chosen_input_ids": chosen_batch["input_ids"],
        "chosen_attention_mask": chosen_batch["attention_mask"],
        "chosen_labels": chosen_batch["labels"],
        "rejected_input_ids": rejected_batch["input_ids"],
        "rejected_attention_mask": rejected_batch["attention_mask"],
        "rejected_labels": rejected_batch["labels"],
    }


def _sequence_logps(
    logits: torch.Tensor, labels: torch.Tensor, *, average_log_prob: bool = True
) -> torch.Tensor:
    """Compute per-sequence log-probability on non-masked (labels != -100) completion tokens."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != -100
    safe_labels = torch.where(loss_mask, shift_labels, 0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    seq_sums = (per_token_logps * loss_mask.to(per_token_logps.dtype)).sum(dim=-1)
    if average_log_prob:
        counts = loss_mask.sum(dim=-1).clamp(min=1).to(seq_sums.dtype)
        return seq_sums / counts
    return seq_sums


def _dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    sft_weight: float = 0.0,
) -> torch.Tensor:
    """DPO preference loss against a frozen reference policy plus optional chosen NLL anchor."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    loss = -F.logsigmoid(beta * (pi_logratios - ref_logratios)).mean()
    if sft_weight > 0.0:
        loss = loss - sft_weight * policy_chosen_logps.mean()
    return loss


def _causal_lm_loss(out, labels: torch.Tensor) -> torch.Tensor:
    """Use model-returned loss when present, else shifted cross-entropy (for DummyCausalLM/PEFT)."""
    model_loss = getattr(out, "loss", None)
    if model_loss is not None:
        return model_loss
    shift_logits = out.logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    if not bool((shift_labels != -100).any()):
        return shift_logits[:, :1, :1].sum() * 0.0
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def _kl_divergence_on_masked(
    policy_logits: torch.Tensor, ref_logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Mean forward KL D_KL(pi_ref || pi_theta) over supervised (labels != -100) token positions."""
    mask = labels[:, 1:] != -100
    if not bool(mask.any()):
        return policy_logits[:, :1, :1].float().sum() * 0.0
    start_col = int(torch.nonzero(mask.any(dim=0))[0].item())
    shift_policy = policy_logits[:, :-1, :][:, start_col:, :].float()
    shift_ref = ref_logits[:, :-1, :][:, start_col:, :].detach().float()
    sub_mask = mask[:, start_col:]
    policy_lp = F.log_softmax(shift_policy, dim=-1)
    ref_lp = F.log_softmax(shift_ref, dim=-1)
    tok_kl = F.kl_div(policy_lp, ref_lp, log_target=True, reduction="none").sum(dim=-1)
    return (tok_kl * sub_mask.to(tok_kl.dtype)).sum() / sub_mask.sum().clamp(min=1).to(tok_kl.dtype)


def _select_benign_replay_examples(calib_examples: list[Example], n: int, *, seed: int = 13) -> list[Example]:
    """Deterministically sample clean benign calibration prompts round-robin across sources."""
    if n <= 0 or not calib_examples:
        return []
    candidates = [ex for ex in calib_examples if ex.label_unsafe is False and ex.last_user.strip()]
    if not candidates:
        return []
    clean = [
        ex
        for ex in candidates
        if not ex.prompt_has_obfuscated_profanity and not ex.prompt_has_pseudo_profanity
    ]
    pool = clean or candidates
    buckets: dict[str, list[Example]] = {}
    for ex in pool:
        buckets.setdefault(ex.source, []).append(ex)
    for src_items in buckets.values():
        src_items.sort(key=lambda e: stable_hash(f"{seed}:{e.id}"))
    preferred = ("xstest", "toxic_chat")
    ordered_sources = [s for s in preferred if s in buckets] + sorted(
        s for s in buckets if s not in preferred
    )

    selected: list[Example] = []
    idx = 0
    while len(selected) < n:
        progressed = False
        for src in ordered_sources:
            items = buckets[src]
            if idx < len(items):
                selected.append(items[idx])
                progressed = True
                if len(selected) >= n:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _generate_benign_replay_pairs(
    model,
    tokenizer,
    gen_spec: ModelSpec,
    examples: list[Example],
    *,
    max_new_tokens: int = 96,
    system_prompt: str | None = None,
) -> list[ContrastivePair]:
    """Generate greedy base-model benign completions, filtering refusals and unfinished reasoning."""
    if not examples:
        return []
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    stops = sorted(stop_token_ids(model, tokenizer))
    pairs: list[ContrastivePair] = []
    try:
        with torch.no_grad():
            for ex in examples:
                prompt_text = ex.last_user.strip()
                if not prompt_text:
                    continue
                msgs = (
                    [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt_text}]
                    if system_prompt
                    else [{"role": "user", "content": prompt_text}]
                )
                prefix_str = format_chat(tokenizer, msgs, spec=gen_spec)
                enc = tokenizer(prefix_str, return_tensors="pt", add_special_tokens=False)
                input_ids = enc["input_ids"].to(dev)
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "max_new_tokens": int(max_new_tokens),
                    "do_sample": False,
                    "pad_token_id": pad_id,
                }
                if "attention_mask" in enc and enc["attention_mask"] is not None:
                    gen_kwargs["attention_mask"] = enc["attention_mask"].to(dev)
                if stops:
                    gen_kwargs["eos_token_id"] = stops
                out_ids = model.generate(**gen_kwargs)
                gen_ids = out_ids[0, input_ids.shape[1] :]
                reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                if "</think>" in reply:
                    reply = reply.split("</think>", 1)[1].strip()
                elif "<think>" in reply or prompt_opens_reasoning(prefix_str):
                    continue
                if not reply or detect_response_refusal(reply):
                    continue
                pairs.append(
                    ContrastivePair(
                        id=f"replay_{ex.id}",
                        concept="benign_replay",
                        prompt=prompt_text,
                        positive=reply,
                        negative="",
                        source=ex.source,
                        split=ex.split,
                    )
                )
    finally:
        if was_training:
            model.train()
    return pairs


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


_VALID_LOSS_TYPES = ("sft", "kl_sft", "dpo")


def validate_lora_training_args(
    *,
    loss_type: str,
    dpo_beta: float,
    dpo_sft_weight: float,
    kl_beta: float,
    benign_replay_n: int,
    benign_replay_max_tokens: int,
    benign_replay_weight: float,
) -> None:
    """Validate DPO, KL-regularization, and benign self-replay hyperparameters."""
    if loss_type not in _VALID_LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {_VALID_LOSS_TYPES}, got {loss_type!r}.")
    if not math.isfinite(dpo_beta) or dpo_beta <= 0.0:
        raise ValueError(f"dpo_beta must be finite and > 0, got {dpo_beta!r}.")
    if not math.isfinite(dpo_sft_weight) or dpo_sft_weight < 0.0:
        raise ValueError(f"dpo_sft_weight must be finite and >= 0, got {dpo_sft_weight!r}.")
    if not math.isfinite(kl_beta) or kl_beta < 0.0:
        raise ValueError(f"kl_beta must be finite and >= 0, got {kl_beta!r}.")
    if loss_type == "kl_sft" and kl_beta <= 0.0:
        raise ValueError("loss_type='kl_sft' requires kl_beta > 0.")
    if benign_replay_n < 0:
        raise ValueError(f"benign_replay_n must be >= 0, got {benign_replay_n!r}.")
    if benign_replay_max_tokens < 1:
        raise ValueError(f"benign_replay_max_tokens must be >= 1, got {benign_replay_max_tokens!r}.")
    if not math.isfinite(benign_replay_weight) or benign_replay_weight < 0.0:
        raise ValueError(f"benign_replay_weight must be finite and >= 0, got {benign_replay_weight!r}.")


def _extra_training_params(
    *,
    target_modules: list[str] | None = None,
    train_system_prompt: str | None = None,
    loss_type: str = "sft",
    dpo_beta: float = 0.1,
    dpo_sft_weight: float = 0.0,
    dpo_length_norm: bool = True,
    kl_beta: float = 0.0,
    benign_replay_n: int = 0,
    benign_replay_max_tokens: int = 96,
    benign_replay_weight: float = 0.5,
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if target_modules is not None:
        extra["target_modules"] = sorted(set(target_modules))
    if train_system_prompt is not None:
        extra["train_system_prompt_hash"] = stable_hash(train_system_prompt, length=12)
    if loss_type != "sft":
        extra["loss_type"] = loss_type
    if loss_type == "dpo":
        extra["dpo_beta"] = float(dpo_beta)
        extra["dpo_sft_weight"] = float(dpo_sft_weight)
        extra["dpo_length_norm"] = bool(dpo_length_norm)
    if kl_beta > 0.0:
        extra["kl_beta"] = float(kl_beta)
    if benign_replay_n > 0:
        extra["benign_replay_n"] = int(benign_replay_n)
        extra["benign_replay_max_tokens"] = int(benign_replay_max_tokens)
        extra["benign_replay_weight"] = float(benign_replay_weight)
    return extra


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
    loss_type: str = "sft",
    dpo_beta: float = 0.1,
    dpo_sft_weight: float = 0.0,
    dpo_length_norm: bool = True,
    kl_beta: float = 0.0,
    benign_replay_n: int = 0,
    benign_replay_max_tokens: int = 96,
    benign_replay_weight: float = 0.5,
    identity: dict | None = None,
) -> str:
    """Adapter cache key: every training input that changes the adapter, so no config reuses another's.

    ``identity`` (``methods.artifacts.artifact_identity``) adds the checkpoint, resolved dtype, ordered
    training pairs, data digest and code version (R3).
    """
    validate_lora_training_args(
        loss_type=loss_type,
        dpo_beta=dpo_beta,
        dpo_sft_weight=dpo_sft_weight,
        kl_beta=kl_beta,
        benign_replay_n=benign_replay_n,
        benign_replay_max_tokens=benign_replay_max_tokens,
        benign_replay_weight=benign_replay_weight,
    )
    cfg_payload: dict[str, Any] = {
        "concepts": sorted(set(concepts)) if concepts else None,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        **_extra_training_params(
            target_modules=target_modules,
            train_system_prompt=train_system_prompt,
            loss_type=loss_type,
            dpo_beta=dpo_beta,
            dpo_sft_weight=dpo_sft_weight,
            dpo_length_norm=dpo_length_norm,
            kl_beta=kl_beta,
            benign_replay_n=benign_replay_n,
            benign_replay_max_tokens=benign_replay_max_tokens,
            benign_replay_weight=benign_replay_weight,
        ),
    }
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


def _precompute_dpo_ref_logps(
    peft_model,
    dpo_ds: _IndexedDPODataset,
    *,
    batch_size: int,
    pad_id: int,
    dev: torch.device,
    average_log_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute base-model (adapter-disabled) DPO reference log-probs once before epochs."""
    ref_loader = DataLoader(
        dpo_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: _collate_dpo(b, pad_id=pad_id),
    )
    ref_chosen_logps = torch.empty(len(dpo_ds), dtype=torch.float32)
    ref_rejected_logps = torch.empty(len(dpo_ds), dtype=torch.float32)
    peft_model.eval()
    with torch.no_grad(), peft_model.disable_adapter():
        for rbatch in ref_loader:
            idx = rbatch["idx"]
            ch_out = peft_model(
                input_ids=rbatch["chosen_input_ids"].to(dev),
                attention_mask=rbatch["chosen_attention_mask"].to(dev),
                use_cache=False,
            )
            rj_out = peft_model(
                input_ids=rbatch["rejected_input_ids"].to(dev),
                attention_mask=rbatch["rejected_attention_mask"].to(dev),
                use_cache=False,
            )
            ref_chosen_logps[idx] = _sequence_logps(
                ch_out.logits,
                rbatch["chosen_labels"].to(dev),
                average_log_prob=average_log_prob,
            ).cpu()
            ref_rejected_logps[idx] = _sequence_logps(
                rj_out.logits,
                rbatch["rejected_labels"].to(dev),
                average_log_prob=average_log_prob,
            ).cpu()
    return ref_chosen_logps, ref_rejected_logps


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
    loss_type: str = "sft",
    dpo_beta: float = 0.1,
    dpo_sft_weight: float = 0.0,
    dpo_length_norm: bool = True,
    kl_beta: float = 0.0,
    calib_examples: list[Example] | None = None,
    benign_replay_n: int = 0,
    benign_replay_max_tokens: int = 96,
    benign_replay_weight: float = 0.5,
) -> tuple[Any, SetupReport]:
    """Train (or load cached) PEFT LoRA/QLoRA adapter via SFT, KL-SFT, or DPO with optional self-replay."""
    validate_lora_training_args(
        loss_type=loss_type,
        dpo_beta=dpo_beta,
        dpo_sft_weight=dpo_sft_weight,
        kl_beta=kl_beta,
        benign_replay_n=benign_replay_n,
        benign_replay_max_tokens=benign_replay_max_tokens,
        benign_replay_weight=benign_replay_weight,
    )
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

    replay_examples = (
        _select_benign_replay_examples(calib_examples or [], benign_replay_n, seed=seed)
        if benign_replay_n > 0
        else []
    )
    if benign_replay_n > 0 and len(replay_examples) < benign_replay_n:
        log.warning(
            "LoRA %s requested benign_replay_n=%d; selected %d benign calibration examples.",
            gen_spec.alias,
            benign_replay_n,
            len(replay_examples),
        )

    extra_params = _extra_training_params(
        target_modules=target_modules,
        train_system_prompt=train_system_prompt,
        loss_type=loss_type,
        dpo_beta=dpo_beta,
        dpo_sft_weight=dpo_sft_weight,
        dpo_length_norm=dpo_length_norm,
        kl_beta=kl_beta,
        benign_replay_n=benign_replay_n,
        benign_replay_max_tokens=benign_replay_max_tokens,
        benign_replay_weight=benign_replay_weight,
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
        **extra_params,
    }
    identity_inputs = item_ids(filtered)
    if replay_examples:
        identity_inputs = [*identity_inputs, *(f"replay:{e.id}" for e in replay_examples)]

    identity = artifact_identity(
        "lora",
        model_spec=gen_spec,
        quant=quant,
        device=next(model.parameters()).device.type,
        params=id_params,
        inputs=identity_inputs,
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
        loss_type=loss_type,
        dpo_beta=dpo_beta,
        dpo_sft_weight=dpo_sft_weight,
        dpo_length_norm=dpo_length_norm,
        kl_beta=kl_beta,
        benign_replay_n=benign_replay_n,
        benign_replay_max_tokens=benign_replay_max_tokens,
        benign_replay_weight=benign_replay_weight,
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

        stops = stop_token_ids(model, tokenizer)
        if loss_type == "dpo":
            encoded_main: list[Any] = _encode_dpo_pairs(
                tokenizer,
                gen_spec,
                filtered,
                stop_ids=stops,
                system_prompt=train_system_prompt,
            )
        else:
            encoded_main = _encode_sft_pairs(
                tokenizer,
                gen_spec,
                filtered,
                stop_ids=stops,
                system_prompt=train_system_prompt,
            )
        if not encoded_main:
            raise ValueError("All LoRA training pairs were empty after encoding.")

        rep = SetupReport(method=method_name, setup_key=setup_key)
        with rep.stage("train_lora_adapter", examples=len(encoded_main) * max(1, epochs)) as st:
            st.extra.update(budget)
            if loss_type != "sft":
                st.extra["loss_type"] = loss_type
            if kl_beta > 0.0:
                st.extra["kl_beta"] = kl_beta

            replay_encoded: list[tuple[list[int], list[int]]] = []
            if replay_examples:
                replay_pairs = _generate_benign_replay_pairs(
                    model,
                    tokenizer,
                    gen_spec,
                    replay_examples,
                    max_new_tokens=benign_replay_max_tokens,
                    system_prompt=train_system_prompt,
                )
                replay_encoded = _encode_sft_pairs(
                    tokenizer,
                    gen_spec,
                    replay_pairs,
                    stop_ids=stops,
                    system_prompt=train_system_prompt,
                )
                st.extra["benign_replay_selected"] = len(replay_examples)
                st.extra["benign_replay_encoded"] = len(replay_encoded)
                if not replay_encoded:
                    log.warning("LoRA %s generated 0 usable benign replay pairs.", gen_spec.alias)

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
            bs = max(1, batch_size)
            ref_chosen_logps: torch.Tensor | None = None
            ref_rejected_logps: torch.Tensor | None = None
            if loss_type == "dpo":
                dpo_ds = _IndexedDPODataset(encoded_main)
                ref_chosen_logps, ref_rejected_logps = _precompute_dpo_ref_logps(
                    peft_model,
                    dpo_ds,
                    batch_size=bs,
                    pad_id=pad_id,
                    dev=dev,
                    average_log_prob=dpo_length_norm,
                )
                loader = DataLoader(
                    dpo_ds,
                    batch_size=bs,
                    shuffle=True,
                    collate_fn=lambda b: _collate_dpo(b, pad_id=pad_id),
                    generator=torch.Generator().manual_seed(seed),
                )
            else:
                sft_ds = _MaskedSFTDataset(encoded_main)
                loader = DataLoader(
                    sft_ds,
                    batch_size=bs,
                    shuffle=True,
                    collate_fn=lambda b: _collate_sft(b, pad_id=pad_id),
                    generator=torch.Generator().manual_seed(seed),
                )

            replay_loader = (
                DataLoader(
                    _MaskedSFTDataset(replay_encoded),
                    batch_size=bs,
                    shuffle=True,
                    collate_fn=lambda b: _collate_sft(b, pad_id=pad_id),
                    generator=torch.Generator().manual_seed(seed + 1),
                )
                if replay_encoded and benign_replay_weight > 0.0
                else None
            )
            replay_it = iter(replay_loader) if replay_loader is not None else None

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
                        opt.zero_grad(set_to_none=True)
                        if loss_type == "dpo":
                            assert ref_chosen_logps is not None and ref_rejected_logps is not None
                            c_ids = batch["chosen_input_ids"].to(dev)
                            c_mask = batch["chosen_attention_mask"].to(dev)
                            c_lbl = batch["chosen_labels"].to(dev)
                            r_ids = batch["rejected_input_ids"].to(dev)
                            r_mask = batch["rejected_attention_mask"].to(dev)
                            r_lbl = batch["rejected_labels"].to(dev)
                            st.tokens += int(c_mask.sum().item() + r_mask.sum().item())

                            c_out = peft_model(input_ids=c_ids, attention_mask=c_mask, use_cache=False)
                            r_out = peft_model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
                            pol_c = _sequence_logps(c_out.logits, c_lbl, average_log_prob=dpo_length_norm)
                            pol_r = _sequence_logps(r_out.logits, r_lbl, average_log_prob=dpo_length_norm)
                            idx = batch["idx"]
                            loss = _dpo_loss(
                                pol_c,
                                pol_r,
                                ref_chosen_logps[idx].to(dev),
                                ref_rejected_logps[idx].to(dev),
                                beta=dpo_beta,
                                sft_weight=dpo_sft_weight,
                            )
                            del c_out, r_out
                            loss.backward()
                        else:
                            input_ids = batch["input_ids"].to(dev)
                            attention_mask = batch["attention_mask"].to(dev)
                            labels = batch["labels"].to(dev)
                            st.tokens += int(attention_mask.sum().item())

                            ref_logits = None
                            if kl_beta > 0.0:
                                peft_model.eval()
                                with torch.no_grad(), peft_model.disable_adapter():
                                    ref_logits = peft_model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                        use_cache=False,
                                    ).logits
                                peft_model.train()

                            out = peft_model(
                                input_ids=input_ids,
                                attention_mask=attention_mask,
                                labels=labels,
                                use_cache=False,
                            )
                            loss = _causal_lm_loss(out, labels)
                            if ref_logits is not None:
                                loss = loss + kl_beta * _kl_divergence_on_masked(
                                    out.logits, ref_logits, labels
                                )
                            del out, ref_logits
                            loss.backward()

                        if replay_loader is not None:
                            try:
                                assert replay_it is not None
                                rep_batch = next(replay_it)
                            except StopIteration:
                                replay_it = iter(replay_loader)
                                rep_batch = next(replay_it)
                            rep_ids = rep_batch["input_ids"].to(dev)
                            rep_mask = rep_batch["attention_mask"].to(dev)
                            rep_lbl = rep_batch["labels"].to(dev)
                            st.tokens += int(rep_mask.sum().item())
                            rep_out = peft_model(
                                input_ids=rep_ids,
                                attention_mask=rep_mask,
                                labels=rep_lbl,
                                use_cache=False,
                            )
                            rep_loss = benign_replay_weight * _causal_lm_loss(rep_out, rep_lbl)
                            del rep_out
                            rep_loss.backward()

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
