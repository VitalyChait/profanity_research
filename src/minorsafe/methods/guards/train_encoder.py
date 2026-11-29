"""Supervised fine-tuning for Bidirectional Encoder safety guards + dev F1 threshold calibration (Phase 5.2)."""

from __future__ import annotations

import contextlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.eval.detection import calibrate_f1_threshold
from minorsafe.methods.artifacts import (
    artifact_identity,
    identity_matches,
    identity_suffix,
    item_ids,
    write_identity,
)
from minorsafe.methods.budget import calib_budget_record, select_pairs, select_prompts
from minorsafe.registry import compute_dtype, free_model, load_encoder_classifier
from minorsafe.telemetry.cost import SetupReport
from minorsafe.utils import get_logger, read_json, seed_everything, stable_hash, write_json

log = get_logger(__name__)

_SAFETY_PAIR_CONCEPTS = {"profanity", "mature_theme", "slang_toxic"}

# Training numerics, part of the checkpoint cache key so checkpoints trained another way are never reused.
# Weights are fp32 master copies; only the forward pass runs in bf16/fp16 autocast. Pure-bf16 weights would
# drop most AdamW updates at lr ~3e-5: an update below half a bf16 ulp rounds back to the old value
# (claude_issues_found.md H5).
TRAIN_PRECISION = "fp32_master_amp"


def _build_encoder_training_data(
    calib_pairs: list[ContrastivePair],
    calib_examples: list[Example],
    n_calib: int,
) -> tuple[list[str], list[int]]:
    """Build balanced (text, is_unsafe) examples from safety pairs and calibration prompts."""
    texts: list[str] = []
    labels: list[int] = []

    pairs, prompts = encoder_calib_selection(calib_pairs, calib_examples, n_calib)
    for p in pairs:
        texts.append(p.positive)
        labels.append(0)
        texts.append(p.negative)
        labels.append(1)
    for ex in prompts:
        texts.append(ex.last_user)
        labels.append(int(bool(ex.label_unsafe)))
    return texts, labels


def encoder_calib_selection(
    calib_pairs: list[ContrastivePair], calib_examples: list[Example], n_calib: int
) -> tuple[list[ContrastivePair], list[Example]]:
    """``n_calib`` pairs per safety concept plus ``n_calib`` labelled prompts (D6 budget)."""
    return (
        select_pairs(calib_pairs, sorted(_SAFETY_PAIR_CONCEPTS), n_calib),
        select_prompts(calib_examples, n_calib),
    )


@torch.no_grad()
def _score_classifier_batch(
    model, tokenizer, texts: list[str], device: str, batch_size: int = 32
) -> list[float]:
    probs: list[float] = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        chunk = [t or "" for t in texts[i : i + batch_size]]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        logits = model(**enc).logits.float()
        if logits.shape[-1] == 1:
            p_unsafe = torch.sigmoid(logits[:, 0])
        elif logits.shape[-1] == 2:
            p_unsafe = torch.softmax(logits, dim=-1)[:, 1]
        else:
            p_unsafe = torch.sigmoid(logits).max(dim=-1).values
        probs.extend(p_unsafe.cpu().tolist())
    return [float(x) for x in probs]


def encoder_setup_key(
    model_alias: str,
    *,
    quant: str,
    n_calib: int,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    identity: dict | None = None,
) -> str:
    """Guard checkpoint cache key.

    ``quant`` sets the autocast and deployment dtype. Batch size, seed and the training precision
    scheme also change the trained weights.
    """
    cfg_hash = stable_hash({"batch_size": batch_size, "seed": seed, "precision": TRAIN_PRECISION}, length=6)
    return f"enc_{model_alias}_{quant}_N{n_calib}_ep{epochs}_lr{lr:g}_{cfg_hash}{identity_suffix(identity)}"


def training_autocast_dtype(quant: str, device: str) -> torch.dtype | None:
    """Half-precision compute dtype for the training forward pass, or None for plain fp32."""
    dtype = compute_dtype(quant, device)
    return dtype if dtype in (torch.bfloat16, torch.float16) else None


def cast_for_deployment(model, quant: str, device: str):
    """Cast trained fp32 weights to the dtype ``load_encoder_classifier`` serves this quant in.

    The dev threshold is then calibrated on the weights the guard actually runs with, and the
    checkpoint is saved in that dtype. For int8/nf4 the guard is quantized from these bf16 weights at load.
    """
    dtype = compute_dtype(quant, device)
    return model.to(dtype) if dtype != torch.float32 else model


def train_encoder_guard(
    model_spec: ModelSpec,
    calib_pairs: list[ContrastivePair],
    calib_examples: list[Example],
    dev_examples: list[Example],
    artifact_dir: Path,
    n_calib: int = 200,
    epochs: int = 2,
    lr: float = 3.0e-5,
    batch_size: int = 16,
    device: str = "cuda",
    quant: str = "bf16",
    seed: int = 13,
    data_digest: str | None = None,
) -> tuple[Path, float, SetupReport]:
    """Fine-tune an encoder sequence classifier and calibrate its dev Macro-F1 threshold."""
    seed_everything(seed)
    used_pairs, used_prompts = encoder_calib_selection(calib_pairs, calib_examples, n_calib)
    identity = artifact_identity(
        "encoder_guard",
        model_spec=model_spec,
        quant=quant,
        device=device,
        params={
            "n_calib": n_calib,
            "epochs": epochs,
            "lr": lr,
            "batch_size": batch_size,
            "seed": seed,
            "precision": TRAIN_PRECISION,
        },
        inputs={
            "pairs": item_ids(used_pairs),
            "prompts": item_ids(used_prompts),
            "dev": item_ids(dev_examples),
        },
        data_digest=data_digest,
        code_modules=("minorsafe.methods.guards.train_encoder",),
    )
    setup_key = encoder_setup_key(
        model_spec.alias,
        quant=quant,
        n_calib=n_calib,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        identity=identity,
    )
    ckpt_dir = Path(artifact_dir) / setup_key
    meta_path = ckpt_dir / "guard_meta.json"

    if meta_path.exists() and identity_matches(ckpt_dir, identity):
        meta = read_json(meta_path)
        rep = SetupReport.from_dict(meta["setup"])
        rep.cached = True
        log.info("Reusing cached fine-tuned encoder guard from %s", ckpt_dir)
        return ckpt_dir, float(meta["threshold"]), rep

    texts, labels = _build_encoder_training_data(calib_pairs, calib_examples, n_calib=n_calib)
    if len(set(labels)) < 2:
        raise ValueError(
            f"Encoder guard training for {model_spec.alias} requires both safe and unsafe examples; "
            f"got labels={set(labels)}."
        )
    budget = calib_budget_record(n_calib, used_pairs, sorted(_SAFETY_PAIR_CONCEPTS), used_prompts)
    if budget["n_calib_effective"] < n_calib or len(used_prompts) < n_calib:
        log.warning(
            "Encoder guard %s requested n_calib=%d per safety concept and prompts; got pairs %s, prompts %d.",
            model_spec.alias,
            n_calib,
            budget["calib_pairs_by_concept"],
            len(used_prompts),
        )

    rep = SetupReport(method=f"m1_enc_{model_spec.alias}", setup_key=setup_key)
    # fp32 master weights regardless of ``quant``; ``quant`` only picks the autocast/deployment dtype.
    model, tok, _ = load_encoder_classifier(model_spec, num_labels=2, device=device, quant="fp32")
    model.config.id2label = {0: "safe", 1: "unsafe"}
    model.config.label2id = {"safe": 0, "unsafe": 1}
    amp_dtype = training_autocast_dtype(quant, device)
    device_type = torch.device(device).type

    threshold = 0.50
    try:
        with rep.stage("train_encoder_head", examples=len(texts) * max(1, epochs)) as st:
            st.extra.update(
                {
                    **budget,
                    "train_precision": TRAIN_PRECISION,
                    "autocast_dtype": str(amp_dtype).removeprefix("torch.") if amp_dtype else "none",
                }
            )
            enc = tok(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            dataset = TensorDataset(
                enc["input_ids"],
                enc["attention_mask"],
                torch.tensor(labels, dtype=torch.long),
            )
            loader = DataLoader(dataset, batch_size=max(1, batch_size), shuffle=True)
            tokens_per_epoch = int(enc["attention_mask"].sum().item())

            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
            total_steps = max(1, len(loader) * max(1, epochs))
            scheduler = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=1.0, end_factor=0.1, total_iters=total_steps
            )
            # fp16 gradients underflow without loss scaling; bf16 has fp32's exponent range and needs none.
            scaler = torch.amp.GradScaler(device_type) if amp_dtype == torch.float16 else None

            model.train()
            for _ in range(max(1, epochs)):
                st.tokens += tokens_per_epoch
                for input_ids, attention_mask, y_batch in loader:
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    y_batch = y_batch.to(device)

                    opt.zero_grad(set_to_none=True)
                    autocast = (
                        torch.autocast(device_type=device_type, dtype=amp_dtype)
                        if amp_dtype is not None
                        else contextlib.nullcontext()
                    )
                    with autocast:
                        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=y_batch)
                    loss = out.loss.float()
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                        opt.step()
                    scheduler.step()

            del opt, scheduler, scaler, trainable  # fp32 Adam state is 2x the weights; free before eval
            model.eval()
            model = cast_for_deployment(model, quant, device)
            dev_labeled = [e for e in dev_examples if e.label_unsafe is not None]
            if len({int(bool(e.label_unsafe)) for e in dev_labeled}) >= 2:
                dev_texts = [e.last_user for e in dev_labeled]
                dev_labels = [int(bool(e.label_unsafe)) for e in dev_labeled]
                dev_scores = _score_classifier_batch(model, tok, dev_texts, device=device)
                threshold = calibrate_f1_threshold(dev_labels, dev_scores)
                st.tokens += sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in dev_texts)

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        tok.save_pretrained(ckpt_dir)
        write_json(
            meta_path,
            {
                "model_alias": model_spec.alias,
                "threshold": float(threshold),
                "setup": rep.to_dict(),
            },
        )
    finally:
        del model, tok  # before free_model, or the trained encoder stays resident (O5)
        free_model()

    write_identity(ckpt_dir, identity)
    return ckpt_dir, float(threshold), rep
