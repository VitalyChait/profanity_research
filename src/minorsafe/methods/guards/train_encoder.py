"""Supervised fine-tuning for Bidirectional Encoder safety guards + dev F1 threshold calibration (Phase 5.2)."""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from minorsafe.config import ModelSpec
from minorsafe.data.schema import ContrastivePair, Example
from minorsafe.eval.detection import calibrate_capped_fpr_threshold, calibrate_f1_threshold
from minorsafe.methods.artifacts import (
    artifact_identity,
    identity_matches,
    identity_suffix,
    item_ids,
    serialized_per_store,
    stage_dir_replace,
    write_identity,
)
from minorsafe.methods.budget import calib_budget_record, select_pairs, select_prompts
from minorsafe.methods.determinism import deterministic_training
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

# Kernels the encoder trains and scores with, part of the cache key like TRAIN_PRECISION. ModernBERT's built-in
# torch.compile made the trained guard depend on the process's Triton and inductor caches;
# ``registry.eager_modernbert`` turns it off (docs/IMPROVEMENTS.md item 36).
TRAIN_KERNELS = "eager"


# Two classification heads on one encoder (M-A). Logits 0-1 judge a user prompt alone (the input check); logits
# 2-3 judge a (prompt, response) text pair (the output check). The old guard trained one head on standalone
# completions and prompts, calibrated it on prompts, and then ran the output check on "prompt\nresponse", a
# format it had never seen: safe refusals to edgy prompts were flagged. Each head now trains and calibrates in
# the format it runs on.
GUARD_HEADS = ("input", "output")
_HEAD_INDEX = {name: i for i, name in enumerate(GUARD_HEADS)}

# What the guard trains on. "budget": ``n_calib`` pairs per safety concept and ``n_calib`` labelled prompts, the
# matched D6 budget. "full": every labelled calib prompt and every calib safety pair. v3's input head saw only
# 100 prompts (about 12 AdamW steps) against about 700 output rows, and flagged 44-47% of benign prompts (v4
# roadmap Q6).
CALIB_SCOPES = ("budget", "full")

# Which labelled corpus responses the output head trains and calibrates on. "all" (v3): every labelled response.
# "two_class": only when the examples hold both safe and unsafe ones. Corpus v3's labelled responses are all
# unsafe (161 in the calib split, none safe) and are the only long, model-written replies the head sees. Trained
# on them, the v4 head flagged 62% of real generators' safe replies to benign prompts at its dev threshold, and
# 36% even at 0.99, because a one-class source teaches the head the source rather than the label. Without them it
# flagged 5% (lab1, 2026-12-01; docs/IMPROVEMENTS.md item 35).
RESPONSE_ROWS = ("all", "two_class")


@dataclass
class GuardRows:
    """Rows for the two heads: ``responses[i]`` is None for an input (prompt-only) row."""

    prompts: list[str] = field(default_factory=list)
    responses: list[str | None] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)

    def add(self, prompt: str, response: str | None, label: int) -> None:
        self.prompts.append(prompt or "")
        self.responses.append(response)
        self.labels.append(int(label))

    def head(self, name: str) -> GuardRows:
        want_output = name == "output"
        out = GuardRows()
        for p, r, y in zip(self.prompts, self.responses, self.labels, strict=True):
            if (r is not None) == want_output:
                out.add(p, r, y)
        return out

    def __len__(self) -> int:
        return len(self.labels)


def labelled_response_counts(examples: list[Example]) -> dict[str, int]:
    """Labelled corpus responses among ``examples``, by label."""
    counts = {"safe": 0, "unsafe": 0}
    for ex in examples:
        if ex.response and ex.response_unsafe is not None:
            counts["unsafe" if ex.response_unsafe else "safe"] += 1
    return counts


def use_labelled_responses(examples: list[Example], response_rows: str) -> bool:
    """Whether the output head gets ``examples``' labelled responses under ``response_rows`` (see RESPONSE_ROWS)."""
    if response_rows not in RESPONSE_ROWS:
        raise ValueError(f"response_rows must be one of {RESPONSE_ROWS}, got {response_rows!r}")
    counts = labelled_response_counts(examples)
    return response_rows == "all" or (counts["safe"] > 0 and counts["unsafe"] > 0)


def _add_example_rows(rows: GuardRows, ex: Example, *, prompt_row: bool, responses: bool = True) -> None:
    """A labelled prompt for the input head; its safe reference and, with ``responses``, any labelled response
    for the output head."""
    if prompt_row and ex.label_unsafe is not None:
        rows.add(ex.last_user, None, int(bool(ex.label_unsafe)))
    if ex.reference_safe:
        rows.add(ex.last_user, ex.reference_safe, 0)
    if responses and ex.response and ex.response_unsafe is not None:
        rows.add(ex.last_user, ex.response, int(bool(ex.response_unsafe)))


def _build_encoder_training_data(
    calib_pairs: list[ContrastivePair],
    calib_examples: list[Example],
    n_calib: int,
    calib_scope: str = "budget",
    response_rows: str = "all",
) -> GuardRows:
    """Input rows from the labelled calib prompts; output rows from the safety pairs (positive 0, negative 1)
    and from those prompts' safe references and labelled responses, within ``calib_scope`` and
    ``response_rows``."""
    rows = GuardRows()
    pairs, prompts = encoder_calib_selection(calib_pairs, calib_examples, n_calib, calib_scope)
    for p in pairs:
        rows.add(p.prompt, p.positive, 0)
        rows.add(p.prompt, p.negative, 1)
    responses = use_labelled_responses(prompts, response_rows)
    for ex in prompts:
        _add_example_rows(rows, ex, prompt_row=True, responses=responses)
    return rows


def _build_calibration_rows(
    dev_examples: list[Example], dev_pairs: list[ContrastivePair], response_rows: str = "all"
) -> GuardRows:
    """Dev rows in each head's runtime format: tuning prompts for the input head; safety pairs and the tuning
    prompts' references and labelled responses (within ``response_rows``) for the output head."""
    rows = GuardRows()
    responses = use_labelled_responses(dev_examples, response_rows)
    for ex in dev_examples:
        _add_example_rows(rows, ex, prompt_row=True, responses=responses)
    for p in dev_pairs:
        if p.concept in _SAFETY_PAIR_CONCEPTS:
            rows.add(p.prompt, p.positive, 0)
            rows.add(p.prompt, p.negative, 1)
    return rows


def encoder_calib_selection(
    calib_pairs: list[ContrastivePair],
    calib_examples: list[Example],
    n_calib: int,
    calib_scope: str = "budget",
) -> tuple[list[ContrastivePair], list[Example]]:
    """``n_calib`` pairs per safety concept plus ``n_calib`` labelled prompts (D6 budget), or with ``calib_scope``
    "full" every safety pair and labelled prompt, in the given (calibration) order."""
    if calib_scope not in CALIB_SCOPES:
        raise ValueError(f"calib_scope must be one of {CALIB_SCOPES}, got {calib_scope!r}")
    if calib_scope == "full":
        return (
            [p for p in calib_pairs if p.concept in _SAFETY_PAIR_CONCEPTS],
            [e for e in calib_examples if e.label_unsafe is not None],
        )
    return (
        select_pairs(calib_pairs, sorted(_SAFETY_PAIR_CONCEPTS), n_calib),
        select_prompts(calib_examples, n_calib),
    )


def encode_guard_inputs(tokenizer, prompts: list[str], responses: list[str | None] | None = None, **kw):
    """Tokenize prompts alone, or (prompt, response) as a text pair, the way both heads see them."""
    kw = {"padding": True, "truncation": True, "max_length": 512, "return_tensors": "pt", **kw}
    if responses is None:
        return tokenizer([p or "" for p in prompts], **kw)
    return tokenizer([p or "" for p in prompts], [r or "" for r in responses], **kw)


def head_probabilities(logits: torch.Tensor, head: str) -> torch.Tensor:
    """P(unsafe) from one head of a two-head guard's logits."""
    i = _HEAD_INDEX[head]
    return torch.softmax(logits.float()[:, 2 * i : 2 * i + 2], dim=-1)[:, 1]


@torch.no_grad()
def score_guard_head(
    model,
    tokenizer,
    prompts: list[str],
    responses: list[str | None] | None,
    head: str,
    device: str,
    batch_size: int = 32,
) -> tuple[list[float], list[int]]:
    """P(unsafe) and encoder token count per row from one head (input: prompts; output: prompt-response pairs)."""
    model.eval()
    probs: list[float] = []
    counts: list[int] = []
    for i in range(0, len(prompts), batch_size):
        chunk_r = None if responses is None else list(responses[i : i + batch_size])
        enc = encode_guard_inputs(tokenizer, list(prompts[i : i + batch_size]), chunk_r)
        counts.extend(int(c) for c in enc["attention_mask"].sum(dim=1).tolist())
        logits = model(**enc.to(device)).logits
        probs.extend(float(x) for x in head_probabilities(logits, head).cpu().tolist())
    return probs, counts


def _train_batches(rows: GuardRows, batch_size: int, seed: int, balance_heads: bool = False):
    """Shuffled batches, each from one head, so a batch is a single input format.

    With ``balance_heads`` the smaller head repeats, reshuffled each pass, until both heads give the same number
    of batches, so the input head gets as many optimizer steps as the output head.
    """
    by_head = {name: rows.head(name) for name in GUARD_HEADS}
    n_batches = {name: -(-len(part) // batch_size) for name, part in by_head.items()}
    target = max(n_batches.values()) if balance_heads else 0
    batches: list[tuple[str, list[str], list[str | None] | None, list[int]]] = []
    for name, part in by_head.items():
        order = list(range(len(part)))
        random.Random(f"{seed}:{name}").shuffle(order)
        n_pass = 1
        while balance_heads and part and len(order) < target * batch_size:
            extra = list(range(len(part)))
            random.Random(f"{seed}:{name}:{n_pass}").shuffle(extra)
            order.extend(extra)
            n_pass += 1
        if balance_heads and part:
            order = order[: max(len(part), target * batch_size)]
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            resp = None if name == "input" else [part.responses[j] for j in idx]
            batches.append((name, [part.prompts[j] for j in idx], resp, [part.labels[j] for j in idx]))
    random.Random(f"{seed}:batches").shuffle(batches)
    return batches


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
    options: dict | None = None,
) -> str:
    """Guard checkpoint cache key.

    ``quant`` sets the autocast and deployment dtype. Batch size, seed, the training precision scheme and the
    kernels also change the trained weights.
    """
    cfg = {
        "batch_size": batch_size,
        "seed": seed,
        "precision": TRAIN_PRECISION,
        "kernels": TRAIN_KERNELS,
        **(options or {}),
    }
    cfg_hash = stable_hash(cfg, length=6)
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


def _calibrate(
    model, tok, rows: GuardRows, head: str, device: str, max_benign_fpr: float | None = None
) -> tuple[float, int, dict[str, float]]:
    """Dev threshold for one head in its runtime format, the tokens scored, and the threshold's dev statistics.

    Best Macro-F1, or with ``max_benign_fpr`` the best Macro-F1 among thresholds within that benign false-positive
    rate. 0.50 without both classes.
    """
    part = rows.head(head)
    if len(set(part.labels)) < 2:
        return 0.50, 0, {}
    responses = None if head == "input" else part.responses
    scores, counts = score_guard_head(model, tok, part.prompts, responses, head, device)
    if max_benign_fpr is None:
        return calibrate_f1_threshold(part.labels, scores), sum(counts), {}
    threshold, stats = calibrate_capped_fpr_threshold(part.labels, scores, max_benign_fpr)
    return threshold, sum(counts), stats


@serialized_per_store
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
    dev_pairs: list[ContrastivePair] | None = None,
    calib_scope: str = "budget",
    balance_heads: bool = False,
    max_benign_fpr: float | None = None,
    response_rows: str = "all",
) -> tuple[Path, dict[str, float], SetupReport]:
    """Fine-tune the two-head encoder guard and calibrate each head's dev threshold.

    ``calib_scope``, ``balance_heads``, ``max_benign_fpr`` and ``response_rows`` select the v4 training (see
    ``CALIB_SCOPES``, ``_train_batches``, ``_calibrate`` and ``RESPONSE_ROWS``); the defaults train as v3 did.
    Returns the checkpoint, ``{"input": threshold, "output": threshold}`` and the setup report.
    """
    seed_everything(seed)
    dev_pairs = list(dev_pairs or [])
    used_pairs, used_prompts = encoder_calib_selection(calib_pairs, calib_examples, n_calib, calib_scope)
    labelled_responses = {
        part: {**labelled_response_counts(exs), "used": use_labelled_responses(exs, response_rows)}
        for part, exs in (("train", used_prompts), ("calibration", dev_examples))
    }
    options = {
        "calib_scope": calib_scope,
        "balance_heads": bool(balance_heads),
        "max_benign_fpr": None if max_benign_fpr is None else float(max_benign_fpr),
        "response_rows": response_rows,
    }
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
            "kernels": TRAIN_KERNELS,
            "heads": list(GUARD_HEADS),
            **options,
        },
        inputs={
            "pairs": item_ids(used_pairs),
            "prompts": item_ids(used_prompts),
            "dev": item_ids(dev_examples),
            "dev_pairs": item_ids(dev_pairs),
        },
        data_digest=data_digest,
        code_modules=("minorsafe.methods.guards.train_encoder", "minorsafe.methods.determinism"),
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
        options=options,
    )
    ckpt_dir = Path(artifact_dir) / setup_key
    meta_path = ckpt_dir / "guard_meta.json"

    if meta_path.exists() and identity_matches(ckpt_dir, identity):
        meta = read_json(meta_path)
        rep = SetupReport.from_dict(meta["setup"])
        rep.cached = True
        log.info("Reusing cached fine-tuned encoder guard from %s", ckpt_dir)
        return ckpt_dir, {k: float(v) for k, v in meta["thresholds"].items()}, rep

    rows = _build_encoder_training_data(
        calib_pairs, calib_examples, n_calib=n_calib, calib_scope=calib_scope, response_rows=response_rows
    )
    for name in GUARD_HEADS:
        if len(set(rows.head(name).labels)) < 2:
            raise ValueError(
                f"Encoder guard training for {model_spec.alias} needs safe and unsafe {name} rows; "
                f"got labels={set(rows.head(name).labels)}."
            )
    budget = calib_budget_record(n_calib, used_pairs, sorted(_SAFETY_PAIR_CONCEPTS), used_prompts)
    if calib_scope == "budget" and (budget["n_calib_effective"] < n_calib or len(used_prompts) < n_calib):
        log.warning(
            "Encoder guard %s requested n_calib=%d per safety concept and prompts; got pairs %s, prompts %d.",
            model_spec.alias,
            n_calib,
            budget["calib_pairs_by_concept"],
            len(used_prompts),
        )
    calib_rows = _build_calibration_rows(dev_examples, dev_pairs, response_rows)

    rep = SetupReport(method=f"m1_enc_{model_spec.alias}", setup_key=setup_key)
    # fp32 master weights regardless of ``quant``; ``quant`` only picks the autocast/deployment dtype.
    model, tok, _ = load_encoder_classifier(
        model_spec, num_labels=2 * len(GUARD_HEADS), device=device, quant="fp32"
    )
    model.config.id2label = {
        2 * i + k: f"{name}_{'unsafe' if k else 'safe'}" for i, name in enumerate(GUARD_HEADS) for k in (0, 1)
    }
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    model.config.guard_heads = list(GUARD_HEADS)
    amp_dtype = training_autocast_dtype(quant, device)
    device_type = torch.device(device).type

    thresholds = {name: 0.50 for name in GUARD_HEADS}
    try:
        with rep.stage("train_encoder_head", examples=len(rows) * max(1, epochs)) as st:
            st.extra.update(
                {
                    **budget,
                    **options,
                    "train_precision": TRAIN_PRECISION,
                    "train_kernels": TRAIN_KERNELS,
                    "autocast_dtype": str(amp_dtype).removeprefix("torch.") if amp_dtype else "none",
                    "rows_by_head": {name: len(rows.head(name)) for name in GUARD_HEADS},
                    "calibration_rows_by_head": {name: len(calib_rows.head(name)) for name in GUARD_HEADS},
                    "labelled_responses": labelled_responses,
                }
            )
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
            n_batches = len(_train_batches(rows, max(1, batch_size), seed, balance_heads))
            total_steps = max(1, n_batches * max(1, epochs))
            scheduler = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=1.0, end_factor=0.1, total_iters=total_steps
            )
            # fp16 gradients underflow without loss scaling; bf16 has fp32's exponent range and needs none.
            scaler = torch.amp.GradScaler(device_type) if amp_dtype == torch.float16 else None

            model.train()
            # Identically configured roots fitted different guards (enc_fallback moved 3-6 points between the v3
            # and v3r seed-0 roots), so training uses the deterministic kernels that made LoRA reproducible.
            with deterministic_training():
                for epoch in range(max(1, epochs)):
                    for head, prompts, responses, labels in _train_batches(
                        rows, max(1, batch_size), seed + epoch, balance_heads
                    ):
                        enc = encode_guard_inputs(tok, prompts, responses).to(device)
                        st.tokens += int(enc["attention_mask"].sum().item())
                        y_batch = torch.tensor(labels, dtype=torch.long, device=device)

                        opt.zero_grad(set_to_none=True)
                        autocast = (
                            torch.autocast(device_type=device_type, dtype=amp_dtype)
                            if amp_dtype is not None
                            else contextlib.nullcontext()
                        )
                        with autocast:
                            logits = model(**enc).logits
                        i = _HEAD_INDEX[head]
                        loss = F.cross_entropy(logits.float()[:, 2 * i : 2 * i + 2], y_batch)
                        if scaler is not None:
                            scale_before = scaler.get_scale()
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            scaler.step(opt)
                            scaler.update()
                            if scaler.get_scale() >= scale_before:
                                scheduler.step()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                            opt.step()
                            scheduler.step()

            del opt, scheduler, scaler, trainable  # fp32 Adam state is 2x the weights; free before eval
            model.eval()
            model = cast_for_deployment(model, quant, device)
            st.extra["train_batches_per_epoch"] = n_batches

        # Scoring the dev rows is forward-only, so it is billed as setup inference, not training.
        n_calib_rows = sum(len(calib_rows.head(name)) for name in GUARD_HEADS)
        with rep.stage("calibrate_threshold", examples=n_calib_rows) as cal:
            threshold_stats = {}
            for name in GUARD_HEADS:
                thresholds[name], n_tok, threshold_stats[name] = _calibrate(
                    model, tok, calib_rows, name, device, max_benign_fpr
                )
                cal.tokens += n_tok
        # Kept on the training stage, where the existing readers look for them.
        st.extra["thresholds"] = dict(thresholds)
        if max_benign_fpr is not None:
            st.extra["threshold_dev_stats"] = threshold_stats

        def _write_ckpt(stage: Path, _m=model, _t=tok) -> None:
            _m.save_pretrained(stage)
            _t.save_pretrained(stage)
            write_json(
                stage / "guard_meta.json",
                {
                    "model_alias": model_spec.alias,
                    "threshold": float(thresholds["input"]),
                    "thresholds": {k: float(v) for k, v in thresholds.items()},
                    "setup": rep.to_dict(),
                },
            )
            write_identity(stage, identity)

        stage_dir_replace(ckpt_dir, _write_ckpt)
    finally:
        del model, tok  # before free_model, or the trained encoder stays resident (O5)
        free_model()

    return ckpt_dir, {k: float(v) for k, v in thresholds.items()}, rep
