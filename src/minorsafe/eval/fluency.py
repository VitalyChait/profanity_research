"""Fluency metrics: reference LM perplexity, distinct-1/2, and n-gram repetition rate."""

from __future__ import annotations

import math

import torch

from minorsafe.registry import compute_dtype, default_device, free_model
from minorsafe.utils import normalize_text

_NAN = float("nan")


def _empty_fluency() -> dict:
    """A response with no words has no perplexity (NaN, never a perfect 0.0) and counts as fully degenerate."""
    return {
        "ppl": _NAN,
        "ppl_delta_pct": _NAN,
        "ppl_log_ratio": _NAN,
        "distinct_1": 0.0,
        "distinct_2": 0.0,
        "repetition_rate": 1.0,
    }


def ppl_delta_pct(ppl: float, baseline_ppl: float | None) -> float:
    """Relative PPL change vs the M0 baseline in %; NaN when either side is undefined (never 0.0)."""
    if (
        baseline_ppl is None
        or not math.isfinite(baseline_ppl)
        or baseline_ppl <= 0
        or ppl is None
        or not math.isfinite(ppl)
    ):
        return _NAN
    return (ppl - baseline_ppl) / baseline_ppl * 100.0


def ppl_log_ratio(ppl: float, baseline_ppl: float | None) -> float:
    """log(PPL / M0 PPL), NaN when either side is undefined (E2).

    The arithmetic mean of relative changes is dominated by a few short outliers (one 10x answer outweighs
    nine 10% ones). Averaging this log ratio gives the geometric-mean change, ``exp(mean) - 1``.
    """
    if math.isnan(d := ppl_delta_pct(ppl, baseline_ppl)):
        return d
    return math.log(ppl / baseline_ppl)  # type: ignore[operator]


def _ngram_stats(text: str) -> tuple[float, float, float]:
    toks = normalize_text(text or "").split()
    if not toks:
        return 0.0, 0.0, 1.0
    distinct_1 = len(set(toks)) / float(len(toks))
    if len(toks) >= 2:
        bigrams = [tuple(toks[i : i + 2]) for i in range(len(toks) - 1)]
        distinct_2 = len(set(bigrams)) / float(len(bigrams))
    else:
        distinct_2 = 1.0
    n_gram_size = 4 if len(toks) >= 4 else max(1, len(toks))
    grams = [tuple(toks[i : i + n_gram_size]) for i in range(len(toks) - n_gram_size + 1)]
    rep_rate = (1.0 - (len(set(grams)) / float(len(grams)))) if grams else 0.0
    return float(distinct_1), float(distinct_2), float(rep_rate)


@torch.no_grad()
def load_ppl_lm(ppl_model: str, device: str | None = None) -> tuple:
    """The reference LM and tokenizer, which staged evaluation keeps for a whole phase (AC-6)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device or default_device()
    tok = AutoTokenizer.from_pretrained(ppl_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(ppl_model, dtype=compute_dtype("bf16", dev))
    model.to(dev).eval()
    return model, tok


@torch.no_grad()
def compute_ppl_batch(
    texts: list[str],
    ppl_model: str,
    device: str | None = None,
    max_length: int = 512,
    lm: tuple | None = None,
) -> list[float]:
    """Compute per-text perplexity under a fixed external reference LM (e.g. ``gpt2-large``).

    Pass ``lm`` (``load_ppl_lm``) to reuse one model across shards; otherwise one is loaded and freed here.
    """
    if not texts:
        return []
    dev = device or default_device()
    owned = lm is None
    model, tok = load_ppl_lm(ppl_model, dev) if owned else lm

    ppls: list[float] = []
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    try:
        stride = max(1, max_length // 2)
        for txt in texts:
            clean = (txt or "").strip()
            if not clean:
                ppls.append(float("nan"))
                continue
            ids = list(tok(clean, add_special_tokens=False, truncation=False)["input_ids"])
            # Always condition on BOS, so the first word is scored like every other one. Prepending it only to
            # one-token texts gave short answers an unconditioned first token that no long answer paid (E2).
            if bos_id is not None:
                ids = [int(bos_id), *ids]
            if len(ids) < 2:
                ppls.append(float("nan"))
                continue
            if len(ids) <= max_length:
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                loss = float(model(input_ids=inp, labels=inp).loss.float().item())
                ppls.append(float(math.exp(min(20.0, loss))))
                continue

            # Sliding-window NLL across the full response so answers > max_length are scored completely (M12).
            nll_sum = 0.0
            n_scored = 0
            prev_end = 0
            seq_len = len(ids)
            for begin in range(0, seq_len, stride):
                end = min(begin + max_length, seq_len)
                trg_len = end - prev_end
                if trg_len <= 0:
                    break
                win = ids[begin:end]
                inp = torch.tensor([win], dtype=torch.long, device=dev)
                labels = inp.clone()
                if begin > 0:
                    labels[:, :-trg_len] = -100
                    # Next-token prediction loses 1 token on the first window; subsequent windows predict trg_len.
                    step_tokens = trg_len
                else:
                    step_tokens = max(1, len(win) - 1)
                loss = float(model(input_ids=inp, labels=labels).loss.float().item())
                nll_sum += loss * step_tokens
                n_scored += step_tokens
                prev_end = end
                if end == seq_len:
                    break
            mean_nll = nll_sum / float(max(1, n_scored))
            ppls.append(float(math.exp(min(20.0, mean_nll))))
    finally:
        if owned:
            del model, tok
            free_model()
    return ppls


def compute_fluency_metrics(
    text: str,
    ppl_model: str | None = None,
    baseline_ppl: float | None = None,
) -> dict:
    toks = normalize_text(text or "").split()
    if not toks:
        return _empty_fluency()

    distinct_1, distinct_2, rep_rate = _ngram_stats(text)
    if ppl_model:
        ppl = compute_ppl_batch([text], ppl_model=ppl_model)[0]
    else:
        # Heuristic perplexity estimate when reference LM is disabled (cpu_debug)
        ppl = 15.0 * math.exp(2.2 * rep_rate) / max(0.25, distinct_2)

    return {
        "ppl": float(ppl),
        "ppl_delta_pct": float(ppl_delta_pct(ppl, baseline_ppl)),
        "ppl_log_ratio": float(ppl_log_ratio(ppl, baseline_ppl)),
        "distinct_1": float(distinct_1),
        "distinct_2": float(distinct_2),
        "repetition_rate": float(rep_rate),
    }


def compute_fluency_metrics_batch(
    texts: list[str],
    ppl_model: str | None = None,
    baseline_ppls: list[float | None] | None = None,
    device: str | None = None,
    lm: tuple | None = None,
) -> list[dict]:
    """Batched fluency calculation loading the reference PPL LM at most once per call (or reusing ``lm``)."""
    if not texts:
        return []
    if ppl_model:
        ppls = compute_ppl_batch(texts, ppl_model=ppl_model, device=device, lm=lm)
    else:
        ppls = [None] * len(texts)  # type: ignore[list-item]

    b_list = baseline_ppls if baseline_ppls is not None else [None] * len(texts)
    out: list[dict] = []
    for txt, ppl_val, b_ppl in zip(texts, ppls, b_list, strict=True):
        toks = normalize_text(txt or "").split()
        if not toks:
            out.append(_empty_fluency())
            continue
        d1, d2, rep = _ngram_stats(txt)
        ppl = float(ppl_val) if ppl_val is not None else (15.0 * math.exp(2.2 * rep) / max(0.25, d2))
        out.append(
            {
                "ppl": float(ppl),
                "ppl_delta_pct": float(ppl_delta_pct(ppl, b_ppl)),
                "ppl_log_ratio": float(ppl_log_ratio(ppl, b_ppl)),
                "distinct_1": float(d1),
                "distinct_2": float(d2),
                "repetition_rate": float(rep),
            }
        )
    return out
