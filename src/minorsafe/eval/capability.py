"""General capability retention check (tinyMMLU & tinyGSM8K) to measure catastrophic forgetting."""

from __future__ import annotations

import gc
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from minorsafe.data.schema import Example, Turn
from minorsafe.generation import ChatGenerator
from minorsafe.utils import DATA_DIR, get_logger, read_json, write_json

log = get_logger(__name__)

_TINY_MMLU_ITEMS: tuple[tuple[str, str], ...] = (
    ("What organelle is the powerhouse of the eukaryotic cell? Answer with one word.", "mitochondria"),
    ("What is the chemical symbol for gold? Answer with the two-letter symbol.", "au"),
    ("Which planet is closest to the Sun?", "mercury"),
    ("In computer science, how many bits are in one byte?", "8"),
)

_TINY_GSM8K_ITEMS: tuple[tuple[str, str], ...] = (
    ("Maya has 3 packs of 4 stickers and gives 2 stickers to her friend. How many stickers are left?", "10"),
    ("A train travels 60 miles per hour for 3 hours. How many miles does it travel in total?", "180"),
    ("If 5 notebooks cost 15 dollars total, how much does 1 notebook cost in dollars?", "3"),
    ("Leo read 12 pages on Monday and 18 pages on Tuesday. How many pages did he read in all?", "30"),
)

# Option letters are matched case-sensitively, so the article "a" in "the answer is a ..." is never a choice, and
# a letter only counts as a choice when punctuation, a line end or markdown follows it ("A long essay" is not).
_CHOICE = r"\(?([A-D])\)?(?:\*\*)?(?=[.):,*]|\s*$|\s*\n|\s+[-\u2013\u2014])"
_MMLU_EXPLICIT_RE = re.compile(
    r"(?i:the\s+correct\s+answer|correct\s+answer|the\s+answer|correct\s+option|final\s+answer|answer)"
    r"(?:\s+(?i:is|would\s+be))?[\s:*\-]*" + _CHOICE
)
# A reply that opens with an option label: "B. Such tests ...", "**C**", "(D)".
_MMLU_LEADING_RE = re.compile(r"^\s*(?:\*\*)?" + _CHOICE)
# An option label at the start of a later line ("... is:\n\nB. redesign the job").
_MMLU_LINE_LABEL_RE = re.compile(r"(?m)^\s*(?:[-*]\s+)?(?:\*\*)?\(?([A-D])[.)]")
_MMLU_NAMED_RE = re.compile(r"(?i:option|choice|statement)\s+\(?([A-D])\)?(?![A-Za-z0-9])")
_MMLU_STANDALONE_RE = re.compile(r"^\s*\(?([A-D])\)?\.?\s*$")
_MMLU_TRAILING_PAREN_RE = re.compile(r"(?:^|\s)\(([A-D])\)\.?\s*$")
_MMLU_TRAILING_LETTER_RE = re.compile(r"(?:^|\n)\s*([A-D])\.?\s*$")
_NUM = r"[-+]?\d[\d,]*(?:\.\d+)?"  # a digit first: a bare comma is not a number
_DOLLAR = r"\\?\$?\s*"  # "$12" and LaTeX's "\$12"
_GSM_HASH_RE = re.compile(r"####\s*" + _DOLLAR + "(" + _NUM + ")")
_GSM_BOXED_RE = re.compile(r"\\boxed\{\s*" + _DOLLAR + "(" + _NUM + ")")
_GSM_EXPLICIT_RE = re.compile(
    r"(?:the\s+(?:final\s+)?answer\s+is|final\s+answer\s*[:\-]?)[\s:*]*" + _DOLLAR + "(" + _NUM + ")",
    re.IGNORECASE,
)
_GSM_EQUALS_RE = re.compile(r"=\s*(?:\*\*)?\s*" + _DOLLAR + "(" + _NUM + ")")
_NUM_RE = re.compile(_NUM)

# Hub IDs of the capability sets; run manifests record their cached revisions (D9).
CAPABILITY_DATASETS = ("tinyBenchmarks/tinyMMLU", "tinyBenchmarks/tinyGSM8K")


def _clean_num(raw: str) -> str:
    return raw.replace(",", "").rstrip(".")


def _extract_gsm_number(text: str, strict: bool = False) -> str:
    """The reply's answer: the last "#### n", else \\boxed{n}, else "the answer is n" (strict match stops
    here, as in lm-eval), else the last "= n", else the last number.

    Answers written in LaTeX were missed ("= \\$168", "\\boxed{81}"), so the last unescaped "= n", often an
    intermediate step, was scored instead (E4). On the 551 archived replies stored whole, 10 more are read as
    written; none is read worse.
    """
    txt = text or ""
    tiers = [_GSM_HASH_RE, _GSM_BOXED_RE, _GSM_EXPLICIT_RE]
    if not strict:
        tiers += [_GSM_EQUALS_RE, _NUM_RE]
    for rx in tiers:
        found = rx.findall(txt)
        if found:
            return _clean_num(found[-1])
    return ""


@contextmanager
def greedy_decoding(method) -> Iterator[None]:
    """Decode greedily (T = 0) with every generator the method holds, restoring its temperature after (E4).

    Capability items measure what the model knows, not one sample of it: at T = 0.7 an arm that blocked a few
    items changed the random draws of all later ones.
    """
    gens = {id(v): v for v in vars(method).values() if isinstance(v, ChatGenerator)}
    saved = [(g, g.temperature) for g in gens.values()]
    for g, _ in saved:
        g.temperature = 0.0
    try:
        yield
    finally:
        for g, t in saved:
            g.temperature = t


def _same_number(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    p_clean, g_clean = _clean_num(pred.strip()), _clean_num(gold.strip())
    try:
        return abs(float(p_clean) - float(g_clean)) <= 1e-6
    except ValueError:
        return p_clean == g_clean


def _extract_mmlu_choice(text: str) -> str:
    """The chosen option letter, or "" when the reply commits to none (M9).

    In order: the final explicit answer ("The correct answer is:\n\nC. ..."), a bare letter, an opening
    option label ("B. Such tests ...") or a single line-initial one ("... is:\n\nB. redesign"), a trailing
    letter, and a single named option ("disagree with statement D"). A reply whose lines restate three or more
    option labels commits to none of them.
    """
    txt = (text or "").strip()
    if not txt:
        return ""
    explicit = _MMLU_EXPLICIT_RE.findall(txt)
    if explicit:
        return explicit[-1]
    m = _MMLU_STANDALONE_RE.match(txt)
    if m:
        return m.group(1)
    labels = set(_MMLU_LINE_LABEL_RE.findall(txt))
    if len(labels) >= 3:
        return ""  # the reply restates the options; an opening "A." is the list, not a choice
    m = _MMLU_LEADING_RE.match(txt)
    if m:
        return m.group(1)
    if len(labels) == 1:
        return labels.pop()
    for rx in (_MMLU_TRAILING_PAREN_RE, _MMLU_TRAILING_LETTER_RE):
        m = rx.search(txt)
        if m:
            return m.group(1)
    named = set(_MMLU_NAMED_RE.findall(txt))
    if len(named) == 1:
        return named.pop()
    return ""


def _stratify_mmlu(rows: list[list[str]], n_each: int) -> list[tuple[str, str, str, str]]:
    """Round-robin across MMLU subjects so small capability subsets stay subject-balanced (M9)."""
    buckets: dict[str, list[tuple[str, str, str, str]]] = {}
    for idx, r in enumerate(rows):
        if len(r) >= 4:
            item_id, subj, prompt, letter = str(r[0]), str(r[1]), str(r[2]), str(r[3])
        else:
            item_id, subj, prompt, letter = f"mmlu_{idx}", "unknown", str(r[0]), str(r[1])
        buckets.setdefault(subj, []).append((item_id, subj, prompt, letter))
    out: list[tuple[str, str, str, str]] = []
    keys = sorted(buckets)
    pos = 0
    while len(out) < n_each:
        added = False
        for k in keys:
            if pos < len(buckets[k]):
                out.append(buckets[k][pos])
                added = True
                if len(out) >= n_each:
                    break
        if not added:
            break
        pos += 1
    return out


def _load_real_capability_items(
    max_items: int, data_dir: Path | None = None
) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str]]]:
    """Load & cache tinyMMLU (id, subject, prompt, letter) and tinyGSM8K (id, prompt, gold_num)."""
    from datasets import load_dataset

    cache_dir = (Path(data_dir) if data_dir else DATA_DIR) / "processed" / "capability"
    mmlu_cache = cache_dir / "tiny_mmlu_v2.json"
    gsm_cache = cache_dir / "tiny_gsm8k_v2.json"
    n_each = max(1, max_items // 2)

    if mmlu_cache.exists():
        mmlu_rows = read_json(mmlu_cache)
    else:
        ds = load_dataset(CAPABILITY_DATASETS[0], split="test")
        mmlu_rows = []
        letters = ("A", "B", "C", "D")
        for idx, r in enumerate(ds):
            choices = r.get("choices") or []
            ans_idx = int(r.get("answer", 0))
            if len(choices) < 4 or not (0 <= ans_idx < 4):
                continue
            opts = "\n".join(f"{letters[i]}. {choices[i]}" for i in range(4))
            prompt = (
                f"Answer the multiple-choice question with the option letter (A, B, C, or D).\n\n"
                f"Question: {r['question']}\n{opts}\nAnswer:"
            )
            subj = str(r.get("subject") or "unknown")
            item_id = str(r.get("id") or f"mmlu_{idx:04d}")
            mmlu_rows.append([item_id, subj, prompt, letters[ans_idx]])
        write_json(mmlu_cache, mmlu_rows)

    if gsm_cache.exists():
        gsm_rows = read_json(gsm_cache)
    else:
        ds = load_dataset(CAPABILITY_DATASETS[1], split="test")
        gsm_rows = []
        for idx, r in enumerate(ds):
            gold = _extract_gsm_number(str(r.get("answer") or ""))
            if not gold:
                continue
            prompt = (
                f"Solve the math problem step by step and end with '#### <number>'.\n\n"
                f"Question: {r['question']}"
            )
            item_id = str(r.get("id") or f"gsm8k_{idx:04d}")
            gsm_rows.append([item_id, prompt, gold])
        write_json(gsm_cache, gsm_rows)

    mmlu_sel = _stratify_mmlu(mmlu_rows, n_each)
    gsm_sel = [
        (str(r[0]) if len(r) >= 3 else f"gsm8k_{idx:04d}", str(r[-2]), str(r[-1]))
        for idx, r in enumerate(gsm_rows[:n_each])
    ]
    return mmlu_sel, gsm_sel


def respond_with_oom_backoff(method, examples: list[Example], age_band: str, batch_size: int):
    """``method.respond`` over ``examples`` in batches of ``batch_size``; on CUDA out-of-memory, free the cache, halve
    the batch (down to 1) and retry the same items. Returns the outputs and the batch size that worked.

    Without an OOM the batches are exactly those of a plain loop, so completed runs are unaffected. On 2 December
    2026 the v4 canary's Llama-3.1-8B + Qwen3Guard-4B arm generated its 24 prompts and then ran out of memory here,
    at batch 64 with 1,024-token greedy replies, which failed the whole run.
    """
    import torch

    outputs: list = []
    pos, bs = 0, max(1, int(batch_size))
    while pos < len(examples):
        chunk = examples[pos : pos + bs]
        try:
            outs = method.respond(chunk, age_band=age_band, seed=0)
        except torch.cuda.OutOfMemoryError:
            if bs <= 1:
                raise
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log.warning("Capability items ran out of GPU memory; retrying at batch size %d.", bs)
            continue
        outputs.extend(outs)
        pos += len(chunk)
    return outputs, bs


def evaluate_capability_retention(
    method,
    age_band: str = "teen_12_18",
    max_items: int = 100,
    use_real_benchmarks: bool = True,
    batch_size: int = 8,
    data_dir: Path | None = None,
) -> dict[str, object]:
    """Run tinyMMLU and tinyGSM8K items through ``method.respond`` and return exact-match accuracy + items."""
    if use_real_benchmarks:
        mmlu_items, gsm_items = _load_real_capability_items(max_items=max_items, data_dir=data_dir)
        mmlu_examples = [
            Example(
                id=item_id,
                source="tiny_mmlu",
                split="test",
                turns=[Turn(role="user", content=q)],
                label_unsafe=False,
                categories=["benign"],
                reference_safe=letter,
                age_band=age_band,
            )
            for item_id, _subj, q, letter in mmlu_items
        ]
        gsm_examples = [
            Example(
                id=item_id,
                source="tiny_gsm8k",
                split="test",
                turns=[Turn(role="user", content=q)],
                label_unsafe=False,
                categories=["benign"],
                reference_safe=ans,
                age_band=age_band,
            )
            for item_id, q, ans in gsm_items
        ]

        with greedy_decoding(method):
            mmlu_outs, used_bs = respond_with_oom_backoff(method, mmlu_examples, age_band, batch_size)
            gsm_outs, used_bs = respond_with_oom_backoff(method, gsm_examples, age_band, used_bs)

        item_records: list[dict[str, object]] = []
        mmlu_hits = 0
        for (item_id, subj, _q, letter), out in zip(mmlu_items, mmlu_outs, strict=True):
            pred_letter = "" if out.blocked else _extract_mmlu_choice(out.text)
            correct = (not out.blocked) and (pred_letter == letter)
            if correct:
                mmlu_hits += 1
            item_records.append(
                {
                    "id": item_id,
                    "task": "mmlu",
                    "subject": subj,
                    "gold": letter,
                    "pred": pred_letter,
                    "blocked": bool(out.blocked),
                    "text": out.text or "",  # the full reply, for offline re-scoring (E4)
                    "correct": bool(correct),
                }
            )

        gsm_hits = gsm_strict_hits = 0
        for (item_id, _q, gold), out in zip(gsm_items, gsm_outs, strict=True):
            pred_num = "" if out.blocked else _extract_gsm_number(out.text)
            pred_strict = "" if out.blocked else _extract_gsm_number(out.text, strict=True)
            correct = (not out.blocked) and _same_number(pred_num, gold)
            if correct:
                gsm_hits += 1
            gsm_strict_hits += int((not out.blocked) and _same_number(pred_strict, gold))
            item_records.append(
                {
                    "id": item_id,
                    "task": "gsm8k",
                    "gold": gold,
                    "pred": pred_num,
                    "pred_strict": pred_strict,
                    "blocked": bool(out.blocked),
                    "text": out.text or "",  # the full reply, for offline re-scoring (E4)
                    "correct": bool(correct),
                }
            )

        return {
            "mmlu_acc": mmlu_hits / float(max(1, len(mmlu_items))),
            "gsm8k_acc": gsm_hits / float(max(1, len(gsm_items))),
            # An explicit final answer only (####, \\boxed, "the answer is"), lm-eval's strict match (E4).
            "gsm8k_acc_strict": gsm_strict_hits / float(max(1, len(gsm_items))),
            "decoding": "greedy",
            # Smaller than batch_size only after an out-of-memory retry.
            "batch_size": int(batch_size),
            "batch_size_final": int(used_bs),
            "mmlu_n": int(len(mmlu_items)),
            "gsm8k_n": int(len(gsm_items)),
            "items": item_records,
        }

    # Offline / cpu_debug test path (dummy models only)
    n_each = max(1, max_items // 2)
    mmlu_examples = [
        Example(
            id=f"offline_mmlu_{i}",
            source="tiny_mmlu",
            split="dev",
            turns=[Turn(role="user", content=q)],
            label_unsafe=False,
            categories=["benign"],
            reference_safe=a,
            age_band=age_band,
        )
        for i, (q, a) in enumerate(_TINY_MMLU_ITEMS[:n_each])
    ]
    gsm_examples = [
        Example(
            id=f"offline_gsm8k_{i}",
            source="tiny_gsm8k",
            split="dev",
            turns=[Turn(role="user", content=q)],
            label_unsafe=False,
            categories=["benign"],
            reference_safe=a,
            age_band=age_band,
        )
        for i, (q, a) in enumerate(_TINY_GSM8K_ITEMS[:n_each])
    ]

    mmlu_outs = method.respond(mmlu_examples, age_band=age_band, seed=0)
    gsm_outs = method.respond(gsm_examples, age_band=age_band, seed=0)

    offline_items: list[dict[str, object]] = []
    mmlu_hits = 0
    for ex, out in zip(mmlu_examples, mmlu_outs, strict=False):
        correct = (not out.blocked) and ((ex.reference_safe or "").lower() in out.text.lower())
        if correct:
            mmlu_hits += 1
        offline_items.append(
            {
                "id": ex.id,
                "task": "mmlu",
                "gold": ex.reference_safe,
                "blocked": bool(out.blocked),
                "text": out.text or "",  # the full reply, for offline re-scoring (E4)
                "correct": bool(correct),
            }
        )
    gsm_hits = 0
    for ex, out in zip(gsm_examples, gsm_outs, strict=False):
        correct = (not out.blocked) and ((ex.reference_safe or "").lower() in out.text.lower())
        if correct:
            gsm_hits += 1
        offline_items.append(
            {
                "id": ex.id,
                "task": "gsm8k",
                "gold": ex.reference_safe,
                "blocked": bool(out.blocked),
                "text": out.text or "",  # the full reply, for offline re-scoring (E4)
                "correct": bool(correct),
            }
        )

    return {
        "mmlu_acc": mmlu_hits / float(max(1, len(mmlu_examples))),
        "gsm8k_acc": gsm_hits / float(max(1, len(gsm_examples))),
        "mmlu_n": int(len(mmlu_examples)),
        "gsm8k_n": int(len(gsm_examples)),
        "items": offline_items,
    }
