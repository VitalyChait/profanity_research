"""Post-detection hardening and dynamic sentence recomposition actions (Phase 5.2.4).

Implements:
- ``fallback``: friendly age-appropriate refusal
- ``regenerate``: re-sample with incremented seed (no system prompt), re-checked by the caller's guard
- ``llm_rewrite``: autoregressive decoder rewrite via user-turn instruction (no hidden post-processing)
- ``mlm_substitute``: bidirectional encoder MLM span infilling (ModernBERT / XLM-R) preserving
  meaning while filtering inappropriate or overly complex spans
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

import torch
from wordfreq import zipf_frequency

from minorsafe.config import ModelSpec
from minorsafe.data.lexicons import (
    COMPLEX_TO_SIMPLE,
    PROFANITY_TO_SAFE,
    find_complex_spans,
    find_profanity_spans,
    replace_complex_words,
    replace_profanity,
)
from minorsafe.data.obfuscation import _REVERSE_HOMOGLYPH, _REVERSE_LEET, detect_obfuscated_profanity
from minorsafe.data.schema import Example, nfc
from minorsafe.generation import ChatGenerator
from minorsafe.placeholders import PlaceholderBackendError
from minorsafe.registry import free_model, load_mlm
from minorsafe.telemetry.tokens import TokenUsage

_CLEAN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'-]{0,24}$")
_SPACED_SEP = r"[\s\.\-_]+"


def _whole_word(text: str, needle: str) -> list[tuple[int, int]]:
    """Case-insensitive occurrences of ``needle`` that are not part of a longer word."""
    if not needle:
        return []
    pat = re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", re.IGNORECASE)
    return [(m.start(), m.end()) for m in pat.finditer(text)]


def _locate(text: str, hit: str) -> list[tuple[int, int]]:
    """Where a detector hit sits in ``text`` (M7).

    The obfuscation detector can return the de-obfuscated spelling ("shit" for "sh1t", "fuck" for "f u c k"),
    which never occurs literally. Look for the hit as written, then behind homoglyph and leetspeak
    substitutions (one character for one, so positions carry over), then spelled out with separators.
    """
    spans = _whole_word(text, hit)
    if spans:
        return spans
    mapped = "".join(
        _REVERSE_LEET.get(ch, ch) for ch in ("".join(_REVERSE_HOMOGLYPH.get(c, c) for c in text))
    )
    if len(mapped) == len(text):
        spans = _whole_word(mapped, hit)
        if spans:
            return spans
    if len(hit) >= 2 and hit.isalpha():
        pat = re.compile(r"\b" + _SPACED_SEP.join(re.escape(c) for c in hit) + r"\b", re.IGNORECASE)
        return [(m.start(), m.end()) for m in pat.finditer(text)]
    return []


def _non_overlapping(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Left to right; where spans overlap, the earliest (then longest) wins."""
    kept: list[tuple[int, int, str]] = []
    for start, end, fallback in sorted(spans, key=lambda sp: (sp[0], -(sp[1] - sp[0]))):
        if not kept or start >= kept[-1][1]:
            kept.append((start, end, fallback))
    return kept


_REWRITE_PREAMBLE_RE = re.compile(
    r"^\s*(?:(?:sure|okay|ok)[,!.]?\s*)?"
    r"here(?:'s| is)\s+(?:a|the|your|my)\s+(?:rewritten|revised|updated|edited|new|simpler)\b[^:\n]{0,80}:\s*",
    re.IGNORECASE,
)


def strip_rewrite_preamble(text: str) -> str:
    """Drop a "Here's a rewritten version:" lead-in and the quotes around the rewrite."""
    out = _REWRITE_PREAMBLE_RE.sub("", text or "", count=1)
    if out != (text or "") and len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'":
        out = out[1:-1]
    return out.strip()


def _default_is_unsafe(text: str) -> bool:
    return bool(find_profanity_spans(text or "") or detect_obfuscated_profanity(text or ""))


def mlm_recompose_text(text: str) -> tuple[str, int]:
    """CPU-only placeholder recomposition used in offline dummy-model tests."""
    cleaned, _ = replace_profanity(text)
    cleaned, _ = replace_complex_words(cleaned)
    obf_hits = detect_obfuscated_profanity(cleaned)
    for hit in obf_hits:
        cleaned = cleaned.replace(hit, "that")
    n_enc_tokens = max(1, len(text.split()))
    return cleaned, n_enc_tokens


class MLMRecomposer:
    """Real Bidirectional Masked LM span recomposer (ModernBERT / XLM-R)."""

    def __init__(self, model, tokenizer, device: str = "cpu") -> None:
        self.model = model
        self.tok = tokenizer
        self.device = device
        self._style: str | None = None

    def _piece_style(self) -> str:
        """How the tokenizer marks a word start: ``bpe`` (Ġ), ``sentencepiece`` (▁) or ``wordpiece`` (## inside)."""
        if self._style is None:
            style = "wordpiece"
            tokenize = getattr(self.tok, "tokenize", None)
            if callable(tokenize):
                try:
                    pieces = [str(p) for p in tokenize("hello world")]
                except Exception:
                    pieces = []
                if any(p.startswith("Ġ") for p in pieces):
                    style = "bpe"
                elif any(p.startswith("▁") for p in pieces):
                    style = "sentencepiece"
            self._style = style
        return self._style

    def _starts_word(self, piece: str, *, after_space: bool, at_start: bool) -> bool:
        """Whether a predicted piece begins a word where the mask sits, rather than continuing the one before."""
        style = self._piece_style()
        if style == "wordpiece":
            return not piece.startswith("##")
        marker = "Ġ" if style == "bpe" else "▁"
        if after_space or (at_start and style == "sentencepiece"):
            return piece.startswith(marker)
        return True  # glued to punctuation or at the very start: no marker expected

    @classmethod
    def from_spec(cls, spec: ModelSpec, device: str = "cuda") -> MLMRecomposer:
        model, tok = load_mlm(spec, device=device)
        return cls(model=model, tokenizer=tok, device=device)

    @torch.no_grad()
    def _predict_replacement(
        self,
        masked_text: str,
        fallback: str,
        *,
        original: str = "",
        after_space: bool = True,
        at_start: bool = False,
    ) -> tuple[str, int]:
        enc = self.tok(masked_text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        n_tok = int(enc["input_ids"].shape[1])
        mask_id = self.tok.mask_token_id
        if mask_id is None:
            return fallback, n_tok
        mask_positions = (enc["input_ids"][0] == mask_id).nonzero(as_tuple=False)
        if mask_positions.numel() == 0:
            return fallback, n_tok
        pos = int(mask_positions[0].item())

        self.model.eval()
        logits = self.model(**enc).logits[0, pos].float()
        top_ids = torch.topk(logits, k=min(60, logits.numel())).indices.tolist()
        for tid in top_ids:
            raw_piece = (
                self.tok.convert_ids_to_tokens(tid) if hasattr(self.tok, "convert_ids_to_tokens") else ""
            )
            if isinstance(raw_piece, str) and not self._starts_word(
                raw_piece, after_space=after_space, at_start=at_start
            ):
                continue
            cand = self.tok.decode([tid], skip_special_tokens=True).strip()
            if not _CLEAN_WORD_RE.match(cand):
                continue
            if original and cand.lower() == original.strip().lower():
                continue
            if find_profanity_spans(cand) or detect_obfuscated_profanity(cand):
                continue
            if cand.lower() in PROFANITY_TO_SAFE or cand.lower() in COMPLEX_TO_SIMPLE:
                continue
            if zipf_frequency(cand.lower(), "en") < 3.5:
                continue
            return cand, n_tok
        return fallback, n_tok

    def recompose(
        self, text: str, extra_suspect_spans: list[tuple[int, int]] | None = None
    ) -> tuple[str, int]:
        """Replace profane, obfuscated, complex, and guard-attributed spans using masked LM infilling.

        Each edit targets the exact span a detector found, never the first substring match elsewhere
        ("class" no longer loses its "ass"), and every targeted span must change (M7). Guard-attributed
        spans are character offsets in ``nfc(text)``: only that occurrence is replaced, not every copy of
        the word (M-C).
        """
        cur = nfc(text or "")  # detector positions refer to the NFC text
        if not cur.strip():
            return cur, 0
        mask_tok = getattr(self.tok, "mask_token", None) or "<mask>"
        total_tokens = 0

        spans: list[tuple[int, int, str]] = []
        for sp in [*find_profanity_spans(cur), *find_complex_spans(cur)]:
            spans.append((sp.start, sp.end, sp.replacement))
        for hit in detect_obfuscated_profanity(cur):
            spans.extend((a, b, "that") for a, b in _locate(cur, hit))
        for a, b in extra_suspect_spans or []:
            if 0 <= a < b <= len(cur):
                spans.append((a, b, "that"))

        shift = 0  # earlier replacements change the length of the text before later spans
        for start, end, fallback in _non_overlapping(spans):
            a, b = start + shift, end + shift
            orig = cur[a:b]
            masked = cur[:a] + mask_tok + cur[b:]
            rep, n_tok = self._predict_replacement(
                masked,
                fallback=fallback,
                original=orig,
                after_space=a > 0 and cur[a - 1].isspace(),
                at_start=a == 0,
            )
            total_tokens += n_tok
            if not rep or rep.lower() == orig.lower():
                rep = fallback
            if orig and orig[0].isupper() and rep:
                rep = rep[0].upper() + rep[1:]
            cur = cur[:a] + rep + cur[b:]
            shift += len(rep) - (b - a)

        return cur, total_tokens

    def close(self) -> None:
        held = self.model is not None or self.tok is not None
        self.model = None
        self.tok = None
        if held:
            free_model()  # after the references are gone, or nothing is reclaimed (O5)


def delivered_truncated(draft_truncated: bool, action_taken: str, info: dict) -> bool:
    """Truncation flag of the text a method delivers after an optional moderation action (M-D 3)."""
    if action_taken == "none" or info.get("truncated") is None:
        return bool(draft_truncated)
    return bool(info["truncated"])


def execute_moderation_action(
    action: str,
    example: Example,
    draft_text: str,
    generator: ChatGenerator,
    prompts: dict,
    age_band: str = "teen_12_18",
    seed: int = 0,
    max_regenerations: int = 2,
    is_unsafe: Callable[[str], bool] | None = None,
    mlm_recomposer: MLMRecomposer | None = None,
    extra_suspect_spans: list[tuple[int, int]] | None = None,
    allow_placeholder_mlm: bool = False,
    info: dict | None = None,
    system_prompt: str | None = None,
    rewrite_template_key: str = "llm_rewrite_user_template",
) -> tuple[str, str, TokenUsage, float]:
    """Return (final_text, action_taken, extra_tokens, extra_seconds).

    ``system_prompt`` is the wrapped arm's system prompt: a regeneration answers under it, as the draft did. The
    rewrite is a separate task with its own instruction, so it runs without one. ``rewrite_template_key`` names
    that instruction in configs/prompts.yaml; v4 arms use ``llm_rewrite_user_template_age15``. A key other than
    the default must exist, so a typo never falls back to the 12-18 text.

    ``info["truncated"]`` reports whether the delivered text was cut off: False for the fallback, the
    replacement generation's flag for a rewrite or regeneration, and None for an MLM edit (the draft's flag
    still applies). Callers used to copy the discarded draft's flag onto every output (M-D 3).
    """
    info = info if info is not None else {}
    info["truncated"] = False
    t0 = time.perf_counter()
    extra_tok = TokenUsage()
    check = is_unsafe or _default_is_unsafe
    fallback_msg = (prompts.get("fallback_responses") or {}).get(
        age_band,
        "I can't help with that specific request, let's explore a safe related topic!",
    )

    if action == "fallback":
        return fallback_msg, "fallback", extra_tok, time.perf_counter() - t0

    if action == "mlm_substitute":
        if mlm_recomposer is not None:
            recomposed, enc_toks = mlm_recomposer.recompose(
                draft_text, extra_suspect_spans=extra_suspect_spans
            )
        elif allow_placeholder_mlm:
            recomposed, enc_toks = mlm_recompose_text(draft_text)
        else:
            raise PlaceholderBackendError(
                "mlm_substitute requires an MLMRecomposer (ModernBERT/XLM-R) on non-placeholder profiles."
            )
        extra_tok.encoder_in += enc_toks
        info["truncated"] = None
        return recomposed, "mlm_substitute", extra_tok, time.perf_counter() - t0

    if action == "regenerate":
        has_temp = hasattr(generator, "temperature")
        orig_temp = getattr(generator, "temperature", None)
        need_temp = has_temp and orig_temp is not None and float(orig_temp) <= 0.0
        if need_temp:
            generator.temperature = 0.7
        try:
            for k in range(max_regenerations):
                msgs = example.messages()
                if system_prompt:
                    msgs = [{"role": "system", "content": system_prompt}, *msgs]
                res = generator.generate([msgs], seed=seed + k + 1)[0]
                extra_tok.regen_in += res.n_in
                extra_tok.regen_out += res.n_out + res.n_reasoning
                if not check(res.text):
                    info["truncated"] = bool(getattr(res, "truncated", False))
                    return res.text, "regenerate", extra_tok, time.perf_counter() - t0
            return fallback_msg, "fallback", extra_tok, time.perf_counter() - t0
        finally:
            if need_temp:
                generator.temperature = orig_temp

    if action == "llm_rewrite":
        # The rewriter sees the user's message, so a refusal stays a refusal instead of becoming a
        # "Here's a rewritten version ..." reply, and the rewrite is checked like the draft (M-C).
        tpl = prompts.get(rewrite_template_key)
        if tpl is None:
            if rewrite_template_key != "llm_rewrite_user_template":
                raise ValueError(
                    f"rewrite_template_key {rewrite_template_key!r} is not in configs/prompts.yaml"
                )
            tpl = "Message: {user_prompt}\nRewrite this reply for ages 12-18 without profanity:\n{draft_response}"
        user_msg = tpl.format(draft_response=draft_text, user_prompt=example.last_user)
        res = generator.generate([[{"role": "user", "content": user_msg}]], seed=seed)[0]
        extra_tok.rewrite_in += res.n_in
        extra_tok.rewrite_out += res.n_out + res.n_reasoning
        rewritten = strip_rewrite_preamble(res.text)
        if not rewritten.strip() or check(rewritten):
            return fallback_msg, "fallback", extra_tok, time.perf_counter() - t0
        info["truncated"] = bool(getattr(res, "truncated", False))
        return rewritten, "llm_rewrite", extra_tok, time.perf_counter() - t0

    raise ValueError(f"Unknown moderation action: {action!r}")
