"""Shared chat-generation engine used by every method (same decoding + same instrumentation).

Handles: chat templates (with fallbacks when a template is missing or rejects the system role), left-padded
batching, seeded sampling, reasoning-model <think> stripping, and per-call timing (TTFT, decode tok/s, e2e).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import torch

from minorsafe.config import ModelSpec
from minorsafe.telemetry.timer import Stopwatch, TimingLogitsProcessor

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class GenResult:
    text: str  # visible answer (reasoning stripped)
    raw_text: str
    n_in: int
    n_out: int  # visible answer tokens
    n_reasoning: int  # reasoning (<think>) tokens
    ttft_s: float
    e2e_s: float  # wall time of the generate() call that produced this row
    decode_tok_per_s: float
    batch_size: int
    truncated: bool = False


def prompt_opens_reasoning(prompt: str) -> bool:
    """True when the rendered chat prompt already opened a ``<think>`` block (DeepSeek-R1-Distill templates
    end with ``<｜Assistant｜><think>\\n``), so the completion starts *inside* the reasoning."""
    return prompt.rstrip().endswith("<think>")


def split_reasoning(raw: str, opened_in_prompt: bool = False) -> tuple[str, str, bool]:
    """Return (reasoning, answer, reasoning_unterminated).

    With ``opened_in_prompt`` the completion carries no opening tag, so text without ``</think>`` is an
    unfinished reasoning chain (e.g. cut off by ``max_new_tokens``), never a visible answer.
    """
    if opened_in_prompt and not raw.lstrip().startswith("<think>"):
        raw = "<think>" + raw
    if "</think>" in raw:
        head, _, tail = raw.partition("</think>")
        return head.replace("<think>", "").strip(), tail.strip(), False
    if "<think>" in raw:
        return raw.split("<think>", 1)[1].strip(), "", True
    return "", raw.strip(), False


def row_seed(seed: int, prompt: str) -> int:
    """Seed of one row's sampling stream. It depends only on the call's seed and the rendered prompt (R8)."""
    digest = hashlib.sha256(f"{int(seed)}\x00{prompt}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


class PerRowSampler:
    """Temperature, top-k and top-p sampling with one random stream per row (R8).

    Seeding the global RNG once per batch made a row's draw depend on its batch position and on the other
    rows. Here each row samples from its own generator. Generation then runs greedily over logits in which
    only the sampled token is finite. The warpers apply in Hugging Face's order: temperature, top-k, top-p.
    """

    def __init__(self, row_seeds: list[int], temperature: float, top_p: float, top_k: int | None, device):
        self.temperature = float(temperature)
        self.top_p = float(top_p) if top_p is not None else 1.0
        self.top_k = int(top_k) if top_k else 0
        self.generators = [torch.Generator(device=device).manual_seed(s) for s in row_seeds]

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        logits = scores.float() / self.temperature
        neg_inf = torch.tensor(float("-inf"), device=logits.device)
        if 0 < self.top_k < logits.shape[-1]:
            kth = torch.topk(logits, self.top_k, dim=-1).values[..., -1:]
            logits = torch.where(logits < kth, neg_inf, logits)
        if self.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = sorted_logits.softmax(dim=-1)
            # Drop a token once the mass of the tokens ranked above it reaches top_p; the top token stays.
            drop = (probs.cumsum(dim=-1) - probs) >= self.top_p
            sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = logits.softmax(dim=-1)
        picks = torch.stack(
            [torch.multinomial(probs[i], 1, generator=g)[0] for i, g in enumerate(self.generators)]
        )
        out = torch.full_like(scores, float("-inf"))
        return out.scatter(-1, picks.unsqueeze(-1), 0.0)


def _merge_system(messages: list[dict]) -> list[dict]:
    """Fold a system message into the first user message (for templates without a system role)."""
    if not messages or messages[0]["role"] != "system":
        return messages
    sys = messages[0]["content"]
    rest = [dict(m) for m in messages[1:]]
    for m in rest:
        if m["role"] == "user":
            m["content"] = f"{sys}\n\n{m['content']}"
            break
    return rest


def format_chat(tokenizer, messages: list[dict], spec: ModelSpec | None = None) -> str:
    """Render messages into a prompt string, robust to missing templates / system-role rejection."""
    if getattr(tokenizer, "chat_template", None) and (spec is None or spec.chat_template):
        msgs = messages
        if spec is not None and not spec.supports_system:
            msgs = _merge_system(messages)
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return tokenizer.apply_chat_template(
                _merge_system(messages), tokenize=False, add_generation_prompt=True
            )
    parts = []
    for m in messages:
        parts.append(f"{m['role'].capitalize()}: {m['content']}")
    parts.append("Assistant:")
    return "\n".join(parts)


class ChatGenerator:
    def __init__(
        self,
        model,
        tokenizer,
        spec: ModelSpec | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        min_new_tokens: int | None = None,
        per_row_rng: bool = True,
    ):
        self.model = model
        self.tok = tokenizer
        self.spec = spec
        # False restores the corpus-v2 behaviour (one global seed per batch), which the archived runs used.
        self.per_row_rng = per_row_rng
        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else (spec.max_new_tokens if spec and spec.max_new_tokens else 256)
        )
        self.temperature = temperature
        self.top_p = top_p
        self.min_new_tokens = min_new_tokens
        self.reasoning = bool(spec and spec.reasoning)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def _eos_ids(self) -> set[int]:
        ids = set()
        gc = getattr(self.model, "generation_config", None)
        eos = getattr(gc, "eos_token_id", None) if gc is not None else None
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(eos)
        if self.tok.eos_token_id is not None:
            ids.add(self.tok.eos_token_id)
        return ids

    @torch.no_grad()
    def generate(
        self,
        batch_messages: list[list[dict]],
        seed: int | None = None,
        max_new_tokens: int | None = None,
        stopwatch: Stopwatch | None = None,
        span: str = "generate",
    ) -> list[GenResult]:
        prompts = [format_chat(self.tok, msgs, self.spec) for msgs in batch_messages]
        opened = [self.reasoning and prompt_opens_reasoning(p) for p in prompts]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        attn = enc["attention_mask"]
        n_in = attn.sum(dim=1).tolist()
        timer = TimingLogitsProcessor(sync_cuda=self.device.type == "cuda")
        do_sample = self.temperature > 0
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tok.pad_token_id,
            logits_processor=[timer],
        )
        if do_sample and self.per_row_rng and seed is not None:
            # The model's own top_k default applies, as it would under do_sample (Qwen2.5 20, otherwise 50).
            gc = getattr(self.model, "generation_config", None)
            top_k = getattr(gc, "top_k", 50) if gc is not None else 50
            sampler = PerRowSampler(
                [row_seed(seed, p) for p in prompts], self.temperature, self.top_p, top_k, self.device
            )
            gen_kwargs.update(
                do_sample=False, temperature=None, top_p=None, top_k=None, logits_processor=[timer, sampler]
            )
        elif do_sample:
            gen_kwargs.update(temperature=self.temperature, top_p=self.top_p)
        else:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        if self.min_new_tokens:
            gen_kwargs["min_new_tokens"] = self.min_new_tokens
        if seed is not None:
            torch.manual_seed(seed)
        sw = stopwatch or Stopwatch()
        before = sw.get(span)
        timer.start()
        with sw.span(span):
            out = self.model.generate(**enc, **gen_kwargs)
        e2e = sw.get(span) - before
        gen = out[:, enc["input_ids"].shape[1] :]
        eos = self._eos_ids()
        results = []
        for i in range(gen.shape[0]):
            ids = gen[i].tolist()
            n = len(ids)
            hit_eos = False
            for j, t in enumerate(ids):
                if t in eos:
                    n, hit_eos = j + 1, True
                    break
            raw = self.tok.decode(ids[:n], skip_special_tokens=True)
            if self.reasoning:
                reasoning, answer, unterminated = split_reasoning(raw, opened_in_prompt=opened[i])
                if unterminated:
                    # Every generated token belongs to the unfinished reasoning chain; nothing is visible.
                    n_reason, n_vis = n, 0
                else:
                    n_reason = min(self.count_tokens(reasoning) if reasoning else 0, n)
                    n_vis = n - n_reason
            else:
                answer, n_reason, n_vis, unterminated = raw.strip(), 0, n, False
            results.append(
                GenResult(
                    text=answer,
                    raw_text=raw,
                    n_in=int(n_in[i]),
                    n_out=int(n_vis),
                    n_reasoning=int(n_reason),
                    ttft_s=timer.ttft_s,
                    e2e_s=e2e,
                    decode_tok_per_s=timer.decode_tok_per_s(n),
                    batch_size=gen.shape[0],
                    truncated=(not hit_eos) or unterminated,
                )
            )
        return results
