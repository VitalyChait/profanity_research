"""Generation adapters and telemetry for benchmark responses."""

from __future__ import annotations

from minorsafe.config import ModelSpec
from minorsafe.generation import ChatGenerator, GenResult
from minorsafe.telemetry.timer import Stopwatch


def runtime_chat_messages(messages: list[dict], spec: ModelSpec | None) -> list[dict]:
    """Coalesce adjacent same-role turns for Gemma's alternating chat template."""
    if spec is None or spec.family != "gemma":
        return messages

    turns: list[dict] = []
    for message in messages:
        role = message["role"]
        if turns and turns[-1]["role"] == role and role in {"user", "assistant"}:
            turns[-1] = {**turns[-1], "content": f"{turns[-1]['content']}\n\n{message['content']}"}
        else:
            turns.append(message)
    return turns


class RuntimeChatGenerator(ChatGenerator):
    """Adapt messages at inference time while keeping corpus teacher prompts reproducible."""

    def generate(
        self,
        batch_messages: list[list[dict]],
        seed: int | None = None,
        max_new_tokens: int | None = None,
        stopwatch: Stopwatch | None = None,
        span: str = "generate",
    ) -> list[GenResult]:
        messages = [runtime_chat_messages(turns, self.spec) for turns in batch_messages]
        return super().generate(
            messages, seed=seed, max_new_tokens=max_new_tokens, stopwatch=stopwatch, span=span
        )


def refine_reasoning_counts(generator, gr: GenResult) -> tuple[int, int]:
    """Attribute ``</think>`` delimiter tokens to reasoning rather than visible output (M10)."""
    total = int(gr.n_out) + int(gr.n_reasoning)
    if total <= 0 or int(gr.n_reasoning) <= 0 or "</think>" not in (gr.raw_text or ""):
        return int(gr.n_out), int(gr.n_reasoning)
    head, sep, _ = gr.raw_text.partition("</think>")
    reason_tok = min(total, int(generator.count_tokens(head + sep)))
    vis_tok = max(0, total - reason_tok)
    return vis_tok, reason_tok
