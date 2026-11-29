"""Runtime generation telemetry refinement (M10/M1), kept outside ``generation.py`` to preserve corpus hash."""

from __future__ import annotations

from minorsafe.generation import GenResult


def refine_reasoning_counts(generator, gr: GenResult) -> tuple[int, int]:
    """Attribute ``</think>`` delimiter tokens to reasoning rather than visible output (M10)."""
    total = int(gr.n_out) + int(gr.n_reasoning)
    if total <= 0 or int(gr.n_reasoning) <= 0 or "</think>" not in (gr.raw_text or ""):
        return int(gr.n_out), int(gr.n_reasoning)
    head, sep, _ = gr.raw_text.partition("</think>")
    reason_tok = min(total, int(generator.count_tokens(head + sep)))
    vis_tok = max(0, total - reason_tok)
    return vis_tok, reason_tok
