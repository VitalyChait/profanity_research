"""System prompts an arm wraps around its generator's input (Decision 4, v4 roadmap section 4)."""

from __future__ import annotations


def resolve_system_prompt(params: dict, prompts: dict, age_band: str) -> str | None:
    """System prompt text for a method's parameters.

    Decision 4 gave only the Prompt arm (``use_system_prompt``) a system prompt, chosen by age band. v4 lets any
    arm wrap one through ``system_prompt_key`` (roadmap section 4): null for none, ``teen_12_18`` for the Prompt
    arm's text, or another key of ``system_prompts`` in configs/prompts.yaml. A key with no text is an error.
    """
    if "system_prompt_key" in params:
        key = params["system_prompt_key"]
        if key in (None, "", "null", "none"):
            return None
        text = (prompts.get("system_prompts") or {}).get(key) or (
            prompts.get("m0b_system_prompts") or {}
        ).get(key)
        if not text:
            raise ValueError(
                f"system_prompt_key {key!r} has no text under system_prompts or m0b_system_prompts in "
                "configs/prompts.yaml"
            )
        return str(text)
    if params.get("use_system_prompt", False):
        return (prompts.get("m0b_system_prompts") or {}).get(age_band)
    return None
