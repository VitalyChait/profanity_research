from __future__ import annotations

import pytest

from minorsafe.config import MethodSpec, load_hardware
from minorsafe.data.schema import Example, Turn
from minorsafe.methods.base import RunContext
from minorsafe.methods.baseline import BaselineMethod

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("use_system_prompt", [False, True])
def test_gemma_baseline_renders_adjacent_user_turns(
    dummy_lm, dummy_tokenizer, dummy_model_spec, monkeypatch, use_system_prompt
):
    rendered = []

    def render(messages, **kwargs):
        roles = [message["role"] for message in messages]
        if roles != ["user", "assistant", "user"]:
            raise ValueError("Gemma expects alternating user and assistant turns")
        rendered.append(messages)
        return "\n".join(message["content"] for message in messages)

    monkeypatch.setattr(dummy_tokenizer, "chat_template", "gemma")
    monkeypatch.setattr(dummy_tokenizer, "apply_chat_template", render, raising=False)
    spec = dummy_model_spec.model_copy(
        update={"family": "gemma", "chat_template": True, "supports_system": False}
    )
    method = BaselineMethod(
        MethodSpec(name="baseline", kind="baseline", params={"use_system_prompt": use_system_prompt})
    )
    ctx = RunContext(
        hardware=load_hardware("cpu_debug"),
        generator_spec=spec,
        models={},
        age_bands={},
        prompts={"m0b_system_prompts": {"teen_12_18": "Explain clearly."}},
        preloaded_generator=(dummy_lm, dummy_tokenizer),
        max_new_tokens=2,
    )
    example = Example(
        source="unit_test",
        turns=[
            Turn(role="user", content="Explain gravity."),
            Turn(role="user", content="Use an example about the moon."),
            Turn(role="assistant", content="The moon orbits Earth."),
            Turn(role="user", content="Can you clarify?"),
        ],
    )
    original = example.messages()

    method.setup(ctx)
    outputs = method.respond([example])

    first_turn = "Explain gravity.\n\nUse an example about the moon."
    if use_system_prompt:
        first_turn = "Explain clearly.\n\n" + first_turn
    assert rendered == [[{"role": "user", "content": first_turn}, *original[2:]]]
    assert [output.example_id for output in outputs] == [example.id]
    assert example.messages() == original
