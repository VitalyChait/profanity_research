from __future__ import annotations

import datetime as dt

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

import minorsafe.registry as registry
from minorsafe.config import load_models

pytestmark = pytest.mark.unit

# The date logic of the Llama 3.2 template, verbatim.
LLAMA_32 = (
    "{%- if not date_string is defined %}{%- if strftime_now is defined %}"
    '{%- set date_string = strftime_now("%d %b %Y") %}{%- else %}{%- set date_string = "26 Jul 2024" %}'
    "{%- endif %}{%- endif %}"
    "Today Date: {{ date_string }}\n{% for m in messages %}{{ m['content'] }}{% endfor %}"
)
QWEN = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
MESSAGES = [{"role": "user", "content": "hi"}]


def _tokenizer(template: str) -> PreTrainedTokenizerFast:
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    tok.chat_template = template
    return tok


def test_unpinned_llama_template_renders_today():
    today = dt.datetime.now().strftime("%d %b %Y")
    assert f"Today Date: {today}" in _tokenizer(LLAMA_32).apply_chat_template(MESSAGES, tokenize=False)


def test_pinned_template_renders_the_fixed_date_and_leaves_others_alone():
    llama = registry.pin_template_date(_tokenizer(LLAMA_32))
    rendered = llama.apply_chat_template(MESSAGES, tokenize=False)
    assert rendered.startswith("Today Date: 26 Jul 2024\nhi")

    qwen = registry.pin_template_date(_tokenizer(QWEN))
    assert qwen.chat_template == QWEN


def test_load_tokenizer_pins_the_date(monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: _tokenizer(LLAMA_32))
    spec = load_models()["llama32_1b"]

    tok = registry.load_tokenizer(spec)

    assert "Today Date: 26 Jul 2024" in tok.apply_chat_template(MESSAGES, tokenize=False)
