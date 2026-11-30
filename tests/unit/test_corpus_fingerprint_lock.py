"""Lock the frozen corpus provenance code hash (Step 4 invariant).

Any AST change to the 16 units in ``minorsafe.data.provenance.code_hashes()`` marks the accepted corpus as
stale. Corpus v2 (the course paper: fingerprint ``dccaea02461ce5b2``, data ``5cce63082590e98d``, code
``54179dcdb806b1d0``) was replaced on branch ``pub/acl2027`` by corpus v3, whose code adds per-row sampling
(R8), stratified family splits (M-D 4) and the within-word obfuscation detector (E3). Corpus v3 was frozen on
2026-11-29: fingerprint ``db2f806876c296bf``, data ``4cc883e01802a7ad``, code ``0ee2ec40612ad3a1``
(``docs/RUNBOOK.md``).
"""

from __future__ import annotations

import pytest

from minorsafe.config import ModelSpec, load_models
from minorsafe.data.provenance import code_hashes
from minorsafe.utils import stable_hash

pytestmark = pytest.mark.unit

FROZEN_CODE_COMPONENT = "0ee2ec40612ad3a1"
FROZEN_CODE_UNITS = 16


def test_frozen_corpus_fingerprint_preserved():
    hashes = code_hashes()
    assert len(hashes) == FROZEN_CODE_UNITS
    assert stable_hash(hashes, 16) == FROZEN_CODE_COMPONENT


def test_modelspec_default_serialization_preserves_frozen_teacher_keys():
    dumped = load_models()["mistral_small_24b_awq"].model_dump(mode="json")
    assert "revision" not in dumped
    assert "trust_remote_code" not in dumped

    pinned = ModelSpec(
        alias="custom",
        hf_id="org/repo",
        arch="decoder",
        role="generator",
        family="qwen",
        revision="abc12345",
        trust_remote_code=True,
    ).model_dump(mode="json")
    assert pinned["revision"] == "abc12345"
    assert pinned["trust_remote_code"] is True
