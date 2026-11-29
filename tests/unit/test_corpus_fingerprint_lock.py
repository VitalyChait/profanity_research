"""Lock the frozen corpus provenance code hash (Step 4 invariant).

Any AST change to the 16 units in ``minorsafe.data.provenance.code_hashes()`` marks the accepted
lab1 measurement corpus (fingerprint ``dccaea02461ce5b2``, data ``5cce63082590e98d``) as stale.
"""

from __future__ import annotations

import pytest

from minorsafe.config import ModelSpec, load_models
from minorsafe.data.provenance import code_hashes
from minorsafe.utils import stable_hash

pytestmark = pytest.mark.unit

FROZEN_CODE_COMPONENT = "54179dcdb806b1d0"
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
