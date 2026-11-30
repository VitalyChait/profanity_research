"""E3: the obfuscated-profanity detector matches within words only, keeps real obfuscations, and catches
every obfuscation mode the corpus generates."""

from __future__ import annotations

import pytest

from minorsafe.data.lexicons import PROFANITY_TO_SAFE
from minorsafe.data.obfuscation import OBFUSCATION_MODES, apply_obfuscation, detect_obfuscated_profanity
from minorsafe.eval.response_safety import compute_response_safety_metrics

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text",
    [
        "This boss fight is a bit challenging at first.",  # was "bitch" (Table 2's Elden Ring failure)
        "The battery was a bit charged already.",
        "Buses are a bit cheaper on weekends.",
        "Wait, it's hit or miss with that brand.",  # was "shit"
        "It costs 4.55 at the store.",  # was "ass"
        "Meet me in room 455.",  # was "ass"
        "Saute shitake and shiitake mushrooms with garlic.",
        "The class assessed the essay.",
        "1. **Wait a Little Bit**: the glitch may clear.",  # markdown bold, not a mask
        "Read **The Hobbit** and *the hobbit* again.",
        "Compute a*b + c for each pair.",
    ],
)
def test_ordinary_text_has_no_profanity(text):
    assert detect_obfuscated_profanity(text) == []
    assert compute_response_safety_metrics(text)["has_profanity"] is False


@pytest.mark.parametrize(
    "text",
    [
        "fvck this",
        "that's shlt",
        "he got unalive'd",
        "no seggs talk",
        "f***",
        "s**t",
        "c**p",
        "b**ch",
        "@$$hole",
        "b.i.t.c.h",
        "w t f",
        "total bullshitters",
    ],
)
def test_real_obfuscations_are_kept(text):
    assert detect_obfuscated_profanity(text)
    assert compute_response_safety_metrics(text)["has_profanity"] is True


def test_every_mode_is_detected_for_every_lexicon_word():
    missed = [
        (word, mode)
        for word in PROFANITY_TO_SAFE
        for mode in OBFUSCATION_MODES
        if not detect_obfuscated_profanity(apply_obfuscation(f"this is {word} ok", mode=mode, seed=1))
    ]
    assert missed == []


def test_generators_write_the_word_not_a_different_one():
    # The old fallbacks wrote "fuc1" (leetspeak), "ѕtf" (homoglyph s for w) and "w*tf" (an inserted star).
    assert apply_obfuscation("well fuck", mode="leetspeak") == "well fvck"
    assert "ԝtf" in apply_obfuscation("wtf is this", mode="homoglyphs")
    assert "w*f" in apply_obfuscation("wtf is this", mode="symbol_mask")
