"""Hand-built pages for the linking rules."""

import sys
from collections import Counter
from pathlib import Path

from sfxread.coo import Page, Region

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linker"))
from rules import candidates, link, vocabulary  # noqa: E402

RULES = {"gap": 1.0, "ratio": 3, "text": "either", "known": 1}


def square(name, x, y, text, side=10):
    return Region(name, [(x, y), (x + side, y), (x + side, y + side), (x, y + side)], text)


def joined(*regions, vocab=None, **changes):
    page = Page("p", 1000, 1000, list(regions), [])
    return link(candidates(page), Counter(vocab or {}), **{**RULES, **changes})


def test_tail_character_joins():
    assert joined(square("a", 0, 0, "ド"), square("b", 15, 0, "ンッ")) == [("a", "b")]


def test_reading_order_is_right_then_down():
    assert joined(square("b", 15, 0, "ン"), square("a", 0, 0, "ド")) == [("a", "b")]
    assert joined(square("b", 0, 15, "ン"), square("a", 0, 0, "ド")) == [("a", "b")]
    assert joined(square("a", 15, 0, "ド"), square("b", 0, 0, "ン")) == []


def test_known_word_joins_and_unknown_does_not():
    parts = square("a", 0, 0, "あた"), square("b", 15, 0, "ふた")
    assert joined(*parts) == []
    assert joined(*parts, vocab={"あたふた": 1}) == [("a", "b")]
    assert joined(*parts, vocab={"あたふた": 1}, known=2) == []


def test_far_or_unlike_fragments_stay_apart():
    assert joined(square("a", 0, 0, "ド"), square("b", 25, 0, "ン")) == []
    assert joined(square("a", 0, 0, "ド", side=40), square("b", 45, 0, "ン")) == []


def test_finished_word_blocks_the_join():
    parts = square("a", 0, 0, "ドン"), square("b", 15, 0, "ッ")
    assert joined(*parts, vocab={"ドン": 9}) == [("a", "b")]
    assert joined(*parts, vocab={"ドン": 9}, whole=5) == []


def test_three_fragments_make_one_link_and_none_is_reused():
    assert joined(square("a", 0, 0, "ド"), square("b", 12, 0, "ー"), square("c", 24, 0, "ン")) == [("a", "b", "c")]
    # Both follow `a`; only the closer one is joined to it.
    assert joined(square("a", 0, 0, "ド"), square("b", 12, 0, "ン"), square("c", 0, 14, "ン"), gap=0.42) == [("a", "b")]


def test_vocabulary_counts_joined_words():
    page = Page("p", 9, 9, [square("a", 0, 0, "ド"), square("b", 15, 0, "ン"), square("c", 30, 0, "バ")], [("a", "b")])
    assert vocabulary({"p": page}) == {"ドン": 1, "バ": 1}
