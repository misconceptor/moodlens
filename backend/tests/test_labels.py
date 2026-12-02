"""Label space and the 27 -> 7 collapse."""

from __future__ import annotations

import pytest
from app.mapping.labels import (
    ARCHETYPES,
    EMOTIONS,
    NUM_LABELS,
    collapse_to_archetypes,
    top_emotions,
)


def test_label_space_matches_goemotions() -> None:
    assert NUM_LABELS == 28
    assert len(set(EMOTIONS)) == 28
    assert EMOTIONS[-1] == "neutral"


def test_collapse_takes_the_strongest_label_per_archetype() -> None:
    probs = [0.0] * NUM_LABELS
    probs[EMOTIONS.index("joy")] = 0.8
    probs[EMOTIONS.index("love")] = 0.3
    probs[EMOTIONS.index("sadness")] = 0.25

    collapsed = collapse_to_archetypes(probs)
    assert set(collapsed) == set(ARCHETYPES)
    # max, not sum: joy and love are the same family, and 0.8 is the strongest
    assert collapsed["joy"] == pytest.approx(0.8)
    assert collapsed["sadness"] == pytest.approx(0.25)
    assert collapsed["anger"] == 0.0


def test_one_confident_label_beats_many_weak_ones() -> None:
    """The regression that made the face smile at bad news.

    Twenty weak 0.4s used to outvote a confident 0.9 through the sum; the face
    is supposed to follow the confident label, not the crowd.
    """
    probs = {label: 0.4 for label in EMOTIONS}
    probs["neutral"] = 0.9
    collapsed = collapse_to_archetypes(probs)
    assert max(collapsed, key=collapsed.get) == "neutral"
    assert collapsed["neutral"] == pytest.approx(0.9)


def test_collapse_accepts_a_label_map() -> None:
    collapsed = collapse_to_archetypes({"annoyance": 0.6, "disapproval": 0.4})
    assert collapsed["anger"] == pytest.approx(0.6)


def test_collapse_rejects_wrong_arity() -> None:
    with pytest.raises(ValueError, match="expected 28"):
        collapse_to_archetypes([0.5, 0.5])


def test_collapse_rejects_unknown_label() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        collapse_to_archetypes({"euphoria": 1.0})


def test_top_emotions_is_ranked_and_capped() -> None:
    probs = [0.01] * NUM_LABELS
    probs[EMOTIONS.index("anger")] = 0.9
    probs[EMOTIONS.index("joy")] = 0.5
    ranked = top_emotions(probs, 3)
    assert [label for label, _ in ranked] == ["anger", "joy", ranked[2][0]]
    assert ranked[0][1] == pytest.approx(0.9)


def test_top_emotions_breaks_ties_by_label_order() -> None:
    probs = [0.0] * NUM_LABELS
    probs[EMOTIONS.index("curiosity")] = 0.4
    probs[EMOTIONS.index("admiration")] = 0.4
    assert top_emotions(probs, 2)[0][0] == "admiration"  # earlier in EMOTIONS
