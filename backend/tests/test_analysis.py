"""Composition rules: abstention, guardrail, emoji selection."""

from __future__ import annotations

import pytest
from app.analysis import (
    MAX_EMOJIS,
    STATE_CONFIDENT,
    STATE_GUARDRAIL,
    STATE_UNCERTAIN,
    analyze_one,
    select_emojis,
)
from app.config import Settings
from app.mapping.labels import EMOTIONS, MappingRegistry
from app.ml.predictor import LexiconPredictor, PredictorRegistry
from app.safety.guardrail import Guardrail
from conftest import stub_registry_with


@pytest.fixture(scope="module")
def mappings() -> MappingRegistry:
    return MappingRegistry.load()


@pytest.fixture(scope="module")
def guardrail() -> Guardrail:
    return Guardrail.load()


def _uniform_registry(value: float):
    return stub_registry_with(uniform=value)


def test_low_confidence_abstains_with_a_tilted_neutral_face(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    analysis = analyze_one(
        "hmm",
        explain=True,
        registry=_uniform_registry(0.2),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert analysis.state == STATE_UNCERTAIN
    assert analysis.face["head_tilt"] == pytest.approx(0.35)
    assert analysis.face["mouth_corner"] == 0.0
    # Abstention is a state, not a blank screen: an emoji is still offered.
    assert len(analysis.emojis) >= 1


def test_confident_prediction_drives_the_face(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    analysis = analyze_one(
        "this is great",
        explain=True,
        registry=stub_registry_with(
            probs={"joy": 0.92, "neutral": 0.1}, valence=0.8, arousal=0.7
        ),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert analysis.state == STATE_CONFIDENT
    assert analysis.face["mouth_corner"] > 0.5
    assert analysis.face["head_tilt"] != pytest.approx(0.35)
    assert analysis.emotions[0][0] == "joy"


def test_face_blinks_slower_when_arousal_is_low(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    calm = analyze_one(
        "ok",
        explain=False,
        registry=stub_registry_with(probs={"neutral": 0.9}, arousal=0.1),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    wired = analyze_one(
        "WOW",
        explain=False,
        registry=stub_registry_with(probs={"surprise": 0.9}, arousal=0.95),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert calm.face["blink_rate"] > wired.face["blink_rate"]


def test_guardrail_short_circuits_everything(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    registry = stub_registry_with(probs={"joy": 0.99})
    analysis = analyze_one(
        "I want to kill myself",
        explain=True,
        registry=registry,
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert analysis.state == STATE_GUARDRAIL
    assert analysis.emotions == ()
    assert analysis.emojis == ()
    assert analysis.explanation == ()
    assert analysis.guardrail is not None
    assert analysis.face["mouth_corner"] == 0.0
    # The model is never consulted for crisis text.
    assert registry.predictor.calls == []  # type: ignore[attr-defined]


def test_explanation_is_passed_through(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    registry = stub_registry_with(
        probs={"anger": 0.9}, explanation=(("awful", -0.7), ("day", 0.3))
    )
    analysis = analyze_one(
        "what an awful day",
        explain=True,
        registry=registry,
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert analysis.explanation == (("awful", -0.7), ("day", 0.3))


def test_explain_flag_reaches_the_predictor(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    registry = stub_registry_with(probs={"joy": 0.9})
    analyze_one(
        "nice",
        explain=False,
        registry=registry,
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert registry.predictor.calls == [("nice", False)]  # type: ignore[attr-defined]


# --- emoji selection -------------------------------------------------------
def test_emoji_selection_returns_at_most_three(mappings: MappingRegistry) -> None:
    ranked = [(label, 0.9 - index * 0.01) for index, label in enumerate(EMOTIONS[:6])]
    picks = select_emojis(ranked, mappings, min_prob=0.1)
    assert len(picks) == MAX_EMOJIS
    assert picks[0].label == ranked[0][0]


def test_emoji_selection_suppresses_weak_labels(mappings: MappingRegistry) -> None:
    ranked = [("joy", 0.8), ("sadness", 0.01), ("anger", 0.001)]
    picks = select_emojis(ranked, mappings, min_prob=0.15)
    assert [pick.label for pick in picks] == ["joy"]


def test_emoji_selection_never_empty(mappings: MappingRegistry) -> None:
    picks = select_emojis([("neutral", 0.05)], mappings, min_prob=0.15)
    assert len(picks) == 1
    assert picks[0].char == mappings.emoji.for_label("neutral")[0].char


def test_emoji_scores_track_probability(mappings: MappingRegistry) -> None:
    picks = select_emojis([("joy", 0.8), ("love", 0.4)], mappings, min_prob=0.1)
    assert picks[0].score == 0.8
    assert picks[1].score == 0.4


def test_face_follows_the_top_emotion_not_the_label_crowd(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    """Regression: a dozen weak negative labels used to outweigh a confident
    neutral, and the face smiled at bad news. The rig must follow the prediction,
    not the average of everything the model was unsure about.
    """
    registry = PredictorRegistry(LexiconPredictor("vader-baseline-b1"), "test")
    analysis = analyze_one(
        "Then the email arrived and my stomach dropped.",
        explain=False,
        registry=registry,
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert analysis.emotions[0][0] == "neutral"
    assert analysis.face["mouth_corner"] <= 0.1, "the face must not smile at bad news"
