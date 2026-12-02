"""B1 baseline behaviour: it must be sane, not good.

These assertions protect direction and shape, not accuracy — accuracy is what
``eval/`` measures and the report reports.
"""

from __future__ import annotations

import pytest
from app.mapping.labels import NUM_LABELS, top_emotions
from app.ml import lexicon_fallback
from app.ml.predictor import LexiconPredictor

POSITIVE = "I love this so much, it's amazing!"
NEGATIVE = "I am so angry about this, absolutely furious."
ANGRY_CALM = "I am angry about this."
NEUTRAL = "The meeting is at 3pm in room 204."


def test_probabilities_are_well_formed() -> None:
    result = lexicon_fallback.score_text(POSITIVE)
    assert len(result.probs) == NUM_LABELS
    assert all(0.0 <= p <= 1.0 for p in result.probs)
    assert 0.0 <= result.arousal <= 1.0
    assert -1.0 <= result.valence <= 1.0


def test_positive_text_leans_positive() -> None:
    result = lexicon_fallback.score_text(POSITIVE)
    labels = [label for label, _ in top_emotions(result.probs, 3)]
    assert {"love", "admiration", "joy"} & set(labels)
    assert result.valence > 0.3


def test_negative_text_leans_negative() -> None:
    result = lexicon_fallback.score_text(NEGATIVE)
    labels = [label for label, _ in top_emotions(result.probs, 3)]
    assert {"anger", "annoyance", "disapproval", "disgust"} & set(labels)
    assert result.valence < -0.3


def test_plain_text_lands_on_neutral_above_the_abstention_line() -> None:
    result = lexicon_fallback.score_text(NEUTRAL)
    assert result.top_label == "neutral"
    assert result.top_prob >= 0.35


def test_exclamation_raises_arousal() -> None:
    calm = lexicon_fallback.score_text(ANGRY_CALM)
    loud = lexicon_fallback.score_text("I am so ANGRY about this!!!")
    assert loud.arousal > calm.arousal


def test_explanation_is_normalised_and_bounded() -> None:
    result = lexicon_fallback.score_text("I am so angry, this is infuriating and awful.")
    assert 0 < len(result.explanation) <= lexicon_fallback.EXPLAIN_TOP_K
    assert sum(abs(weight) for _, weight in result.explanation) == pytest.approx(1.0, abs=0.01)
    surfaces = {token for token, _ in result.explanation}
    assert surfaces <= {"I", "am", "so", "angry", "this", "is", "infuriating", "and", "awful"}


def test_neutral_gets_no_token_attribution() -> None:
    assert lexicon_fallback.score_text(NEUTRAL).explanation == ()


def test_explain_false_returns_nothing() -> None:
    assert lexicon_fallback.score_text(POSITIVE, explain=False).explanation == ()


def test_predictor_adapter_marks_itself_degraded() -> None:
    predictor = LexiconPredictor("vader-baseline-b1")
    prediction = predictor.predict(POSITIVE)
    assert prediction.degraded is True
    assert prediction.model_version == "vader-baseline-b1"
    assert prediction.top_label in {"love", "admiration", "joy"}
    assert predictor.info()["kind"] == "lexicon"


def test_describe_reports_the_active_lexicon() -> None:
    described = lexicon_fallback.describe()
    assert described["lexicon_source"] in {"vader", "bundled"}
    assert described["labels"] == NUM_LABELS
    assert described["cue_terms"] > 100
