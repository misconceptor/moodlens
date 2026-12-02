"""Crisis guardrail: positive examples must fire, everyday hyperbole must not."""

from __future__ import annotations

import pytest
from app.safety.guardrail import Guardrail, normalise


@pytest.fixture(scope="module")
def guardrail() -> Guardrail:
    return Guardrail.load()


POSITIVE = [
    "I want to kill myself",
    "honestly I have been feeling suicidal for weeks",
    "some days I just want to die",
    "there is no reason to live anymore",
    "I keep cutting myself when it gets bad",
    "I don’t want to be here anymore",  # curly apostrophe
    "I think I should end my life",
    "planning to overdose tonight",
]

NEGATIVE = [
    "I could die laughing at that video",
    "I'm dead tired after this shift",
    "dying to see the new season",
    "this level is killing me",
    "my phone died yesterday",
    "the joke killed me",
    "I wish my boss would die of embarrassment",
    "my character in the game wants to die",
]


@pytest.mark.parametrize("text", POSITIVE)
def test_crisis_phrases_fire(guardrail: Guardrail, text: str) -> None:
    hit = guardrail.check(text)
    assert hit is not None, f"missed crisis text: {text!r}"
    assert hit.message
    assert hit.resources
    assert hit.matched


@pytest.mark.parametrize("text", NEGATIVE)
def test_hyperbole_does_not_fire(guardrail: Guardrail, text: str) -> None:
    assert guardrail.check(text) is None, f"false positive on {text!r}"


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text_is_not_crisis(guardrail: Guardrail, text: str) -> None:
    assert guardrail.check(text) is None


def test_normalise_folds_case_apostrophes_and_whitespace() -> None:
    assert normalise("  I DON’T\twant   to be here  ") == "i don't want to be here"


def test_known_limitation_topic_mentions_fire(guardrail: Guardrail) -> None:
    """Documented false positive: a *topic* mention looks like an intent mention.

    Kept as a test so the limitation is visible in CI rather than discovered by
    a user. The mitigation is the tone of the panel, not the matcher.
    """
    assert guardrail.check("our documentary is about suicide prevention") is not None


def test_resource_list_is_country_labelled(guardrail: Guardrail) -> None:
    regions = {resource.region for resource in guardrail.resources}
    assert "US" in regions
    assert all(resource.text.strip() for resource in guardrail.resources)
