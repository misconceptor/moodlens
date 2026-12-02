"""Arc mode: sentence splitting and per-sentence timelines."""

from __future__ import annotations

import pytest
from app.analysis import STATE_GUARDRAIL, analyze_arc, split_sentences
from app.config import Settings
from app.mapping.labels import MappingRegistry
from app.safety.guardrail import Guardrail
from conftest import stub_registry_with


@pytest.fixture(scope="module")
def mappings() -> MappingRegistry:
    return MappingRegistry.load()


@pytest.fixture(scope="module")
def guardrail() -> Guardrail:
    return Guardrail.load()


def test_split_sentences_keeps_terminators() -> None:
    sentences, truncated = split_sentences("One thing. Two things! Three?", 40)
    assert sentences == ["One thing.", "Two things!", "Three?"]
    assert truncated is False


def test_split_sentences_caps_and_reports() -> None:
    sentences, truncated = split_sentences("A. B. C. D. E.", 3)
    assert sentences == ["A.", "B.", "C."]
    assert truncated is True


def test_split_sentences_handles_newlines_and_empty_input() -> None:
    assert split_sentences("line one\nline two", 40)[0] == ["line one", "line two"]
    assert split_sentences("   ", 40) == ([], False)


def test_arc_produces_one_step_per_sentence(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    steps, truncated = analyze_arc(
        "I was happy. Then I was sad. Finally calm.",
        explain=False,
        registry=stub_registry_with(probs={"joy": 0.9}),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert len(steps) == 3
    assert truncated is False
    assert steps[0].text == "I was happy."
    assert all(step.analysis.prediction_id for step in steps)


def test_arc_respects_the_sentence_cap(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    capped = settings.model_copy(update={"arc_max_sentences": 2})
    steps, truncated = analyze_arc(
        "A. B. C. D.",
        explain=False,
        registry=stub_registry_with(probs={"joy": 0.9}),
        mappings=mappings,
        settings=capped,
        guardrail=guardrail,
    )
    assert len(steps) == 2
    assert truncated is True


def test_arc_guardrail_returns_a_single_panel(
    settings: Settings, mappings: MappingRegistry, guardrail: Guardrail
) -> None:
    steps, truncated = analyze_arc(
        "I had a bad day. I want to die. Nothing helps.",
        explain=False,
        registry=stub_registry_with(probs={"sadness": 0.9}),
        mappings=mappings,
        settings=settings,
        guardrail=guardrail,
    )
    assert len(steps) == 1
    assert steps[0].analysis.state == STATE_GUARDRAIL
    assert truncated is False
