"""Tests for the automated face-readability instrument.

The instrument exists because the human study cannot be cheaply repeated: it turns "does the
face read as the intended emotion?" into a deterministic comparison against FACS prototypes,
and it converts the raters' three complaints into named, countable failure types. What is
tested here is the instrument's own arithmetic and taxonomy — if those drift, the report's
numbers become meaningless.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.mapping.labels import MappingRegistry  # noqa: E402

from eval import face_readability as fr  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return MappingRegistry.load().face


def test_prototypes_cover_every_archetype(table) -> None:
    assert set(fr.PROTOTYPES) == set(table.archetypes)


def test_prototypes_only_use_expressive_parameters(table) -> None:
    """Style parameters (tilt, pupil, blink) must not influence readability scoring."""
    for name, params in fr.PROTOTYPES.items():
        assert set(params) == set(fr.EXPRESSIVE), name


def test_authored_archetypes_match_their_prototypes(table) -> None:
    """The archetype table is FACS-consistent; the failures are in blending, not authoring."""
    result = fr.arm_a(table)
    assert result["accuracy"] == 1.0, [
        row for row in result["rows"] if not row["correct"]
    ]


def test_magnitude_is_zero_for_a_flat_face_and_positive_for_a_smile() -> None:
    flat = dict.fromkeys(fr.EXPRESSIVE, 0.0)
    happy = dict(flat, mouth_corner=1.0, cheek_raise=0.8)
    assert fr.magnitude(flat) == 0.0
    assert fr.magnitude(happy) == pytest.approx((1.0 + 0.64) ** 0.5)


@pytest.mark.parametrize(
    "case,expected",
    [
        # The face is faithful to a positive label the annotators would not have chosen.
        (
            {"face_proto": "joy", "blend_proto": "joy", "top": "joy", "top_share": 0.9,
             "expected": "disgust"},
            "label_mismatch",
        ),
        # Valence modulation pulled the face off its own blend.
        (
            {"face_proto": "sadness", "blend_proto": "surprise", "top": "surprise",
             "top_share": 0.7, "expected": "curiosity"},
            "modulation_shift",
        ),
        # The blend leans somewhere else than the argmax, but consistently so.
        (
            {"face_proto": "anger", "blend_proto": "anger", "top": "neutral",
             "top_share": 0.52, "expected": "anger"},
            "blend_off_argmax",
        ),
        # Everything lines up.
        (
            {"face_proto": "anger", "blend_proto": "anger", "top": "anger",
             "top_share": 0.8, "expected": "anger"},
            "ok",
        ),
    ],
)
def test_failure_taxonomy(case: dict[str, object], expected: str) -> None:
    assert (
        fr._classify(
            face_proto=str(case["face_proto"]),
            blend_proto=str(case["blend_proto"]),
            top=str(case["top"]),
            top_share=float(case["top_share"]),
            expected=str(case["expected"]),
        )
        == expected
    )
