"""Emotion vector -> 12 rig parameters.

Two steps, per the spec: probability-weighted blend of the 7 archetypes, then
a valence/arousal modulation. The blend is what makes the face continuous
instead of a switch between seven poses; the modulation is what makes two
different texts with the same top emotion look different.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .labels import ARCHETYPES, RIG_PARAMS, FaceTable

# Modulation coefficients (spec 5.1). Kept in code, not YAML: they are part of
# the mapping's *behaviour*, and the rig has to agree with them exactly.
MOUTH_CORNER_PER_VALENCE = 0.35
EYE_OPEN_PER_AROUSAL = 0.30
BROW_RAISE_PER_AROUSAL = 0.20
BLINK_BASE_PER_10S = 2.0
BLINK_SPAN_PER_10S = 6.0

#: Pose used when the model abstains: neutral, head tilted, no expression.
UNCERTAIN_HEAD_TILT = 0.35

#: Extra float noise below this is clamped to 0 so the API payload stays clean.
_EPS = 1e-9


@dataclass(frozen=True)
class FacePose:
    params: dict[str, float] = field(default_factory=dict)
    blink_rate: float = BLINK_BASE_PER_10S + BLINK_SPAN_PER_10S

    def as_dict(self) -> dict[str, float]:
        return {**self.params, "blink_rate": self.blink_rate}


def _clamp(value: float) -> float:
    return max(-1.0, min(1.0, value))


def _round(value: float) -> float:
    if abs(value) < _EPS:
        return 0.0
    return round(_clamp(value), 3)


def normalized_weights(archetype_probs: Mapping[str, float]) -> dict[str, float]:
    """Normalise archetype probabilities to sum to 1 (uniform over neutral if empty)."""
    weights = {name: max(0.0, float(archetype_probs.get(name, 0.0))) for name in ARCHETYPES}
    total = sum(weights.values())
    if total <= _EPS:
        return {name: (1.0 if name == "neutral" else 0.0) for name in ARCHETYPES}
    return {name: value / total for name, value in weights.items()}


def blend_archetypes(
    archetype_probs: Mapping[str, float], table: FaceTable
) -> dict[str, float]:
    """Probability-weighted average of the archetype parameter sets."""
    weights = normalized_weights(archetype_probs)
    blended: dict[str, float] = {}
    for param in RIG_PARAMS:
        blended[param] = sum(
            weights[name] * table.archetypes[name][param] for name in ARCHETYPES
        )
    return blended


def compose_face(
    archetype_probs: Mapping[str, float],
    valence: float,
    arousal: float,
    table: FaceTable,
) -> FacePose:
    """Blend archetypes, apply valence/arousal modulation, clamp and round."""
    params = blend_archetypes(archetype_probs, table)

    valence = _clamp(float(valence))
    arousal = _clamp(float(arousal))

    params["mouth_corner"] += MOUTH_CORNER_PER_VALENCE * valence
    params["eye_open"] += EYE_OPEN_PER_AROUSAL * (arousal - 0.5)
    params["brow_inner_raise"] += BROW_RAISE_PER_AROUSAL * arousal
    params["brow_outer_raise"] += BROW_RAISE_PER_AROUSAL * arousal

    blink_rate = BLINK_BASE_PER_10S + BLINK_SPAN_PER_10S * (1.0 - arousal)

    return FacePose(
        params={param: _round(params[param]) for param in RIG_PARAMS},
        blink_rate=round(blink_rate, 2),
    )


def uncertain_pose(table: FaceTable) -> FacePose:
    """The abstention pose: neutral archetype, head tilted, nothing else moved."""
    params = {param: _round(table.archetypes["neutral"][param]) for param in RIG_PARAMS}
    params["head_tilt"] = UNCERTAIN_HEAD_TILT
    return FacePose(params=params, blink_rate=round(BLINK_BASE_PER_10S, 2))


def guardrail_pose(table: FaceTable) -> FacePose:
    """Deliberately still, unsmiling, no head tilt.

    When someone writes about self-harm the app must not perform an emotion at
    them, so the crisis face is the flat neutral one with a slow blink rate.
    """
    params = {param: _round(table.archetypes["neutral"][param]) for param in RIG_PARAMS}
    return FacePose(params=params, blink_rate=round(BLINK_BASE_PER_10S, 2))
