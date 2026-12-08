"""Text -> the whole analysis object: emotions, emoji, face, explanation, verdict.

This module is the only place where the pieces meet. It is deliberately free of
FastAPI and SQLAlchemy imports so it can be unit-tested as plain functions, and
so the "degraded" and "abstain" rules live in one readable file.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from .config import Settings
from .mapping.face import compose_face, guardrail_pose, uncertain_pose
from .mapping.labels import MappingRegistry, collapse_to_archetypes, top_emotions
from .ml.ood import OODVerdict, OutOfDomainDetector
from .ml.predictor import PredictorRegistry
from .safety.guardrail import Guardrail, GuardrailHit

SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")
TOP_EMOTIONS = 5
MAX_EMOJIS = 3

STATE_CONFIDENT = "confident"
STATE_UNCERTAIN = "uncertain"
STATE_GUARDRAIL = "guardrail"


@dataclass(frozen=True)
class EmojiPick:
    char: str
    name: str
    score: float
    label: str


@dataclass(frozen=True)
class Analysis:
    prediction_id: str
    model_version: str
    mapping_version: str
    degraded: bool
    state: str
    emotions: tuple[tuple[str, float], ...]
    valence: float
    arousal: float
    emojis: tuple[EmojiPick, ...]
    face: dict[str, float]
    explanation: tuple[tuple[str, float], ...]
    guardrail: GuardrailHit | None = None
    ood: OODVerdict | None = None


@dataclass(frozen=True)
class ArcStep:
    """One sentence of an arc: the text that produced the analysis, kept together."""

    text: str
    analysis: Analysis


def split_sentences(text: str, limit: int) -> tuple[list[str], bool]:
    """Split into sentences, capped at ``limit``.

    Returns ``(sentences, truncated)``. Truncation is reported to the client so
    the arc UI can say so instead of quietly dropping the end of a paragraph.
    """
    sentences = [match.group(0).strip() for match in SENTENCE_RE.finditer(text)]
    sentences = [sentence for sentence in sentences if sentence]
    if not sentences:
        return ([text.strip()] if text.strip() else []), False
    if len(sentences) > limit:
        return sentences[:limit], True
    return sentences, False


def select_emojis(
    ranked: tuple[tuple[str, float], ...] | list[tuple[str, float]],
    mappings: MappingRegistry,
    min_prob: float,
) -> tuple[EmojiPick, ...]:
    """Top label -> primary emoji, next labels -> alternates. Never empty.

    Labels under ``min_prob`` are suppressed so a 0.02 emotion does not get a
    glyph, but the top label's primary is always returned (spec 4, ranking rule).
    """
    picks: list[EmojiPick] = []
    for label, prob in ranked:
        if prob < min_prob and picks:
            continue
        mapping = mappings.emoji.for_label(label)[0]
        picks.append(
            EmojiPick(
                char=mapping.char,
                name=mapping.name,
                score=round(float(prob), 3),
                label=label,
            )
        )
        if len(picks) >= MAX_EMOJIS:
            break
    if not picks and ranked:
        label, prob = ranked[0]
        mapping = mappings.emoji.for_label(label)[0]
        picks.append(
            EmojiPick(
                char=mapping.char,
                name=mapping.name,
                score=round(float(prob), 3),
                label=label,
            )
        )
    return tuple(picks)


def guardrail_analysis(
    hit: GuardrailHit,
    *,
    model_version: str,
    mapping_version: str,
    degraded: bool,
    mappings: MappingRegistry,
) -> Analysis:
    """The crisis panel: no emotions, no emoji, a deliberately flat face."""
    return Analysis(
        prediction_id=str(uuid.uuid4()),
        model_version=model_version,
        mapping_version=mapping_version,
        degraded=degraded,
        state=STATE_GUARDRAIL,
        emotions=(),
        valence=0.0,
        arousal=0.2,
        emojis=(),
        face=guardrail_pose(mappings.face).as_dict(),
        explanation=(),
        guardrail=hit,
    )


def analyze_one(
    text: str,
    *,
    explain: bool,
    registry: PredictorRegistry,
    mappings: MappingRegistry,
    settings: Settings,
    guardrail: Guardrail,
    ood: OutOfDomainDetector | None = None,
) -> Analysis:
    """Analyse a single piece of text (one sentence, or the whole input)."""
    model_version = registry.predictor.model_version

    hit = guardrail.check(text)
    if hit is not None:
        return guardrail_analysis(
            hit,
            model_version=model_version,
            mapping_version=mappings.version,
            degraded=registry.degraded,
            mappings=mappings,
        )

    raw = registry.predictor.predict(text, explain=explain)
    ranked = top_emotions(raw.probs, TOP_EMOTIONS)
    archetypes = collapse_to_archetypes(raw.probs)

    if raw.top_prob < settings.uncertain_threshold:
        face = uncertain_pose(mappings.face)
        state = STATE_UNCERTAIN
    else:
        face = compose_face(archetypes, raw.valence, raw.arousal, mappings.face)
        state = STATE_CONFIDENT

    return Analysis(
        prediction_id=str(uuid.uuid4()),
        model_version=raw.model_version,
        mapping_version=mappings.version,
        degraded=raw.degraded,
        state=state,
        emotions=ranked,
        valence=raw.valence,
        arousal=raw.arousal,
        emojis=select_emojis(ranked, mappings, settings.emoji_min_prob),
        face=face.as_dict(),
        explanation=raw.explanation,
        # Additive on purpose: the flag describes the *input*, not the prediction, so it
        # never rewrites the probabilities or the state. Silently demoting a confident
        # answer to "uncertain" would hide which of the two rules fired.
        ood=ood.check(text) if ood is not None else None,
    )


def analyze_arc(
    text: str,
    *,
    explain: bool,
    registry: PredictorRegistry,
    mappings: MappingRegistry,
    settings: Settings,
    guardrail: Guardrail,
    ood: OutOfDomainDetector | None = None,
) -> tuple[list[ArcStep], bool]:
    """Analyse a paragraph sentence by sentence. Returns ``(steps, truncated)``."""
    hit = guardrail.check(text)
    if hit is not None:
        analysis = guardrail_analysis(
            hit,
            model_version=registry.predictor.model_version,
            mapping_version=mappings.version,
            degraded=registry.degraded,
            mappings=mappings,
        )
        return [ArcStep(text=text, analysis=analysis)], False

    sentences, truncated = split_sentences(text, settings.arc_max_sentences)
    steps = [
        ArcStep(
            text=sentence,
            analysis=analyze_one(
                sentence,
                explain=explain,
                registry=registry,
                mappings=mappings,
                settings=settings,
                guardrail=guardrail,
                ood=ood,
            ),
        )
        for sentence in sentences
    ]
    return steps, truncated
