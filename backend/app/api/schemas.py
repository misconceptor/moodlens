"""Request/response models.

Field names and shapes follow the API contract in the spec (section 6) with two
additive exceptions, both documented in docs/DECISIONS.md:

``state``   gains ``"guardrail"`` so the crisis panel is distinguishable from a
            normal prediction (the spec asks for "no emoji, no face" but does not
            name a state for it).
``support`` is only present on guardrail responses: the helpline text the UI has
            to show instead of an emotion.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ..mapping.labels import LABEL_INDEX

#: Mirrors ``Settings.max_text_chars``; a test asserts the two stay equal.
MAX_TEXT_CHARS = 2000

PredictionState = Literal["confident", "uncertain", "guardrail"]


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    mode: Literal["single", "arc"] = "single"
    explain: bool = True

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class EmotionScore(BaseModel):
    label: str
    prob: float


class VadOut(BaseModel):
    valence: float
    arousal: float


class EmojiOut(BaseModel):
    char: str
    name: str
    score: float
    label: str


class ExplanationToken(BaseModel):
    token: str
    weight: float


class FaceOut(BaseModel):
    brow_inner_raise: float
    brow_outer_raise: float
    brow_angle: float
    eye_open: float
    eye_squint: float
    pupil_scale: float
    mouth_corner: float
    mouth_open: float
    mouth_width: float
    lip_press: float
    cheek_raise: float
    head_tilt: float
    #: Blinks per 10 s, derived from arousal. Not one of the 12 rig params but the
    #: renderer needs it, so it rides along with them.
    blink_rate: float


class CrisisResourceOut(BaseModel):
    region: str
    text: str


class SupportOut(BaseModel):
    message: str
    resources: list[CrisisResourceOut]


class OODInfo(BaseModel):
    """Out-of-domain flag (REPORT §8d): describes the input, not the prediction."""

    flagged: bool
    score: float
    threshold: float
    signal: str


class AnalyzeResponse(BaseModel):
    prediction_id: str
    model_version: str
    mapping_version: str
    degraded: bool
    language: Literal["en"] = "en"
    state: PredictionState
    emotions: list[EmotionScore]
    vad: VadOut
    emojis: list[EmojiOut]
    face: FaceOut
    explanation: list[ExplanationToken]
    latency_ms: float
    support: SupportOut | None = None
    ood: OODInfo | None = None


class SentenceEvent(BaseModel):
    """One SSE ``event: sentence`` frame in arc mode."""

    index: int
    text: str
    state: PredictionState
    emotions: list[EmotionScore]
    vad: VadOut
    emojis: list[EmojiOut]
    face: FaceOut


class DoneEvent(BaseModel):
    """SSE ``event: done`` frame; carries the ids needed for feedback/history."""

    prediction_id: str
    model_version: str
    mapping_version: str
    degraded: bool
    latency_ms: float
    sentences: int
    truncated: bool
    #: One id per sentence, so the UI can attach feedback to a single step.
    sentence_ids: list[str] = []


class FeedbackRequest(BaseModel):
    prediction_id: str = Field(min_length=8, max_length=36)
    verdict: Literal["correct", "wrong"]
    corrected_label: str | None = None

    @field_validator("corrected_label")
    @classmethod
    def _known_label(cls, value: str | None) -> str | None:
        if value is not None and value not in LABEL_INDEX:
            raise ValueError(f"unknown label {value!r}")
        return value


class FeedbackResponse(BaseModel):
    accepted: bool = True


class CorrectionCount(BaseModel):
    label: str
    count: int


class FeedbackSummaryResponse(BaseModel):
    correct: int
    wrong: int
    total: int
    with_correction: int
    top_corrections: list[CorrectionCount] = []


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    degraded: bool
    uptime_s: float
    model_version: str
    mapping_version: str
    predictor: dict[str, object]
    storage: dict[str, object]
    ood: dict[str, object] = {}


class GuardrailRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class GuardrailResponse(BaseModel):
    crisis: bool
    message: str | None = None
    resources: list[CrisisResourceOut] = []
