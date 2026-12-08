"""Read-only metadata, history, health and the internal guardrail check."""

from __future__ import annotations

from fastapi import APIRouter, Query

from ..mapping.labels import ARCHETYPES, EMOTION_TO_ARCHETYPE, EMOTIONS, RIG_PARAMS
from ..ml import explainer
from ..state import ContainerDep, SessionDep
from .schemas import GuardrailRequest, GuardrailResponse, HealthResponse

router = APIRouter(prefix="/api/v1", tags=["meta"])

#: Shown on every result view (spec 9, E2). Kept verbatim in one place so the
#: frontend cannot drift from the served wording.
DISCLAIMER = (
    "Estimated from text. Not a measurement of a person's feelings, not a diagnosis."
)

MODEL_LIMITATIONS = (
    "Trained on Reddit comments (GoEmotions). Your text is not Reddit text: "
    "sarcasm, dialect and short idioms are systematically mismeasured. "
    "The app says 'uncertain' rather than guessing when the evidence is weak."
)


@router.get("/model-info", summary="Versions, labels, thresholds and model card text")
def model_info(container: ContainerDep) -> dict[str, object]:
    mappings = container.mappings
    emoji_table = {
        label: [
            {"char": entry.char, "name": entry.name, "rationale": entry.rationale}
            for entry in mappings.emoji.for_label(label)
        ]
        for label in EMOTIONS
    }
    return {
        "model_version": container.predictor.predictor.model_version,
        "mapping_version": mappings.version,
        "degraded": container.predictor.degraded,
        "fallback_reason": container.predictor.reason,
        "predictor": container.predictor.predictor.info(),
        "labels": list(EMOTIONS),
        "archetypes": list(ARCHETYPES),
        "emotion_to_archetype": dict(EMOTION_TO_ARCHETYPE),
        "rig_params": list(RIG_PARAMS),
        "emojis": emoji_table,
        "explanation": explainer.describe(),
        "limits": {
            "max_text_chars": container.settings.max_text_chars,
            "arc_max_sentences": container.settings.arc_max_sentences,
            "uncertain_threshold": container.settings.uncertain_threshold,
            "emoji_min_prob": container.settings.emoji_min_prob,
        },
        "card": {"disclaimer": DISCLAIMER, "limitations": MODEL_LIMITATIONS},
        "retention_days": container.settings.retention_days,
    }


@router.get("/history", summary="Recent analyses for this browser session")
def history(
    container: ContainerDep,
    session_id: SessionDep,
    limit: int = Query(default=50, ge=1, le=200),
    include_text: bool = Query(
        default=False,
        description="Echo the raw text back. Off by default: /journal hides it unless asked.",
    ),
) -> list[dict[str, object]]:
    return container.repository.history(
        session_id=session_id,
        limit=min(limit, container.settings.history_limit),
        include_text=include_text,
    )


@router.get("/health", response_model=HealthResponse, summary="Liveness and degradation")
def health(container: ContainerDep) -> HealthResponse:
    degraded = container.predictor.degraded
    return HealthResponse(
        status="degraded" if degraded else "ok",
        # "Loaded" means the real model is serving, not merely that the process
        # answered: a lexicon fallback is a degraded app, and /health says so.
        model_loaded=not degraded,
        degraded=degraded,
        uptime_s=container.uptime_s,
        model_version=container.predictor.predictor.model_version,
        mapping_version=container.mappings.version,
        predictor={
            **container.predictor.predictor.info(),
            "fallback_reason": container.predictor.reason,
        },
        storage={
            "predictions": container.repository.count(),
            "retention_days": container.settings.retention_days,
        },
        # Says whether the guard is *live*, not merely requested: a missing artifact
        # leaves the app running with the old over-confident behaviour, and that must be
        # visible instead of being discovered from a response that has no flag on it.
        ood={
            "enabled": container.settings.ood_guard,
            "available": container.ood is not None,
            "threshold": container.ood.threshold if container.ood else None,
            "signal": "char-4gram-lm" if container.ood else None,
        },
    )


@router.post("/guardrail", response_model=GuardrailResponse, summary="Internal crisis check")
def guardrail_check(payload: GuardrailRequest, container: ContainerDep) -> GuardrailResponse:
    hit = container.guardrail.check(payload.text)
    if hit is None:
        return GuardrailResponse(crisis=False)
    return GuardrailResponse(
        crisis=True,
        message=hit.message,
        resources=[{"region": r.region, "text": r.text} for r in hit.resources],
    )
