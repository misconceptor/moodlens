"""``POST /feedback`` — thumbs up/down plus an optional corrected label (spec 6, S8)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from ..state import ContainerDep, SessionDep, enforce_rate_limit
from .schemas import (
    FeedbackRequest,
    FeedbackResponse,
    FeedbackSummaryResponse,
)

router = APIRouter(prefix="/api/v1", tags=["feedback"])


@router.get(
    "/feedback/summary",
    response_model=FeedbackSummaryResponse,
    summary="Verdict counts for this session",
)
def feedback_summary(
    container: ContainerDep, session_id: SessionDep
) -> FeedbackSummaryResponse:
    """What this session has told the model so far.

    Deliberately read-only and session-scoped: the spec wants feedback *collected*
    for a future active-learning pool, not a training trigger, and one browser's
    corrections must not be visible to another.
    """
    return FeedbackSummaryResponse(**container.repository.feedback_summary(session_id=session_id))


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    dependencies=[Depends(enforce_rate_limit)],
    summary="Record a verdict on a prediction",
)
def submit_feedback(payload: FeedbackRequest, container: ContainerDep) -> FeedbackResponse:
    stored = container.repository.save_feedback(
        prediction_id=payload.prediction_id,
        verdict=payload.verdict,
        corrected_label=payload.corrected_label,
    )
    if not stored:
        # A verdict that points at nothing is a client bug, and silently accepting
        # it would poison the (future) active-learning pool.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"unknown prediction_id: {payload.prediction_id}",
        )
    return FeedbackResponse(accepted=True)
