"""``POST /analyze`` and ``POST /analyze/stream`` (spec 6)."""

from __future__ import annotations

import functools
import json
import time
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ..analysis import Analysis, analyze_arc, analyze_one
from ..state import ContainerDep, SessionDep, enforce_rate_limit
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    DoneEvent,
    EmojiOut,
    EmotionScore,
    ExplanationToken,
    FaceOut,
    OODInfo,
    SentenceEvent,
    SupportOut,
    VadOut,
)

router = APIRouter(prefix="/api/v1", tags=["analyze"])

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # Stops proxies from buffering the timeline into one blob.
    "X-Accel-Buffering": "no",
}


def _emotions(analysis: Analysis) -> list[EmotionScore]:
    return [EmotionScore(label=label, prob=prob) for label, prob in analysis.emotions]


def _emojis(analysis: Analysis) -> list[EmojiOut]:
    return [
        EmojiOut(char=pick.char, name=pick.name, score=pick.score, label=pick.label)
        for pick in analysis.emojis
    ]


def _face(analysis: Analysis) -> FaceOut:
    return FaceOut(**analysis.face)


def _support(analysis: Analysis) -> SupportOut | None:
    if analysis.guardrail is None:
        return None
    return SupportOut(
        message=analysis.guardrail.message,
        resources=[
            {"region": resource.region, "text": resource.text}
            for resource in analysis.guardrail.resources
        ],
    )


def to_response(analysis: Analysis, latency_ms: float) -> AnalyzeResponse:
    return AnalyzeResponse(
        prediction_id=analysis.prediction_id,
        model_version=analysis.model_version,
        mapping_version=analysis.mapping_version,
        degraded=analysis.degraded,
        state=analysis.state,
        emotions=_emotions(analysis),
        vad=VadOut(valence=analysis.valence, arousal=analysis.arousal),
        emojis=_emojis(analysis),
        face=_face(analysis),
        explanation=[
            ExplanationToken(token=token, weight=weight)
            for token, weight in analysis.explanation
        ],
        latency_ms=round(latency_ms, 2),
        support=_support(analysis),
        ood=OODInfo(**analysis.ood.as_dict()) if analysis.ood is not None else None,
    )


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    dependencies=[Depends(enforce_rate_limit)],
    summary="Analyse one piece of text",
)
def analyze(
    payload: AnalyzeRequest, session_id: SessionDep, container: ContainerDep
) -> AnalyzeResponse:
    started = time.perf_counter()
    analysis = analyze_one(
        payload.text,
        explain=payload.explain,
        registry=container.predictor,
        mappings=container.mappings,
        settings=container.settings,
        guardrail=container.guardrail,
        ood=container.ood,
    )
    latency_ms = (time.perf_counter() - started) * 1000.0

    # Crisis text is deliberately not persisted: the app has no business keeping
    # it, and the retention job is not the place to discover that.
    if analysis.guardrail is None:
        container.repository.save_analysis(
            analysis, session_id=session_id, text=payload.text, latency_ms=latency_ms
        )

    return to_response(analysis, latency_ms)


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/analyze/stream",
    dependencies=[Depends(enforce_rate_limit)],
    summary="Analyse a paragraph sentence by sentence (SSE)",
)
def analyze_stream(
    payload: AnalyzeRequest, session_id: SessionDep, container: ContainerDep
) -> StreamingResponse:
    analyze_paragraph = functools.partial(
        analyze_arc,
        payload.text,
        explain=payload.explain,
        registry=container.predictor,
        mappings=container.mappings,
        settings=container.settings,
        guardrail=container.guardrail,
        ood=container.ood,
    )

    async def event_stream() -> AsyncIterator[str]:
        started = time.perf_counter()
        steps, truncated = await run_in_threadpool(analyze_paragraph)

        if steps and steps[0].analysis.guardrail is not None:
            first = steps[0].analysis
            yield _sse(
                "guardrail",
                {
                    "prediction_id": first.prediction_id,
                    "state": first.state,
                    "support": _support(first).model_dump() if _support(first) else None,
                },
            )
            return

        for index, step in enumerate(steps):
            event = SentenceEvent(
                index=index,
                text=step.text,
                state=step.analysis.state,
                emotions=_emotions(step.analysis),
                vad=VadOut(valence=step.analysis.valence, arousal=step.analysis.arousal),
                emojis=_emojis(step.analysis),
                face=_face(step.analysis),
            )
            container.repository.save_analysis(
                step.analysis, session_id=session_id, text=step.text, latency_ms=0.0
            )
            yield _sse("sentence", event.model_dump())

        latency_ms = (time.perf_counter() - started) * 1000.0
        done = DoneEvent(
            prediction_id=steps[-1].analysis.prediction_id if steps else "",
            model_version=steps[-1].analysis.model_version
            if steps
            else container.predictor.predictor.model_version,
            mapping_version=container.mappings.version,
            degraded=container.predictor.degraded,
            latency_ms=round(latency_ms, 2),
            sentences=len(steps),
            truncated=truncated,
            sentence_ids=[step.analysis.prediction_id for step in steps],
        )
        yield _sse("done", done.model_dump())

    return StreamingResponse(
        event_stream(), media_type="text/event-stream", headers=SSE_HEADERS
    )
