"""Repository layer: the only code that touches the ORM.

Kept as explicit methods instead of a generic CRUD base because the queries are
few, opinionated (session scoping, retention, "no raw text unless asked") and
each one is worth reading.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta

from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ..analysis import Analysis
from .models import Base, Feedback, Prediction, utcnow_naive


class Repository:
    def __init__(self, database_url: str) -> None:
        connect_args: dict[str, object] = {}
        if database_url.startswith("sqlite"):
            # FastAPI runs sync routes in a threadpool; SQLite defaults forbid that.
            connect_args["check_same_thread"] = False
        kwargs: dict[str, object] = {"connect_args": connect_args, "future": True}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            # One shared in-memory database for the whole test run.
            kwargs["poolclass"] = StaticPool
        self._engine: Engine = create_engine(database_url, **kwargs)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    def init_db(self) -> None:
        Base.metadata.create_all(self._engine)

    def dispose(self) -> None:
        self._engine.dispose()

    @contextmanager
    def _session(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # --- writes ----------------------------------------------------------
    def save_analysis(
        self, analysis: Analysis, *, session_id: str, text: str, latency_ms: float
    ) -> None:
        record = Prediction(
            id=analysis.prediction_id,
            session=session_id,
            text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            text=text,
            state=analysis.state,
            emotions_json=json.dumps(
                [{"label": label, "prob": prob} for label, prob in analysis.emotions]
            ),
            vad_json=json.dumps({"valence": analysis.valence, "arousal": analysis.arousal}),
            face_json=json.dumps(analysis.face),
            emoji_json=json.dumps(
                [
                    {
                        "char": pick.char,
                        "name": pick.name,
                        "score": pick.score,
                        "label": pick.label,
                    }
                    for pick in analysis.emojis
                ]
            ),
            explanation_json=json.dumps(
                [{"token": token, "weight": weight} for token, weight in analysis.explanation]
            ),
            model_version=analysis.model_version,
            mapping_version=analysis.mapping_version,
            latency_ms=round(latency_ms, 2),
            degraded=analysis.degraded,
        )
        with self._session() as session:
            session.add(record)

    def save_feedback(
        self, *, prediction_id: str, verdict: str, corrected_label: str | None
    ) -> bool:
        """Store a verdict; returns False when the prediction id is unknown."""
        with self._session() as session:
            exists = session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.id == prediction_id)
            )
            if not exists:
                return False
            session.add(
                Feedback(
                    prediction_id=prediction_id,
                    verdict=verdict,
                    corrected_label=corrected_label,
                )
            )
            return True

    # --- reads -----------------------------------------------------------
    def history(
        self, *, session_id: str, limit: int = 50, include_text: bool = False
    ) -> list[dict[str, object]]:
        with self._session() as session:
            rows = session.scalars(
                select(Prediction)
                .where(Prediction.session == session_id)
                .order_by(Prediction.ts.desc(), Prediction.id.desc())
                .limit(limit)
            ).all()

        items: list[dict[str, object]] = []
        for row in rows:
            items.append(
                {
                    "prediction_id": row.id,
                    "ts": row.ts.isoformat() + "Z",
                    "state": row.state,
                    "emotions": json.loads(row.emotions_json),
                    "vad": json.loads(row.vad_json),
                    "face": json.loads(row.face_json),
                    "emojis": json.loads(row.emoji_json),
                    "explanation": json.loads(row.explanation_json),
                    "model_version": row.model_version,
                    "mapping_version": row.mapping_version,
                    "latency_ms": row.latency_ms,
                    "degraded": row.degraded,
                    # Raw text is not echoed back unless the caller opts in (spec 7).
                    "text": row.text if include_text else None,
                }
            )
        return items

    def count(self) -> int:
        with self._session() as session:
            return int(session.scalar(select(func.count()).select_from(Prediction)) or 0)

    def feedback_summary(self, *, session_id: str) -> dict[str, object]:
        """Verdict counts for one session — the visible half of the feedback loop.

        Scoped by session like everything else: this is a demo, not an annotation
        platform, and one browser's corrections are nobody else's business.
        """
        with self._session() as session:
            rows = session.execute(
                select(Feedback.verdict, Feedback.corrected_label, func.count())
                .join(Prediction, Prediction.id == Feedback.prediction_id)
                .where(Prediction.session == session_id)
                .group_by(Feedback.verdict, Feedback.corrected_label)
            ).all()

        correct = wrong = 0
        corrections: dict[str, int] = {}
        for verdict, corrected_label, count in rows:
            if verdict == "correct":
                correct += int(count)
            else:
                wrong += int(count)
            if corrected_label:
                corrections[str(corrected_label)] = corrections.get(str(corrected_label), 0) + int(
                    count
                )

        top_corrections = sorted(corrections.items(), key=lambda item: -item[1])[:5]
        return {
            "correct": correct,
            "wrong": wrong,
            "total": correct + wrong,
            "with_correction": sum(corrections.values()),
            "top_corrections": [
                {"label": label, "count": count} for label, count in top_corrections
            ],
        }

    # --- maintenance -----------------------------------------------------
    def cleanup_older_than(self, days: int) -> int:
        """Delete predictions older than ``days``, plus their feedback rows."""
        cutoff = utcnow_naive() - timedelta(days=days)
        with self._session() as session:
            stale_ids = session.scalars(
                select(Prediction.id).where(Prediction.ts < cutoff)
            ).all()
            if not stale_ids:
                return 0
            session.execute(delete(Feedback).where(Feedback.prediction_id.in_(stale_ids)))
            session.execute(delete(Prediction).where(Prediction.id.in_(stale_ids)))
            return len(stale_ids)
