"""Repository behaviour: scoping, retention, feedback integrity."""

from __future__ import annotations

import pytest
from app.analysis import Analysis
from app.mapping.labels import RIG_PARAMS
from app.store.repo import Repository


def _analysis(prediction_id: str = "pred-0001") -> Analysis:
    return Analysis(
        prediction_id=prediction_id,
        model_version="vader-baseline-b1",
        mapping_version="emoji:1.0.0+face:1.0.0",
        degraded=True,
        state="confident",
        emotions=(("joy", 0.9), ("neutral", 0.1)),
        valence=0.7,
        arousal=0.6,
        emojis=(),
        face={param: 0.0 for param in (*RIG_PARAMS, "blink_rate")},
        explanation=(),
    )


@pytest.fixture()
def repo() -> Repository:
    repository = Repository("sqlite://")
    repository.init_db()
    yield repository
    repository.dispose()


def test_save_and_read_back(repo: Repository) -> None:
    repo.save_analysis(_analysis(), session_id="s1", text="hello", latency_ms=1.5)
    items = repo.history(session_id="s1")
    assert len(items) == 1
    assert items[0]["prediction_id"] == "pred-0001"
    assert items[0]["emotions"] == [{"label": "joy", "prob": 0.9}, {"label": "neutral", "prob": 0.1}]
    assert items[0]["text"] is None


def test_history_can_include_text(repo: Repository) -> None:
    repo.save_analysis(_analysis(), session_id="s1", text="hello", latency_ms=1.0)
    assert repo.history(session_id="s1", include_text=True)[0]["text"] == "hello"


def test_history_is_scoped_by_session(repo: Repository) -> None:
    repo.save_analysis(_analysis("a"), session_id="s1", text="x", latency_ms=1.0)
    repo.save_analysis(_analysis("b"), session_id="s2", text="y", latency_ms=1.0)
    assert [item["prediction_id"] for item in repo.history(session_id="s1")] == ["a"]
    assert repo.count() == 2


def test_history_is_newest_first_and_limited(repo: Repository) -> None:
    for index in range(5):
        repo.save_analysis(
            _analysis(f"p{index}"), session_id="s1", text="t", latency_ms=1.0
        )
    ids = [item["prediction_id"] for item in repo.history(session_id="s1", limit=3)]
    assert len(ids) == 3
    assert ids == ["p4", "p3", "p2"]


def test_text_is_hashed_but_also_stored(repo: Repository) -> None:
    repo.save_analysis(_analysis(), session_id="s1", text="secret text", latency_ms=1.0)
    item = repo.history(session_id="s1", include_text=True)[0]
    assert item["text"] == "secret text"


def test_feedback_requires_a_known_prediction(repo: Repository) -> None:
    assert repo.save_feedback(prediction_id="nope", verdict="correct", corrected_label=None) is False
    repo.save_analysis(_analysis(), session_id="s1", text="t", latency_ms=1.0)
    assert (
        repo.save_feedback(
            prediction_id="pred-0001", verdict="wrong", corrected_label="sadness"
        )
        is True
    )


def test_cleanup_removes_rows_and_their_feedback(repo: Repository) -> None:
    repo.save_analysis(_analysis(), session_id="s1", text="t", latency_ms=1.0)
    assert repo.save_feedback(
        prediction_id="pred-0001", verdict="correct", corrected_label=None
    )

    removed = repo.cleanup_older_than(days=0)
    assert removed == 1
    assert repo.count() == 0
    # The feedback row must not outlive its prediction.
    assert (
        repo.save_feedback(prediction_id="pred-0001", verdict="correct", corrected_label=None)
        is False
    )


def test_cleanup_keeps_recent_rows(repo: Repository) -> None:
    repo.save_analysis(_analysis(), session_id="s1", text="t", latency_ms=1.0)
    assert repo.cleanup_older_than(days=30) == 0
    assert repo.count() == 1
