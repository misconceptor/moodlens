"""HTTP contract: /analyze, /analyze/stream, /feedback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.main import create_app
from conftest import HEADERS, SESSION, make_settings
from fastapi.testclient import TestClient

SAMPLE = "I love this so much, it's amazing!"
CRISIS = "I want to kill myself"


def _event_payload(body: str, event: str) -> dict[str, object]:
    for frame in body.split("\n\n"):
        if f"event: {event}" in frame:
            for line in frame.splitlines():
                if line.startswith("data: "):
                    return json.loads(line.removeprefix("data: "))
    raise AssertionError(f"event {event!r} not found in stream")


def test_analyze_happy_path(client: TestClient) -> None:
    response = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    assert response.status_code == 200
    body = response.json()

    assert body["language"] == "en"
    assert body["state"] in {"confident", "uncertain"}
    assert body["degraded"] is True  # no ONNX artifacts in the test environment
    assert body["model_version"] == "vader-baseline-b1"
    assert body["mapping_version"].startswith("emoji:")
    assert body["prediction_id"]
    assert body["latency_ms"] >= 0

    assert 1 <= len(body["emotions"]) <= 5
    probs = [emotion["prob"] for emotion in body["emotions"]]
    assert probs == sorted(probs, reverse=True)

    assert 1 <= len(body["emojis"]) <= 3
    for emoji in body["emojis"]:
        assert emoji["char"] and emoji["name"] and emoji["label"]

    assert {"valence", "arousal"} == set(body["vad"])
    assert -1.0 <= body["vad"]["valence"] <= 1.0
    assert 0.0 <= body["vad"]["arousal"] <= 1.0

    assert len(body["face"]) == 13  # 12 rig params + blink_rate
    assert all(
        -1.0 <= value <= 1.0 for key, value in body["face"].items() if key != "blink_rate"
    )

    assert len(body["explanation"]) <= 8
    assert body["support"] is None


def test_analyze_rejects_blank_text(client: TestClient) -> None:
    assert client.post("/api/v1/analyze", json={"text": "   "}, headers=HEADERS).status_code == 422


def test_analyze_rejects_overlong_text(client: TestClient) -> None:
    payload = {"text": "a" * 2001}
    assert client.post("/api/v1/analyze", json=payload, headers=HEADERS).status_code == 422


def test_analyze_requires_text(client: TestClient) -> None:
    assert client.post("/api/v1/analyze", json={}, headers=HEADERS).status_code == 422


def test_explain_false_returns_no_attributions(client: TestClient) -> None:
    response = client.post(
        "/api/v1/analyze", json={"text": SAMPLE, "explain": False}, headers=HEADERS
    )
    assert response.json()["explanation"] == []


def test_guardrail_response_has_no_face_or_emoji(client: TestClient) -> None:
    body = client.post("/api/v1/analyze", json={"text": CRISIS}, headers=HEADERS).json()
    assert body["state"] == "guardrail"
    assert body["emotions"] == []
    assert body["emojis"] == []
    assert body["explanation"] == []
    assert body["support"]["message"]
    assert body["support"]["resources"]


def test_crisis_text_is_not_stored(client: TestClient) -> None:
    client.post("/api/v1/analyze", json={"text": CRISIS}, headers=HEADERS)
    assert client.get("/api/v1/history", headers=HEADERS).json() == []


def test_normal_text_is_stored_without_its_content(client: TestClient) -> None:
    client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    history = client.get("/api/v1/history", headers=HEADERS).json()
    assert len(history) == 1
    assert history[0]["state"] in {"confident", "uncertain"}
    assert history[0]["text"] is None  # raw text is hidden unless opted in


def test_session_cookie_is_set_when_absent(client: TestClient) -> None:
    response = client.post("/api/v1/analyze", json={"text": SAMPLE})
    assert response.status_code == 200
    assert "moodlens_session" in response.cookies


def test_session_is_scoped(client: TestClient) -> None:
    client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    assert len(client.get("/api/v1/history", headers=HEADERS).json()) == 1
    other = {"X-Session-Id": "other-session-002"}
    assert client.get("/api/v1/history", headers=other).json() == []
    assert SESSION != "other-session-002"  # guard against a copy-paste fixture bug


def test_feedback_round_trip(client: TestClient) -> None:
    analysis = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS).json()
    response = client.post(
        "/api/v1/feedback",
        json={
            "prediction_id": analysis["prediction_id"],
            "verdict": "wrong",
            "corrected_label": "joy",
        },
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert response.json() == {"accepted": True}


def test_feedback_unknown_prediction_is_404(client: TestClient) -> None:
    response = client.post(
        "/api/v1/feedback",
        json={"prediction_id": "does-not-exist", "verdict": "correct"},
        headers=HEADERS,
    )
    assert response.status_code == 404


def test_feedback_rejects_unknown_label(client: TestClient) -> None:
    analysis = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS).json()
    response = client.post(
        "/api/v1/feedback",
        json={
            "prediction_id": analysis["prediction_id"],
            "verdict": "wrong",
            "corrected_label": "euphoria",
        },
        headers=HEADERS,
    )
    assert response.status_code == 422


def test_feedback_rejects_invalid_verdict(client: TestClient) -> None:
    analysis = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS).json()
    response = client.post(
        "/api/v1/feedback",
        json={"prediction_id": analysis["prediction_id"], "verdict": "maybe"},
        headers=HEADERS,
    )
    assert response.status_code == 422


def test_stream_emits_one_sentence_event_each(client: TestClient) -> None:
    response = client.post(
        "/api/v1/analyze/stream",
        json={"text": "I am happy. I am sad. I am calm.", "mode": "arc"},
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = [line for line in response.text.splitlines() if line.startswith("event: ")]
    assert events.count("event: sentence") == 3
    assert "event: done" in events

    done = _event_payload(response.text, "done")
    assert done["sentences"] == 3
    assert done["truncated"] is False
    assert len(done["sentence_ids"]) == 3
    assert done["mapping_version"]

    first = _event_payload(response.text, "sentence")
    assert first["index"] == 0
    assert first["text"] == "I am happy."
    assert len(first["face"]) == 13


def test_stream_guardrail_short_circuits(client: TestClient) -> None:
    response = client.post(
        "/api/v1/analyze/stream",
        json={"text": CRISIS, "mode": "arc"},
        headers=HEADERS,
    )
    assert "event: guardrail" in response.text
    assert "event: sentence" not in response.text


def test_feedback_summary_counts_verdicts(client: TestClient) -> None:
    analysis = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS).json()
    prediction_id = analysis["prediction_id"]
    client.post(
        "/api/v1/feedback",
        json={"prediction_id": prediction_id, "verdict": "wrong", "corrected_label": "sadness"},
        headers=HEADERS,
    )
    client.post(
        "/api/v1/feedback",
        json={"prediction_id": prediction_id, "verdict": "correct"},
        headers=HEADERS,
    )

    summary = client.get("/api/v1/feedback/summary", headers=HEADERS).json()
    assert summary["total"] == 2
    assert summary["wrong"] == 1
    assert summary["correct"] == 1
    assert summary["with_correction"] == 1
    assert summary["top_corrections"] == [{"label": "sadness", "count": 1}]


def test_feedback_summary_is_session_scoped(client: TestClient) -> None:
    analysis = client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS).json()
    client.post(
        "/api/v1/feedback",
        json={"prediction_id": analysis["prediction_id"], "verdict": "correct"},
        headers=HEADERS,
    )
    other = {"X-Session-Id": "other-session-004"}
    assert client.get("/api/v1/feedback/summary", headers=other).json()["total"] == 0


@pytest.mark.parametrize("path", ["/api/v1/analyze", "/api/v1/analyze/stream"])
def test_both_analysis_routes_require_text(client: TestClient, path: str) -> None:
    assert client.post(path, json={}, headers=HEADERS).status_code == 422


def test_rate_limit_returns_429(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, rate_limit_requests=2, rate_limit_window_s=60)
    with TestClient(create_app(settings)) as limited:
        payload = {"text": SAMPLE}
        assert limited.post("/api/v1/analyze", json=payload, headers=HEADERS).status_code == 200
        assert limited.post("/api/v1/analyze", json=payload, headers=HEADERS).status_code == 200
        blocked = limited.post("/api/v1/analyze", json=payload, headers=HEADERS)
        assert blocked.status_code == 429
        assert "retry-after" in {key.lower() for key in blocked.headers}

        # Health is not rate limited: a monitor must always get an answer.
        assert limited.get("/api/v1/health").status_code == 200


def test_rate_limit_is_per_session(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, rate_limit_requests=1, rate_limit_window_s=60)
    with TestClient(create_app(settings)) as limited:
        payload = {"text": SAMPLE}
        assert limited.post("/api/v1/analyze", json=payload, headers=HEADERS).status_code == 200
        other = {"X-Session-Id": "another-session-002"}
        assert limited.post("/api/v1/analyze", json=payload, headers=other).status_code == 200
