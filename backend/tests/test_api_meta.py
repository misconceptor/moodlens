"""Meta endpoints: /health, /model-info, /history, /guardrail."""

from __future__ import annotations

from app.api.schemas import MAX_TEXT_CHARS
from app.config import Settings
from app.mapping.labels import ARCHETYPES, EMOTIONS, RIG_PARAMS
from conftest import HEADERS
from fastapi.testclient import TestClient

SAMPLE = "I love this so much, it's amazing!"


def test_health_reports_degraded_without_artifacts(client: TestClient) -> None:
    body = client.get("/api/v1/health").json()
    assert body["status"] == "degraded"
    assert body["degraded"] is True
    # A lexicon fallback is NOT a loaded model; /health says so plainly.
    assert body["model_loaded"] is False
    assert body["model_version"] == "vader-baseline-b1"
    assert body["predictor"]["kind"] == "lexicon"
    assert body["predictor"]["fallback_reason"] == "artifacts-missing"
    assert body["storage"]["retention_days"] == 30
    assert body["uptime_s"] >= 0


def test_health_counts_predictions(client: TestClient) -> None:
    assert client.get("/api/v1/health").json()["storage"]["predictions"] == 0
    client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    assert client.get("/api/v1/health").json()["storage"]["predictions"] == 1


def test_model_info_documents_the_whole_mapping(client: TestClient) -> None:
    body = client.get("/api/v1/model-info").json()

    assert body["labels"] == list(EMOTIONS)
    assert body["archetypes"] == list(ARCHETYPES)
    assert body["rig_params"] == list(RIG_PARAMS)
    assert set(body["emotion_to_archetype"]) == set(EMOTIONS)
    assert set(body["emojis"]) == set(EMOTIONS)
    assert all(len(entries) == 3 for entries in body["emojis"].values())
    # The rationale belongs to the pick, i.e. the primary entry.
    assert all(entries[0]["rationale"] for entries in body["emojis"].values())
    assert all(
        entry["name"] for entries in body["emojis"].values() for entry in entries
    )

    assert body["limits"]["max_text_chars"] == MAX_TEXT_CHARS
    assert body["card"]["disclaimer"].startswith("Estimated from text")
    assert body["retention_days"] == 30
    assert "explanation_available" in body["explanation"]


def test_max_text_chars_stays_in_sync_with_settings() -> None:
    """The schema constant and the settings default must not drift apart."""
    assert Settings().max_text_chars == MAX_TEXT_CHARS


def test_history_limit_is_capped(client: TestClient) -> None:
    for _ in range(3):
        client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    body = client.get("/api/v1/history", params={"limit": 2}, headers=HEADERS).json()
    assert len(body) == 2


def test_history_can_include_text_when_asked(client: TestClient) -> None:
    client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    body = client.get(
        "/api/v1/history", params={"include_text": "true"}, headers=HEADERS
    ).json()
    assert body[0]["text"] == SAMPLE


def test_history_entries_carry_versions_and_face(client: TestClient) -> None:
    client.post("/api/v1/analyze", json={"text": SAMPLE}, headers=HEADERS)
    entry = client.get("/api/v1/history", headers=HEADERS).json()[0]
    assert entry["model_version"] == "vader-baseline-b1"
    assert entry["mapping_version"]
    assert set(entry["face"]) == set(RIG_PARAMS) | {"blink_rate"}
    assert entry["emojis"]
    assert entry["ts"].endswith("Z")


def test_guardrail_endpoint_flags_crisis_text(client: TestClient) -> None:
    body = client.post(
        "/api/v1/guardrail", json={"text": "I want to kill myself"}
    ).json()
    assert body["crisis"] is True
    assert body["message"]
    assert body["resources"]


def test_guardrail_endpoint_passes_ordinary_text(client: TestClient) -> None:
    body = client.post("/api/v1/guardrail", json={"text": SAMPLE}).json()
    assert body == {"crisis": False, "message": None, "resources": []}


def test_openapi_schema_builds(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert "/api/v1/analyze" in schema["paths"]
    assert "/api/v1/analyze/stream" in schema["paths"]
    assert "/api/v1/feedback" in schema["paths"]
    assert "/api/v1/model-info" in schema["paths"]
    assert "/api/v1/history" in schema["paths"]
    assert "/api/v1/health" in schema["paths"]
    assert "/api/v1/guardrail" in schema["paths"]
