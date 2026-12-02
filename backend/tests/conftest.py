"""Shared fixtures.

Every test gets a fresh in-memory database and a throwaway artifacts directory,
so nothing leaks between tests and no test can accidentally read a real model.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.mapping.labels import EMOTIONS
from app.ml.predictor import PredictorRegistry, RawPrediction
from fastapi.testclient import TestClient

SESSION = "test-session-0001"
HEADERS = {"X-Session-Id": SESSION}


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("artifacts")


def make_settings(artifacts_dir: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "artifacts_dir": artifacts_dir,
        "database_url": "sqlite://",
        "run_cleanup": False,
        "rate_limit_requests": 10_000,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


@pytest.fixture()
def settings(artifacts_dir: Path) -> Settings:
    return make_settings(artifacts_dir)


@pytest.fixture()
def client(settings: Settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


class StubPredictor:
    """Deterministic predictor for testing the composition rules.

    Lets a test say "the model is 0.2 sure of everything" without depending on
    the lexicon's numbers, which exist to be beaten, not to be asserted on.
    """

    degraded = False

    def __init__(
        self,
        probs: dict[str, float] | None = None,
        *,
        uniform: float = 0.0,
        valence: float = 0.0,
        arousal: float = 0.5,
        explanation: tuple[tuple[str, float], ...] = (),
        model_version: str = "stub-v1",
    ) -> None:
        values = [uniform] * len(EMOTIONS)
        for label, prob in (probs or {}).items():
            values[EMOTIONS.index(label)] = prob
        self.probs = tuple(values)
        self.valence = valence
        self.arousal = arousal
        self.explanation = explanation
        self.model_version = model_version
        self.calls: list[tuple[str, bool]] = []

    def predict(self, text: str, explain: bool = True) -> RawPrediction:
        self.calls.append((text, explain))
        return RawPrediction(
            probs=self.probs,
            valence=self.valence,
            arousal=self.arousal,
            explanation=self.explanation,
            degraded=self.degraded,
            model_version=self.model_version,
        )

    def info(self) -> dict[str, object]:
        return {"kind": "stub", "model_version": self.model_version}


@pytest.fixture()
def stub_registry() -> PredictorRegistry:
    return PredictorRegistry(StubPredictor({"joy": 0.92, "neutral": 0.1}), "stub")


def stub_registry_with(**kwargs: object) -> PredictorRegistry:
    return PredictorRegistry(StubPredictor(**kwargs), "stub")  # type: ignore[arg-type]
