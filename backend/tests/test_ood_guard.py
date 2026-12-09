"""The OOD guard: does it flag nonsense, spare real text, and degrade loudly?

The signal's quality is measured in ``eval/ood_lm_probe.py`` and REPORT §8d; what is
tested here is the serving contract — the numbers below are whatever the shipped artifact
says, and the assertions are about *ordering* (nonsense worse than text) and about the
app's behaviour when the artifact is missing or disabled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.analysis import analyze_one
from app.config import Settings
from app.mapping.labels import MappingRegistry
from app.ml.ood import NAME as OOD_NAME
from app.ml.ood import OutOfDomainDetector
from app.ml.predictor import PredictorRegistry
from app.safety.guardrail import Guardrail
from conftest import StubPredictor

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED = REPO_ROOT / "training" / "artifacts" / OOD_NAME

requires_artifact = pytest.mark.skipif(
    not SHIPPED.is_file(), reason="ood_lm.json not exported (run training/export_ood_lm.py)"
)

ENGLISH = "I love this so much, it is amazing!"
NONSENSE = "asdf qwer zxcv"
CYRILLIC = "Я очень счастлив сегодня"


@requires_artifact
def test_nonsense_scores_worse_than_real_text() -> None:
    detector = OutOfDomainDetector.load(SHIPPED)
    assert detector.score(NONSENSE) > detector.score(ENGLISH)
    assert detector.score(CYRILLIC) > detector.score(ENGLISH)


@requires_artifact
def test_the_flag_fires_where_the_report_says_it_does() -> None:
    detector = OutOfDomainDetector.load(SHIPPED)
    assert detector.check(NONSENSE).flagged is True
    assert detector.check(CYRILLIC).flagged is True
    assert detector.check(ENGLISH).flagged is False
    # A curated GoEmotions-style sentence must not be flagged: 0/30 of the study pack
    # fire, and that is the property that makes the banner credible.
    assert detector.check("The meal was fine, nothing special.").flagged is False


@requires_artifact
def test_the_verdict_exposes_the_margin() -> None:
    detector = OutOfDomainDetector.load(SHIPPED)
    verdict = detector.check(NONSENSE)
    assert verdict.threshold == detector.threshold
    assert verdict.score > verdict.threshold
    assert verdict.as_dict()["signal"] == "char-4gram-lm"


@requires_artifact
def test_analysis_carries_the_flag_but_keeps_the_prediction(artifacts_dir: Path) -> None:
    """The flag describes the input; it must not rewrite the model's answer."""
    detector = OutOfDomainDetector.load(SHIPPED)
    registry = PredictorRegistry(StubPredictor({"joy": 0.92}), "stub")
    analysis = analyze_one(
        NONSENSE,
        explain=False,
        registry=registry,
        mappings=MappingRegistry.load(),
        settings=Settings(database_url="sqlite://", run_cleanup=False),
        guardrail=Guardrail.load(),
        ood=detector,
    )
    assert analysis.ood is not None and analysis.ood.flagged is True
    # Same emotions the model produced — no silent demotion to "uncertain".
    assert analysis.state == "confident"
    assert analysis.emotions[0][0] == "joy"


@requires_artifact
def test_a_digit_free_ordinary_sentence_is_clean() -> None:
    """The property the banner's credibility rests on.

    Note the qualifier: *digit-free*. Digits are the most expensive characters for this
    model ("The meeting is at 3pm in room 204." scores 3.25, just under the 3.358
    threshold, because GoEmotions contains almost no digits), so a longer digit-heavy
    sentence is the first thing that would flag spuriously — REPORT §8d names that as the
    signal's known edge. This test pins the part that must keep working.
    """
    detector = OutOfDomainDetector.load(SHIPPED)
    for text in (
        "I love this so much, it is amazing!",
        "The meal was fine, nothing special.",
        "Honestly I am not sure how I feel about any of this.",
        "Yeah that was inexcusable",
    ):
        assert detector.check(text).flagged is False, text


@requires_artifact
def test_the_stored_threshold_matches_its_stated_false_alarm_rate() -> None:
    """Regression test for a real bug: calibrating on one model, serving another.

    The first shipped artifact computed its threshold on the *unpruned* language model and
    served the pruned one. Pruning raises scores, so the stored threshold produced a 9%
    false-alarm rate against a documented 2%. Nothing in the response shape or the unit
    tests could see it; only re-measuring the shipped path could.

    This asserts the invariant directly: the threshold in the artifact, applied to the
    same dev rows the exporter used, yields the false-alarm rate the artifact claims.
    """
    dev_path = REPO_ROOT / "training" / "data" / "dev.jsonl"
    if not dev_path.is_file():
        pytest.skip("dev split not downloaded")
    payload = json.loads(SHIPPED.read_text(encoding="utf-8"))
    detector = OutOfDomainDetector.load(SHIPPED)

    rows = [
        json.loads(line)["text"]
        for line in dev_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: int(payload["threshold_on"]["rows"])]
    actual = sum(1 for text in rows if detector.score(text) > detector.threshold) / len(rows)

    assert abs(actual - float(payload["fpr"])) <= 0.01, (
        f"threshold {detector.threshold:.3f} yields {actual:.1%} false alarms, "
        f"artifact claims {float(payload['fpr']):.1%}"
    )


def test_without_a_detector_there_is_no_flag(artifacts_dir: Path) -> None:
    registry = PredictorRegistry(StubPredictor({"joy": 0.92}), "stub")
    analysis = analyze_one(
        NONSENSE,
        explain=False,
        registry=registry,
        mappings=MappingRegistry.load(),
        settings=Settings(database_url="sqlite://", run_cleanup=False),
        guardrail=Guardrail.load(),
    )
    assert analysis.ood is None


def _app_with_artifact(artifacts_dir: Path, *, copy_artifact: bool):  # noqa: ANN202
    from shutil import copyfile

    from app.main import create_app
    from conftest import make_settings
    from fastapi.testclient import TestClient

    if copy_artifact:
        copyfile(SHIPPED, artifacts_dir / OOD_NAME)
    settings = make_settings(artifacts_dir)
    return TestClient(create_app(settings)), settings


@requires_artifact
def test_health_reports_the_guard_as_live(artifacts_dir: Path) -> None:
    with _app_with_artifact(artifacts_dir, copy_artifact=True)[0] as client:
        ood = client.get("/api/v1/health").json()["ood"]
    assert ood["enabled"] is True
    assert ood["available"] is True
    assert ood["signal"] == "char-4gram-lm"
    assert ood["threshold"] > 0


def test_health_reports_a_missing_artifact_instead_of_pretending(tmp_path: Path) -> None:
    """Enabled but unavailable must be visible: otherwise the guard looks live and is not.

    Uses a private empty directory rather than the shared session fixture: another test
    copies the artifact into that one, and "missing" has to mean missing.
    """
    with _app_with_artifact(tmp_path, copy_artifact=False)[0] as client:
        ood = client.get("/api/v1/health").json()["ood"]
    assert ood["enabled"] is True
    assert ood["available"] is False
    assert ood["threshold"] is None


@requires_artifact
def test_the_api_flags_nonsense_and_not_real_text(artifacts_dir: Path) -> None:
    headers = {"X-Session-Id": "ood-test-session-01"}
    with _app_with_artifact(artifacts_dir, copy_artifact=True)[0] as client:
        flagged = client.post(
            "/api/v1/analyze", json={"text": NONSENSE, "explain": False}, headers=headers
        ).json()
        clean = client.post(
            "/api/v1/analyze", json={"text": ENGLISH, "explain": False}, headers=headers
        ).json()

    assert flagged["ood"]["flagged"] is True
    assert clean["ood"]["flagged"] is False
    # The flag never suppresses the prediction: both responses keep emotions and state.
    assert flagged["emotions"] and flagged["state"] in {"confident", "uncertain"}


@requires_artifact
def test_the_guard_can_be_switched_off(artifacts_dir: Path) -> None:
    from shutil import copyfile

    from app.main import create_app
    from conftest import make_settings
    from fastapi.testclient import TestClient

    copyfile(SHIPPED, artifacts_dir / OOD_NAME)
    settings = make_settings(artifacts_dir, ood_guard=False)
    with TestClient(create_app(settings)) as client:
        health = client.get("/api/v1/health").json()
        response = client.post(
            "/api/v1/analyze",
            json={"text": NONSENSE, "explain": False},
            headers={"X-Session-Id": "ood-off-session-1"},
        ).json()
    assert health["ood"] == {
        "enabled": False,
        "available": False,
        "threshold": None,
        "signal": None,
    }
    assert response["ood"] is None
