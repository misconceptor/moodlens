"""Per-label isotonic calibration: loading, application, and the fallback.

The calibration changes every probability the API returns, so it gets tests rather than
trust: curves must load, must be applied per label, must clamp outside their range, and
must degrade to temperature when the artifact ships no curves.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.mapping.labels import EMOTIONS, NUM_LABELS
from app.ml.predictor import OnnxPredictor, _load_isotonic


class _FakeSession:
    """Enough of an ORT session for ``_calibrate``; no inference is performed."""

    def get_inputs(self) -> list[object]:
        return []


def _settings(tmp_path: Path) -> Settings:
    return Settings(artifacts_dir=tmp_path, database_url="sqlite://", run_cleanup=False)


def _write_curves(tmp_path: Path, curves: dict) -> None:
    (tmp_path / "isotonic.json").write_text(
        json.dumps({"method": "isotonic", "curves": curves}), encoding="utf-8"
    )


def test_missing_file_means_no_isotonic(tmp_path: Path) -> None:
    assert _load_isotonic(_settings(tmp_path)) is None


def test_malformed_file_is_ignored(tmp_path: Path) -> None:
    (tmp_path / "isotonic.json").write_text("{not json", encoding="utf-8")
    assert _load_isotonic(_settings(tmp_path)) is None
    (tmp_path / "isotonic.json").write_text(json.dumps({"curves": {}}), encoding="utf-8")
    assert _load_isotonic(_settings(tmp_path)) is None


def test_curves_load_as_pairs(tmp_path: Path) -> None:
    _write_curves(tmp_path, {"joy": {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.2, 1.0]}})
    curves = _load_isotonic(_settings(tmp_path))
    assert curves is not None
    xs, ys = curves["joy"]
    assert xs == [0.0, 0.5, 1.0]
    assert ys == [0.0, 0.2, 1.0]


def test_mismatched_lengths_are_dropped(tmp_path: Path) -> None:
    _write_curves(tmp_path, {"joy": {"x": [0.0, 1.0], "y": [0.0]}})
    assert _load_isotonic(_settings(tmp_path)) is None


def _predictor(curves: dict | None, temperature: float = 0.9) -> OnnxPredictor:
    return OnnxPredictor(
        session=_FakeSession(),
        tokenizer=None,
        thresholds={label: 0.5 for label in EMOTIONS},
        temperature=temperature,
        model_version="test",
        device="cpu",
        precision="fp32",
        isotonic=curves,
    )


def test_temperature_is_used_when_no_curves() -> None:
    logits = np.zeros(NUM_LABELS)
    probs = _predictor(None)._calibrate(logits)
    assert probs == pytest.approx(0.5)


def test_isotonic_supersedes_temperature() -> None:
    """A curve fitted on raw probabilities must be fed raw probabilities."""
    logits = np.zeros(NUM_LABELS)  # raw sigmoid = 0.5
    curves = {"joy": ([0.0, 0.5, 1.0], [0.0, 0.8, 1.0])}
    probs = _predictor(curves)._calibrate(logits)
    joy = EMOTIONS.index("joy")
    assert probs[joy] == pytest.approx(0.8)  # the curve's value at 0.5, not temperature's
    others = [value for index, value in enumerate(probs) if index != joy]
    assert others == pytest.approx([0.5] * (NUM_LABELS - 1))


def test_values_outside_the_curve_are_clamped() -> None:
    curves = {"anger": ([0.2, 0.8], [0.1, 0.6])}
    logits = np.full(NUM_LABELS, -8.0)  # raw sigmoid ~0.0003, below the curve's range
    probs = _predictor(curves)._calibrate(logits)
    assert probs[EMOTIONS.index("anger")] == pytest.approx(0.1)
