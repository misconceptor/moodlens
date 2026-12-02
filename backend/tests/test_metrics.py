"""Tests for the shared evaluation metrics.

The point of these is that B1 and B2 are compared by *this* code, so a bug here
silently rewrites the headline table. Synthetic matrices with known answers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval import metrics  # noqa: E402

LABELS = ["joy", "anger", "neutral"]


def test_to_matrix_maps_names_to_columns() -> None:
    rows = [{"labels": ["joy"]}, {"labels": ["anger", "neutral"]}, {"labels": []}]
    matrix = metrics.to_matrix(rows, LABELS)
    assert matrix.shape == (3, 3)
    assert matrix.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 0]]


def test_to_matrix_rejects_unknown_labels() -> None:
    with pytest.raises(KeyError):
        metrics.to_matrix([{"labels": ["euphoria"]}], LABELS)


def test_tune_thresholds_recovers_a_separable_cutoff() -> None:
    y_true = np.array([[1], [1], [0], [0]], dtype=np.int8)
    y_score = np.array([[0.9], [0.8], [0.2], [0.1]])
    thresholds = metrics.tune_thresholds(y_true, y_score, ["joy"])
    assert 0.21 <= thresholds["joy"] <= 0.79  # anywhere between the classes works
    predicted = metrics.apply_thresholds(y_score, thresholds, ["joy"])
    assert predicted.tolist() == [[1], [1], [0], [0]]


def test_tune_thresholds_falls_back_to_half_when_nothing_fires() -> None:
    y_true = np.zeros((3, 1), dtype=np.int8)
    y_score = np.array([[0.01], [0.02], [0.03]])
    assert metrics.tune_thresholds(y_true, y_score, ["joy"])["joy"] == pytest.approx(0.5)


def test_apply_thresholds_respects_per_label_cutoffs() -> None:
    y_score = np.array([[0.4, 0.4, 0.4]])
    thresholds = {label: 0.5 for label in LABELS}
    thresholds["anger"] = 0.3
    predicted = metrics.apply_thresholds(y_score, thresholds, LABELS)
    assert predicted.tolist() == [[0, 1, 0]]


def test_summarise_perfect_and_empty_predictions() -> None:
    y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int8)
    perfect = metrics.summarise(y_true, y_true.copy(), LABELS)
    assert perfect["macro_f1"] == pytest.approx(1.0)
    assert perfect["micro_f1"] == pytest.approx(1.0)
    assert perfect["per_label"]["joy"]["support"] == 1

    silent = metrics.summarise(y_true, np.zeros_like(y_true), LABELS)
    assert silent["macro_f1"] == 0.0
    assert silent["micro_f1"] == 0.0


def test_summarise_counts_all_labels_in_the_macro_average() -> None:
    """A label nobody predicts still drags macro-F1 down; that is the point."""
    y_true = np.array([[1, 0], [0, 1]], dtype=np.int8)
    y_pred = np.array([[1, 0], [1, 0]], dtype=np.int8)
    summary = metrics.summarise(y_true, y_pred, ["joy", "anger"])
    # joy F1 = 2*1/(2+0+0) = 0.667, anger F1 = 0 -> macro 0.333
    assert summary["macro_f1"] == pytest.approx(1 / 3, abs=0.01)
    assert summary["per_label"]["anger"]["f1"] == 0.0


def test_ece_is_zero_when_probabilities_match_frequencies() -> None:
    y_true = np.array([[1], [1], [0], [0]], dtype=np.int8)
    # every example says 0.5, and half of them are positive
    y_score = np.full((4, 1), 0.5)
    assert metrics.expected_calibration_error(y_true, y_score) == pytest.approx(0.0, abs=1e-9)


def test_ece_is_large_for_confident_wrong_predictions() -> None:
    y_true = np.zeros((4, 1), dtype=np.int8)
    y_score = np.full((4, 1), 0.95)
    assert metrics.expected_calibration_error(y_true, y_score) > 0.9


def test_markdown_table_renders_every_row() -> None:
    table = metrics.markdown_table(
        [
            metrics.BaselineRow("B1", 0.31, 0.37, 0.25, 0.1, 0.0, "no training"),
            metrics.BaselineRow("B2", 0.45, 0.52, 0.05, 4.2, 12.4, "tf-idf"),
        ]
    )
    lines = table.splitlines()
    assert lines[0].startswith("| baseline |")
    assert len(lines) == 4
    assert "| B1 | 0.310 |" in lines[2]
    assert "| B2 | 0.450 |" in lines[3]
