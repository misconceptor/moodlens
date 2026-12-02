"""Shared multilabel metrics for the baselines and the eval report (spec §11).

One implementation, used by B1 and B2, so the comparison table cannot quietly
measure two different things. Everything here operates on
``(n_examples, n_labels)`` matrices in ``app/mapping/labels.py::EMOTIONS`` order.

Decisions worth flagging:

* **Macro-F1 uses all 28 labels, with 0 for labels that never fire.** Dropping
  rare labels from the average is the standard way to make a GoEmotions number
  look better than it is; ``per_label`` is reported alongside so nobody has to
  trust the aggregate.
* **ECE is computed per label and averaged.** Calibration is per-label here
  (28 independent sigmoids), so one global binning would hide the labels that
  matter. 15 equal-width bins.
* **Thresholds are tuned on dev, never on test.** Tuning on test would leak and
  inflate every number in the table.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

DEFAULT_GRID = tuple(round(0.05 + 0.01 * step, 2) for step in range(91))  # 0.05 .. 0.95
ECE_BINS = 15


def to_matrix(rows: Iterable[dict], labels: Sequence[str]) -> np.ndarray:
    """Dense 0/1 label matrix from ``{"labels": [...]}`` rows."""
    index = {label: position for position, label in enumerate(labels)}
    rows = list(rows)
    matrix = np.zeros((len(rows), len(labels)), dtype=np.int8)
    for row_number, row in enumerate(rows):
        for label in row["labels"]:
            position = index.get(label)
            if position is None:
                raise KeyError(f"unknown label {label!r} in row {row_number}")
            matrix[row_number, position] = 1
    return matrix


def _binary_f1(true: np.ndarray, predicted: np.ndarray) -> float:
    tp = float(np.sum(true & predicted))
    fp = float(np.sum(~true & predicted))
    fn = float(np.sum(true & ~predicted))
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else 2 * tp / denominator


def tune_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    labels: Sequence[str],
    grid: Sequence[float] = DEFAULT_GRID,
) -> dict[str, float]:
    """Per-label threshold maximising F1 on the *dev* split.

    Ties resolve to the threshold closest to 0.5, which keeps the decision rule
    as boring as possible when the data cannot distinguish the options.
    """
    thresholds: dict[str, float] = {}
    for position, label in enumerate(labels):
        true = y_true[:, position].astype(bool)
        scores = y_score[:, position]
        best_score = -1.0
        best_threshold = 0.5
        for threshold in grid:
            predicted = scores >= threshold
            empty_case = not predicted.any() and not true.any()
            score = 0.0 if empty_case else _binary_f1(true, predicted)
            improved = score > best_score + 1e-9
            tied_and_closer = (
                abs(score - best_score) <= 1e-9
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            )
            if improved or tied_and_closer:
                best_score = score
                best_threshold = threshold
        thresholds[label] = float(best_threshold)
    return thresholds


def apply_thresholds(
    y_score: np.ndarray, thresholds: dict[str, float], labels: Sequence[str]
) -> np.ndarray:
    cutoffs = np.array([thresholds.get(label, 0.5) for label in labels])
    return (y_score >= cutoffs).astype(np.int8)


def summarise(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[str]) -> dict:
    """Macro/micro F1 plus the per-label table, all from the same matrices."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=list(range(len(labels)))
    )
    micro = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "precision_micro": float(micro[0]),
        "recall_micro": float(micro[1]),
        "per_label": {
            label: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
    }


def expected_calibration_error(
    y_true: np.ndarray, y_score: np.ndarray, bins: int = ECE_BINS
) -> float:
    """Mean per-label binary ECE over 15 equal-width confidence bins."""
    if not len(y_true):
        return 0.0
    errors: list[float] = []
    for position in range(y_true.shape[1]):
        true = y_true[:, position].astype(float)
        scores = y_score[:, position]
        ece = 0.0
        for lower in np.linspace(0.0, 1.0, bins, endpoint=False):
            upper = lower + 1.0 / bins
            mask = (scores > lower) & (scores <= upper)
            if not mask.any():
                continue
            confidence = float(scores[mask].mean())
            accuracy = float(true[mask].mean())
            ece += (mask.sum() / len(scores)) * abs(confidence - accuracy)
        errors.append(ece)
    return float(np.mean(errors))


def latency_summary(
    predict_one: Callable[[str], object], texts: Sequence[str], sample: int = 400
) -> dict[str, float]:
    """p50/p95/p99 wall-clock latency per example, single-threaded."""
    import time

    timings: list[float] = []
    for text in list(texts[:sample]):
        started = time.perf_counter()
        predict_one(text)
        timings.append((time.perf_counter() - started) * 1000.0)
    if not timings:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "examples": 0}
    array = np.sort(np.array(timings))
    return {
        "p50_ms": round(float(np.percentile(array, 50)), 2),
        "p95_ms": round(float(np.percentile(array, 95)), 2),
        "p99_ms": round(float(np.percentile(array, 99)), 2),
        "examples": len(timings),
    }


@dataclass(frozen=True)
class BaselineRow:
    """One row of the comparison table (spec §3.4)."""

    name: str
    macro_f1: float
    micro_f1: float
    ece: float
    p95_ms: float
    size_mb: float
    notes: str = ""


def markdown_table(rows: Sequence[BaselineRow]) -> str:
    lines = [
        "| baseline | macro-F1 | micro-F1 | ECE | p95 latency | size | notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.macro_f1:.3f} | {row.micro_f1:.3f} | {row.ece:.3f} | "
            f"{row.p95_ms:.1f} ms | {row.size_mb:.1f} MB | {row.notes} |"
        )
    return "\n".join(lines)
