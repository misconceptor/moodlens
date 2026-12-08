"""Per-label isotonic calibration, measured against temperature scaling.

Why this exists: the report's two ugliest findings are the same finding. B3 is the
worst-calibrated model (ECE 0.113) and its abstention state never fires, because it
answers gibberish with 0.97 confidence. One global temperature cannot fix that — it
can only squeeze everything uniformly.

Method: fit an isotonic regression per label on **dev** (monotone, so ranking is
preserved), then compare three mappings on **test**:

    raw  ->  sigmoid(logit)
    temp ->  sigmoid(logit / T)          (T fitted earlier, 0.90)
    iso  ->  isotonic_label(raw)

Reported for each: mean per-label ECE, and how many test items fall under the 0.35
abstention threshold. That second number is the one that decides whether abstention
comes back to life.

    python training/calibrate_isotonic.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402

from eval import metrics  # noqa: E402
from training.calibrate import collect_logits, load_rows  # noqa: E402

ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"
TORCH_DIR = ARTIFACT_DIR / "torch"
ABSTAIN = 0.35


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def fit_isotonic(
    dev_probs: np.ndarray, y_dev: np.ndarray, labels: list[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One monotone map per label, exported as breakpoints."""
    from sklearn.isotonic import IsotonicRegression

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for position, label in enumerate(labels):
        x = dev_probs[:, position]
        y = y_dev[:, position].astype(float)
        if len(np.unique(y)) < 2:
            # A label that never fires on dev cannot be calibrated; keep it as-is.
            curves[label] = (np.array([0.0, 1.0]), np.array([0.0, 1.0]))
            continue
        model = IsotonicRegression(increasing=True, out_of_bounds="clip")
        model.fit(x, y)
        grid = np.unique(np.clip(np.linspace(0.0, 1.0, 201), 0.0, 1.0))
        curves[label] = (grid, model.predict(grid))
    return curves


def apply_isotonic(
    probs: np.ndarray, curves: dict[str, tuple[np.ndarray, np.ndarray]], labels: list[str]
) -> np.ndarray:
    out = np.empty_like(probs)
    for position, label in enumerate(labels):
        xs, ys = curves[label]
        out[:, position] = np.interp(probs[:, position], xs, ys)
    return out


def abstention_rate(probs: np.ndarray) -> dict[str, float]:
    top = probs.max(axis=1)
    return {
        "abstain_fraction": round(float((top < ABSTAIN).mean()), 4),
        "min_top_prob": round(float(top.min()), 4),
        "median_top_prob": round(float(np.median(top)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--write",
        action="store_true",
        help="write artifacts/isotonic.json so the serving path applies these curves",
    )
    args = parser.parse_args()

    from app.ml.torch_model import load_checkpoint

    model, tokenizer, meta = load_checkpoint(TORCH_DIR)
    max_len = int(meta.get("max_len", 128))
    labels = list(EMOTIONS)

    print("collecting dev logits…")
    dev = load_rows("dev", args.limit)
    dev_logits, _ = collect_logits(model, tokenizer, [r["text"] for r in dev], max_len, 128, "cpu", 0)
    y_dev = metrics.to_matrix(dev, labels)

    print("collecting test logits…")
    test = load_rows("test", args.limit)
    test_logits, _ = collect_logits(model, tokenizer, [r["text"] for r in test], max_len, 128, "cpu", 0)
    y_test = metrics.to_matrix(test, labels)

    calibration_path = ARTIFACT_DIR / "calibration.json"
    temperature = 1.0
    if calibration_path.exists():
        temperature = float(json.loads(calibration_path.read_text()).get("temperature", 1.0))

    dev_probs = sigmoid(dev_logits)
    test_probs = sigmoid(test_logits)
    curves = fit_isotonic(dev_probs, y_dev, labels)

    variants = {
        "raw": test_probs,
        f"temperature({temperature:.2f})": sigmoid(test_logits / temperature),
        "isotonic (per label)": apply_isotonic(test_probs, curves, labels),
    }

    rows = {}
    print(f"\n{'mapping':24s} {'ECE':>7s} {'abstain':>9s} {'min top':>8s} {'median top':>11s}")
    for name, probs in variants.items():
        ece = metrics.expected_calibration_error(y_test, probs)
        abstain = abstention_rate(probs)
        rows[name] = {"ece": round(ece, 4), **abstain}
        print(
            f"{name:24s} {ece:7.4f} {abstain['abstain_fraction']:9.4f} "
            f"{abstain['min_top_prob']:8.3f} {abstain['median_top_prob']:11.3f}"
        )

    best = min(rows, key=lambda name: rows[name]["ece"])
    print(f"\nbest ECE: {best} ({rows[best]['ece']:.4f})")

    payload = {
        "labels": labels,
        "temperature": temperature,
        "abstain_threshold": ABSTAIN,
        "variants": rows,
        "best": best,
        "isotonic_curves": {
            label: {"x": xs.round(4).tolist(), "y": ys.round(4).tolist()}
            for label, (xs, ys) in curves.items()
        },
    }
    if args.write:
        serving = {
            "method": "isotonic",
            "fitted_on": "dev",
            "abstain_threshold": ABSTAIN,
            "ece_test": rows[best]["ece"],
            "abstain_fraction_test": rows[best]["abstain_fraction"],
            "temperature": temperature,
            "curves": payload["isotonic_curves"],
        }
        serving_path = ARTIFACT_DIR / "isotonic.json"
        serving_path.write_text(json.dumps(serving, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {serving_path} (serving path will apply isotonic curves)")

    report_path = args.report or REPO_ROOT / "eval" / "reports" / "isotonic_calibration.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
