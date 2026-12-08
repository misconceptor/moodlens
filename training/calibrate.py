"""Post-hoc calibration (spec §3.3): per-label thresholds + temperature scaling.

Fitted on **dev**, reported on dev and test. Two separate jobs, deliberately:

* **Thresholds** pick the operating point — a 0.5 cutoff is wrong for a label that
  fires on 0.3% of examples. Fitted by maximising per-label F1 on dev.
* **Temperature** fixes the *numbers*: one scalar divided into the logits before
  the sigmoid, fitted by minimising BCE on dev. It cannot change the ranking,
  only how confident the model claims to be.

Writes the exact filenames ``app/ml/predictor.py`` already looks for:

    artifacts/thresholds.json   {label: threshold}
    artifacts/calibration.json  {"temperature": T, "ece_before": ..., ...}

The predictor reports ``temperature: 1.0`` when this file is missing, so an
uncalibrated model can never masquerade as a calibrated one.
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

ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts"
TORCH_DIR = ARTIFACT_DIR / "torch"
DATA_DIR = REPO_ROOT / "training" / "data"

DEFAULT_GRID = tuple(round(0.5 + 0.05 * step, 2) for step in range(51))  # 0.5 .. 3.0


def load_rows(split: str, limit: int = 0) -> list[dict]:
    path = DATA_DIR / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing — run training/prepare_data.py first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit else rows


def collect_logits(
    model, tokenizer, texts: list[str], max_len: int, batch: int, device: str, log_every: int = 40
):
    """Raw Head A logits and range-scaled Head B outputs, as numpy.

    Kept device-agnostic on purpose: calibration is the one place a CPU-only run is
    tempting, and 10k sequences on 2 CPU cores takes half an hour. The first Colab
    run did exactly that.
    """
    import torch

    logits: list[np.ndarray] = []
    vads: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch):
            chunk = texts[start : start + batch]
            encoded = tokenizer(
                chunk, return_tensors="pt", truncation=True, max_length=max_len, padding=True
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            emotion, vad = model(encoded["input_ids"], encoded["attention_mask"])
            logits.append(emotion.cpu().numpy())
            vads.append(
                torch.stack([torch.tanh(vad[:, 0]), torch.sigmoid(vad[:, 1])], dim=1)
                .cpu()
                .numpy()
            )
            if log_every and (start // batch) % log_every == 0:
                print(f"  {min(start + batch, len(texts))}/{len(texts)}", flush=True)
    return np.vstack(logits), np.vstack(vads)


def fit_temperature(
    logits: np.ndarray, y_true: np.ndarray, grid=DEFAULT_GRID
) -> tuple[float, float]:
    """Single temperature minimising multilabel BCE on dev."""
    best_temperature, best_loss = 1.0, float("inf")
    for temperature in grid:
        probabilities = 1.0 / (1.0 + np.exp(-logits / temperature))
        clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
        loss = float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped)))
        if loss < best_loss:
            best_temperature, best_loss = temperature, loss
    return float(best_temperature), best_loss


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="rows per split (smoke test)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=40, help="print progress every N batches")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    args = parser.parse_args()

    import torch
    from app.ml.torch_model import load_checkpoint

    if args.artifacts_dir:
        global ARTIFACT_DIR, TORCH_DIR
        ARTIFACT_DIR = args.artifacts_dir
        TORCH_DIR = args.artifacts_dir / "torch"

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer, meta = load_checkpoint(TORCH_DIR)
    model = model.to(device)
    max_len = int(meta.get("max_len", 128))
    labels = list(EMOTIONS)
    print(f"device={device} batch={args.batch_size}")

    print("collecting dev logits…")
    dev = load_rows("dev", args.limit)
    dev_logits, _ = collect_logits(
        model,
        tokenizer,
        [row["text"] for row in dev],
        max_len,
        args.batch_size,
        device,
        args.log_every,
    )
    y_dev = metrics.to_matrix(dev, labels)

    print("collecting test logits…")
    test = load_rows("test", args.limit)
    test_logits, _ = collect_logits(
        model,
        tokenizer,
        [row["text"] for row in test],
        max_len,
        args.batch_size,
        device,
        args.log_every,
    )
    y_test = metrics.to_matrix(test, labels)

    before_test = 1.0 / (1.0 + np.exp(-test_logits))
    temperature, _ = fit_temperature(dev_logits, y_dev)
    after_dev = 1.0 / (1.0 + np.exp(-dev_logits / temperature))
    after_test = 1.0 / (1.0 + np.exp(-test_logits / temperature))

    # Thresholds on the *calibrated* dev probabilities — that is what serves.
    thresholds = metrics.tune_thresholds(y_dev, after_dev, labels)
    dev_summary = metrics.summarise(
        y_dev, metrics.apply_thresholds(after_dev, thresholds, labels), labels
    )
    test_summary = metrics.summarise(
        y_test, metrics.apply_thresholds(after_test, thresholds, labels), labels
    )

    ece_before = metrics.expected_calibration_error(y_test, before_test)
    ece_after = metrics.expected_calibration_error(y_test, after_test)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2) + "\n", encoding="utf-8"
    )
    calibration = {
        "temperature": temperature,
        "fitted_on": "dev",
        "metric": "multilabel-bce",
        "ece_before": round(ece_before, 4),
        "ece_after": round(ece_after, 4),
        "dev": dev_summary,
        "test": test_summary,
        "threshold_grid": "0.05..0.95 step 0.01, per-label F1 on dev",
        "temperature_grid": list(DEFAULT_GRID),
    }
    (ARTIFACT_DIR / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\ntemperature {temperature:.2f} | ECE (test) {ece_before:.4f} -> {ece_after:.4f}\n"
        f"test macro-F1 {test_summary['macro_f1']:.4f} | micro-F1 "
        f"{test_summary['micro_f1']:.4f} | dev macro-F1 {dev_summary['macro_f1']:.4f}"
    )
    print(f"wrote {ARTIFACT_DIR}/thresholds.json + calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
