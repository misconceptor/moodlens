"""Side-by-side baseline evaluation: B1 (lexicon) vs B2 (TF-IDF + LR).

Produces ``eval/reports/baselines.{md,json}``: the comparison table from spec
§3.4, measured by one shared metrics module so the rows are comparable.

Both baselines get the same treatment — per-label thresholds tuned on dev, then
scored on test, ECE on the raw scores, latency on the same sample size — because
the usual way to win an argument with a baseline is to measure it badly.

    python eval/evaluate.py            # writes the report
    python eval/evaluate.py --sample 500   # faster, for iteration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402
from app.ml import lexicon_fallback  # noqa: E402

from eval import metrics  # noqa: E402

DATA_DIR = REPO_ROOT / "training" / "data"
B2_ARTIFACT = REPO_ROOT / "training" / "artifacts" / "b2" / "b2_tfidf.joblib"
REPORT_DIR = REPO_ROOT / "eval" / "reports"


def load_split(name: str, sample: int = 0) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing — run training/prepare_data.py first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[:sample] if sample else rows


def score_lexicon(texts: list[str]) -> np.ndarray:
    return np.array(
        [lexicon_fallback.score_text(text, explain=False).probs for text in texts], dtype=float
    )


def score_b2(pipeline, texts: list[str]) -> np.ndarray:
    return np.asarray(pipeline.predict_proba(texts), dtype=float)


def score_onnx_batch(artifacts_dir: Path, texts: list[str], batch: int = 64) -> np.ndarray:
    """Batched ONNX scoring for evaluation (the serving path is single-text).

    Batching does not change the arithmetic, only the number of session calls; the
    per-request latency quoted in the report comes from ``eval/verify_artifacts.py``,
    which measures the real single-request path.
    """
    import onnxruntime as ort
    from transformers import AutoTokenizer

    with (artifacts_dir / "calibration.json").open(encoding="utf-8") as handle:
        temperature = float(json.load(handle).get("temperature", 1.0))

    # Serving applies isotonic curves when the artifact ships them, and isotonic
    # supersedes temperature (they are alternatives, not stages). Evaluation has to use
    # the same mapping or the B3 row describes a model nobody serves.
    isotonic_path = artifacts_dir / "isotonic.json"
    curves = None
    if isotonic_path.exists():
        payload = json.loads(isotonic_path.read_text(encoding="utf-8"))
        curves = payload.get("curves") or None

    session = ort.InferenceSession(
        str(artifacts_dir / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    tokenizer = AutoTokenizer.from_pretrained(str(artifacts_dir))
    input_names = [item.name for item in session.get_inputs()]
    probs: list[np.ndarray] = []

    for start in range(0, len(texts), batch):
        encoded = tokenizer(
            texts[start : start + batch],
            return_tensors="np",
            truncation=True,
            max_length=128,
            padding=True,
        )
        feeds = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": encoded["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        logits = np.asarray(session.run(None, feeds)[0], dtype=float)
        batch_probs = 1.0 / (1.0 + np.exp(-logits))
        if curves:
            for position, label in enumerate(EMOTIONS):
                points = curves.get(label)
                if points:
                    batch_probs[:, position] = np.interp(
                        batch_probs[:, position], points["x"], points["y"]
                    )
            # Same clip as the serving path: isotonic steps can emit exactly 0 or 1.
            batch_probs = np.clip(batch_probs, 0.001, 0.999)
        else:
            batch_probs = 1.0 / (1.0 + np.exp(-logits / temperature))
        probs.append(batch_probs)

    return np.vstack(probs)


def evaluate_baseline(
    name: str,
    labels: list[str],
    dev: list[dict],
    test: list[dict],
    dev_scores: np.ndarray,
    test_scores: np.ndarray,
    predict_one,
    size_mb: float,
    notes: str,
    sample: int,
) -> tuple[dict, metrics.BaselineRow]:
    y_dev = metrics.to_matrix(dev, labels)
    y_test = metrics.to_matrix(test, labels)

    thresholds = metrics.tune_thresholds(y_dev, dev_scores, labels)
    test_tuned = metrics.apply_thresholds(test_scores, thresholds, labels)
    test_at_half = (test_scores >= 0.5).astype(np.int8)

    summary = metrics.summarise(y_test, test_tuned, labels)
    half = metrics.summarise(y_test, test_at_half, labels)
    ece = metrics.expected_calibration_error(y_test, test_scores)

    latency = metrics.latency_summary(predict_one, [row["text"] for row in test], sample=sample)
    thresholds_dispersion = float(np.std(list(thresholds.values())))

    detail = {
        "name": name,
        "notes": notes,
        "thresholds": thresholds,
        "threshold_std": round(thresholds_dispersion, 3),
        "test_tuned": summary,
        "test_at_0.5": half,
        "ece_test": round(ece, 4),
        "latency": latency,
        "size_mb": round(size_mb, 2),
    }
    row = metrics.BaselineRow(
        name=name,
        macro_f1=summary["macro_f1"],
        micro_f1=summary["micro_f1"],
        ece=ece,
        p95_ms=latency["p95_ms"],
        size_mb=size_mb,
        notes=notes,
    )
    return detail, row


def per_label_table(details: dict[str, dict], labels: list[str]) -> str:
    """One row per label, one F1 column per baseline, plus the best-vs-rest delta."""
    names = list(details)
    header = "| label | support | " + " | ".join(names) + " | best − B2 |"
    lines = [header, "|" + "---|" * (len(names) + 3)]
    for label in labels:
        cells = [f"{details[name]['test_tuned']['per_label'][label]['f1']:.3f}" for name in names]
        support = details[names[0]]["test_tuned"]["per_label"][label]["support"]
        best = max(
            float(details[name]["test_tuned"]["per_label"][label]["f1"]) for name in names
        )
        reference = float(details["B2 tf-idf + logreg"]["test_tuned"]["per_label"][label]["f1"])
        lines.append(
            f"| {label} | {support} | " + " | ".join(cells) + f" | {best - reference:+.3f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=0, help="rows per split (0 = all)")
    parser.add_argument("--with-b3", action="store_true", help="also score the ONNX artifact")
    parser.add_argument("--out", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    labels = list(EMOTIONS)
    dev = load_split("dev", args.sample)
    test = load_split("test", args.sample)
    print(f"dev={len(dev)} test={len(test)}")

    if not B2_ARTIFACT.exists():
        raise SystemExit(f"{B2_ARTIFACT} is missing — run training/baselines.py first")
    bundle = joblib.load(B2_ARTIFACT)
    pipeline = bundle["pipeline"]
    b2_size_mb = B2_ARTIFACT.stat().st_size / (1024 * 1024)

    dev_texts = [row["text"] for row in dev]
    test_texts = [row["text"] for row in test]

    print("scoring B1 (lexicon)…")
    b1_dev = score_lexicon(dev_texts)
    b1_test = score_lexicon(test_texts)

    print("scoring B2 (tf-idf + logreg)…")
    b2_dev = score_b2(pipeline, dev_texts)
    b2_test = score_b2(pipeline, test_texts)

    b1_detail, b1_row = evaluate_baseline(
        "B1 lexicon (VADER + cues)",
        labels,
        dev,
        test,
        b1_dev,
        b1_test,
        predict_one=lambda text: lexicon_fallback.score_text(text, explain=False).probs,
        size_mb=0.0,
        notes="no training, ships in the image",
        sample=args.sample or 400,
    )
    b2_detail, b2_row = evaluate_baseline(
        "B2 tf-idf + logreg",
        labels,
        dev,
        test,
        b2_dev,
        b2_test,
        predict_one=lambda text: pipeline.predict_proba([text])[0],
        size_mb=b2_size_mb,
        notes="word 1-2 grams, 28 binary LR",
        sample=args.sample or 400,
    )

    table = metrics.markdown_table([b1_row, b2_row])
    delta = b2_row.macro_f1 - b1_row.macro_f1

    details = {"B1 lexicon (VADER + cues)": b1_detail, "B2 tf-idf + logreg": b2_detail}

    if args.with_b3:
        artifacts = REPO_ROOT / "training" / "artifacts"
        if not (artifacts / "model.onnx").exists():
            raise SystemExit("--with-b3 needs training/artifacts/model.onnx")
        print("scoring B3 (onnx artifact)…")
        b3_dev = score_onnx_batch(artifacts, dev_texts)
        b3_test = score_onnx_batch(artifacts, test_texts)
        from app.config import Settings
        from app.ml.predictor import OnnxPredictor

        predictor, _reason = OnnxPredictor.try_create(Settings(artifacts_dir=artifacts))
        if predictor is None:
            raise SystemExit("could not load the ONNX predictor")
        b3_detail, b3_row = evaluate_baseline(
            "B3 distilroberta (onnx)",
            labels,
            dev,
            test,
            b3_dev,
            b3_test,
            predict_one=lambda text: predictor.predict(text, explain=False).probs,
            size_mb=(artifacts / "model.onnx").stat().st_size / (1024 * 1024),
            notes="3 epochs on T4, mean-pooled",
            sample=args.sample or 120,
        )
        details["B3 distilroberta (onnx)"] = b3_detail
        table = metrics.markdown_table([b1_row, b2_row, b3_row])

    markdown = "\n".join(
        [
            "# Baseline comparison (B1 vs B2)",
            "",
            "Generated by `eval/evaluate.py` from the official GoEmotions split.",
            "Both baselines use the same metrics module, the same per-label threshold",
            "tuning on dev, and the same test split. Thresholds are never tuned on test.",
            "",
            f"- train: {len(load_split('train'))} examples",
            f"- dev: {len(dev)} examples",
            f"- test: {len(test)} examples",
            f"- label space: {len(labels)} (27 GoEmotions + neutral)",
            "",
            table,
            "",
            f"**B2 − B1 macro-F1: {delta:+.3f}**",
            "",
            "## What the numbers mean",
            "",
            f"- Tuned thresholds buy B1 {b1_detail['test_tuned']['macro_f1'] - b1_detail['test_at_0.5']['macro_f1']:+.3f} "
            f"macro-F1 and B2 {b2_detail['test_tuned']['macro_f1'] - b2_detail['test_at_0.5']['macro_f1']:+.3f}: "
            "the per-label tuning is doing real work, so any transformer must be",
            "  compared against B2's *tuned* row, not its 0.5 row.",
            f"- B1's ECE is {b1_detail['ece_test']:.3f} against B2's {b2_detail['ece_test']:.3f}: "
            "the lexicon's numbers look like",
            "  probabilities but are not calibrated, which is why the API never claims",
            "  calibration for the fallback.",
            f"- Threshold spread (std): B1 {b1_detail['threshold_std']:.3f}, "
            f"B2 {b2_detail['threshold_std']:.3f}.",
            "",
            "## Per-label F1",
            "",
            per_label_table(details, labels),
            "",
            "## Reproduce",
            "",
            "```bash",
            "python training/prepare_data.py",
            "python training/baselines.py",
            "python eval/evaluate.py",
            "```",
            "",
        ]
    )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baselines.md").write_text(markdown, encoding="utf-8")
    (args.out / "baselines.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8"
    )

    print()
    print(table)
    print(f"\nB2 − B1 macro-F1: {delta:+.3f}")
    print(f"report: {(args.out / 'baselines.md').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
