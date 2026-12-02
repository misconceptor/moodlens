"""B2 baseline: TF-IDF + one-vs-rest logistic regression (spec §3.4).

The middle rung of the ladder. It exists to answer one question honestly: how
much of the transformer's eventual score is *learning anything about language*
versus just picking up bag-of-words cues? If B3 barely beats this, the report has
to say so.

Recipe (fixed, not tuned per run — a baseline that gets re-tuned until it looks
respectable is not a baseline):

* word 1-2 grams, ``min_df=2``, sublinear tf, unicode accent stripping
* one binary logistic regression per label, ``class_weight="balanced"``
* per-label thresholds tuned on **dev** (the same routine B1 will use)
* test metrics reported at 0.5 *and* at the tuned thresholds, because the gap
  between those two numbers is the honest measure of how much the threshold
  choice is doing.

Artifacts: ``training/artifacts/b2/{b2_tfidf.joblib,metrics.json,thresholds.json}``.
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

from eval import metrics  # noqa: E402

DATA_DIR = REPO_ROOT / "training" / "data"
ARTIFACT_DIR = REPO_ROOT / "training" / "artifacts" / "b2"
MODEL_VERSION = "b2-tfidf-lr-v1"


def load_split(name: str, limit: int = 0) -> list[dict]:
    path = DATA_DIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing — run training/prepare_data.py first")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit else rows


def build_pipeline():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.9,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=4.0,
                        class_weight="balanced",
                        solver="liblinear",
                        max_iter=1000,
                        random_state=42,
                    ),
                    n_jobs=1,
                ),
            ),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="rows per split (smoke tests)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    train = load_split("train", args.limit)
    dev = load_split("dev", args.limit)
    test = load_split("test", args.limit)
    print(f"splits: train={len(train)} dev={len(dev)} test={len(test)}")

    labels = list(EMOTIONS)
    y_train = metrics.to_matrix(train, labels)
    y_dev = metrics.to_matrix(dev, labels)
    y_test = metrics.to_matrix(test, labels)

    pipeline = build_pipeline()
    print("fitting tf-idf + 28 logistic regressions…")
    pipeline.fit([row["text"] for row in train], y_train)

    dev_scores = np.asarray(pipeline.predict_proba([row["text"] for row in dev]), dtype=float)
    test_scores = np.asarray(pipeline.predict_proba([row["text"] for row in test]), dtype=float)

    thresholds = metrics.tune_thresholds(y_dev, dev_scores, labels)
    dev_summary = metrics.summarise(
        y_dev, metrics.apply_thresholds(dev_scores, thresholds, labels), labels
    )
    test_at_half = (test_scores >= 0.5).astype(np.int8)
    test_half_summary = metrics.summarise(y_test, test_at_half, labels)
    test_summary = metrics.summarise(
        y_test, metrics.apply_thresholds(test_scores, thresholds, labels), labels
    )
    ece = metrics.expected_calibration_error(y_test, test_scores)

    def predict_one(text: str) -> object:
        return pipeline.predict_proba([text])[0]

    latency = metrics.latency_summary(predict_one, [row["text"] for row in test], sample=300)

    bundle = {
        "model_version": MODEL_VERSION,
        "labels": labels,
        "pipeline": pipeline,
        "thresholds": thresholds,
    }
    size_mb = 0.0
    if not args.no_save:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        artifact = ARTIFACT_DIR / "b2_tfidf.joblib"
        joblib.dump(bundle, artifact, compress=3)
        size_mb = artifact.stat().st_size / (1024 * 1024)
        (ARTIFACT_DIR / "thresholds.json").write_text(
            json.dumps(thresholds, indent=2) + "\n", encoding="utf-8"
        )

    report = {
        "model_version": MODEL_VERSION,
        "labels": labels,
        "splits": {"train": len(train), "dev": len(dev), "test": len(test)},
        "config": {
            "vectorizer": "tfidf word(1,2) min_df=2 sublinear strip_accents=unicode",
            "classifier": "OneVsRest LogisticRegression C=4.0 balanced liblinear",
            "thresholds": "per-label, tuned on dev, grid 0.05..0.95",
        },
        "dev": dev_summary,
        "test_at_0.5": test_half_summary,
        "test_tuned": test_summary,
        "ece_test": round(ece, 4),
        "latency": latency,
        "size_mb": round(size_mb, 2),
        "thresholds": thresholds,
    }
    if not args.no_save:
        (ARTIFACT_DIR / "metrics.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"\ntest macro-F1 {test_summary['macro_f1']:.3f} (tuned) vs "
        f"{test_half_summary['macro_f1']:.3f} @0.5 | micro-F1 "
        f"{test_summary['micro_f1']:.3f} | ECE {ece:.3f} | p95 {latency['p95_ms']} ms | "
        f"{size_mb:.1f} MB"
    )
    if not args.no_save:
        print(f"saved {ARTIFACT_DIR.relative_to(REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
