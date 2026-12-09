"""Export the character n-gram LM that flags out-of-domain input (REPORT §8d, D50).

Fit on the **train** split, threshold on **dev** — the same split discipline as everything
else in this repo, because an OOD detector calibrated on the text it is scored against
would report a false-alarm rate it does not have.

The artifact is deliberately small: contexts seen fewer than ``MIN_CONTEXT`` times are
dropped (they carry no reliable continuation distribution) and only the ``TOP_K``
continuations per context are kept. That compression changes the scores, so both the
threshold and the evaluation are computed **through the pruned tables**, by instantiating
the same ``OutOfDomainDetector`` class the API serves with.

That last sentence is a bug fix, not a style note. The first version calibrated the
threshold on the *unpruned* model and shipped the pruned one, so the stated 2% false-alarm
rate was really 9%: pruning raises scores, and a threshold set on the other model does not
follow. Nothing but measuring the shipped path could have caught it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "backend"))

from app.ml.ood import OutOfDomainDetector  # noqa: E402

from eval.ood_embedding_probe import build_families  # noqa: E402
from eval.ood_lm_probe import ALPHA, ORDER, UNSEEN_CHAR_PROB, CharNGramLM  # noqa: E402

DATA = REPO / "training" / "data"
DEFAULT_OUT = REPO / "training" / "artifacts" / "ood_lm.json"
REPORT = REPO / "eval" / "reports" / "ood_lm_shipped.json"

MIN_CONTEXT = 20
TOP_K = 12
#: The operating point: false alarms measured on dev, 2%.
FPR = 0.02


def load_texts(path: Path) -> list[str]:
    return [
        json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line
    ]


def prune(lm: CharNGramLM) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Keep contexts with enough support, and their most likely continuations."""
    counts: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    for context, continuations in lm.counts.items():
        total = lm.totals[context]
        if total < MIN_CONTEXT:
            continue
        top = sorted(continuations.items(), key=lambda item: -item[1])[:TOP_K]
        counts[context] = dict(top)
        totals[context] = total
    return counts, totals


def main() -> int:
    from sklearn.metrics import roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--write", action="store_true", help="write the artifact")
    args = parser.parse_args()

    train = load_texts(DATA / "train.jsonl")
    dev = load_texts(DATA / "dev.jsonl")
    print(f"train rows {len(train)} | dev rows {len(dev)}")

    lm = CharNGramLM().fit(train)
    counts, totals = prune(lm)
    kept = sum(len(v) for v in counts.values())
    print(
        f"contexts {len(lm.counts)} -> kept {len(counts)} (min support {MIN_CONTEXT}) "
        f"| continuations kept {kept}"
    )

    # Score with the tables that will actually ship. Everything below — threshold, false
    # alarm rate, family AUROCs — is measured on this object, not on `lm`.
    payload: dict[str, object] = {
        "order": ORDER,
        "alpha": ALPHA,
        "unseen_prob": UNSEEN_CHAR_PROB,
        "vocabulary": "".join(sorted(lm.vocabulary)),
        "counts": counts,
        "totals": totals,
        "trained_on": {"split": "train", "rows": len(train)},
        "pruning": {"min_context": MIN_CONTEXT, "top_k": TOP_K},
    }
    scorer = OutOfDomainDetector(
        order=ORDER,
        alpha=ALPHA,
        unseen_prob=UNSEEN_CHAR_PROB,
        vocabulary=set(payload["vocabulary"]),
        counts=counts,
        totals=totals,
        threshold=0.0,
    )

    heldout = dev[:1200]
    held_nll = np.array([scorer.score(text) for text in heldout])
    threshold = float(np.quantile(held_nll, 1 - FPR))
    fpr = float((held_nll > threshold).mean())

    reference_words = sorted(
        {word.lower() for text in dev[:2000] for word in text.split() if word.isalpha()}
    )
    families = build_families(random.Random(11), reference_words)
    rows = []
    for name, items in families.items():
        family_nll = np.array([scorer.score(text) for text in items])
        auc = float(
            roc_auc_score(
                [0] * len(held_nll) + [1] * len(family_nll),
                np.concatenate([held_nll, family_nll]),
            )
        )
        tpr = float((family_nll > threshold).mean())
        rows.append({"family": name, "auroc": round(auc, 4), "tpr": round(tpr, 4)})
        print(f"{name:12s} AUROC {auc:.3f} | caught {tpr:.1%}")

    payload.update(
        {
            "threshold": threshold,
            "fpr": fpr,
            "threshold_on": {"split": "dev", "rows": len(heldout)},
            "evaluation": rows,
        }
    )
    size_mb = len(json.dumps(payload)) / 1e6
    print(f"artifact ~{size_mb:.1f} MB | threshold {threshold:.3f} | dev FPR {fpr:.3f}")

    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
        REPORT.write_text(
            json.dumps(
                {
                    "artifact": str(args.out.relative_to(REPO)),
                    "threshold": round(threshold, 4),
                    "dev_fpr": round(fpr, 4),
                    "families": rows,
                    "trained_on": payload["trained_on"],
                    "threshold_on": payload["threshold_on"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
