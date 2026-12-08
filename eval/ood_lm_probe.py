"""The fifth signal: an information-based score, which §8c named as the real fix.

§8c concluded that proximity fails because it measures *centrality*, not *typicality*, and
named two directions: a language-model score under an in-domain model, or a trained unknown
class. This probe tests the cheap end of the first one.

**Signal.** Character 4-gram language model with add-0.1 smoothing, trained on the same
1,200 dev texts the embedding probe used as reference and nothing else. Score = mean
per-character negative log-likelihood. Unseen characters (Cyrillic, box drawing) fall back
to a floor probability rather than to zero.

**Why this and not transformer perplexity.** Honest limitation, stated up front: this is an
n-gram LM, not `distilroberta`'s masked-LM pseudo-perplexity. The transformer version needs
one forward pass per masked token — hours of CPU for this sample — so the cheap version is
what gets measured first. If a character model already separates the families, the expensive
one is not needed to establish the direction; if it does not, that is *not* evidence against
transformer perplexity, and the report says exactly that.

**Pre-registered gate, unchanged from §8c** (fixed before this run): AUROC ≥ 0.90 on at
least 3 of the 5 families **and** ≤ 2% in-domain false alarms at the 98th-percentile
threshold. Higher NLL means more out-of-domain, so AUROC is computed on NLL as the score.

The families come from ``ood_embedding_probe.build_families`` with the same seed, so both
probes are scored on byte-identical inputs — one source of truth, already unit-tested.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path("/home/artsiomh/deep/moodlens")
sys.path.insert(0, str(REPO))

from eval.ood_embedding_probe import (  # noqa: E402
    DATA,
    HELDOUT_N,
    REFERENCE_N,
    build_families,
)

OUT = REPO / "eval" / "reports" / "ood_lm.json"

ORDER = 4
ALPHA = 0.1
#: Probability mass reserved for a character that never appeared in training.
UNSEEN_CHAR_PROB = 1e-6


class CharNGramLM:
    """Character n-gram LM with add-alpha smoothing.

    Deliberately small and self-contained: no dependency, no training loop, no checkpoint.
    A model that needs a GPU is not the cheap signal this project is looking for.
    """

    def __init__(self, order: int = ORDER, alpha: float = ALPHA) -> None:
        self.order = order
        self.alpha = alpha
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.totals: dict[str, int] = defaultdict(int)
        self.vocabulary: set[str] = set()

    def fit(self, texts: list[str]) -> CharNGramLM:
        for text in texts:
            # Pad so the first characters are conditioned on a real context.
            padded = "^" * (self.order - 1) + text.lower() + "$"
            self.vocabulary.update(padded)
            for index in range(self.order - 1, len(padded)):
                context = padded[index - self.order + 1 : index]
                self.counts[context][padded[index]] += 1
                self.totals[context] += 1
        return self

    def score(self, text: str) -> float:
        """Mean per-character NLL. Higher = less like the training text."""
        padded = "^" * (self.order - 1) + text.lower() + "$"
        total = 0.0
        for index in range(self.order - 1, len(padded)):
            context = padded[index - self.order + 1 : index]
            char = padded[index]
            if char not in self.vocabulary:
                total -= math.log(UNSEEN_CHAR_PROB)
                continue
            counts = self.counts.get(context)
            if not counts:
                # Unseen context: uniform over the vocabulary we know.
                total -= math.log(1.0 / max(len(self.vocabulary), 1))
                continue
            numerator = counts.get(char, 0) + self.alpha
            denominator = self.totals[context] + self.alpha * len(self.vocabulary)
            total -= math.log(numerator / denominator)
        return total / max(len(padded) - self.order + 1, 1)


def main() -> int:
    from sklearn.metrics import roc_auc_score

    texts = [
        json.loads(line)["text"]
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reference = texts[:REFERENCE_N]
    heldout = texts[REFERENCE_N : REFERENCE_N + HELDOUT_N]
    families = build_families(
        random.Random(11),
        sorted({word.lower() for text in reference for word in text.split() if word.isalpha()}),
    )

    lm = CharNGramLM().fit(reference)
    held_nll = np.array([lm.score(text) for text in heldout])
    threshold = float(np.quantile(held_nll, 0.98))
    fpr = float((held_nll > threshold).mean())
    print(
        f"char {ORDER}-gram LM | contexts {len(lm.counts)} | vocabulary {len(lm.vocabulary)} "
        f"| reference {len(reference)} | held-out {len(heldout)}"
    )
    print(
        f"held-out in-domain mean NLL {held_nll.mean():.3f} "
        f"| 98th percentile {threshold:.3f} | FPR {fpr:.3f}"
    )

    rows = []
    print(f"\n{'family':12s} {'mean NLL':>9s} {'AUROC':>7s} {'TPR@2%':>7s}")
    for name, items in families.items():
        family_nll = np.array([lm.score(text) for text in items])
        auc = float(
            roc_auc_score(
                [0] * len(held_nll) + [1] * len(family_nll),
                np.concatenate([held_nll, family_nll]),
            )
        )
        tpr = float((family_nll > threshold).mean())
        rows.append(
            {
                "family": name,
                "items": len(items),
                "mean_nll": round(float(family_nll.mean()), 4),
                "auroc": round(auc, 4),
                "tpr_at_threshold": round(tpr, 4),
            }
        )
        print(f"{name:12s} {family_nll.mean():9.3f} {auc:7.3f} {tpr:7.3f}")

    passing = [row["family"] for row in rows if row["auroc"] >= 0.90]
    verdict = {
        "signal": f"char {ORDER}-gram LM, add-{ALPHA} smoothing, mean per-char NLL",
        "auroc_gate": 0.90,
        "fpr_gate": 0.02,
        "in_domain_fpr_at_threshold": round(fpr, 4),
        "families_passing": passing,
        "usable": len(passing) >= 3 and fpr <= 0.02,
        "mean_auroc": round(float(np.mean([row["auroc"] for row in rows])), 4),
        "not_transformer_perplexity": True,
    }
    print("\nverdict:", json.dumps(verdict, indent=2))
    OUT.write_text(
        json.dumps({"verdict": verdict, "families": rows, "threshold": threshold}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
