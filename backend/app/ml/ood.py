"""Out-of-domain detection by character n-gram language model (REPORT §8d, D50).

Four signals were measured and rejected before this one: unknown-token ratio, predictive
entropy, Mahalanobis distance and kNN distance (REPORT §8b–8c). All four are fooled by the
same geometry — text with no emotion maps near ``neutral``, the dominant class at the
centre of the distribution, so it looks *typical* to any proximity measure.

This detector measures something else: how well the text is predicted by a character
4-gram model trained only on GoEmotions train rows. Nonsense, another language, code and
structured data are all cheap to predict *badly*, which is why the separation is real
(mean AUROC 0.95 across five families, 100% catch on gibberish/foreign/structured at a 2%
dev false-alarm rate) where the geometric signals inverted.

Known limits, stated here rather than discovered later:

* **Word salad is not caught** (AUROC 0.90, 3% caught): real English words in meaningless
  order look fine to a character model. Catching that needs syntax or semantics.
* 2% of genuine in-domain text is flagged by construction. The threshold is a chosen
  operating point, not a discovery, and the response says which one fired.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

NAME = "ood_lm.json"


@dataclass(frozen=True)
class OODVerdict:
    """The flag plus the number behind it, so a caller can see the margin."""

    flagged: bool
    score: float
    threshold: float
    signal: str = "char-4gram-lm"

    def as_dict(self) -> dict[str, object]:
        return {
            "flagged": self.flagged,
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "signal": self.signal,
        }


class OutOfDomainDetector:
    """Scores text against a character n-gram LM of the in-domain corpus."""

    def __init__(
        self,
        *,
        order: int,
        alpha: float,
        unseen_prob: float,
        vocabulary: set[str],
        counts: dict[str, dict[str, int]],
        totals: dict[str, int],
        threshold: float,
        trained_on: dict[str, object] | None = None,
    ) -> None:
        self.order = order
        self.alpha = alpha
        self.unseen_prob = unseen_prob
        self.vocabulary = vocabulary
        self.counts = counts
        self.totals = totals
        self.threshold = threshold
        self.trained_on = trained_on or {}
        self._log_unseen = -math.log(unseen_prob)
        self._uniform = -math.log(1.0 / max(len(vocabulary), 1))

    @classmethod
    def load(cls, path: Path) -> OutOfDomainDetector:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            order=int(payload["order"]),
            alpha=float(payload["alpha"]),
            unseen_prob=float(payload["unseen_prob"]),
            vocabulary=set(payload["vocabulary"]),
            counts=payload["counts"],
            totals={key: int(value) for key, value in payload["totals"].items()},
            threshold=float(payload["threshold"]),
            trained_on=payload.get("trained_on"),
        )

    def score(self, text: str) -> float:
        """Mean per-character NLL under the in-domain LM. Higher = less familiar."""
        padded = "^" * (self.order - 1) + text.lower() + "$"
        total = 0.0
        for index in range(self.order - 1, len(padded)):
            context = padded[index - self.order + 1 : index]
            char = padded[index]
            if char not in self.vocabulary:
                total += self._log_unseen
                continue
            continuations = self.counts.get(context)
            if not continuations:
                total += self._uniform
                continue
            numerator = continuations.get(char, 0) + self.alpha
            denominator = self.totals[context] + self.alpha * len(self.vocabulary)
            total -= math.log(numerator / denominator)
        return total / max(len(padded) - self.order + 1, 1)

    def check(self, text: str) -> OODVerdict:
        score = self.score(text)
        return OODVerdict(flagged=score > self.threshold, score=score, threshold=self.threshold)
