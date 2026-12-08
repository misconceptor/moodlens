"""Do the cheap out-of-domain signals actually work on this model?

The report says OOD detection is "future work". Before leaving it there, test the two
signals everyone reaches for first:

1. **unknown-token ratio** — standard for wordpiece models, but distilroberta is
   byte-level BPE and may never emit ``<unk>``, which would make the signal useless.
2. **predictive entropy** — low entropy means "confident", so a confidently-wrong model
   (which is the actual failure here) will look perfectly in-domain.

If both fail, that is the finding, and it is worth more than a heuristic that pretends
to work.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/artsiomh/deep/moodlens")
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))


from eval.evaluate import score_onnx_batch  # noqa: E402

ART = REPO / "training" / "artifacts"

CASES = [
    ("in-domain", "I love this so much, it is amazing!"),
    ("in-domain", "The meal was fine, nothing special."),
    ("in-domain", "Yeah that was inexcusable"),
    ("gibberish", "asdf qwer zxcv"),
    ("gibberish", ".........."),
    ("gibberish", "the the the the"),
    ("foreign", "Я очень счастлив сегодня"),
    ("short", "ok"),
]


def entropy(probs: np.ndarray) -> float:
    """Mean binary entropy over the 28 labels (0 = certain, 0.69 = coin flip)."""
    clipped = np.clip(probs, 1e-9, 1 - 1e-9)
    return float(-(clipped * np.log(clipped) + (1 - clipped) * np.log(1 - clipped)).mean())


def main() -> int:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ART))
    unk = tokenizer.unk_token
    print(f"unk token: {unk!r} | vocab {tokenizer.vocab_size}")

    texts = [text for _, text in CASES]
    probs = score_onnx_batch(ART, texts)

    print(f"\n{'kind':10s} {'unk%':>6s} {'max prob':>9s} {'entropy':>8s}  text")
    rows = []
    for (kind, text), prob_row in zip(CASES, probs, strict=True):
        ids = tokenizer(text)["input_ids"]
        tokens = tokenizer.convert_ids_to_tokens(ids)
        unk_ratio = sum(1 for token in tokens if token == unk) / max(len(tokens), 1)
        row = {
            "kind": kind,
            "text": text,
            "unk_ratio": round(unk_ratio, 3),
            "tokens": tokens,
            "max_prob": round(float(prob_row.max()), 3),
            "entropy": round(entropy(prob_row), 3),
        }
        rows.append(row)
        print(
            f"{kind:10s} {unk_ratio:6.3f} {row['max_prob']:9.3f} {row['entropy']:8.3f}  {text[:44]}"
        )

    gibberish = [row for row in rows if row["kind"] == "gibberish"]
    in_domain = [row for row in rows if row["kind"] == "in-domain"]
    verdict = {
        "unk_signal_usable": any(row["unk_ratio"] > 0 for row in gibberish),
        "gibberish_mean_max_prob": round(
            float(np.mean([row["max_prob"] for row in gibberish])), 3
        ),
        "in_domain_mean_max_prob": round(
            float(np.mean([row["max_prob"] for row in in_domain])), 3
        ),
        "gibberish_mean_entropy": round(float(np.mean([row["entropy"] for row in gibberish])), 3),
        "in_domain_mean_entropy": round(float(np.mean([row["entropy"] for row in in_domain])), 3),
    }
    verdict["entropy_separates"] = (
        verdict["gibberish_mean_entropy"] > verdict["in_domain_mean_entropy"] * 1.5
    )

    print("\nverdict:", json.dumps(verdict, indent=2))
    out = REPO / "eval" / "reports" / "ood_probe.json"
    out.write_text(json.dumps({"rows": rows, "verdict": verdict}, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
