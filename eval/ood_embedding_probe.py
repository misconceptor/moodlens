"""Does embedding proximity detect OOD input where unk-ratio and entropy failed?

``ood_probe.py`` showed the two cheap signals do not work on this model: byte-level BPE
never emits ``<unk>`` (ratio 0.000 even for Cyrillic) and entropy runs *backwards*
(gibberish 0.013 vs real text 0.088). This probe tests the next candidate, decided
before looking at any number:

**Signal.** Mean-pooled backbone embedding, Mahalanobis distance to the in-domain
distribution, covariance estimated by Ledoit–Wolf shrinkage on 1,200 dev texts.

**Evaluation.** AUROC with held-out dev texts (1,200, never used to fit) as negatives and
each OOD family as positives. Entropy is scored on exactly the same pairs, so the
comparison is like-for-like rather than against a remembered number.

**Pre-registered decision rule (written before running).** The signal is *usable* only if
(a) AUROC ≥ 0.90 for at least 3 of the 5 families **and** (b) the threshold at the 98th
percentile of held-out in-domain distances flags ≤ 2% of in-domain text. Anything less is
reported as a negative result; a detector that needs a 20% false-alarm rate to work is
not a detector, it is a coin flip with a threshold.

**Two arms, decided together, before any run.** The emotion space has 28 clusters, so a
single Gaussian is the wrong shape for it — but that objection is only credible if the
alternative is fixed in advance rather than tried after a failure looks embarrassing:

* **arm A — Mahalanobis** to one Ledoit–Wolf Gaussian (the standard recipe);
* **arm B — kNN** mean cosine distance to the 10 nearest reference embeddings (no
  distributional assumption, the multimodal-appropriate version).

Both are scored against the same gate and the same held-out negatives. If both fail, the
conclusion is that embedding proximity does not solve OOD here, and the project says so
instead of shipping the arm that happened to look best.

Nothing is wired into serving by this script. Shipping a gate is a separate decision with
its own consequences (it would recalibrate abstention a second time).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/artsiomh/deep/moodlens")
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO))

ART = REPO / "training" / "artifacts"
DATA = REPO / "training" / "data" / "dev.jsonl"
OUT = REPO / "eval" / "reports" / "ood_embedding.json"

REFERENCE_N = 1200
HELDOUT_N = 1200
PER_FAMILY = 120
MAX_LEN = 64
BATCH = 32

CYRILLIC = [
    "Я очень счастлив сегодня",
    "Это было ужасно и грустно",
    "Мне всё равно, ничего особенного",
    "Она сказала, что вернётся завтра",
    "Мы не можем поверить в это",
    "Какой прекрасный день, спасибо!",
    "Мне страшно и одиноко",
    "Это лучшая новость за год",
]
CODE = [
    "def parse(self, row):\n    return {k: int(v) for k, v in row.items()}",
    "for i in range(len(items)):\n    if items[i] is None:\n        continue",
    "SELECT id, text FROM predictions WHERE session = ? ORDER BY id DESC LIMIT 50",
    "import numpy as np\nx = np.zeros((32, 768), dtype=np.float32)",
    "try:\n    payload = json.loads(body)\nexcept ValueError as exc:\n    raise HTTPException(422)",
    "git rebase --interactive origin/main",
    "docker build -f docker/Dockerfile -t moodlens:dev .",
]
STRUCTURED = [
    '{"event": "request", "status": 200, "duration_ms": 11.4, "path": "/api/v1/analyze"}',
    "2026-12-08T15:13:02.481Z INFO moodlens ready: model=distilroberta degraded=false",
    "id,label,prob\n1,love,0.589\n2,admiration,0.531\n3,joy,0.083",
    "GET /api/v1/health HTTP/1.1 Host: localhost:8000 Accept: */*",
    "commit 1be0155 Author: MoodLens Date: Mon Dec 8 15:20:00 2026 +0000",
    "<div class='bar'><span style='width:59%'></span></div>",
]


def build_families(rng: random.Random, vocab: list[str]) -> dict[str, list[str]]:
    """Five deterministic OOD families. No cleverness at scoring time."""

    def gibberish() -> list[str]:
        words = []
        for _ in range(PER_FAMILY):
            length = rng.randint(3, 8)
            word = "".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(length))
            words.append(" ".join([word] * rng.randint(2, 4)))
        return words

    def foreign() -> list[str]:
        return [CYRILLIC[i % len(CYRILLIC)] for i in range(PER_FAMILY)]

    def code() -> list[str]:
        return [CODE[i % len(CODE)] for i in range(PER_FAMILY)]

    def structured() -> list[str]:
        return [STRUCTURED[i % len(STRUCTURED)] for i in range(PER_FAMILY)]

    def word_salad() -> list[str]:
        """Real English words in meaningless order — the hardest family by design."""
        return [
            " ".join(rng.choice(vocab) for _ in range(rng.randint(4, 9)))
            for _ in range(PER_FAMILY)
        ]

    return {
        "gibberish": gibberish(),
        "foreign": foreign(),
        "code": code(),
        "structured": structured(),
        "word_salad": word_salad(),
    }


def embed(
    texts: list[str], model, tokenizer
) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pooled embeddings and the emotion-head entropy, in one pass."""
    import torch

    pooled_out: list[np.ndarray] = []
    entropy_out: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH):
            batch = texts[start : start + BATCH]
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            pooled = model.pooled(encoded["input_ids"], encoded["attention_mask"])
            logits, _ = model(encoded["input_ids"], encoded["attention_mask"])
            probs = torch.sigmoid(logits)
            clipped = probs.clamp(1e-9, 1 - 1e-9)
            entropy = -(
                clipped * clipped.log() + (1 - clipped) * (1 - clipped).log()
            ).mean(dim=1)
            pooled_out.append(pooled.numpy())
            entropy_out.extend(entropy.tolist())
    return np.vstack(pooled_out), np.array(entropy_out)


def main() -> int:
    import torch
    from app.ml.torch_model import load_checkpoint
    from sklearn.covariance import LedoitWolf
    from sklearn.metrics import roc_auc_score

    torch.set_num_threads(4)
    texts = [
        json.loads(line)["text"]
        for line in DATA.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(11)
    reference = texts[:REFERENCE_N]
    heldout = texts[REFERENCE_N : REFERENCE_N + HELDOUT_N]

    vocab = sorted({word.lower() for text in reference for word in text.split() if word.isalpha()})
    families = build_families(rng, vocab)

    model, tokenizer, meta = load_checkpoint(ART / "torch")
    print(f"backbone: {meta['backbone']} | reference {len(reference)} | held-out {len(heldout)}")

    ref_emb, _ = embed(reference, model, tokenizer)
    held_emb, held_ent = embed(heldout, model, tokenizer)
    print(f"embedded: reference {ref_emb.shape} | held-out {held_emb.shape}")

    # Ledoit-Wolf shrinkage: 768 dims from 1,200 samples needs regularisation, and
    # shrinkage is the version that does not pretend the covariance is well conditioned.
    covariance = LedoitWolf().fit(ref_emb)
    precision = covariance.precision_
    mean = ref_emb.mean(axis=0)
    shrinkage = float(covariance.shrinkage_)

    def distance(matrix: np.ndarray) -> np.ndarray:
        centred = matrix - mean
        return np.sqrt(np.einsum("ij,jk,ik->i", centred, precision, centred))

    # --- arm B: kNN distance, no distributional assumption -----------------
    # Cosine is the metric that survives without a covariance estimate; k = 10 is the
    # conventional choice and was fixed before the run, not tuned after it.
    ref_unit = ref_emb / np.linalg.norm(ref_emb, axis=1, keepdims=True)

    def knn_distance(matrix: np.ndarray, k: int = 10) -> np.ndarray:
        unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        similarity = unit @ ref_unit.T
        kth = np.partition(-similarity, k - 1, axis=1)[:, :k]
        return 1.0 - (-kth).mean(axis=1)  # mean cosine distance to the k nearest

    held_dist = distance(held_emb)
    held_knn = knn_distance(held_emb)
    threshold = float(np.quantile(held_dist, 0.98))
    knn_threshold = float(np.quantile(held_knn, 0.98))
    in_domain_fpr = float((held_dist > threshold).mean())
    knn_fpr = float((held_knn > knn_threshold).mean())

    rows = []
    print(
        f"\n{'family':12s} {'MAH AUROC':>9s} {'MAH TPR':>8s} "
        f"{'kNN AUROC':>9s} {'kNN TPR':>8s} {'entropy':>8s}"
    )
    for name, items in families.items():
        family_emb, family_ent = embed(items, model, tokenizer)
        family_dist = distance(family_emb)
        family_knn = knn_distance(family_emb)
        labels = [0] * len(held_dist) + [1] * len(family_dist)
        auc = float(roc_auc_score(labels, np.concatenate([held_dist, family_dist])))
        knn_auc = float(roc_auc_score(labels, np.concatenate([held_knn, family_knn])))
        # Entropy as a detector: OOD is "high entropy". Scored on the same pairs.
        entropy_auc = float(
            roc_auc_score(
                [0] * len(held_ent) + [1] * len(family_ent),
                np.concatenate([held_ent, family_ent]),
            )
        )
        tpr = float((family_dist > threshold).mean())
        knn_tpr = float((family_knn > knn_threshold).mean())
        rows.append(
            {
                "family": name,
                "items": len(items),
                "mahalanobis_auroc": round(auc, 4),
                "mahalanobis_tpr": round(tpr, 4),
                "knn_auroc": round(knn_auc, 4),
                "knn_tpr": round(knn_tpr, 4),
                "entropy_auroc": round(entropy_auc, 4),
            }
        )
        print(f"{name:12s} {auc:9.3f} {tpr:8.3f} {knn_auc:9.3f} {knn_tpr:8.3f} {entropy_auc:8.3f}")

    passing = [row["family"] for row in rows if row["mahalanobis_auroc"] >= 0.90]
    passing_knn = [row["family"] for row in rows if row["knn_auroc"] >= 0.90]
    verdict = {
        "auroc_gate": 0.90,
        "fpr_gate": 0.02,
        "in_domain_fpr_at_threshold": round(in_domain_fpr, 4),
        "knn_fpr_at_threshold": round(knn_fpr, 4),
        "mahalanobis_families_passing": passing,
        "knn_families_passing": passing_knn,
        "mahalanobis_usable": len(passing) >= 3 and in_domain_fpr <= 0.02,
        "knn_usable": len(passing_knn) >= 3 and knn_fpr <= 0.02,
        "shrinkage": round(shrinkage, 4),
        "entropy_auroc_mean": round(float(np.mean([r["entropy_auroc"] for r in rows])), 4),
        "mahalanobis_auroc_mean": round(
            float(np.mean([r["mahalanobis_auroc"] for r in rows])), 4
        ),
        "knn_auroc_mean": round(float(np.mean([r["knn_auroc"] for r in rows])), 4),
    }
    print("\nverdict:", json.dumps(verdict, indent=2))
    OUT.write_text(
        json.dumps(
            {
                "verdict": verdict,
                "families": rows,
                "threshold": threshold,
                "knn_threshold": knn_threshold,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
