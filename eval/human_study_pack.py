"""Build the human-study pack (spec §11): 30 fixed outputs + a response sheet.

The question the study answers is the one no test set can: *does the face express the
emotion the text conveys?* This script only prepares materials — it deliberately does
not answer anything, and it does not filter to examples the model gets right.

Sampling, stated so the sample can be argued with:

* stratified over labels, so rare emotions appear at least once (a pack of 30
  "neutral" examples would measure nothing);
* up to 4 items flagged `uncertain`, because "the face should look non-committal"
  is itself a claim worth testing;
* fixed seed, so the pack is reproducible.

    python eval/human_study_pack.py     # writes study_pack.csv + study_pack.md
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS, load_emoji_table  # noqa: E402

DATA_DIR = REPO_ROOT / "training" / "data"
REPORT_DIR = REPO_ROOT / "eval" / "reports"
SEED = 11
PER_LABEL = 2
TOTAL = 30


def load_test() -> list[dict]:
    path = DATA_DIR / "test.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing — run training/prepare_data.py first")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sample(rows: list[dict], rng: random.Random) -> list[dict]:
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for label in row["labels"]:
            by_label[label].append(row)

    chosen: list[dict] = []
    seen: set[str] = set()
    for label in EMOTIONS:
        pool = by_label.get(label, [])
        rng.shuffle(pool)
        taken = 0
        for row in pool:
            if row["text"] in seen:
                continue
            chosen.append(row)
            seen.add(row["text"])
            taken += 1
            if taken >= PER_LABEL:
                break
        if len(chosen) >= TOTAL:
            break
    return chosen[:TOTAL]


def score(texts: list[str], artifacts: Path) -> tuple[list[list[float]], float]:
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    with (artifacts / "calibration.json").open(encoding="utf-8") as handle:
        temperature = float(json.load(handle).get("temperature", 1.0))
    session = ort.InferenceSession(
        str(artifacts / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    tokenizer = AutoTokenizer.from_pretrained(str(artifacts))
    names = [item.name for item in session.get_inputs()]
    encoded = tokenizer(
        texts, return_tensors="np", truncation=True, max_length=128, padding=True
    )
    feeds = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    if "token_type_ids" in names:
        feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
    logits = np.asarray(session.run(None, feeds)[0], dtype=float)
    return (1.0 / (1.0 + np.exp(-logits / temperature))).tolist(), temperature


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=REPO_ROOT / "training" / "artifacts")
    parser.add_argument("--out", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    rng = random.Random(SEED)
    test_rows = load_test()
    rows = sample(test_rows, rng)

    # The abstention state is a claim worth testing, so try to include a few items the
    # model is genuinely unsure about instead of only confident examples.
    pool = rng.sample(test_rows, min(400, len(test_rows)))
    pool_probs, _ = score([row["text"] for row in pool], args.artifacts)
    picked_texts = {row["text"] for row in rows}
    uncertain = [
        row
        for row, prob_row in zip(pool, pool_probs, strict=True)
        if max(prob_row) < 0.35 and row["text"] not in picked_texts
    ][:4]
    if uncertain:
        rows = rows[: TOTAL - len(uncertain)] + uncertain
    else:
        print("note: no item under the 0.35 abstention threshold in the 400-row pool")

    probs, temperature = score([row["text"] for row in rows], args.artifacts)
    emoji = load_emoji_table()

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "study_pack.csv"
    states: dict[str, int] = defaultdict(int)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "item_id",
                "text",
                "expected_labels",
                "model_top1",
                "top1_prob",
                "model_state",
                "emoji",
                "rater_yes_no",
                "annotator_yes_no",
                "notes",
            ]
        )
        for number, (row, prob_row) in enumerate(zip(rows, probs, strict=True), start=1):
            top = max(range(len(EMOTIONS)), key=lambda index: prob_row[index])
            label = EMOTIONS[top]
            state = "uncertain" if prob_row[top] < 0.35 else "confident"
            states[state] += 1
            writer.writerow(
                [
                    number,
                    " ".join(row["text"].split()),
                    "|".join(row["labels"]),
                    label,
                    round(prob_row[top], 3),
                    state,
                    emoji.for_label(label)[0].char,
                    "",
                    "",
                    "",
                ]
            )

    (args.out / "study_pack.md").write_text(
        "# Human study pack\n\n"
        f"{len(rows)} items · seed {SEED} · model temperature {temperature}\n\n"
        "Generated by `eval/human_study_pack.py`. Protocol: `human_study.md`.\n\n"
        "Each rater sees the **text** and the **face** the app renders for it, nothing\n"
        "else, and answers one yes/no question: *does this face express the emotion the\n"
        "text conveys?*\n\n"
        "**Do not show raters the `expected_labels` or `model_top1` columns.**\n",
        encoding="utf-8",
    )

    print(f"pack: {len(rows)} items -> {csv_path.relative_to(REPO_ROOT)}")
    print(f"  states: {dict(states)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
