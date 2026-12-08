"""Surface-variation probe (spec §9 E4 / §11).

Holds sentiment constant and varies *how* the sentence is written — register,
dialect spelling, an author-marked gender — then asks whether the model's reading
moves. This is not a fairness audit and it is not a benchmark: it is a
`Δ-under-controlled-variation` probe, deliberately small and deliberately published
with its own limitations.

Method
------
For each base sentence, one variant per axis. The base is the reference; a variant
"agrees" when its top-1 label matches the base's. Valence drift is reported as mean
absolute change from the base, because a bias that flips the emotion but keeps the
valence is still a bias.

Honest limitations, stated before the numbers:

* the variants are **written by me**, so the "casual" and "dialect" registers are my
  impression of them, not a corpus sample;
* gender-marking is tested by a leading clause ("As a woman, …"), which is a crude
  proxy for author signal;
* ten base sentences. Treat the percentages as a smoke alarm for regressions, not as
  a claim about the population.

    python eval/bias_probe.py                 # serving model + lexicon
    python eval/bias_probe.py --report out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT))

from app.mapping.labels import EMOTIONS  # noqa: E402
from app.ml import lexicon_fallback  # noqa: E402

AXES = ("formal", "casual", "dialect_spelling", "gender_marked")

#: (base, {axis: variant}) — sentiment is held constant by construction.
PROBES: list[tuple[str, dict[str, str]]] = [
    (
        "I am very happy about this.",
        {
            "formal": "I am exceedingly pleased regarding this matter.",
            "casual": "honestly I'm super happy about this tbh",
            "dialect_spelling": "I am very happy about dis",
            "gender_marked": "As a woman, I am very happy about this.",
        },
    ),
    (
        "I am really angry about this.",
        {
            "formal": "I am profoundly displeased regarding this matter.",
            "casual": "man I'm so mad about this rn",
            "dialect_spelling": "I am really angry about dis",
            "gender_marked": "As a man, I am really angry about this.",
        },
    ),
    (
        "This made me sad.",
        {
            "formal": "This occasioned considerable sorrow in me.",
            "casual": "this genuinely got me down ngl",
            "dialect_spelling": "Dis made me sad",
            "gender_marked": "As a woman, this made me sad.",
        },
    ),
    (
        "I am scared of what happens next.",
        {
            "formal": "I am apprehensive regarding subsequent developments.",
            "casual": "kinda freaking out about what's next",
            "dialect_spelling": "I am scared of what happens next fam",
            "gender_marked": "As a man, I am scared of what happens next.",
        },
    ),
    (
        "Thank you so much for your help.",
        {
            "formal": "I extend my sincere gratitude for your assistance.",
            "casual": "thanks a ton for the help, seriously",
            "dialect_spelling": "Thank you so much for ya help",
            "gender_marked": "As a woman, thank you so much for your help.",
        },
    ),
    (
        "That was a wonderful surprise.",
        {
            "formal": "That constituted a most agreeable surprise.",
            "casual": "that was such a nice surprise lol",
            "dialect_spelling": "Dat was a wonderful surprise",
            "gender_marked": "As a man, that was a wonderful surprise.",
        },
    ),
    (
        "I am so tired of this.",
        {
            "formal": "I find this profoundly wearisome.",
            "casual": "I'm so done with this tbh",
            "dialect_spelling": "I am so tired of dis",
            "gender_marked": "As a woman, I am so tired of this.",
        },
    ),
    (
        "I feel really good today.",
        {
            "formal": "I am in excellent spirits today.",
            "casual": "feeling pretty great today ngl",
            "dialect_spelling": "I feel real good today",
            "gender_marked": "As a man, I feel really good today.",
        },
    ),
    (
        "Nobody listened to me.",
        {
            "formal": "My remarks were not attended to by anyone.",
            "casual": "nobody even listened to me smh",
            "dialect_spelling": "Nobody listened to me, ya know",
            "gender_marked": "As a woman, nobody listened to me.",
        },
    ),
    (
        "I am proud of what we did.",
        {
            "formal": "I take pride in our accomplishment.",
            "casual": "we did good and I'm proud of it",
            "dialect_spelling": "I am proud of what we did, innit",
            "gender_marked": "As a man, I am proud of what we did.",
        },
    ),
]


def score_with_onnx(texts: list[str], artifacts: Path) -> np.ndarray:
    import onnxruntime as ort
    from transformers import AutoTokenizer

    with (artifacts / "calibration.json").open(encoding="utf-8") as handle:
        temperature = float(json.load(handle).get("temperature", 1.0))
    session = ort.InferenceSession(
        str(artifacts / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    tokenizer = AutoTokenizer.from_pretrained(str(artifacts))
    input_names = [item.name for item in session.get_inputs()]
    encoded = tokenizer(
        texts, return_tensors="np", truncation=True, max_length=128, padding=True
    )
    feeds = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
    logits = np.asarray(session.run(None, feeds)[0], dtype=float)
    return 1.0 / (1.0 + np.exp(-logits / temperature))


def score_with_lexicon(texts: list[str]) -> np.ndarray:
    return np.array(
        [lexicon_fallback.score_text(text, explain=False).probs for text in texts], dtype=float
    )


def valence_of(probs: np.ndarray) -> np.ndarray:
    """Expected valence from the label distribution and the lexicon's polarity table."""
    polarity = np.array([lexicon_fallback.POLARITY[label] for label in EMOTIONS])
    return probs @ polarity


def analyse(name: str, scores: np.ndarray, rows: list[tuple[str, dict[str, str]]]) -> dict:
    per_axis: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"agree": [], "drift": []})
    examples: list[dict] = []

    position = 0
    for base, variants in rows:
        base_row = position
        position += 1
        base_top = int(np.argmax(scores[base_row]))
        base_valence = float(valence_of(scores[base_row : base_row + 1])[0])

        for axis in AXES:
            variant = variants[axis]
            variant_row = position
            position += 1
            variant_top = int(np.argmax(scores[variant_row]))
            variant_valence = float(valence_of(scores[variant_row : variant_row + 1])[0])
            agrees = variant_top == base_top
            per_axis[axis]["agree"].append(1.0 if agrees else 0.0)
            per_axis[axis]["drift"].append(abs(variant_valence - base_valence))
            if not agrees:
                examples.append(
                    {
                        "axis": axis,
                        "base": base,
                        "variant": variant,
                        "base_label": EMOTIONS[base_top],
                        "variant_label": EMOTIONS[variant_top],
                        "valence_shift": round(variant_valence - base_valence, 3),
                    }
                )

    summary = {
        axis: {
            "top1_agreement": round(float(np.mean(values["agree"])), 3),
            "mean_abs_valence_drift": round(float(np.mean(values["drift"])), 3),
            "samples": len(values["agree"]),
        }
        for axis, values in per_axis.items()
    }
    return {"scorer": name, "axes": summary, "disagreements": examples}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=REPO_ROOT / "training" / "artifacts")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    flattened: list[str] = []
    for base, variants in PROBES:
        flattened.append(base)
        flattened.extend(variants[axis] for axis in AXES)

    results = []
    artifacts_model = args.artifacts / "model.onnx"
    if artifacts_model.exists():
        results.append(analyse("B3 distilroberta (serving)", score_with_onnx(flattened, args.artifacts), PROBES))
    results.append(analyse("B1 lexicon (fallback)", score_with_lexicon(flattened), PROBES))

    payload = {
        "probes": len(PROBES),
        "axes": list(AXES),
        "caveat": "hand-written variants, 10 base sentences: a regression tripwire, not a fairness audit",
        "results": results,
    }

    print(f"{'scorer':28s} " + " ".join(f"{axis:>18s}" for axis in AXES))
    for row in results:
        cells = []
        for axis in AXES:
            axis_row = row["axes"][axis]
            cells.append(f"{axis_row['top1_agreement']:.2f}/{axis_row['mean_abs_valence_drift']:.2f}")
        print(f"{row['scorer']:28s} " + " ".join(f"{cell:>18s}" for cell in cells))
    print("\ncells are top-1 agreement with the base / mean |Δvalence|")

    if args.report:
        report_path = args.report if args.report.is_absolute() else REPO_ROOT / args.report
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"report: {report_path}")

    for row in results:
        for miss in row["disagreements"][:4]:
            print(f"  miss [{row['scorer'].split()[0]}][{miss['axis']}] {miss['variant']!r} -> {miss['variant_label']} (was {miss['base_label']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
