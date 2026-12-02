"""GoEmotions -> training-ready JSONL (spec §3.3, week 2).

Downloads the official GoEmotions split (Google Research, CC BY 4.0) and writes:

    training/data/raw/{train,dev,test}.tsv     cached download
    training/data/{train,dev,test}.jsonl       text + labels (+ weak VAD)
    training/data/stats.json                   per-label counts, needed for pos_weight

Why the TSVs and not ``datasets.load_dataset``: the raw files *are* the official
split, they are 7 MB, and skipping ``datasets`` keeps pyarrow out of the image.
``--source hf`` is available if you would rather go through the Hub.

Label order is taken from ``emotions.txt`` in the download and mapped **by name**
onto ``app/mapping/labels.py::EMOTIONS``; a silent order mismatch would poison
every downstream metric, so a mismatch is a hard error.

VAD: if ``--vad-lexicon`` points at the NRC-VAD file, valence/arousal are the mean
of the known tokens' scores. Without it, they are averaged from a per-emotion
prior table, which is weaker and labelled as such (``vad_source`` in the JSONL).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.mapping.labels import EMOTIONS  # noqa: E402

DATA_DIR = REPO_ROOT / "training" / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS = ("train", "dev", "test")

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
TOKEN_RE = re.compile(r"[A-Za-z']+")
#: Second column of a pre-aggregated row: "0" / "4,27" / "12,13,27".
_LABEL_IDS_RE = re.compile(r"\d+(,\d+)*")

#: Weak stand-in for NRC-VAD: one (valence, arousal) point per emotion, averaged
#: over the labels an example carries. Directionally right, dimensionally poor —
#: which is exactly why the real lexicon path exists.
EMOTION_PRIOR_VAD: dict[str, tuple[float, float]] = {
    "admiration": (0.75, 0.55), "amusement": (0.80, 0.70), "anger": (-0.85, 0.85),
    "annoyance": (-0.55, 0.60), "approval": (0.65, 0.40), "caring": (0.70, 0.45),
    "confusion": (-0.20, 0.50), "curiosity": (0.30, 0.55), "desire": (0.60, 0.65),
    "disappointment": (-0.65, 0.40), "disapproval": (-0.60, 0.55), "disgust": (-0.80, 0.65),
    "embarrassment": (-0.45, 0.60), "excitement": (0.85, 0.85), "fear": (-0.75, 0.85),
    "gratitude": (0.80, 0.50), "grief": (-0.90, 0.55), "joy": (0.90, 0.65),
    "love": (0.90, 0.55), "nervousness": (-0.50, 0.70), "optimism": (0.70, 0.55),
    "pride": (0.75, 0.60), "realization": (0.05, 0.55), "relief": (0.60, 0.35),
    "remorse": (-0.60, 0.50), "sadness": (-0.80, 0.35), "surprise": (0.05, 0.80),
    "neutral": (0.00, 0.30),
}


def download(name: str, url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    print(f"  fetching {url}")
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as handle:
        handle.write(response.read())
    return destination


def fetch_raw(force: bool = False) -> list[str]:
    """Download (or reuse) the three TSVs and ``emotions.txt``; return label order."""
    if force:
        for split in SPLITS:
            (RAW_DIR / f"{split}.tsv").unlink(missing_ok=True)
        (RAW_DIR / "emotions.txt").unlink(missing_ok=True)

    for split in SPLITS:
        download(split, f"{BASE_URL}/{split}.tsv", RAW_DIR / f"{split}.tsv")
    emotions_file = download("emotions.txt", f"{BASE_URL}/emotions.txt", RAW_DIR / "emotions.txt")

    order = [
        line.strip()
        for line in emotions_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if set(order) != set(EMOTIONS):
        missing = sorted(set(EMOTIONS) - set(order))
        extra = sorted(set(order) - set(EMOTIONS))
        raise SystemExit(
            f"label mismatch with app/mapping/labels.py — missing {missing}, unexpected {extra}"
        )
    return order


def _labels_from_ids(
    ids: list[str], order: list[str], path: Path, line_number: int
) -> list[str]:
    """Map rater label ids to names, with the file position in any error."""
    labels: list[str] = []
    for raw in ids:
        try:
            index = int(raw)
        except ValueError as exc:
            raise SystemExit(f"{path.name}:{line_number}: bad label id {raw!r}") from exc
        if not 0 <= index < len(order):
            raise SystemExit(f"{path.name}:{line_number}: label id {index} out of range")
        labels.append(order[index])
    return list(dict.fromkeys(labels))


def read_tsv_split(path: Path, order: list[str], min_agreement: int) -> list[dict]:
    """Parse one split in either layout the GoEmotions repository ships.

    * **pre-aggregated** (what ``data/{train,dev,test}.tsv`` contains):
      ``text \\t label_ids \\t comment_id`` — the authors already applied
      majority voting, so ``min_agreement`` does not apply and every listed label
      is kept.
    * **per-rater** (the raw annotated dump): ``text \\t id \\t rater \\t rater \\
      rater`` — a label is kept when at least ``min_agreement`` raters chose it.

    The layouts are distinguished by the second column: label ids are digits and
    commas, comment ids are alphanumeric hashes. Rows whose raters agree on
    nothing are dropped rather than turned into all-zero examples.
    """
    rows: list[dict] = []
    simplified: bool | None = None

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        for line_number, row in enumerate(reader, start=1):
            if len(row) < 2 or not row[0].strip():
                continue

            if simplified is None:
                simplified = bool(_LABEL_IDS_RE.fullmatch(row[1].strip() or ""))

            if simplified:
                ids = [cell for cell in row[1].split(",") if cell.strip()]
                labels = _labels_from_ids(ids, order, path, line_number)
                keep = sorted(labels)
            else:
                votes: Counter[str] = Counter()
                for cell in row[2:]:
                    for raw_index in cell.split(","):
                        if raw_index.strip():
                            votes[raw_index.strip()] += 1
                keep = sorted(
                    _labels_from_ids(
                        [index for index, count in votes.items() if count >= min_agreement],
                        order,
                        path,
                        line_number,
                    )
                )

            if keep:
                rows.append({"text": row[0], "labels": keep})
    return rows


def read_hf_split(split: str, min_agreement: int = 1) -> list[dict]:  # pragma: no cover
    """Alternative source: the Hub dataset. Needs ``pip install datasets``."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("--source hf needs `pip install datasets`") from exc

    name = "validation" if split == "dev" else split
    dataset = load_dataset("google/goemotions", "simplified", split=name)
    names = dataset.features["labels"].feature.names
    rows: list[dict] = []
    for example in dataset:
        labels = sorted(names[index] for index in example["labels"])
        if labels:
            rows.append({"text": example["text"], "labels": labels})
    return rows


def load_vad_lexicon(path: Path | None) -> dict[str, tuple[float, float]] | None:
    """Parse NRC-VAD (``term<TAB>valence<TAB>arousal<TAB>dominance``, header optional)."""
    if path is None:
        return None
    scores: dict[str, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            try:
                scores[parts[0].strip().lower()] = (float(parts[1]), float(parts[2]))
            except ValueError:
                continue  # header row
    if not scores:
        raise SystemExit(f"{path}: no usable rows; expected term/valence/arousal")
    return scores


def weak_vad(
    text: str, labels: list[str], lexicon: dict[str, tuple[float, float]] | None
) -> tuple[float, float, str]:
    """Valence/arousal for one example, and where the numbers came from."""
    if lexicon is not None:
        hits = [
            lexicon[token.lower()]
            for token in TOKEN_RE.findall(text)
            if token.lower() in lexicon
        ]
        if hits:
            valence = sum(hit[0] for hit in hits) / len(hits)
            arousal = sum(hit[1] for hit in hits) / len(hits)
            return round(valence, 4), round(arousal, 4), "nrc-vad"

    points = [EMOTION_PRIOR_VAD[label] for label in labels if label in EMOTION_PRIOR_VAD]
    if not points:
        return 0.0, 0.5, "emotion-prior"
    valence = sum(point[0] for point in points) / len(points)
    arousal = sum(point[1] for point in points) / len(points)
    return round(valence, 4), round(arousal, 4), "emotion-prior"


def build_split(
    split: str,
    order: list[str],
    lexicon: dict[str, tuple[float, float]] | None,
    *,
    source: str,
    min_agreement: int,
    limit: int = 0,
) -> list[dict]:
    if source == "hf":
        rows = read_hf_split(split)
    else:
        rows = read_tsv_split(RAW_DIR / f"{split}.tsv", order, min_agreement)

    if limit:
        rows = rows[:limit]

    output: list[dict] = []
    for row in rows:
        valence, arousal, vad_source = weak_vad(row["text"], row["labels"], lexicon)
        output.append(
            {
                "text": row["text"],
                "labels": row["labels"],
                "valence": valence,
                "arousal": arousal,
                "vad_source": vad_source,
            }
        )
    return output


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_stats(per_split: dict[str, list[dict]], order: list[str]) -> dict:
    counts = {label: 0 for label in order}
    for row in per_split["train"]:
        for label in row["labels"]:
            counts[label] += 1

    total = len(per_split["train"])
    # BCEWithLogitsLoss expects ~neg/pos; clamp so an unseen label cannot blow up.
    pos_weight = {
        label: round(min((total - count) / count, 50.0), 3) if count else 1.0
        for label, count in counts.items()
    }
    return {
        "labels": list(order),
        "splits": {name: len(rows) for name, rows in per_split.items()},
        "train_label_counts": counts,
        "pos_weight": pos_weight,
        "examples_per_label_avg": round(
            sum(len(row["labels"]) for row in per_split["train"]) / max(total, 1), 3
        ),
        "vad_source_counts": dict(
            Counter(row["vad_source"] for row in per_split["train"])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("tsv", "hf"), default="tsv")
    parser.add_argument(
        "--min-agreement",
        type=int,
        default=2,
        help="raters that must agree before a label is kept (tsv source only)",
    )
    parser.add_argument("--vad-lexicon", type=Path, default=None,
                        help="NRC-VAD TSV; without it, emotion-prior VAD is used")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="keep only N rows per split")
    args = parser.parse_args()

    print(f"source: {args.source}")
    order = fetch_raw(force=args.force_download) if args.source == "tsv" else list(EMOTIONS)
    lexicon = load_vad_lexicon(args.vad_lexicon)
    print(f"vad lexicon: {'nrc-vad' if lexicon else 'emotion-prior (weak supervision)'}")

    per_split: dict[str, list[dict]] = {}
    for split in SPLITS:
        rows = build_split(
            split,
            order,
            lexicon,
            source=args.source,
            min_agreement=args.min_agreement,
            limit=args.limit,
        )
        per_split[split] = rows
        write_jsonl(DATA_DIR / f"{split}.jsonl", rows)
        average = sum(len(row["labels"]) for row in rows) / max(len(rows), 1)
        print(f"  {split}: {len(rows)} examples, {average:.2f} labels/example")

    stats = build_stats(per_split, order)
    stats_path = DATA_DIR / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    top = sorted(stats["train_label_counts"].items(), key=lambda item: -item[1])[:5]
    print("  most common labels:", ", ".join(f"{label}={count}" for label, count in top))
    print(f"  wrote {DATA_DIR.relative_to(REPO_ROOT)}/ and {stats_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
